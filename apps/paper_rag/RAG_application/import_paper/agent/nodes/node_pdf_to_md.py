import sys
import time
import zipfile
import shutil
import requests
from pathlib import Path

from RAG_application.logger.logger import logger
from RAG_application.config.mineru_config import mineru_config
from RAG_application.import_paper.agent.state import ImportGraphState
from RAG_application.utils.format_utils import format_state
from RAG_application.utils.task_utils import add_running_task, add_done_task

MINERU_BASE_URL = mineru_config.base_url
MINERU_API_TOKEN = mineru_config.api_key

def step_1_validate_paths(state):

    log_prefix = "[step_1_validate_paths] "

    pdf_path = (state.get("pdf_path") or "").strip()
    local_dir = (state.get("local_dir") or "").strip()
    paper_id = (state.get("paper_meta") or {}).get("paper_id", "")

    if not pdf_path:
        raise ValueError("缺少 pdf_path")
    if not local_dir:
        raise ValueError("缺少 local_dir")
    if not paper_id:
        raise ValueError("缺少 paper_meta.paper_id，请先在 node_entry 生成")

    pdf_path_obj = Path(pdf_path)

    # 文章 按 paper_id 分子目录
    output_dir_obj = Path(local_dir) / paper_id
    # 确保输出目录存在，不存在则递归创建
    if not output_dir_obj.exists():
        logger.info(f"{log_prefix}输出目录不存在，自动创建：{output_dir_obj.absolute()}")
        output_dir_obj.mkdir(parents = True, exist_ok = True)

    return pdf_path_obj, output_dir_obj


def step_2_upload_and_poll(pdf_path_obj):
    """
        步骤2：上传PDF至MinerU并轮询解析任务状态
        核心流程：配置校验 → 获取上传链接 → 文件上传（含重试） → 任务轮询（直至完成/失败/超时）
        参数：pdf_path_obj-已校验的PDF Path对象；output_dir_obj-输出目录Path对象
        返回：解析结果ZIP包下载链接full_zip_url
        异常：ValueError(配置缺失)、RuntimeError(请求/上传失败)、TimeoutError(任务超时)
    """
    if not MINERU_BASE_URL or not MINERU_API_TOKEN:
        raise ValueError("请在 .env 配置 MINERU_BASE_URL 和 MINERU_API_TOKEN")

    # 定义公共请求头
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {MINERU_API_TOKEN}",
    }

    # 向 MinerU 申请临时上传地址 & 批次 ID
    resp = requests.post(
        f"{MINERU_BASE_URL}/file-urls/batch",
        headers = headers,
        json = {"files": [{"name": pdf_path_obj.name}], "model_version": "vlm"},
        timeout = 30,
    )
    resp.raise_for_status()
    data = resp.json()
    if data["code"] != 0:
        raise RuntimeError(data)

    signed_url = data["data"]["file_urls"][0]  # PUT 上传用的临时地址
    batch_id = data["data"]["batch_id"]  # 本次上传批次唯一编号，后续用来查询解析进度

    with open(pdf_path_obj, "rb") as f:
        file_data = f.read()

    # 读取本地 PDF 二进制，PUT 上传到云端存储
    session = requests.Session()
    session.trust_env = False
    try:
        put_resp = session.put(signed_url, data = file_data, timeout = 120)
        if put_resp.status_code != 200:
            put_resp = session.put(
                signed_url,
                data = file_data,
                headers = {"Content-Type": "application/pdf"},
                timeout = 120,
            )
        if put_resp.status_code != 200:
            raise RuntimeError(put_resp.text)
    finally:
        session.close()

    # 循环轮询解析进度（核心阻塞等待逻辑）
    poll_url = f"{MINERU_BASE_URL}/extract-results/batch/{batch_id}"
    start = time.time()
    timeout_seconds = 300

    while time.time() - start < timeout_seconds:
        poll_resp = requests.get(poll_url, headers = headers, timeout = 10)
        poll_data = poll_resp.json()
        if poll_data["code"] != 0:
            raise RuntimeError(poll_data)

        results = poll_data["data"]["extract_result"]
        if not results:
            time.sleep(3)
            continue

        item = results[0]
        if item["state"] == "done":
            zip_url = item.get("full_zip_url")
            if not zip_url:
                raise RuntimeError("done 但未返回 full_zip_url")
            return zip_url
        if item["state"] == "failed":
            raise RuntimeError(item.get("err_msg", "MinerU 解析失败"))

        time.sleep(3)

    raise TimeoutError(f"MinerU 超时, batch_id={batch_id}")


def step_3_download_and_extract(zip_url, output_dir_obj, pdf_stem):
    zip_path = output_dir_obj / f"{pdf_stem}_result.zip"
    resp = requests.get(zip_url, timeout = 120)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)

    extract_dir = output_dir_obj / "mineru_output"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents = True, exist_ok = True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    md_files = list(extract_dir.rglob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"解压后无 md 文件: {extract_dir}")

    target_md = None
    for md in md_files:
        if md.stem == pdf_stem:
            target_md = md
            break
    if not target_md:
        for md in md_files:
            if md.name.lower() == "full.md":
                target_md = md
                break
    if not target_md:
        target_md = md_files[0]

    final_md = target_md
    if target_md.stem != pdf_stem:
        final_md = target_md.with_name(f"{pdf_stem}.md")
        target_md.rename(final_md)

    return str(final_md.resolve())


def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    func_name = sys._getframe().f_code.co_name
    logger.debug(f"【{func_name}】启动\n{format_state(state)}")

    if not state["is_pdf_read_enabled"]:
        logger.debug(f"【{func_name}】跳过，未启用PDF读取")
        return state

    add_running_task(state["task_id"], func_name)

    try:
        # 1. 校验PDF路径和输出目录
        pdf_path_obj, output_dir_obj = step_1_validate_paths(state)

        # 2. 上传PDF至MinerU并轮询解析结果
        zip_url = step_2_upload_and_poll(pdf_path_obj)

        # 3. 步骤3：下载ZIP包并提取MD文件
        md_path = step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)

        state["md_path"] = md_path
        with open(md_path, "r", encoding = "utf-8") as f:
            state["md_content"] = f.read()

        # 填写paper_meta
        paper_meta = dict(state.get("paper_meta") or {})
        paper_meta["source_file_name"] = pdf_path_obj.name  # 文件名
        # 填写paper_title
        lines = state["md_content"].splitlines()
        for line in lines[:5]:
            line = line.strip()
            if line.startswith("# "):
                paper_meta["paper_title"] = line.lstrip("# ").strip()
                state["file_title"] = paper_meta["paper_title"]
                break
        # 3. 抽取 Abstract
        import re
        abstract_match = re.search(
            r"(?is)(?:^|\n)#+\s*abstract\s*\n(.*?)(?=\n#+\s|\Z)",
            state["md_content"],
        )
        if abstract_match:
            paper_meta["abstract"] = abstract_match.group(1).strip()
        state["paper_meta"] = paper_meta

        logger.info(
            f"【{func_name}】完成 | md_path={md_path} | "
            f"length={len(state['md_content'])}"
        )
    except Exception as e:
        logger.error(f"【{func_name}】失败: {e}", exc_info = True)
        raise
    finally:
        add_done_task(state["task_id"], func_name)

    return state



if __name__ == "__main__":
    from RAG_application.import_paper.agent.state import create_default_state

    state = create_default_state(
        task_id="paper_001",
        local_file_path=r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf",
        pdf_path=r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf",
        local_dir=r"E:\AI_Agent_Development\paper_RAG\paper_RAG\temp-files",
        is_pdf_read_enabled=True,
    )
    # 先跑 node_entry 生成 paper_id，或手动填：
    state["paper_meta"]["paper_id"] = "test-paper-001"

    print("===== 运行前 state =====")
    print(format_state(state))

    result = node_pdf_to_md(state)
    print(result["md_path"])
    print(len(result["md_content"]))

    print("\n===== 运行后 state =====")
    print(format_state(result))











































