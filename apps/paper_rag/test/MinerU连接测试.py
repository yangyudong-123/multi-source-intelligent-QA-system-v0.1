import requests
from pathlib import Path
from RAG_application.config.mineru_config import mineru_config

BASE_URL = mineru_config.base_url.rstrip("/")
TOKEN = mineru_config.api_key


def test_mineru_batch_api():
    """测试 MinerU v4 批量接口是否可用（不实际上传 PDF）"""
    print("==== MinerU v4 连通测试 ====")
    print(f"接口地址: {BASE_URL}")
    print(f"当前密钥: {TOKEN[:15]}******")

    if not BASE_URL or not TOKEN:
        print(" 请在 .env 配置 MINERU_BASE_URL 和 MINERU_API_TOKEN")
        return False

    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json",
    }

    # 只申请上传链接，不上传文件
    resp = requests.post(
        f"{BASE_URL}/file-urls/batch",
        headers=headers,
        json={
            "files": [{"name": "test_connectivity.pdf"}],
            "model_version": "vlm",
        },
        timeout=30,
    )

    print(f"HTTP 状态码: {resp.status_code}")
    print(f"返回内容: {resp.text[:500]}")

    if resp.status_code != 200:
        print(" HTTP 请求失败")
        return False

    data = resp.json()
    if data.get("code") != 0:
        print(f" API 业务错误: {data}")
        return False

    batch_id = data["data"].get("batch_id")
    file_urls = data["data"].get("file_urls", [])
    print(f" 接口可用 | batch_id={batch_id}")
    print(f" 获得上传链接: {bool(file_urls)}")
    return True


def test_full_pdf_parse(pdf_path: str):
    """完整 PDF 解析测试（和 node_pdf_to_md 一致）"""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        print(f" PDF 不存在: {pdf_path}")
        return

    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json",
    }

    # 1. 申请上传链接
    resp = requests.post(
        f"{BASE_URL}/file-urls/batch",
        headers=headers,
        json={"files": [{"name": pdf_path.name}], "model_version": "vlm"},
        timeout=30,
    )
    data = resp.json()
    if data.get("code") != 0:
        print(f" 申请上传链接失败: {data}")
        return

    signed_url = data["data"]["file_urls"][0]
    batch_id = data["data"]["batch_id"]
    print(f" batch_id={batch_id}")

    # 2. 上传 PDF
    with open(pdf_path, "rb") as f:
        file_data = f.read()

    session = requests.Session()
    session.trust_env = False
    put_resp = session.put(signed_url, data=file_data, timeout=120)
    if put_resp.status_code != 200:
        put_resp = session.put(
            signed_url,
            data=file_data,
            headers={"Content-Type": "application/pdf"},
            timeout=120,
        )
    session.close()

    if put_resp.status_code != 200:
        print(f" 上传失败: {put_resp.status_code} {put_resp.text}")
        return

    print(" PDF 上传成功，开始轮询（这里可接 node_pdf_to_md 的 poll 逻辑）")


if __name__ == "__main__":
    ok = test_mineru_batch_api()
    if not ok:
        exit(1)

    pdf = r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf"
    test_full_pdf_parse(pdf)