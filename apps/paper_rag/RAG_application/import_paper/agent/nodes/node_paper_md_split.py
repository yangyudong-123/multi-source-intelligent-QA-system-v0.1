import re
import json
import os
import sys
from typing import List, Dict, Any, Tuple
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from RAG_application.logger.logger import logger
from RAG_application.import_paper.agent.state import ImportGraphState, PaperChunk
from RAG_application.utils.format_utils import format_state
from RAG_application.utils.task_utils import add_running_task, add_done_task

DEFAULT_MAX_CONTENT_LENGTH = 2000
MIN_CONTENT_LENGTH = 500
ABSTRACT_PATTERN = re.compile(r"(?is)(?:^|\n)#+\s*abstract\s*\n(.*?)(?=\n#+\s|\Z)")
TITLE_RE = re.compile(r"^(?P<level>#{1,6})\s+(?P<text>.+)$")





def _get_chunk_title(section: dict) -> str:
    return section.get("chunk_title") or section.get("title", "")


def step_1_get_inputs(state):
    """
    步骤1、获取并预处理输入数据
    功能：从状态字典中提取MD内容/文件标题/最大长度，做基础标准化
    :param state: 项目状态字典（ImportGraphState），包含md_content等核心键
    :return: 标准化后的MD内容/文件标题/单个Chunk最大长度（无内容则返回None,None,None）
    """
    # 提取原始md内容
    md_content = state.get("md_content")
    # 空内容兜底：无MD内容则直接返回，终止后续流程
    if not md_content:
        return None, None, None

    # 基础标准化，统一换行符
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    # 提取文件标题,没有就写"None Title File"
    file_title = state.get("file_title", "None Title File")
    # 配置好最大的Chunk长度
    max_len = DEFAULT_MAX_CONTENT_LENGTH

    logger.info(f"步骤1：输入数据预加载完成，文件标题：{file_title}，最大Chunk长度：{max_len}")

    return md_content, file_title, max_len


def step_2_md_split_by_title_hierarchy(md_content: str, file_title: str) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    按 MD 标题层级切分，维护标题栈，为每段填充 parent_title / section_level / section_path。
    """
    lines = md_content.split("\n")
    sections: List[Dict[str, Any]] = []
    title_count = 0
    in_code_block = False

    # 栈元素: {"level": int, "title": str, "raw": str}
    heading_stack: List[Dict[str, Any]] = []
    current_lines: List[str] = []
    current_meta: Dict[str, Any] | None = None

    def _build_meta(level: int, raw_title: str, clean_title: str) -> Dict[str, Any]:
        while heading_stack and heading_stack[-1]["level"] >= level:
            heading_stack.pop()

        parent_title = heading_stack[-1]["raw"] if heading_stack else ""
        heading_stack.append({"level": level, "title": clean_title, "raw": raw_title})
        section_path = " > ".join(item["title"] for item in heading_stack)

        return {
            "chunk_title": raw_title,
            "parent_title": parent_title,
            "section_level": level,
            "section_path": section_path,
            "source_file_name": file_title,
            "part": 0,
        }

    def _flush_section():
        nonlocal current_lines, current_meta
        if not current_lines or current_meta is None:
            return
        sections.append({**current_meta, "content": "\n".join(current_lines)})
        current_lines = []
        current_meta = None

    def _parse_heading_line(line: str) -> tuple[int, str, str]:
        """解析 MD 标题行，返回 (级别, 带#标题, 纯文本标题)。"""
        stripped = line.strip()
        match = TITLE_RE.match(stripped)
        if not match:
            return 0, stripped, stripped
        level = len(match.group("level"))
        clean_title = match.group("text").strip()
        return level, stripped, clean_title

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if not in_code_block:
            level, raw_title, clean_title = _parse_heading_line(line)
            if level > 0:
                _flush_section()
                current_meta = _build_meta(level, raw_title, clean_title)
                current_lines = [raw_title]
                title_count += 1
                logger.debug(f"识别到 MD 标题：{raw_title} | path={current_meta['section_path']}")
                continue

        current_lines.append(line)

    _flush_section()

    if title_count == 0:
        logger.warning(f"未识别到 MD 标题，全文作为单章节处理：{file_title}")
        sections = [{
            "chunk_title": "无标题",
            "parent_title": "",
            "section_level": 0,
            "section_path": file_title,
            "source_file_name": file_title,
            "part": 0,
            "content": md_content,
        }]

    logger.info(f"步骤2：MD 层级切分完成，识别到 {title_count} 个标题，共 {len(lines)} 行")
    return sections, title_count, len(lines)


def step_3_handle_no_title(sections, md_content, file_title, title_count):
    """
    无标题兜底（层级切分函数已处理 title_count==0，此处保持兼容）。
    """
    if title_count == 0:
        return sections
    logger.debug(f"步骤3：检测到 {title_count} 个有效标题，无需兜底")
    return sections


def _split_long_section(section: Dict[str, Any], max_length: int) -> List[Dict[str, Any]]:
    """
    超长章节二次切分，保留 MD 层级字段（parent_title / section_path 等）。
    """
    content = section.get("content", "") or ""
    if len(content) <= max_length:
        return [section]

    content = content.replace("\r\n", "\n").replace("\r", "\n")
    chunk_title = _get_chunk_title(section)
    prefix = f"{chunk_title}\n\n" if chunk_title else ""
    available_len = max_length - len(prefix)
    if available_len <= 0:
        logger.warning(f"章节标题过长，无法切分：{chunk_title[:20]}...")
        return [section]

    body = content
    if chunk_title and body.lstrip().startswith(chunk_title):
        body = body[body.find(chunk_title) + len(chunk_title):].lstrip()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=available_len,
        chunk_overlap=0,
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
    )

    sub_sections = []
    for idx, chunk in enumerate(splitter.split_text(body), start=1):
        text = chunk.strip()
        if not text:
            continue
        sub_title = f"{chunk_title}-{idx}" if chunk_title else f"chunk-{idx}"
        sub_sections.append({
            **section,
            "chunk_title": sub_title,
            "content": (prefix + text).strip(),
            "part": idx,
        })
    logger.info(f"过长章节切分完成，共生成 {len(sub_sections)} 个子章节")
    return sub_sections


def _merge_short_sections(sections: List[Dict[str, Any]], min_length: int = MIN_CONTENT_LENGTH):
    """
    过短章节合并：仅合并相邻且 section_path 相同的 chunk，避免跨章节合并。
    """
    if not sections:
        logger.debug("待合并 chunk 列表为空，直接返回")
        return []

    merged_sections = []
    current_chunk = None

    for sec in sections:
        if current_chunk is None:
            current_chunk = sec
            continue
        is_short_section = len(current_chunk["content"]) < min_length
        is_same_section = current_chunk.get("section_path") == sec.get("section_path")
        if is_short_section and is_same_section:
            next_content = sec["content"]
            next_title = _get_chunk_title(sec)
            if next_title and next_content.startswith(next_title):
                next_content = next_content[len(next_title):].lstrip()
            current_chunk["content"] += "\n\n" + next_content
            if "part" in sec:
                current_chunk["part"] = sec["part"]
        else:
            merged_sections.append(current_chunk)
            current_chunk = sec
    if current_chunk is not None:
        merged_sections.append(current_chunk)
    return merged_sections


def step_4_refine_chunks(sections, max_len):
    """
    步骤4、chunk精细化处理（核心：长切短合，适配大模型/检索）
    执行流程：1.切分超长章节 2.合并过短章节 3.父标题兜底（适配Milvus向量库schema）
    :param sections: 步骤3处理后的章节列表
    :param max_len: 单个chunk最大字符长度
    :return: 长度适中、低碎片化的最终chunk列表
    """
    if not max_len or max_len < 0:
        return sections

    # 阶段1：切分超长章节 → 所有章节长度控制在max_len内
    refined_split = []
    for sec in sections:
        # 对每个章节执行超长切分，结果平铺加入列表（避免嵌套）
        # extend 的作用就是： 把另一个列表（或可迭代对象）里的“元素”，一个个拆出来，直接追加到当前列表的尾部
        refined_split.extend(_split_long_section(sec, max_len))
    logger.info(f"步骤4.1：超长章节切分完成，共生成{len(refined_split)}个chunk")

    # 阶段2：合并过短章节 → 减少碎片化，提升后续检索/大模型调用效果
    final_sections = _merge_short_sections(refined_split)
    logger.info(f"步骤4.2：过短章节合并完成，最终得到{len(final_sections)}个chunk")

    # 兜底：补全层级字段，不覆盖 parent_title
    for sec in final_sections:
        if not isinstance(sec, dict):
            continue
        sec.setdefault("part", 0)
        sec.setdefault("parent_title", "")
        sec.setdefault("section_level", 0)
        if not sec.get("section_path"):
            sec["section_path"] = _get_chunk_title(sec)
        if not sec.get("chunk_title") and sec.get("title"):
            sec["chunk_title"] = sec["title"]
    logger.debug("步骤4.3：层级字段兜底完成")

    return final_sections


def step_5_print_stats(md_lines_count, sections):
    """
    步骤5、输出文档切分统计信息（日志记录，便于监控/调试）
    """
    chunk_num = len(sections)
    logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
    logger.info(f"MD原始文本总行数：{md_lines_count}")
    logger.info(f"最终生成chunk数量：{chunk_num}")
    if sections:
        first_title = _get_chunk_title(sections[0]) or "无标题"
        first_path = sections[0].get("section_path", "")
        logger.info(f"首个chunk标题预览：{first_title}")
        if first_path:
            logger.info(f"首个chunk层级路径：{first_path}")
    logger.info("-" * 110)


def step_6_to_paper_chunk(state, sections):
    paper_meta = state.get("paper_meta") or {}
    paper_id = paper_meta.get("paper_id", "")
    paper_title = paper_meta.get("paper_title") or state.get("file_title", "")
    source_file_name = paper_meta.get("source_file_name", "")

    chunks: list[PaperChunk] = []
    for idx, sec in enumerate(sections, start=1):
        chunks.append(
            {
                "content": sec.get("content", ""),
                "chunk_title": _get_chunk_title(sec),
                "parent_title": sec.get("parent_title", ""),
                "section_level": sec.get("section_level", 0),
                "section_path": sec.get("section_path", ""),
                "part": sec.get("part", 0),
                "source_file_name": source_file_name,
                "paper_id": paper_id,
                "paper_title": paper_title,
                "chunk_id": idx,
            }
        )
    return chunks


def step_7_backup(state, sections):
    """
    步骤7、Chunk 结果本地 JSON 备份（按 paper_id 子目录存放）。
    """
    local_dir = state.get("local_dir")
    if not local_dir:
        logger.warning("步骤7：未配置备份目录（local_dir），跳过 chunk 结果备份")
        return
    try:
        paper_id = (state.get("paper_meta") or {}).get("paper_id", "")
        backup_dir = os.path.join(local_dir, paper_id) if paper_id else local_dir
        os.makedirs(backup_dir, exist_ok=True)
        backup_path = os.path.join(backup_dir, "chunks.json")
        state["split_path"] = backup_path
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(
                sections,
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info(f"步骤7：chunk 结果备份成功，路径：{backup_path}")
    except Exception as e:
        logger.error(f"步骤7：chunk 结果备份失败，错误信息：{str(e)}", exc_info=False)


def node_paper_md_split(state: ImportGraphState) -> ImportGraphState | None:
    """
       【核心节点】文档切分主节点（node_paper_md_split）
       整体流程：加载输入→按MD标题初切→无标题兜底→长切短合→统计输出→结果备份
       核心目的：将长MD文档切分为长度适中的Chunk，适配大模型上下文窗口和向量检索
       后续扩展点：可在各步骤间新增Chunk元信息补充、自定义切分规则、向量入库前置处理等
       :param state: 项目状态字典（ImportGraphState），必须包含md_content/task_id；可选local_dir/max_content_length/file_title
       :return: 更新后的状态字典，
       """
    node_name = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行核心节点：【文档切分】{node_name}")
    add_running_task(state["task_id"], node_name)  #更新全局任务状态

    try:
        # =================== 步骤1、加载并标准化输入数据 ===================
        md_content, file_title, max_len = step_1_get_inputs(state)
        if md_content is None:
            return state

        # =================== 步骤2、按MD标题初次切分 ===================
        # 基于MD标题（#/##/###）切分文档为独立章节，自动跳过代码块内的伪标题，保证章节语义完整
        # 输出：初切后的章节列表、识别到的有效标题数量、MD原始文本总行数（为后续统计/日志使用）
        sections, title_count, md_lines_count = step_2_md_split_by_title_hierarchy(md_content, file_title)

        # =================== 步骤3、无标题场景兜底处理 ===================
        sections = step_3_handle_no_title(sections, md_content, file_title, title_count)

        # =================== 步骤4、chunk精细化处理，长切短合，统计输出 ===================
        # 作用： 将过长的章节按照【段落->句子】二次切分，过短的章节按照【同父段落】合并
        # 额外处理：对所有chunk做parent_title兜底，适配Milvus向量库必填字段要求
        # 输出：长度适中、语义完整、低碎片化的最chunk列表（可直接用于向量入库/大模型调用）
        sections = step_4_refine_chunks(sections, max_len)

        # =================== 步骤5、输出文档切分统计信息 ===================
        # 作用：打印核心统计数据，便于监控切分效果、调试问题（原始行数/最终Chunk数/首个Chunk预览）
        # 输出：无返回值，仅通过logger输出标准化统计日志
        step_5_print_stats(md_lines_count, sections)


        # ================== 步骤6、转换函数，为PaperChunk填写内容 ===================
        paper_chunks = step_6_to_paper_chunk(state, sections)
        state["chunks"] = paper_chunks

        # =================== 步骤7、结果备份 ===================
        # 作用1：将最终Chunk列表备份到local_dir目录的chunks.json，便于后续问题排查、数据复用
        # 作用2：将Chunk列表写入状态字典，传递给下一个节点（如向量入库、大模型摘要等）
        # 输出：状态字典新增chunks键；无local_dir则跳过备份，不影响主流程
        step_7_backup(state, paper_chunks)

    except Exception as e:
        logger.error(f">>> 核心节点执行失败：【文档切分】{node_name}，错误信息：{str(e)}", exc_info = True)

    return state


if __name__ == "__main__":
    from RAG_application.import_paper.agent.state import create_default_state

    md_path = r"E:\AI_Agent_Development\paper_RAG\paper_RAG\temp-files\test-paper-001\mineru_output\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.md"

    state = create_default_state(
        task_id="paper_001",
        local_dir=r"E:\AI_Agent_Development\paper_RAG\paper_RAG\temp-files\test-paper-001",
        file_title="REArtGS++",
        is_section_split_enabled=True,
        is_abstract_first_enabled=True,
    )
    state["paper_meta"] = {
        "paper_id": "test-paper-001",
        "paper_title": "REArtGS++",
        "source_file_name": "REArtGS++.pdf",
    }
    with open(md_path, "r", encoding="utf-8") as f:
        state["md_content"] = f.read()

    result = node_paper_md_split(state)
    print(f"chunks 数量: {len(result['chunks'])}")
    print(f"第一个chunks: {result['chunks'][0]}")
    print(f"备份路径: {result.get('split_path')}")