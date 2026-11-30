from pathlib import Path
import re
from langchain_core.documents import Document

SECTION_HEADER_RE = re.compile(
    r"\n?={10,}\s*\n([一二三四五六七八九十]+、[^\n=]+?)\s*\n={10,}\n?"
)


def clean_text(text: str) -> str:
    """去除装饰性连续等号与冗余空白，保留公式等号、列表换行及正常单空格。"""
    text = re.sub(r"={3,}", "", text)
    lines = [re.sub(r"[ \t]{2,}", " ", line.strip()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _split_long_body(body: str, max_len: int = 460) -> list[str]:
    if len(body) <= max_len:
        return [body]

    parts: list[str] = []
    current = ""
    for sent in re.split(r"(?<=。)", body):
        if not sent:
            continue
        if current and len(current) + len(sent) > max_len:
            parts.append(current.strip())
            current = sent
        else:
            current += sent
    if current.strip():
        parts.append(current.strip())
    return parts or [body]


def _make_doc(
    source: str,
    chunk_type: str,
    section: str,
    title: str,
    body: str,
) -> Document:
    header = f"【所属模块：{section} > {title}】" if title else f"【所属模块：{section}】"
    return Document(
        page_content=f"{header}\n{body}".strip(),
        metadata={
            "source": source,
            "type": chunk_type,
            "section": section,
            "title": title,
        },
    )


def split_knowledge_file(file_path: str) -> list[Document]:
    """按文档四级语义结构切分 knowledge.txt，并注入章节面包屑与结构化元数据。"""
    path = Path(file_path)
    raw_text = path.read_text(encoding="utf-8")
    source_name = path.name

    chunks: list[Document] = []
    parts = SECTION_HEADER_RE.split(raw_text)

    # 0. 文档开头【文档说明】
    preamble = clean_text(parts[0])
    if preamble:
        lines = preamble.splitlines()
        body = "\n".join(lines[1:]) if len(lines) > 1 else preamble
        chunks.append(
            _make_doc(
                source=source_name,
                chunk_type="overview",
                section="文档说明",
                title="适用范围与合同优先级",
                body=body,
            )
        )

    # 1. 遍历成对的 (一级章节标题, 章节正文)
    for idx in range(1, len(parts), 2):
        section = clean_text(parts[idx])
        body = clean_text(parts[idx + 1]) if idx + 1 < len(parts) else ""
        if not body:
            continue

        # 一、产品简介（整章单块）
        if "产品简介" in section:
            chunks.append(
                _make_doc(
                    source=source_name,
                    chunk_type="intro",
                    section=section,
                    title="系统定位与对接范围",
                    body=body,
                )
            )
            continue

        # 二、套餐说明（按四档版本独立切块）
        if "套餐说明" in section:
            plan_blocks = re.split(
                r"\n(?=\d+\.\s*(?:试用版|基础版|专业版|企业版))", body
            )
            for block in plan_blocks:
                block = block.strip()
                if not re.match(r"^\d+\.\s*", block):
                    continue
                lines = block.splitlines()
                title = lines[0].strip()
                plan_body = "\n".join(lines[1:]).strip()
                chunks.append(
                    _make_doc(
                        source=source_name,
                        chunk_type="plan",
                        section=section,
                        title=title,
                        body=plan_body,
                    )
                )
            continue

        # 九、典型客服问答口径（按「问：... 答：...」原子切块）
        if "典型客服问答口径" in section or body.startswith("问："):
            qa_pairs = re.split(r"\n(?=问：)", body)
            for qa in qa_pairs:
                qa = qa.strip()
                if not qa.startswith("问："):
                    continue
                first_line = qa.splitlines()[0].strip()
                chunks.append(
                    _make_doc(
                        source=source_name,
                        chunk_type="faq",
                        section=section,
                        title=first_line,
                        body=qa,
                    )
                )
            continue

        # 三～八章业务规则（按「1. 2. 3.」二级条款切块）
        sub_sections = re.split(r"\n(?=\d+\.\s+)", body)
        for sub in sub_sections:
            sub = sub.strip()
            if len(sub) < 15:
                continue
            lines = sub.splitlines()
            if re.match(r"^\d+\.\s+", lines[0]):
                title = lines[0].strip()
                rule_body = "\n".join(lines[1:]).strip() or title
            else:
                title = section
                rule_body = sub

            for piece in _split_long_body(rule_body, max_len=460):
                chunks.append(
                    _make_doc(
                        source=source_name,
                        chunk_type="rule",
                        section=section,
                        title=title,
                        body=piece,
                    )
                )

    return chunks