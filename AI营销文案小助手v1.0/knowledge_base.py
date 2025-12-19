from pathlib import Path
from typing import List, Tuple


DATA_DIR = Path("data")
DEFAULT_KB_PATH = DATA_DIR / "knowledge_base.txt"


def load_knowledge_base(path: Path | None = None) -> List[str]:
    """
    加载知识库文件，简单按空行切分为“段落片段”。
    用户可以将自己的营销经验、品牌手册、案例等写在 data/knowledge_base.txt 中。
    """
    kb_path = path or DEFAULT_KB_PATH
    if not kb_path.exists():
        return []

    text = kb_path.read_text(encoding="utf-8", errors="ignore")
    # 简单按空行拆成段落
    raw_chunks = [seg.strip() for seg in text.split("\n\n") if seg.strip()]
    return raw_chunks


def simple_retrieval(query: str, kb_chunks: List[str], top_k: int = 5) -> List[Tuple[str, int]]:
    """
    非向量检索的极简版：统计 query 词在各段落中出现的次数，按相关度排序。
    返回 [(chunk, score), ...]
    """
    if not kb_chunks or not query.strip():
        return []

    # 非严格分词：按空白与常见标点粗略分割
    import re

    tokens = [t for t in re.split(r"[，。、“”、：:\s,.!?！？;；]", query) if t]

    scored: List[Tuple[str, int]] = []
    for chunk in kb_chunks:
        score = sum(chunk.count(t) for t in tokens)
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


