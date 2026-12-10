"""文本清洗：只做对检索有意义的规范化。"""

from __future__ import annotations

import re

_WHITESPACE = re.compile(r"[ \t\u3000]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """统一换行与空白，保留段落结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def strip_front_matter(text: str) -> str:
    """去掉 Markdown 开头的 YAML front matter。"""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].lstrip("\n")
    return text
