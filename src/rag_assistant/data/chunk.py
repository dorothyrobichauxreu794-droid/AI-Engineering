"""分块：滑动窗口 + 句子边界回退。"""

from __future__ import annotations

_BOUNDARIES = ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", "; ")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """把长文本切成有重叠的块。

    chunk_size 为单块最大字符数；overlap 为相邻块的重叠长度。
    """
    text = text.strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正数")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")

    chunks: list[str] = []
    start = 0
    total = len(text)

    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            end = _find_boundary(text, start, end)

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _find_boundary(text: str, start: int, end: int) -> int:
    """在窗口后半段找最靠后的自然边界；找不到就按长度硬切。"""
    window_start = start + int((end - start) * 0.5)
    window = text[window_start:end]
    best = -1
    best_len = 0
    for sep in _BOUNDARIES:
        pos = window.rfind(sep)
        if pos > best:
            best = pos
            best_len = len(sep)
    if best < 0:
        return end
    return window_start + best + best_len
