from rag_assistant.data.chunk import chunk_text
from rag_assistant.data.clean import normalize_text, strip_front_matter


def test_chunk_empty_text():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_respects_size():
    text = "这是一句用来测试分块边界的句子。" * 100
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_chunk_keeps_overlap():
    text = "".join(f"第{i}段内容。" for i in range(200))
    chunks = chunk_text(text, chunk_size=120, overlap=30)
    assert len(chunks) >= 2
    assert chunks[0][-10:] in chunks[1]


def test_chunk_rejects_bad_params():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_normalize_text():
    assert normalize_text("a   b\r\n\r\n\r\nc") == "a b\n\nc"


def test_strip_front_matter():
    assert strip_front_matter("---\ntitle: x\n---\n正文") == "正文"
