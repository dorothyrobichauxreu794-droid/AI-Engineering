"""RAG 主流程：检索 + 生成。"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

from rag_assistant.config import Settings, load_settings
from rag_assistant.retrieval.index import load_index, search

SYSTEM_PROMPT = (
    "你是知识库助手。只根据提供的资料回答；资料里没有的信息要明确说不知道。"
    "回答末尾用 [1][2] 标注引用的资料序号。"
)


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"[{i}] 来源：{hit['source']}\n{hit['text']}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"资料：\n{format_context(hits)}\n\n问题：{question}"},
    ]


def _client(settings: Settings):
    try:
        import ollama
    except ImportError as exc:
        raise RuntimeError('缺少 ollama 依赖，请先安装：pip install -e ".[llm]"') from exc
    return ollama.Client(host=settings.llm_host)


def _retrieve(question: str, settings: Settings) -> list[dict]:
    return search(load_index(settings.artifact_dir), question, settings.top_k)


def answer(question: str, settings: Settings | None = None) -> dict:
    settings = settings or load_settings()
    hits = _retrieve(question, settings)
    if not hits:
        return {"answer": "知识库里没有找到相关内容。", "sources": []}

    response = _client(settings).chat(
        model=settings.llm_model,
        messages=build_messages(question, hits),
        options={"temperature": settings.temperature},
    )
    return {
        "answer": response["message"]["content"],
        "sources": [
            {"source": hit["source"], "chunk_id": hit["chunk_id"], "score": hit["score"]}
            for hit in hits
        ],
    }


def stream_answer(question: str, settings: Settings | None = None) -> Iterator[str]:
    """逐段产出，供 SSE 接口使用。"""
    settings = settings or load_settings()
    hits = _retrieve(question, settings)
    if not hits:
        yield "知识库里没有找到相关内容。"
        return

    stream = _client(settings).chat(
        model=settings.llm_model,
        messages=build_messages(question, hits),
        options={"temperature": settings.temperature},
        stream=True,
    )
    for part in stream:
        content = part.get("message", {}).get("content", "")
        if content:
            yield content


def main() -> None:
    parser = argparse.ArgumentParser(description="向知识库提问")
    parser.add_argument("question", help="你的问题")
    args = parser.parse_args()

    result = answer(args.question)
    print(result["answer"])
    for i, hit in enumerate(result["sources"], start=1):
        print(f"[{i}] {hit['source']}  score={hit['score']:.3f}")


if __name__ == "__main__":
    main()
