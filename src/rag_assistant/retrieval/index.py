"""索引与检索。

默认实现用字符级 TF-IDF，对中文无需分词、零配置即可跑通。
升级时只需替换 build_index / search 的实现，接口保持不变。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag_assistant.config import load_settings
from rag_assistant.data.chunk import chunk_text

INDEX_FILE = "tfidf_index.joblib"


def load_documents(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_index(documents_path: Path, artifact_dir: Path, chunk_size: int, overlap: int) -> int:
    documents = load_documents(documents_path)
    chunks = []
    for doc in documents:
        for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}::{i}",
                    "doc_id": doc["doc_id"],
                    "source": doc["source"],
                    "text": piece,
                }
            )

    if not chunks:
        raise ValueError("没有可索引的分块：请先运行 rag-ingest")

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    matrix = vectorizer.fit_transform([chunk["text"] for chunk in chunks])

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks},
        artifact_dir / INDEX_FILE,
    )
    return len(chunks)


def load_index(artifact_dir: Path) -> dict:
    path = artifact_dir / INDEX_FILE
    if not path.exists():
        raise FileNotFoundError(f"索引不存在：{path}，请先运行 rag-index")
    return joblib.load(path)


def search(index: dict, query: str, top_k: int = 5) -> list[dict]:
    query_vec = index["vectorizer"].transform([query])
    scores = cosine_similarity(query_vec, index["matrix"]).ravel()
    order = scores.argsort()[::-1][:top_k]
    return [
        {**index["chunks"][i], "score": float(scores[i])}
        for i in order
        if scores[i] > 0
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="构建检索索引")
    parser.add_argument("--documents", default=None, help="默认 data/interim/documents.jsonl")
    parser.add_argument("--artifacts", default=None, help="默认 artifacts/")
    args = parser.parse_args()

    settings = load_settings()
    documents_path = (
        Path(args.documents) if args.documents else settings.interim_dir / "documents.jsonl"
    )
    artifact_dir = Path(args.artifacts) if args.artifacts else settings.artifact_dir

    if not documents_path.exists():
        raise SystemExit(f"找不到 {documents_path}，请先运行 rag-ingest")

    count = build_index(documents_path, artifact_dir, settings.chunk_size, settings.chunk_overlap)
    print(f"已索引 {count} 个分块 -> {artifact_dir / INDEX_FILE}")


if __name__ == "__main__":
    main()
