"""检索评估：recall@k。

评测集格式（data/eval/qa.jsonl，每行一条）：
{"question": "...", "source_ids": ["doc-a", "doc-b"], "reference": "可选的标准答案"}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_assistant.config import load_settings
from rag_assistant.retrieval.index import load_index, search


def load_eval_set(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(eval_set: list[dict], index: dict, top_k: int) -> dict:
    hits = 0
    misses = []
    for item in eval_set:
        results = search(index, item["question"], top_k)
        retrieved = {hit["doc_id"] for hit in results}
        if retrieved & set(item["source_ids"]):
            hits += 1
        else:
            misses.append(item["question"])

    total = len(eval_set)
    return {
        "total": total,
        "recall": hits / total if total else 0.0,
        "misses": misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="评估检索效果")
    parser.add_argument("--eval", default=None, help="评测集 jsonl，默认 data/eval/qa.jsonl")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    settings = load_settings()
    eval_path = Path(args.eval) if args.eval else settings.eval_dir / "qa.jsonl"
    if not eval_path.exists():
        raise SystemExit(f"找不到评测集 {eval_path}")

    top_k = args.top_k or settings.top_k
    result = evaluate(load_eval_set(eval_path), load_index(settings.artifact_dir), top_k)
    print(f"样本数 {result['total']}，recall@{top_k} = {result['recall']:.2%}")
    for question in result["misses"]:
        print(f"  未命中：{question}")


if __name__ == "__main__":
    main()
