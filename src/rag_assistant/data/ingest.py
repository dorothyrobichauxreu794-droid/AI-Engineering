"""采集：把 data/raw 下的文本文件转成 data/interim 的 jsonl。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from rag_assistant.config import load_settings
from rag_assistant.data.clean import normalize_text, strip_front_matter

SUPPORTED_SUFFIXES = {".txt", ".md"}


def iter_documents(raw_dir: Path) -> Iterator[Path]:
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def build_records(raw_dir: Path) -> list[dict]:
    records = []
    for path in iter_documents(raw_dir):
        text = path.read_text(encoding="utf-8", errors="ignore")
        records.append(
            {
                "doc_id": path.stem,
                "source": path.relative_to(raw_dir).as_posix(),
                "title": path.stem,
                "text": normalize_text(strip_front_matter(text)),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="采集原始文档")
    parser.add_argument("--input", default=None, help="原始文档目录，默认 data/raw")
    parser.add_argument("--output", default=None, help="输出 jsonl，默认 data/interim/documents.jsonl")
    args = parser.parse_args()

    settings = load_settings()
    raw_dir = Path(args.input) if args.input else settings.raw_dir
    output = Path(args.output) if args.output else settings.interim_dir / "documents.jsonl"

    records = build_records(raw_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"已采集 {len(records)} 篇文档 -> {output}")
    if not records:
        print(f"提示：把 .txt / .md 文件放进 {raw_dir} 后重试")


if __name__ == "__main__":
    main()
