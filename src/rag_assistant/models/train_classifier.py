"""意图分类器：100 行以内的传统 ML 练习，输入 CSV（text,label）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from rag_assistant.config import load_settings


def train(csv_path: Path, output_path: Path, text_column: str, label_column: str) -> None:
    frame = pd.read_csv(csv_path)
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"CSV 缺少列：{sorted(missing)}")

    train_x, test_x, train_y, test_y = train_test_split(
        frame[text_column],
        frame[label_column],
        test_size=0.2,
        random_state=42,
        stratify=frame[label_column],
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(train_x, train_y)
    print(classification_report(test_y, model.predict(test_x), zero_division=0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    print(f"模型已保存：{output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="训练查询意图分类器")
    parser.add_argument("--csv", default=None, help="默认 data/processed/intents.csv")
    parser.add_argument("--output", default=None, help="默认 artifacts/intent_clf.joblib")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args()

    settings = load_settings()
    csv_path = Path(args.csv) if args.csv else settings.processed_dir / "intents.csv"
    output = Path(args.output) if args.output else settings.artifact_dir / "intent_clf.joblib"

    if not csv_path.exists():
        raise SystemExit(f"找不到 {csv_path}")

    train(csv_path, output, args.text_column, args.label_column)


if __name__ == "__main__":
    main()
