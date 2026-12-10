# 数据目录说明

- `raw/`：原始文档，只放 .txt / .md，不要直接改内容。
- `interim/`：`rag-ingest` 产出的 jsonl，可随时重建。
- `processed/`：特征表、训练数据（如 `intents.csv`）。
- `eval/`：评测集。`qa.jsonl` 为正式评测集，格式见 `qa.example.jsonl`。

约定：任何进入 `processed/` 的数据都要能由上游脚本重新生成，禁止手工修补。
