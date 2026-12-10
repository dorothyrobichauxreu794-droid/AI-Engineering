# RAG 知识助手

ldh-28 周学习计划的旗舰项目骨架。目标：把本地文档变成**可检索、可评估、可上线**的问答服务。

## 目录结构

```
learn/
├── configs/base.yaml          # 全局配置（分块、top_k、模型）
├── data/
│   ├── raw/                   # 原始文档（.txt / .md）
│   ├── interim/               # 清洗后的 jsonl
│   ├── processed/             # 特征表 / 训练数据
│   └── eval/                  # 评测集（问题 + 标准来源）
├── src/rag_assistant/
│   ├── config.py              # 配置加载（YAML + 环境变量）
│   ├── data/                  # ingest / clean / chunk
│   ├── retrieval/             # 索引与检索（当前 TF-IDF）
│   ├── rag/                   # 检索 + 生成主流程
│   ├── models/                # 意图分类器等传统模型
│   ├── eval/                  # recall@k 评估
│   └── api/                   # FastAPI 服务
├── tests/                     # pytest
└── artifacts/                 # 索引与模型产物（不入库）
```

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

1. 把文档放进 `data/raw/`（仓库自带一篇示例）
2. 采集与建索引：`rag-ingest` → `rag-index`
3. 评测集：`data/eval/qa.jsonl` 已内置 6 条，按同样格式继续扩充
4. 提问：`rag-ask "这个项目用什么做检索？"`（需要先装 `.[llm]` 并启动 Ollama）
5. 起服务：`rag-api`，打开 http://127.0.0.1:8000/docs
6. 评估：`rag-eval`

## 和 28 周计划的对应

| 周次 | 用到的位置 |
|---|---|
| W1–W4 | 环境、`notebooks` 里做 EDA |
| W8 | `models/train_classifier.py` 跑第一个分类 baseline |
| W11 | `data/eval/qa.jsonl` 建立评测集 |
| W15–W18 | 深度学习实验，产物放 `artifacts/` |
| W22–W24 | 把 `retrieval/` 从 TF-IDF 换成 embedding + 向量库 |
| W25 | `eval/run_eval.py` 跑 recall@k 并迭代 |
| W26–W27 | `api/` 服务化 + Docker 部署 |
| W28 | 安全加固、README、演示 |

## 升级路径

- 检索：TF-IDF（零配置）→ sentence-transformers + Chroma/pgvector（W22）
- 生成：Ollama 本地模型 → 任意 OpenAI 兼容接口
- 评估：recall@k → 答案忠实度、相关性、拒答率（W25）

## 常用命令

```powershell
pytest                      # 跑测试
ruff check src              # 静态检查
```
