"""配置加载：YAML 打底，环境变量覆盖。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "base.yaml"


@dataclass(frozen=True)
class Settings:
    root: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    eval_dir: Path
    artifact_dir: Path
    chunk_size: int
    chunk_overlap: int
    top_k: int
    llm_model: str
    llm_host: str
    temperature: float


def load_settings(config_path: str | Path | None = None) -> Settings:
    """读取配置；环境变量优先级高于 YAML。"""
    load_dotenv(ROOT / ".env")
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    data = data or {}

    paths = data.get("paths", {})
    chunk = data.get("chunk", {})
    retrieval = data.get("retrieval", {})
    llm = data.get("llm", {})

    def resolve(key: str, default: str) -> Path:
        return (ROOT / paths.get(key, default)).resolve()

    return Settings(
        root=ROOT,
        raw_dir=resolve("raw", "data/raw"),
        interim_dir=resolve("interim", "data/interim"),
        processed_dir=resolve("processed", "data/processed"),
        eval_dir=resolve("eval", "data/eval"),
        artifact_dir=resolve("artifacts", "artifacts"),
        chunk_size=int(chunk.get("size", 800)),
        chunk_overlap=int(chunk.get("overlap", 120)),
        top_k=int(retrieval.get("top_k", 5)),
        llm_model=os.getenv("OLLAMA_MODEL", llm.get("model", "qwen2.5:7b")),
        llm_host=os.getenv("OLLAMA_HOST", llm.get("host", "http://127.0.0.1:11434")),
        temperature=float(llm.get("temperature", 0.2)),
    )
