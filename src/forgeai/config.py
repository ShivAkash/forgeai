"""Application configuration loaded from YAML with environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    agent_model: str = "qwen2.5:7b-instruct"
    judge_model: str = "llama3.1:8b"
    timeout_seconds: float = Field(default=45, gt=0)
    max_retries: int = Field(default=6, ge=1, le=10)
    retry_backoff_seconds: float = Field(default=1.5, ge=0)
    cache_dir: Path = Path(".cache/forgeai")


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_size: int = Field(default=500, ge=50)
    overlap: int = Field(default=80, ge=0)
    top_k: int = Field(default=5, ge=1)
    hybrid_alpha: float = Field(default=0.5, ge=0, le=1)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_backend: Literal["hashing", "sentence_transformers"] = (
        "sentence_transformers"
    )
    minimum_relevance: float = Field(default=0.08, ge=0, le=1)
    groundability_min_similarity: float = Field(default=0.2, ge=0, le=1)
    groundability_supported_coverage: float = Field(default=0.5, ge=0, le=1)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)


def load_config(path: Path | str | None = None) -> AppConfig:
    config_path = Path(path) if path else Path("config/default.yaml")
    raw: dict[str, Any] = {}
    if config_path.is_file():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration must be a YAML object: {config_path}")
        raw = loaded

    llm = raw.setdefault("llm", {})
    overrides = {
        "base_url": "LLM_BASE_URL",
        "api_key": "LLM_API_KEY",
        "agent_model": "AGENT_MODEL",
        "judge_model": "JUDGE_MODEL",
        "cache_dir": "FORGEAI_CACHE_DIR",
    }
    for key, env_name in overrides.items():
        if value := os.getenv(env_name):
            llm[key] = value
    return AppConfig.model_validate(raw)
