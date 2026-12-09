"""Runtime configuration. Every setting can be overridden with a FILINGLENS_* environment variable."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FILINGLENS_", env_file=".env", extra="ignore")

    # --- data ---------------------------------------------------------------------------------------
    data_dir: Path = ROOT / "data"
    corpus_path: Path = ROOT / "data" / "corpus" / "chunks.jsonl.gz"
    index_dir: Path = ROOT / "data" / "index"
    sec_user_agent: str = Field(default="", description="'Name email@domain' required by SEC fair-access policy")
    sec_max_rps: float = 5.0  # SEC allows 10/s; stay well under it

    # --- chunking -----------------------------------------------------------------------------------
    chunk_words: int = 220
    chunk_overlap: int = 40

    # --- retrieval ----------------------------------------------------------------------------------
    index_backend: str = "local"  # local | opensearch
    opensearch_url: str = "http://localhost:9200"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_mode: str = "hybrid_rerank"  # bm25 | dense | hybrid | hybrid_rerank
    candidates: int = 40
    top_k: int = 6
    rrf_k: int = 60
    refusal_threshold: float = -2.0  # cross-encoder logit below which we refuse

    # --- generation ---------------------------------------------------------------------------------
    # extractive = deterministic, no LLM, $0 (default). openai_compat = Ollama / LM Studio / any
    # OpenAI-compatible endpoint. anthropic = Claude (paid; blocked unless a budget is set).
    llm_provider: str = "extractive"
    llm_model: str = "llama3.1:8b"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = ""
    anthropic_model: str = "claude-opus-5-5"
    llm_timeout_s: float = 60.0
    llm_max_concurrency: int = 4

    # --- guardrails & limits ------------------------------------------------------------------------
    max_question_chars: int = 600
    daily_cost_budget_usd: float = 0.0  # 0 => paid providers are refused: cost-free by default
    rate_limit_per_minute: int = 30
    rate_limit_burst: int = 10
    rate_limit_backend: str = "memory"  # memory | redis
    redis_url: str = "redis://localhost:6379/0"
    api_keys: str = ""  # comma-separated; empty => open (rate-limited by client IP)
    trust_proxy_headers: bool = False

    # --- observability ------------------------------------------------------------------------------
    otel_exporter: str = "none"  # none | console | otlp
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
