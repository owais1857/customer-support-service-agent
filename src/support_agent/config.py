from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local SQLite and telemetry file paths
    store_db_path: Path = Path("data/store.db")
    checkpoints_db_path: Path = Path("data/checkpoints.db")
    runtime_log_path: Path = Path("logs/runtime.jsonl")
    policies_dir: Path = Path("data/policies")

    # SQLite concurrency and async worker lease tuning
    sqlite_busy_timeout_ms: int = 5000
    worker_poll_interval_ms: int = 200
    job_lease_seconds: int = 180

    # Simulated RBAC token signing (Step 4C SSOT; override via AUTH_TOKEN_SECRET)
    auth_token_secret: SecretStr = SecretStr("voltcraft-local-dev-auth-secret-change-me")
    auth_token_ttl_seconds: int = 86400

    # Hybrid Policy RAG settings (Slice 2)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rag_top_k: int = 4
    rag_max_retrieval_hops: int = 3
    rag_min_cosine_sim: float = 0.71

    # Store policy & financial boundary settings (Slices 3 & 4 SSOT)
    return_window_days: int = 14
    auto_refund_max_cents: int = 5000
    refund_velocity_window_days: int = 90
    refund_velocity_max_auto_refunds: int = 2
    confirmation_max_reprompts: int = 1

    # 2-Model Gemini cascade & resilience settings
    gemini_api_key: SecretStr | None = None
    triage_model: str = "gemini-3.5-flash-lite"
    agent_model: str = "gemini-4-hydrogen"
    agent_fallback_model: str | None = "gemini-3.8-flash"
    llm_timeout_seconds: float = 90.0
    llm_timeout_max_retries: int = 0
    llm_max_retries: int = 3
    llm_base_backoff_seconds: float = 1.0
    llm_backoff_jitter_ratio: float = 0.25

    # Agent loop budgets, deferred tool loading & checkpoint hardening
    tool_search_top_k: int = 3
    max_tool_steps: int = 8
    max_unresolved_loops: int = 2
    langgraph_strict_msgpack: bool = True


def get_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    return Settings()