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

    # SQLite concurrency and async worker lease tuning
    sqlite_busy_timeout_ms: int = 5000
    worker_poll_interval_ms: int = 200
    job_lease_seconds: int = 60

    # Optional in Slice 1 (no LLM calls yet); required starting Slice 2
    gemini_api_key: SecretStr | None = None


def get_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    return Settings()
