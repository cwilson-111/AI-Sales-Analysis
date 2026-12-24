"""Settings, read from SCA_* environment variables and config/.env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / "config" / ".env"


def _default_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "SalesCallAnalysis"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCA_", env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    # HubSpot private app token (Settings > Integrations > Private Apps).
    hubspot_token: SecretStr
    hubspot_base_url: str = "https://api.hubapi.com"

    # Which model analyzes transcripts: "ollama" (local) or "openai" (hosted).
    analyzer: Literal["ollama", "openai"] = "ollama"
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:14b"
    # Largest context window to ask Ollama for; each call gets only what it needs.
    ollama_max_ctx: int = Field(default=32768, ge=4096)
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("SCA_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    openai_model: str = "gpt-5-mini"

    # faster-whisper model size and device ("auto" = GPU if it works, else CPU).
    whisper_model: str = "small"
    whisper_device: Literal["auto", "cuda", "cpu"] = "auto"

    # Tell the rep and the customer apart and label the transcript. Turn this off
    # with a small model: qwen2.5:7b often mixes up which voice is the rep.
    speaker_labels: bool = True

    poll_interval_seconds: int = Field(default=300, ge=30)
    # Only calls from the last N days are picked up.
    lookback_days: int = Field(default=30, ge=1)
    # Calls shorter than this are not analyzed (dials, voicemail drops).
    min_call_seconds: int = Field(default=30, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    max_recording_mb: int = Field(default=200, ge=1)

    # Add a timeline note to the call's contacts and deals.
    create_note: bool = True
    # Set ai_close_likelihood on the call's deals (newest call wins).
    update_deals: bool = True

    # Delete a call's transcript this many days after it finished. Unset keeps
    # transcripts until they are deleted by hand.
    transcript_days: int | None = Field(default=None, ge=1)

    data_dir: Path = Field(default_factory=_default_data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.sqlite3"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"
