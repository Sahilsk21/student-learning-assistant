"""
Application configuration using pydantic-settings.

All settings are loaded from environment variables or a .env file.
Import the singleton `settings` object wherever config values are needed.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralised application settings loaded from .env / environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Google Gemini ──────────────────────────────────────────────────────────
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key (get free key at aistudio.google.com)",
    )
    gemini_chat_model: str = Field(
        default="gemini-2.5-flash",
        description="Gemini model name for chat / function calling",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-2",
        description="Gemini model name for text embeddings",
    )

    # ── Retrieval ──────────────────────────────────────────────────────────────
    semantic_similarity_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity to include a search result",
    )
    semantic_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of results returned by semantic search",
    )

    # ── Data paths ─────────────────────────────────────────────────────────────
    data_dir: Path = Field(
        default=Path("./data"),
        description="Directory containing the JSON data files",
    )

    @property
    def student_profile_path(self) -> Path:
        return self.data_dir / "student_profile.json"

    @property
    def performance_history_path(self) -> Path:
        return self.data_dir / "performance_history.json"

    @property
    def study_materials_path(self) -> Path:
        return self.data_dir / "study_materials.json"

    @property
    def upcoming_tests_path(self) -> Path:
        return self.data_dir / "upcoming_tests.json"

    # ── API ────────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_reload: bool = Field(default=True)

    # ── Logging ────────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    log_format: str = Field(default="console", pattern=r"^(json|console)$")

    # ── Agent ──────────────────────────────────────────────────────────────────
    agent_max_tool_rounds: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum tool-calling rounds per query (prevents infinite loops)",
    )


# ── Singleton ──────────────────────────────────────────────────────────────────
settings = Settings()
