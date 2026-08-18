"""Centralized application configuration.

All secrets and deployment-specific values are read from environment variables
(or a local ``.env`` file).  Keeping configuration outside source code makes the
same package usable in Kaggle, Docker, and a local Python environment.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings with safe defaults for local development."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # General application settings.
    app_name: str = "Environment Health AI Platform V9.1"
    app_version: str = "9.1.0"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[1])
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    upload_dir: Path = Path("uploads")
    artifact_dir: Path = Path("artifacts")

    # NCBI asks automated clients to identify a tool and contact email.
    ncbi_email: str = "your_email@example.com"
    ncbi_tool: str = "environment_health_ai_platform"
    ncbi_api_key: str | None = None
    ncbi_timeout_seconds: float = 45.0
    ncbi_max_retries: int = 4
    pubmed_default_max_results: int = 5
    require_pmc_full_text: bool = True

    # PubMedBERT/BiomedBERT NER.  The base checkpoint must be fine-tuned for
    # token classification before it can be used as a learned NER model.
    ner_base_model: str = (
        "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    )
    ner_model_path: Path = Path("models/pubmedbert_ner")
    ner_device: str = "auto"
    ner_chunk_chars: int = 1800
    ner_chunk_overlap_chars: int = 240
    enable_lexicon_fallback: bool = True

    # Full-text RAG index settings.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rag_index_path: Path = Path("models/fulltext_rag.faiss")
    rag_metadata_path: Path = Path("models/fulltext_rag_metadata.json")
    rag_chunk_chars: int = 1400
    rag_chunk_overlap_chars: int = 220
    rag_auto_build: bool = True

    # Neo4j settings.  Docker Compose supplies these values automatically.
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change_me_please"
    neo4j_database: str = "neo4j"
    neo4j_connect_on_startup: bool = True

    # OpenAI-compatible LLM endpoint.  ``base_url`` can point to OpenAI or a
    # compatible local/provider endpoint.  Chat Completions is the broadest
    # compatibility mode; Responses API can be selected when supported.
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_api_mode: Literal["chat_completions", "responses"] = "chat_completions"
    llm_timeout_seconds: float = 120.0
    llm_temperature: float = 0.1
    llm_max_evidence_chars: int = 60_000

    # Air-quality and risk-model settings.
    open_meteo_aqi_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aqi_timeout_seconds: float = 30.0
    risk_model_path: Path = Path("models/environment_health_risk.joblib")

    # API settings.
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "*"
    max_upload_mb: int = 100

    def resolve_path(self, value: Path) -> Path:
        """Resolve a path relative to the project root when needed."""

        value = Path(value).expanduser()
        return value if value.is_absolute() else (self.project_root / value).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_model_dir(self) -> Path:
        return self.resolve_path(self.model_dir)

    @property
    def resolved_upload_dir(self) -> Path:
        return self.resolve_path(self.upload_dir)

    @property
    def resolved_artifact_dir(self) -> Path:
        return self.resolve_path(self.artifact_dir)

    @property
    def resolved_ner_model_path(self) -> Path:
        return self.resolve_path(self.ner_model_path)

    @property
    def resolved_rag_index_path(self) -> Path:
        return self.resolve_path(self.rag_index_path)

    @property
    def resolved_rag_metadata_path(self) -> Path:
        return self.resolve_path(self.rag_metadata_path)

    @property
    def resolved_risk_model_path(self) -> Path:
        return self.resolve_path(self.risk_model_path)

    @property
    def parsed_cors_origins(self) -> list[str]:
        """Convert a comma-separated CORS setting into a list."""

        if self.cors_origins.strip() == "*":
            return ["*"]
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def llm_enabled(self) -> bool:
        """Return whether enough configuration exists to call an LLM."""

        # Some local compatible servers accept any non-empty placeholder key.
        return bool(self.llm_model.strip() and (self.llm_api_key.strip() or self.llm_base_url.strip()))

    def ensure_directories(self) -> None:
        """Create writable runtime directories if they do not already exist."""

        for directory in (
            self.resolved_data_dir,
            self.resolved_model_dir,
            self.resolved_upload_dir,
            self.resolved_artifact_dir,
            self.resolved_ner_model_path.parent,
            self.resolved_risk_model_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for dependency injection."""

    settings = Settings()
    settings.ensure_directories()
    return settings
