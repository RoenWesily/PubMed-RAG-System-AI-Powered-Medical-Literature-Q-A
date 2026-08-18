"""Pydantic request/response schemas shared by services and FastAPI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ArticleRecord(BaseModel):
    """Normalized representation of a PubMed/PMC or uploaded full-text article."""

    model_config = ConfigDict(extra="allow")

    article_id: str
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    title: str = ""
    journal: str = ""
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    sections: dict[str, str] = Field(default_factory=dict)
    full_text: str = ""
    full_text_available: bool = False
    content_source: str = "unknown"
    license_text: str | None = None
    warnings: list[str] = Field(default_factory=list)


class EntitySpan(BaseModel):
    """One extracted entity span with character offsets in the source text."""

    text: str
    label: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    normalized_text: str | None = None
    backend: str = "unknown"

    @field_validator("end")
    @classmethod
    def end_must_be_nonnegative(cls, value: int) -> int:
        return value


class RelationEvidence(BaseModel):
    """Evidence connecting one pollutant to one disease."""

    pollutant: str
    disease: str
    relation: Literal[
        "ASSOCIATED_WITH",
        "INCREASES_RISK_OF",
        "DECREASES_RISK_OF",
        "NO_ASSOCIATION_WITH",
    ] = "ASSOCIATED_WITH"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    sentence: str = ""
    article_id: str = "unknown"
    pmid: str | None = None
    pmcid: str | None = None
    title: str = ""
    source: str = "literature_rule_extraction"


class LiteratureSearchRequest(BaseModel):
    query: str = Field(min_length=2)
    max_results: int = Field(default=3, ge=1, le=50)
    require_full_text: bool = True


class NERRequest(BaseModel):
    text: str = Field(min_length=1)
    include_lexicon_fallback: bool = True


class AQIRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    forecast_days: int = Field(default=3, ge=1, le=7)
    timezone: str = "auto"


class RiskPredictionRequest(BaseModel):
    """Risk input can use supplied measurements, live coordinates, or both."""

    features: dict[str, Any] = Field(default_factory=dict)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    profile: dict[str, Any] = Field(default_factory=dict)


class AgentAnalysisRequest(BaseModel):
    question: str = Field(min_length=3)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    profile: dict[str, Any] = Field(default_factory=dict)
    max_articles: int = Field(default=3, ge=1, le=20)
    ingest_graph: bool = True


class KGQueryRequest(BaseModel):
    pollutant: str | None = None
    disease: str | None = None
    limit: int = Field(default=25, ge=1, le=500)


class TrainingResult(BaseModel):
    task: str
    target_column: str
    feature_columns: list[str]
    metrics: dict[str, float | int | str | None]
    model_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)
