"""FastAPI service for the Environment Health AI Platform."""

from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .literature import LocalDocumentParser
from .model_export import build_deployment_bundle
from .orchestrator import ServiceRegistry
from .schemas import (
    AgentAnalysisRequest,
    ArticleRecord,
    LiteratureSearchRequest,
    NERRequest,
    RelationEvidence,
    RiskPredictionRequest,
)
from .training import KaggleDataManager, train_pubmedbert_ner

LOGGER = logging.getLogger(__name__)
SETTINGS = get_settings()
logging.basicConfig(
    level=getattr(logging, SETTINGS.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize reusable models/connections once and close them cleanly."""

    registry = ServiceRegistry(SETTINGS)
    registry.start()
    app.state.registry = registry
    yield
    registry.close()


app = FastAPI(
    title=SETTINGS.app_name,
    version=SETTINGS.app_version,
    description=(
        "Full-text PubMed/PMC mining, PubMedBERT NER, Neo4j pollutant-disease graph, "
        "real-time AQI, trainable risk prediction, and an OpenAI-compatible LLM agent."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=SETTINGS.parsed_cors_origins,
    allow_credentials=SETTINGS.parsed_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RAGBuildRequest(BaseModel):
    articles: list[ArticleRecord]


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)


class KGIngestRequest(BaseModel):
    relations: list[RelationEvidence]


def registry_from(request: Request) -> ServiceRegistry:
    return request.app.state.registry


async def _save_upload(file: UploadFile, destination_dir: Path, max_mb: int) -> Path:
    """Stream an uploaded file to a sanitized, unique local path."""

    destination_dir.mkdir(parents=True, exist_ok=True)
    original = Path(file.filename or "upload.bin").name
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", original)
    destination = destination_dir / f"{uuid4().hex}_{safe_name}"
    max_bytes = max_mb * 1024 * 1024
    written = 0
    try:
        with destination.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"Upload exceeds {max_mb} MB.")
                handle.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    return destination


def _parse_feature_columns(value: str) -> list[str] | None:
    value = value.strip()
    if not value:
        return None
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass
    return [item.strip() for item in value.split(",") if item.strip()]


@app.get("/", tags=["system"])
def root() -> dict[str, Any]:
    return {
        "name": SETTINGS.app_name,
        "version": SETTINGS.app_version,
        "docs": "/docs",
        "health": "/health",
        "disclaimer": "Research and public-health decision support; not a clinical diagnosis.",
    }


@app.get("/health", tags=["system"])
def health(request: Request) -> dict[str, Any]:
    return registry_from(request).health()


@app.post("/literature/search-fulltext", tags=["literature"])
def search_fulltext(payload: LiteratureSearchRequest, request: Request) -> dict[str, Any]:
    """Search PubMed and return complete PMC articles; abstract-only records can be excluded."""

    registry = registry_from(request)
    try:
        records = registry.pubmed.search_and_fetch_full_text(
            payload.query,
            max_results=payload.max_results,
            require_full_text=payload.require_full_text,
        )
        return {
            "query": payload.query,
            "count": len(records),
            "require_full_text": payload.require_full_text,
            "articles": [record.model_dump() for record in records],
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"NCBI retrieval failed: {exc}") from exc


@app.post("/literature/upload-fulltext", tags=["literature"])
async def upload_fulltext(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF, JATS XML/NXML, TXT, or Markdown")],
    run_ner: Annotated[bool, Form()] = True,
    ingest_graph: Annotated[bool, Form()] = False,
) -> dict[str, Any]:
    """Parse a user-supplied complete article and optionally run NER/graph ingestion."""

    registry = registry_from(request)
    path = await _save_upload(file, SETTINGS.resolved_upload_dir, SETTINGS.max_upload_mb)
    try:
        article = LocalDocumentParser().parse(path)
        output: dict[str, Any] = {"article": article.model_dump(), "saved_path": str(path)}
        if run_ner:
            ner_output = registry.ner.extract(article.full_text, include_lexicon_fallback=True)
            relations = registry.relations.extract(article.full_text, ner_output["entities"], article)
            output["ner"] = ner_output
            output["relations"] = [item.model_dump() for item in relations]
            if ingest_graph:
                if not registry.graph.health().get("connected"):
                    output["graph_warning"] = "Neo4j is not connected; relations were not ingested."
                else:
                    output["graph_ingestion"] = registry.graph.ingest_relations(relations)
        return output
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/ner/status", tags=["ner"])
def ner_status(request: Request) -> dict[str, Any]:
    return registry_from(request).ner.status()


@app.post("/ner/extract", tags=["ner"])
def extract_entities(payload: NERRequest, request: Request) -> dict[str, Any]:
    return registry_from(request).ner.extract(
        payload.text,
        include_lexicon_fallback=payload.include_lexicon_fallback,
    )


@app.post("/rag/build", tags=["rag"])
def build_rag(payload: RAGBuildRequest, request: Request) -> dict[str, Any]:
    try:
        return registry_from(request).rag.build(payload.articles)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/rag/query", tags=["rag"])
def query_rag(payload: RAGQueryRequest, request: Request) -> dict[str, Any]:
    try:
        results = registry_from(request).rag.query(payload.query, payload.k)
        return {"query": payload.query, "count": len(results), "results": results}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/kg/relations", tags=["knowledge-graph"])
def query_graph(
    request: Request,
    pollutant: str | None = Query(default=None),
    disease: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=500),
) -> dict[str, Any]:
    graph = registry_from(request).graph
    if not graph.health().get("connected"):
        raise HTTPException(status_code=503, detail=graph.health())
    return {"relations": graph.query_relations(pollutant, disease, limit)}


@app.post("/kg/ingest", tags=["knowledge-graph"])
def ingest_graph(payload: KGIngestRequest, request: Request) -> dict[str, Any]:
    graph = registry_from(request).graph
    if not graph.health().get("connected"):
        raise HTTPException(status_code=503, detail=graph.health())
    results = graph.ingest_relations(payload.relations)
    return {"requested": len(payload.relations), "results": results}


@app.post("/kg/seed", tags=["knowledge-graph"])
def seed_graph(request: Request) -> dict[str, Any]:
    graph = registry_from(request).graph
    if not graph.health().get("connected"):
        raise HTTPException(status_code=503, detail=graph.health())
    seed_path = SETTINGS.resolved_data_dir / "seed_pollutant_disease.csv"
    return {"seed_path": str(seed_path), "results": graph.seed_from_csv(seed_path)}


@app.get("/aqi/current", tags=["air-quality"])
def current_aqi(
    request: Request,
    latitude: float = Query(ge=-90, le=90),
    longitude: float = Query(ge=-180, le=180),
    timezone: str = Query(default="auto"),
) -> dict[str, Any]:
    try:
        return registry_from(request).aqi.current(latitude, longitude, timezone)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AQI retrieval failed: {exc}") from exc


@app.get("/aqi/forecast", tags=["air-quality"])
def forecast_aqi(
    request: Request,
    latitude: float = Query(ge=-90, le=90),
    longitude: float = Query(ge=-180, le=180),
    forecast_days: int = Query(default=3, ge=1, le=7),
    timezone: str = Query(default="auto"),
) -> dict[str, Any]:
    try:
        return registry_from(request).aqi.forecast(
            latitude, longitude, forecast_days=forecast_days, timezone=timezone
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AQI forecast failed: {exc}") from exc


@app.post("/risk/predict", tags=["risk"])
def predict_risk(payload: RiskPredictionRequest, request: Request) -> dict[str, Any]:
    registry = registry_from(request)
    aqi_payload = None
    if payload.latitude is not None and payload.longitude is not None:
        try:
            aqi_payload = registry.aqi.current(payload.latitude, payload.longitude)
        except Exception as exc:
            LOGGER.warning("Live AQI was unavailable for risk prediction: %s", exc)
    features = registry.risk_model.merge_live_aqi_features(
        aqi_payload,
        supplied_features=payload.features,
        profile=payload.profile,
    )
    return {
        "aqi": aqi_payload,
        "features": features,
        "prediction": registry.risk_model.predict(features),
    }


@app.post("/training/risk", tags=["training"])
async def train_risk_model(
    request: Request,
    file: Annotated[UploadFile, File(description="CSV, Parquet, JSON/JSONL, or Excel table")],
    target_column: Annotated[str, Form()],
    feature_columns: Annotated[str, Form()] = "",
    task: Annotated[Literal["auto", "classification", "regression"], Form()] = "auto",
    positive_label: Annotated[str | None, Form()] = None,
) -> dict[str, Any]:
    """Upload a table, train the risk model, and persist a downloadable joblib bundle."""

    path = await _save_upload(file, SETTINGS.resolved_upload_dir, SETTINGS.max_upload_mb)
    try:
        frame = KaggleDataManager.load_table(path)
        registry = registry_from(request)
        metadata = registry.risk_model.train(
            dataframe=frame,
            target_column=target_column,
            feature_columns=_parse_feature_columns(feature_columns),
            task=task,
            positive_label=positive_label,
        )
        bundle = build_deployment_bundle(settings=SETTINGS)
        return {
            "dataset_path": str(path),
            "dataset_rows": len(frame),
            "training": metadata,
            "deployment_bundle": str(bundle),
            "download_endpoint": "/models/download",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Risk training failed: {exc}") from exc


@app.post("/training/ner", tags=["training"])
async def train_ner_model(
    request: Request,
    file: Annotated[UploadFile, File(description="CoNLL/TXT, CSV, JSON, or JSONL NER labels")],
    epochs: Annotated[float, Form(ge=0.1, le=50)] = 3.0,
    batch_size: Annotated[int, Form(ge=1, le=128)] = 8,
    learning_rate: Annotated[float, Form(gt=0, le=0.01)] = 2e-5,
) -> dict[str, Any]:
    """Fine-tune PubMedBERT token classification and hot-reload the checkpoint."""

    path = await _save_upload(file, SETTINGS.resolved_upload_dir, SETTINGS.max_upload_mb)
    try:
        metadata = train_pubmedbert_ner(
            dataset_path=path,
            output_dir=SETTINGS.resolved_ner_model_path,
            base_model=SETTINGS.ner_base_model,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        registry = registry_from(request)
        registry.reload_ner()
        bundle = build_deployment_bundle(settings=SETTINGS)
        return {
            "training": metadata,
            "deployment_bundle": str(bundle),
            "download_endpoint": "/models/download",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"NER training failed: {exc}") from exc


@app.post("/agent/analyze", tags=["agent"])
def agent_analyze(payload: AgentAnalysisRequest, request: Request) -> dict[str, Any]:
    return registry_from(request).orchestrator.analyze(payload)


@app.post("/models/export", tags=["models"])
def export_models() -> dict[str, Any]:
    path = build_deployment_bundle(settings=SETTINGS)
    return {"bundle": str(path), "download_endpoint": "/models/download"}


@app.get("/models/download", tags=["models"])
def download_models() -> FileResponse:
    path = SETTINGS.resolved_artifact_dir / "environment_health_ai_deployment_bundle.zip"
    if not path.exists():
        path = build_deployment_bundle(settings=SETTINGS)
    return FileResponse(
        path=str(path),
        media_type="application/zip",
        filename=path.name,
    )
