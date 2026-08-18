"""Create a downloadable, locally deployable model and API bundle."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .config import Settings, get_settings

DEFAULT_PROJECT_FILES = [
    "ehai",
    "data",
    "README.md",
    "requirements.txt",
    "requirements-deploy.txt",
    "requirements-optional.txt",
    "scripts",
    "Dockerfile",
    "docker-compose.yml",
    ".env.example",
    "pyproject.toml",
]


def _copy_entry(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(
            source,
            destination,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
    elif source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def build_deployment_bundle(
    project_root: str | Path | None = None,
    output_zip: str | Path | None = None,
    settings: Settings | None = None,
    include_entries: Iterable[str] = DEFAULT_PROJECT_FILES,
) -> Path:
    """Package source, configuration templates, and trained local models."""

    settings = settings or get_settings()
    root = Path(project_root or settings.project_root).expanduser().resolve()
    output = (
        Path(output_zip).expanduser().resolve()
        if output_zip
        else settings.resolved_artifact_dir / "environment_health_ai_deployment_bundle.zip"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ehai_bundle_") as temp_dir:
        bundle_root = Path(temp_dir) / "environment_health_ai_platform"
        bundle_root.mkdir(parents=True, exist_ok=True)
        for entry in include_entries:
            source = root / entry
            if source.exists():
                _copy_entry(source, bundle_root / entry)

        # Include trained artifacts only when they exist; empty model directories
        # are not useful in a deployment bundle.
        models_destination = bundle_root / "models"
        models_destination.mkdir(parents=True, exist_ok=True)
        included_models: list[str] = []
        for model_path in (
            settings.resolved_risk_model_path,
            settings.resolved_ner_model_path,
            settings.resolved_rag_index_path,
            settings.resolved_rag_metadata_path,
            settings.resolved_rag_index_path.with_suffix(".npy"),
        ):
            if model_path.exists():
                destination = models_destination / model_path.name
                _copy_entry(model_path, destination)
                included_models.append(str(destination.relative_to(bundle_root)))

        manifest = {
            "platform_version": settings.app_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "included_models": included_models,
            "entrypoint": "ehai.main:app",
            "start_command": "uvicorn ehai.main:app --host 0.0.0.0 --port 8000",
            "notes": [
                "Copy .env.example to .env and fill NCBI, Neo4j, and optional LLM settings.",
                "The risk output is for research screening and is not a clinical diagnosis.",
            ],
        }
        (bundle_root / "bundle_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in bundle_root.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(bundle_root.parent))
    return output
