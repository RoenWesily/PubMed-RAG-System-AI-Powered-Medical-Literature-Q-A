"""PubMedBERT-based biomedical NER with long-document support.

The Microsoft PubMedBERT/BiomedBERT checkpoint is a pretrained language model,
not a ready-made token classifier.  This service loads a locally fine-tuned NER
checkpoint when present.  A transparent lexicon fallback keeps the rest of the
pipeline runnable before fine-tuning; every entity reports which backend made it.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

from .config import Settings, get_settings
from .schemas import EntitySpan

LOGGER = logging.getLogger(__name__)

# The fallback list is intentionally compact and editable.  Learned NER should
# be trained on the user's domain data for production use.
POLLUTANT_TERMS = {
    "pm2.5",
    "pm10",
    "particulate matter",
    "fine particulate matter",
    "ultrafine particles",
    "nitrogen dioxide",
    "no2",
    "sulfur dioxide",
    "sulphur dioxide",
    "so2",
    "ozone",
    "o3",
    "carbon monoxide",
    "co",
    "lead",
    "arsenic",
    "cadmium",
    "mercury",
    "benzene",
    "asbestos",
    "formaldehyde",
    "polycyclic aromatic hydrocarbons",
    "pah",
    "pahs",
    "diesel exhaust",
    "air pollution",
}

DISEASE_TERMS = {
    "asthma",
    "lung cancer",
    "mesothelioma",
    "leukemia",
    "chronic obstructive pulmonary disease",
    "copd",
    "cardiovascular disease",
    "ischemic heart disease",
    "stroke",
    "hypertension",
    "respiratory disease",
    "pneumonia",
    "bronchitis",
    "allergic rhinitis",
    "neurodevelopmental disorder",
    "kidney disease",
    "diabetes",
}


def normalize_entity_label(label: str) -> str:
    """Map heterogeneous checkpoint labels into platform labels."""

    normalized = label.upper().replace("B-", "").replace("I-", "").strip()
    aliases = {
        "DIS": "DISEASE",
        "DISEASES": "DISEASE",
        "DISO": "DISEASE",
        "CHEM": "CHEMICAL",
        "CHEMICALS": "CHEMICAL",
        "POLLUTION": "POLLUTANT",
        "ENVIRONMENTAL_EXPOSURE": "POLLUTANT",
        "EXPOSURE": "POLLUTANT",
    }
    return aliases.get(normalized, normalized)


def split_text_windows(text: str, max_chars: int, overlap_chars: int) -> list[tuple[int, str]]:
    """Split long text into overlapping windows while preferring sentence ends."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    overlap_chars = max(0, min(overlap_chars, max_chars // 2))
    if len(text) <= max_chars:
        return [(0, text)]

    windows: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        hard_end = min(len(text), start + max_chars)
        end = hard_end
        if hard_end < len(text):
            # Search the latter half of the window for a readable boundary.
            boundary_zone = text[start + max_chars // 2 : hard_end]
            matches = list(re.finditer(r"[.!?。！？]\s+|\n{2,}", boundary_zone))
            if matches:
                end = start + max_chars // 2 + matches[-1].end()
        if end <= start:
            end = hard_end
        windows.append((start, text[start:end]))
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start
    return windows


class LexiconNER:
    """Deterministic fallback for pollutants and a small disease vocabulary."""

    def __init__(
        self,
        pollutant_terms: Iterable[str] = POLLUTANT_TERMS,
        disease_terms: Iterable[str] = DISEASE_TERMS,
    ) -> None:
        self.entries: list[tuple[str, str, re.Pattern[str]]] = []
        for label, terms in (("POLLUTANT", pollutant_terms), ("DISEASE", disease_terms)):
            for term in sorted(set(terms), key=len, reverse=True):
                # Lookarounds work for both words and expressions such as PM2.5.
                pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
                self.entries.append((term, label, pattern))

    def extract(self, text: str) -> list[EntitySpan]:
        candidates: list[EntitySpan] = []
        for canonical, label, pattern in self.entries:
            for match in pattern.finditer(text):
                candidates.append(
                    EntitySpan(
                        text=text[match.start() : match.end()],
                        normalized_text=canonical,
                        label=label,
                        start=match.start(),
                        end=match.end(),
                        score=1.0,
                        backend="lexicon_fallback",
                    )
                )
        return _remove_overlapping_entities(candidates)


def _remove_overlapping_entities(entities: list[EntitySpan]) -> list[EntitySpan]:
    """Prefer longer, higher-confidence spans when entity candidates overlap."""

    ranked = sorted(
        entities,
        key=lambda item: (item.start, -(item.end - item.start), -item.score, item.label),
    )
    accepted: list[EntitySpan] = []
    for entity in ranked:
        overlaps = [
            existing
            for existing in accepted
            if not (entity.end <= existing.start or entity.start >= existing.end)
        ]
        if not overlaps:
            accepted.append(entity)
            continue
        # Replace an overlapping span only when it is clearly more informative.
        best_existing = max(overlaps, key=lambda item: ((item.end - item.start), item.score))
        candidate_rank = (entity.end - entity.start, entity.score)
        existing_rank = (best_existing.end - best_existing.start, best_existing.score)
        if candidate_rank > existing_rank:
            accepted = [item for item in accepted if item not in overlaps]
            accepted.append(entity)
    return sorted(accepted, key=lambda item: (item.start, item.end))


class PubMedBERTNER:
    """Long-document token classification backed by a fine-tuned PubMedBERT."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_path = self.settings.resolved_ner_model_path
        self.lexicon = LexiconNER()
        self._pipeline = None
        self._load_error: str | None = None
        self._attempted_load = False
        self._pollutant_lower = {item.lower() for item in POLLUTANT_TERMS}

    @property
    def model_ready(self) -> bool:
        """Return true when a fine-tuned token-classification checkpoint exists."""

        return (self.model_path / "config.json").exists() and any(
            (self.model_path / name).exists()
            for name in ("model.safetensors", "pytorch_model.bin")
        )

    def status(self) -> dict:
        return {
            "base_model": self.settings.ner_base_model,
            "fine_tuned_model_path": str(self.model_path),
            "model_ready": self.model_ready,
            "pipeline_loaded": self._pipeline is not None,
            "load_error": self._load_error,
            "lexicon_fallback_enabled": self.settings.enable_lexicon_fallback,
        }

    def _device_index(self) -> int:
        if self.settings.ner_device not in {"", "auto"}:
            try:
                return int(self.settings.ner_device)
            except ValueError:
                return -1 if self.settings.ner_device.lower() == "cpu" else 0
        try:
            import torch

            return 0 if torch.cuda.is_available() else -1
        except Exception:
            return -1

    def _load_pipeline(self) -> bool:
        """Load Transformers lazily so API startup remains lightweight."""

        if self._pipeline is not None:
            return True
        if self._attempted_load and self._load_error:
            return False
        self._attempted_load = True
        if not self.model_ready:
            self._load_error = (
                "No fine-tuned PubMedBERT token-classification checkpoint was found. "
                "Run train_pubmedbert_ner() or set NER_MODEL_PATH."
            )
            return False
        try:
            from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), use_fast=True)
            model = AutoModelForTokenClassification.from_pretrained(str(self.model_path))
            self._pipeline = pipeline(
                task="token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="simple",
                device=self._device_index(),
            )
            self._load_error = None
            return True
        except Exception as exc:
            self._load_error = f"Failed to load PubMedBERT NER model: {exc}"
            LOGGER.exception(self._load_error)
            return False

    def _extract_transformer(self, text: str) -> list[EntitySpan]:
        if not self._load_pipeline():
            return []
        assert self._pipeline is not None
        candidates: list[EntitySpan] = []
        windows = split_text_windows(
            text,
            max_chars=self.settings.ner_chunk_chars,
            overlap_chars=self.settings.ner_chunk_overlap_chars,
        )
        for window_start, window_text in windows:
            predictions = self._pipeline(window_text, truncation=True, max_length=512)
            for prediction in predictions:
                start = prediction.get("start")
                end = prediction.get("end")
                if start is None or end is None or end <= start:
                    continue
                label = normalize_entity_label(
                    str(prediction.get("entity_group") or prediction.get("entity") or "")
                )
                if not label or label == "O":
                    continue
                absolute_start = window_start + int(start)
                absolute_end = window_start + int(end)
                surface = text[absolute_start:absolute_end]
                normalized_surface = surface.lower().strip()
                if label == "CHEMICAL" and normalized_surface in self._pollutant_lower:
                    label = "POLLUTANT"
                candidates.append(
                    EntitySpan(
                        text=surface,
                        normalized_text=normalized_surface,
                        label=label,
                        start=absolute_start,
                        end=absolute_end,
                        score=float(prediction.get("score", 0.0)),
                        backend="pubmedbert_token_classifier",
                    )
                )
        return _remove_overlapping_entities(candidates)

    def extract(self, text: str, include_lexicon_fallback: bool = True) -> dict:
        """Extract entities from the entire input text in overlapping chunks."""

        learned = self._extract_transformer(text)
        fallback: list[EntitySpan] = []
        if include_lexicon_fallback and self.settings.enable_lexicon_fallback:
            fallback = self.lexicon.extract(text)

        # Learned spans are retained; lexicon spans fill pollutant/disease gaps.
        combined = learned + fallback
        deduplicated = _remove_overlapping_entities(combined)
        backends = sorted({item.backend for item in deduplicated})
        if not backends:
            backends = ["none"]
        return {
            "entities": [item.model_dump() for item in deduplicated],
            "entity_count": len(deduplicated),
            "backends": backends,
            "model_status": self.status(),
        }
