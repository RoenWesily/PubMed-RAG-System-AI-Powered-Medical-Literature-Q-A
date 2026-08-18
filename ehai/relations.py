"""Pollutant-disease relation extraction from NER spans and source sentences."""

from __future__ import annotations

import re
from typing import Iterable

from .ner import POLLUTANT_TERMS
from .schemas import ArticleRecord, EntitySpan, RelationEvidence

_SENTENCE_BOUNDARY = re.compile(r"(?:(?<!\d)\.(?!\d)|[!?。！？])(?:\s+|$)|\n+")


def _sentence_spans(text: str):
    """Yield sentence spans without splitting decimal pollutant names such as PM2.5."""

    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        end = match.end()
        if text[start:end].strip():
            yield start, end, text[start:end].strip()
        start = end
    if start < len(text) and text[start:].strip():
        yield start, len(text), text[start:].strip()


class PollutantDiseaseRelationExtractor:
    """Create auditable candidate relations from co-occurring entity spans.

    This deterministic extractor is deliberately conservative and keeps the
    exact supporting sentence.  An LLM can later re-rank or normalize these
    candidates, but the graph never needs to depend on an opaque free-text claim.
    """

    def __init__(self) -> None:
        self.pollutant_terms = {item.lower() for item in POLLUTANT_TERMS}

    @staticmethod
    def _relation_from_sentence(sentence: str) -> tuple[str, float]:
        lowered = sentence.lower()
        if re.search(r"\b(no|not|without)\s+(significant\s+)?association\b", lowered) or re.search(
            r"\bwas not associated with\b", lowered
        ):
            return "NO_ASSOCIATION_WITH", 0.82
        if re.search(
            r"\b(reduc(?:e|es|ed|ing)|protect(?:s|ed|ive)?|lower(?:s|ed)?)\b.{0,60}\b(risk|incidence|odds)\b",
            lowered,
        ):
            return "DECREASES_RISK_OF", 0.76
        if re.search(
            r"\b(increas(?:e|es|ed|ing)|elevat(?:e|es|ed|ing)|raise(?:s|d)?|higher)\b.{0,80}\b(risk|incidence|odds|mortality)\b",
            lowered,
        ) or re.search(r"\b(risk|incidence|odds)\b.{0,80}\b(increas|higher|elevat)", lowered):
            return "INCREASES_RISK_OF", 0.82
        if re.search(
            r"\b(associated with|linked (?:to|with)|correlat(?:ed|ion)|related to|contribut(?:e|es|ed))\b",
            lowered,
        ):
            return "ASSOCIATED_WITH", 0.72
        return "ASSOCIATED_WITH", 0.55

    def _is_pollutant(self, entity: EntitySpan) -> bool:
        if entity.label == "POLLUTANT":
            return True
        return entity.label == "CHEMICAL" and (
            (entity.normalized_text or entity.text).lower() in self.pollutant_terms
        )

    def extract(
        self,
        text: str,
        entities: Iterable[EntitySpan | dict],
        article: ArticleRecord | dict | None = None,
    ) -> list[RelationEvidence]:
        """Pair pollutant and disease entities that occur in the same sentence."""

        spans = [item if isinstance(item, EntitySpan) else EntitySpan.model_validate(item) for item in entities]
        article_record = (
            article
            if isinstance(article, ArticleRecord)
            else ArticleRecord.model_validate(article)
            if article
            else ArticleRecord(article_id="unknown")
        )

        results: list[RelationEvidence] = []
        seen: set[tuple[str, str, int, int]] = set()
        for sentence_start, sentence_end, sentence in _sentence_spans(text):
            if not sentence:
                continue
            sentence_entities = [
                entity
                for entity in spans
                if entity.start < sentence_end and entity.end > sentence_start
            ]
            pollutants = [entity for entity in sentence_entities if self._is_pollutant(entity)]
            diseases = [entity for entity in sentence_entities if entity.label == "DISEASE"]
            if not pollutants or not diseases:
                continue

            relation, confidence = self._relation_from_sentence(sentence)
            for pollutant in pollutants:
                for disease in diseases:
                    pollutant_name = pollutant.normalized_text or pollutant.text
                    disease_name = disease.normalized_text or disease.text
                    key = (
                        pollutant_name.lower(),
                        disease_name.lower(),
                        sentence_start,
                        sentence_end,
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    # Entity confidence contributes to the final extraction score.
                    combined_confidence = min(
                        0.99,
                        confidence * max(0.5, pollutant.score) * max(0.5, disease.score),
                    )
                    results.append(
                        RelationEvidence(
                            pollutant=pollutant_name,
                            disease=disease_name,
                            relation=relation,
                            confidence=combined_confidence,
                            sentence=sentence,
                            article_id=article_record.article_id,
                            pmid=article_record.pmid,
                            pmcid=article_record.pmcid,
                            title=article_record.title,
                            source="full_text_ner_sentence_rule",
                        )
                    )
        return results
