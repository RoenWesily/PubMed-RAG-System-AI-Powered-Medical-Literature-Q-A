"""Neo4j-backed pollutant-disease knowledge graph."""

from __future__ import annotations

import csv
import hashlib
import logging
from pathlib import Path
from typing import Iterable

from .config import Settings, get_settings
from .schemas import RelationEvidence

LOGGER = logging.getLogger(__name__)


class Neo4jKnowledgeGraph:
    """Store normalized entities, articles, and sentence-level evidence in Neo4j."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.driver = None
        self.last_error: str | None = None

    @property
    def connected(self) -> bool:
        return self.driver is not None

    def connect(self, verify: bool = True) -> None:
        """Create one reusable Neo4j driver for the application lifetime."""

        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
            if verify:
                self.driver.verify_connectivity()
            self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            self.driver = None
            raise

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
            self.driver = None

    def health(self) -> dict:
        if not self.connected:
            return {"connected": False, "error": self.last_error}
        try:
            rows = self._run("RETURN 1 AS ok")
            return {"connected": bool(rows and rows[0].get("ok") == 1), "error": None}
        except Exception as exc:
            self.last_error = str(exc)
            return {"connected": False, "error": self.last_error}

    def _require_driver(self) -> None:
        if self.driver is None:
            raise RuntimeError(
                "Neo4j is not connected. Set NEO4J_URI/USER/PASSWORD or start docker compose."
            )

    def _run(self, cypher: str, parameters: dict | None = None) -> list[dict]:
        self._require_driver()
        assert self.driver is not None
        with self.driver.session(database=self.settings.neo4j_database) as session:
            result = session.run(cypher, parameters or {})
            rows = [record.data() for record in result]
            result.consume()
            return rows

    def ensure_schema(self) -> None:
        """Create idempotent uniqueness constraints for core graph entities."""

        constraints = [
            "CREATE CONSTRAINT pollutant_normalized_unique IF NOT EXISTS "
            "FOR (n:Pollutant) REQUIRE n.normalized_name IS UNIQUE",
            "CREATE CONSTRAINT disease_normalized_unique IF NOT EXISTS "
            "FOR (n:Disease) REQUIRE n.normalized_name IS UNIQUE",
            "CREATE CONSTRAINT article_id_unique IF NOT EXISTS "
            "FOR (n:Article) REQUIRE n.article_id IS UNIQUE",
            "CREATE CONSTRAINT evidence_id_unique IF NOT EXISTS "
            "FOR (n:Evidence) REQUIRE n.evidence_id IS UNIQUE",
        ]
        for statement in constraints:
            self._run(statement)

    @staticmethod
    def _evidence_id(item: RelationEvidence) -> str:
        raw = "|".join(
            [
                item.pollutant.lower().strip(),
                item.disease.lower().strip(),
                item.relation,
                item.article_id,
                item.sentence.strip(),
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def upsert_evidence(self, relation: RelationEvidence | dict) -> dict:
        """Upsert a relation and preserve its source article and exact sentence."""

        item = relation if isinstance(relation, RelationEvidence) else RelationEvidence.model_validate(relation)
        parameters = {
            **item.model_dump(),
            "pollutant_normalized": item.pollutant.lower().strip(),
            "disease_normalized": item.disease.lower().strip(),
            "evidence_id": self._evidence_id(item),
        }
        rows = self._run(
            """
            MERGE (p:Pollutant {normalized_name: $pollutant_normalized})
              ON CREATE SET p.name = $pollutant, p.created_at = datetime()
              ON MATCH SET p.name = coalesce(p.name, $pollutant)
            MERGE (d:Disease {normalized_name: $disease_normalized})
              ON CREATE SET d.name = $disease, d.created_at = datetime()
              ON MATCH SET d.name = coalesce(d.name, $disease)
            MERGE (a:Article {article_id: $article_id})
              ON CREATE SET a.created_at = datetime()
            SET a.pmid = $pmid,
                a.pmcid = $pmcid,
                a.title = $title,
                a.updated_at = datetime()
            MERGE (e:Evidence {evidence_id: $evidence_id})
              ON CREATE SET e.created_at = datetime()
            SET e.sentence = $sentence,
                e.confidence = $confidence,
                e.relation = $relation,
                e.source = $source,
                e.updated_at = datetime()
            MERGE (p)-[:HAS_EVIDENCE]->(e)
            MERGE (e)-[:SUPPORTS]->(d)
            MERGE (e)-[:FROM_ARTICLE]->(a)
            MERGE (p)-[r:ASSOCIATED_WITH]->(d)
              ON CREATE SET r.first_seen = datetime()
            SET r.last_seen = datetime(),
                r.relation_types = CASE
                    WHEN r.relation_types IS NULL THEN [$relation]
                    WHEN $relation IN r.relation_types THEN r.relation_types
                    ELSE r.relation_types + $relation
                END
            WITH p, d, r
            OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(ev:Evidence)-[:SUPPORTS]->(d)
            WITH p, d, r, count(DISTINCT ev) AS evidence_count
            SET r.evidence_count = evidence_count
            RETURN p.name AS pollutant,
                   d.name AS disease,
                   r.relation_types AS relation_types,
                   r.evidence_count AS evidence_count
            """,
            parameters,
        )
        return rows[0] if rows else {}

    def ingest_relations(self, relations: Iterable[RelationEvidence | dict]) -> list[dict]:
        """Insert multiple evidence records, continuing after individual failures."""

        outcomes: list[dict] = []
        for relation in relations:
            try:
                outcomes.append(self.upsert_evidence(relation))
            except Exception as exc:
                LOGGER.exception("Failed to ingest relation into Neo4j")
                outcomes.append({"error": str(exc)})
        return outcomes

    def query_relations(
        self,
        pollutant: str | None = None,
        disease: str | None = None,
        limit: int = 25,
    ) -> list[dict]:
        """Query pollutant-disease pairs with their strongest evidence snippets."""

        return self._run(
            """
            MATCH (p:Pollutant)-[r:ASSOCIATED_WITH]->(d:Disease)
            WHERE ($pollutant = '' OR toLower(p.name) CONTAINS toLower($pollutant))
              AND ($disease = '' OR toLower(d.name) CONTAINS toLower($disease))
            OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(e:Evidence)-[:SUPPORTS]->(d)
            OPTIONAL MATCH (e)-[:FROM_ARTICLE]->(a:Article)
            WITH p, d, r, e, a
            ORDER BY e.confidence DESC
            WITH p, d, r,
                 collect(CASE WHEN e IS NULL THEN null ELSE {
                     evidence_id: e.evidence_id,
                     relation: e.relation,
                     confidence: e.confidence,
                     sentence: e.sentence,
                     source: e.source,
                     article_id: a.article_id,
                     pmid: a.pmid,
                     pmcid: a.pmcid,
                     title: a.title
                 } END)[0..5] AS evidence
            RETURN p.name AS pollutant,
                   d.name AS disease,
                   r.relation_types AS relation_types,
                   r.evidence_count AS evidence_count,
                   evidence
            ORDER BY evidence_count DESC, pollutant, disease
            LIMIT $limit
            """,
            {
                "pollutant": (pollutant or "").strip(),
                "disease": (disease or "").strip(),
                "limit": int(limit),
            },
        )

    def seed_from_csv(self, path: str | Path) -> list[dict]:
        """Load a small curated/demo CSV using the same evidence schema."""

        file_path = Path(path).expanduser().resolve()
        outcomes: list[dict] = []
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                relation = RelationEvidence(
                    pollutant=row["pollutant"],
                    disease=row["disease"],
                    relation=row.get("relation") or "ASSOCIATED_WITH",
                    confidence=float(row.get("confidence") or 0.5),
                    sentence=row.get("sentence") or "",
                    article_id=row.get("article_id") or f"seed-{hashlib.md5(str(row).encode()).hexdigest()[:12]}",
                    pmid=row.get("pmid") or None,
                    pmcid=row.get("pmcid") or None,
                    title=row.get("title") or "Seed relation",
                    source=row.get("source") or "seed_csv",
                )
                outcomes.append(self.upsert_evidence(relation))
        return outcomes
