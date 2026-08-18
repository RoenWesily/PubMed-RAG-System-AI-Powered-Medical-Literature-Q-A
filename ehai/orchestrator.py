"""Multi-agent orchestration for literature, graph, AQI, risk, and reporting."""

from __future__ import annotations

import logging
from typing import Any

from .aqi import OpenMeteoAQIClient
from .config import Settings, get_settings
from .knowledge_graph import Neo4jKnowledgeGraph
from .literature import PubMedFullTextClient
from .llm_agent import OpenAICompatibleLLM
from .ner import PubMedBERTNER
from .rag import FullTextRAGIndex
from .relations import PollutantDiseaseRelationExtractor
from .risk import RiskModelManager
from .schemas import AgentAnalysisRequest, ArticleRecord, EntitySpan

LOGGER = logging.getLogger(__name__)


class SupervisorAgent:
    """Select tools using the LLM when configured, otherwise deterministic routing."""

    def __init__(self, llm: OpenAICompatibleLLM) -> None:
        self.llm = llm

    def plan(self, question: str, has_location: bool) -> dict[str, Any]:
        if self.llm.enabled:
            try:
                return self.llm.plan(question, has_location)
            except Exception as exc:
                LOGGER.exception("LLM supervisor failed; deterministic routing will be used")
                fallback = self._heuristic_plan(question, has_location)
                fallback["warning"] = f"LLM planner failed: {exc}"
                return fallback
        return self._heuristic_plan(question, has_location)

    @staticmethod
    def _heuristic_plan(question: str, has_location: bool) -> dict[str, Any]:
        lowered = question.lower()
        tasks = ["literature", "ner", "knowledge_graph"]
        if has_location or any(term in lowered for term in ("aqi", "空气质量", "实时", "暴露", "风险")):
            tasks.extend(["aqi", "risk"])
        else:
            tasks.append("risk")
        tasks.append("report")
        return {
            "tasks": list(dict.fromkeys(tasks)),
            "rationale": "Deterministic route based on literature, relation, exposure, and risk intents.",
            "planner": "heuristic",
        }


class LiteratureAgent:
    """Retrieve complete articles, run NER, extract relations, and build RAG."""

    def __init__(
        self,
        client: PubMedFullTextClient,
        ner: PubMedBERTNER,
        relation_extractor: PollutantDiseaseRelationExtractor,
        rag: FullTextRAGIndex,
        settings: Settings,
    ) -> None:
        self.client = client
        self.ner = ner
        self.relation_extractor = relation_extractor
        self.rag = rag
        self.settings = settings

    def run(self, question: str, max_articles: int) -> dict[str, Any]:
        articles = self.client.search_and_fetch_full_text(
            question,
            max_results=max_articles,
            require_full_text=True,
        )
        article_outputs: list[dict[str, Any]] = []
        all_relations: list[dict[str, Any]] = []
        for article in articles:
            ner_output = self.ner.extract(article.full_text, include_lexicon_fallback=True)
            relations = self.relation_extractor.extract(
                article.full_text,
                ner_output["entities"],
                article,
            )
            relation_dicts = [item.model_dump() for item in relations]
            all_relations.extend(relation_dicts)
            article_outputs.append(
                {
                    "article": article.model_dump(),
                    "ner": ner_output,
                    "relations": relation_dicts,
                }
            )

        rag_status: dict[str, Any] = {"built": False, "results": []}
        if articles and self.settings.rag_auto_build:
            try:
                build_summary = self.rag.build(articles)
                rag_status = {
                    "built": True,
                    "build_summary": build_summary,
                    "results": self.rag.query(question, k=6),
                }
            except Exception as exc:
                rag_status = {"built": False, "results": [], "warning": str(exc)}
        else:
            try:
                rag_status["results"] = self.rag.query(question, k=6)
            except Exception as exc:
                rag_status["warning"] = str(exc)

        return {
            "query": question,
            "full_text_only": True,
            "article_count": len(articles),
            "articles": article_outputs,
            "relations": all_relations,
            "rag": rag_status,
            "warning": (
                None
                if articles
                else "No complete PMC full text was returned; abstracts were not substituted as full articles."
            ),
        }


class KnowledgeGraphAgent:
    """Persist extracted evidence and query the Neo4j graph."""

    def __init__(self, graph: Neo4jKnowledgeGraph) -> None:
        self.graph = graph

    def run(
        self,
        relations: list[dict[str, Any]],
        question_entities: list[dict[str, Any]],
        ingest: bool,
    ) -> dict[str, Any]:
        health = self.graph.health()
        if not health.get("connected"):
            return {
                "connected": False,
                "health": health,
                "ingested": 0,
                "relations": [],
                "warning": "Neo4j is unavailable; start Docker Compose or configure an external instance.",
            }

        ingestion = self.graph.ingest_relations(relations) if ingest and relations else []
        pollutants = [
            item["normalized_text"] or item["text"]
            for item in question_entities
            if item.get("label") == "POLLUTANT"
        ]
        diseases = [
            item["normalized_text"] or item["text"]
            for item in question_entities
            if item.get("label") == "DISEASE"
        ]
        graph_rows = self.graph.query_relations(
            pollutant=pollutants[0] if pollutants else None,
            disease=diseases[0] if diseases else None,
            limit=25,
        )
        return {
            "connected": True,
            "health": health,
            "ingested": len([item for item in ingestion if "error" not in item]),
            "ingestion_results": ingestion,
            "relations": graph_rows,
        }


class RiskAgent:
    """Combine live AQI, supplied exposure values, and a local risk model."""

    def __init__(self, aqi: OpenMeteoAQIClient, risk_model: RiskModelManager) -> None:
        self.aqi = aqi
        self.risk_model = risk_model

    def run(
        self,
        latitude: float | None,
        longitude: float | None,
        supplied_features: dict[str, Any],
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        aqi_payload = None
        aqi_error = None
        if latitude is not None and longitude is not None:
            try:
                aqi_payload = self.aqi.current(latitude, longitude)
            except Exception as exc:
                LOGGER.exception("AQI retrieval failed")
                aqi_error = str(exc)
        merged = self.risk_model.merge_live_aqi_features(
            aqi_payload,
            supplied_features=supplied_features,
            profile=profile,
        )
        prediction = self.risk_model.predict(merged)
        return {
            "aqi": aqi_payload,
            "aqi_error": aqi_error,
            "features": merged,
            "prediction": prediction,
            "model_status": self.risk_model.status(),
        }


class ReportAgent:
    """Generate an LLM report, with an evidence-preserving deterministic fallback."""

    def __init__(self, llm: OpenAICompatibleLLM) -> None:
        self.llm = llm

    def run(self, question: str, evidence: dict[str, Any]) -> dict[str, Any]:
        if self.llm.enabled:
            try:
                return {
                    "generator": "llm",
                    "text": self.llm.generate_report(question, evidence),
                    "llm_status": self.llm.status(),
                }
            except Exception as exc:
                LOGGER.exception("LLM report generation failed")
                return {
                    "generator": "deterministic_fallback",
                    "text": self._deterministic(question, evidence),
                    "warning": f"LLM report failed: {exc}",
                    "llm_status": self.llm.status(),
                }
        return {
            "generator": "deterministic_fallback",
            "text": self._deterministic(question, evidence),
            "llm_status": self.llm.status(),
        }

    @staticmethod
    def _deterministic(question: str, evidence: dict[str, Any]) -> str:
        literature = evidence.get("literature") or {}
        graph = evidence.get("knowledge_graph") or {}
        risk = evidence.get("risk") or {}
        prediction = risk.get("prediction") or {}
        aqi = risk.get("aqi") or {}
        current = aqi.get("current") or {}
        relation_count = len(literature.get("relations") or [])
        graph_count = len(graph.get("relations") or [])
        lines = [
            "环境健康研究分析报告",
            f"问题：{question}",
            "",
            f"全文文献：检索到 {literature.get('article_count', 0)} 篇可用 PMC 全文；未用摘要冒充全文。",
            f"全文关系候选：{relation_count} 条；Neo4j 查询结果：{graph_count} 条。",
        ]
        if current:
            lines.append(
                f"实时 AQI：{current.get('us_aqi', '未知')}；PM2.5：{current.get('pm2_5', '未知')}；"
                f"PM10：{current.get('pm10', '未知')}。"
            )
        else:
            lines.append("实时 AQI：未提供坐标或数据源调用失败。")
        lines.extend(
            [
                f"风险方法：{prediction.get('method', '未知')}；风险等级：{prediction.get('risk_level', '未知')}；"
                f"风险分数：{prediction.get('risk_score', '未知')}。",
                "",
                "解释限制：自动关系抽取表示证据候选，不等同于因果结论；未训练时的风险分数是工程筛查回退值。",
                "本报告用于科研与公共健康信息辅助，不构成诊断、治疗或个体医疗建议。",
            ]
        )
        return "\n".join(lines)


class MultiAgentOrchestrator:
    """Run the complete environmental-health analysis workflow."""

    def __init__(
        self,
        supervisor: SupervisorAgent,
        literature: LiteratureAgent,
        knowledge_graph: KnowledgeGraphAgent,
        risk: RiskAgent,
        report: ReportAgent,
        ner: PubMedBERTNER,
    ) -> None:
        self.supervisor = supervisor
        self.literature = literature
        self.knowledge_graph = knowledge_graph
        self.risk = risk
        self.report = report
        self.ner = ner

    def analyze(self, request: AgentAnalysisRequest | dict[str, Any]) -> dict[str, Any]:
        item = request if isinstance(request, AgentAnalysisRequest) else AgentAnalysisRequest.model_validate(request)
        has_location = item.latitude is not None and item.longitude is not None
        plan = self.supervisor.plan(item.question, has_location)
        question_ner = self.ner.extract(item.question, include_lexicon_fallback=True)

        errors: list[dict[str, str]] = []
        literature_output: dict[str, Any] = {
            "article_count": 0,
            "articles": [],
            "relations": [],
            "warning": "Literature task was not selected.",
        }
        if "literature" in plan["tasks"]:
            try:
                literature_output = self.literature.run(item.question, item.max_articles)
            except Exception as exc:
                LOGGER.exception("Literature agent failed")
                errors.append({"agent": "literature", "error": str(exc)})
                literature_output["warning"] = str(exc)

        graph_output: dict[str, Any] = {"connected": False, "relations": []}
        if "knowledge_graph" in plan["tasks"]:
            try:
                graph_output = self.knowledge_graph.run(
                    literature_output.get("relations") or [],
                    question_ner.get("entities") or [],
                    ingest=item.ingest_graph,
                )
            except Exception as exc:
                LOGGER.exception("Knowledge graph agent failed")
                errors.append({"agent": "knowledge_graph", "error": str(exc)})
                graph_output = {"connected": False, "relations": [], "warning": str(exc)}

        risk_output: dict[str, Any] = {}
        if "risk" in plan["tasks"] or "aqi" in plan["tasks"]:
            try:
                risk_output = self.risk.run(
                    latitude=item.latitude,
                    longitude=item.longitude,
                    supplied_features={},
                    profile=item.profile,
                )
            except Exception as exc:
                LOGGER.exception("Risk agent failed")
                errors.append({"agent": "risk", "error": str(exc)})
                risk_output = {"warning": str(exc)}

        evidence = {
            "plan": plan,
            "question_ner": question_ner,
            "literature": literature_output,
            "knowledge_graph": graph_output,
            "risk": risk_output,
            "errors": errors,
        }
        report_output = self.report.run(item.question, evidence)
        return {**evidence, "report": report_output}


class ServiceRegistry:
    """Construct and own singleton-like services for FastAPI and notebooks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.pubmed = PubMedFullTextClient(self.settings)
        self.ner = PubMedBERTNER(self.settings)
        self.relations = PollutantDiseaseRelationExtractor()
        self.rag = FullTextRAGIndex(self.settings)
        self.graph = Neo4jKnowledgeGraph(self.settings)
        self.aqi = OpenMeteoAQIClient(self.settings)
        self.risk_model = RiskModelManager(self.settings)
        self.llm = OpenAICompatibleLLM(self.settings)

        self.supervisor_agent = SupervisorAgent(self.llm)
        self.literature_agent = LiteratureAgent(
            self.pubmed, self.ner, self.relations, self.rag, self.settings
        )
        self.graph_agent = KnowledgeGraphAgent(self.graph)
        self.risk_agent = RiskAgent(self.aqi, self.risk_model)
        self.report_agent = ReportAgent(self.llm)
        self.orchestrator = MultiAgentOrchestrator(
            self.supervisor_agent,
            self.literature_agent,
            self.graph_agent,
            self.risk_agent,
            self.report_agent,
            self.ner,
        )

    def start(self) -> None:
        if not self.settings.neo4j_connect_on_startup:
            return
        try:
            self.graph.connect(verify=True)
            self.graph.ensure_schema()
        except Exception as exc:
            LOGGER.warning("Neo4j startup connection failed: %s", exc)

    def reload_ner(self) -> None:
        """Reload a newly trained NER checkpoint without rebuilding all services."""

        self.ner = PubMedBERTNER(self.settings)
        self.literature_agent.ner = self.ner
        self.orchestrator.ner = self.ner

    def close(self) -> None:
        self.graph.close()

    def health(self) -> dict[str, Any]:
        return {
            "app": self.settings.app_name,
            "version": self.settings.app_version,
            "neo4j": self.graph.health(),
            "ner": self.ner.status(),
            "risk_model": self.risk_model.status(),
            "llm": self.llm.status(),
        }
