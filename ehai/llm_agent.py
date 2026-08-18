"""OpenAI-compatible LLM client used by supervisor and report agents."""

from __future__ import annotations

import json
import re
from typing import Any

from .config import Settings, get_settings


class OpenAICompatibleLLM:
    """Small provider-neutral wrapper around the official OpenAI Python client.

    Fill ``LLM_BASE_URL``, ``LLM_API_KEY`` and ``LLM_MODEL`` in ``.env``.  The
    base URL can point to an OpenAI-compatible local server or another provider.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = None

    @property
    def enabled(self) -> bool:
        return self.settings.llm_enabled

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "base_url_configured": bool(self.settings.llm_base_url.strip()),
            "api_key_configured": bool(self.settings.llm_api_key.strip()),
            "model": self.settings.llm_model,
            "api_mode": self.settings.llm_api_mode,
        }

    def _get_client(self):
        if not self.enabled:
            raise RuntimeError(
                "LLM is not configured. Fill LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL."
            )
        if self._client is None:
            from openai import OpenAI

            kwargs: dict[str, Any] = {
                "api_key": self.settings.llm_api_key or "EMPTY",
                "timeout": self.settings.llm_timeout_seconds,
            }
            if self.settings.llm_base_url.strip():
                kwargs["base_url"] = self.settings.llm_base_url.strip()
            self._client = OpenAI(**kwargs)
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate text using Chat Completions or the Responses API."""

        client = self._get_client()
        if self.settings.llm_api_mode == "responses":
            response = client.responses.create(
                model=self.settings.llm_model,
                instructions=system_prompt,
                input=user_prompt,
            )
            return str(response.output_text).strip()

        request = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.settings.llm_temperature,
        }
        try:
            completion = client.chat.completions.create(**request)
        except Exception as first_error:
            # Some reasoning/local models reject the temperature parameter.
            request.pop("temperature", None)
            try:
                completion = client.chat.completions.create(**request)
            except Exception:
                raise first_error
        return str(completion.choices[0].message.content or "").strip()

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any]:
        """Parse a JSON object even when a model wraps it in Markdown."""

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
        try:
            payload = json.loads(cleaned)
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                return {}
            try:
                payload = json.loads(match.group(0))
                return payload if isinstance(payload, dict) else {}
            except json.JSONDecodeError:
                return {}

    def plan(self, question: str, has_location: bool) -> dict[str, Any]:
        """Ask the LLM supervisor for a bounded tool plan."""

        system = (
            "You are a supervisor for an environmental-health research platform. "
            "Choose only from literature, ner, knowledge_graph, aqi, risk, report. "
            "Return strict JSON with keys tasks (array) and rationale (string)."
        )
        user = json.dumps(
            {"question": question, "coordinates_available": has_location},
            ensure_ascii=False,
        )
        payload = self._parse_json_object(self.complete(system, user))
        allowed = {"literature", "ner", "knowledge_graph", "aqi", "risk", "report"}
        tasks = [task for task in payload.get("tasks", []) if task in allowed]
        return {
            "tasks": tasks or ["literature", "ner", "knowledge_graph", "risk", "report"],
            "rationale": str(payload.get("rationale") or "LLM plan returned no rationale."),
            "planner": "llm",
        }

    def generate_report(self, question: str, evidence: dict[str, Any]) -> str:
        """Create an evidence-bounded Chinese report without inventing sources."""

        serialized = json.dumps(evidence, ensure_ascii=False, default=str)
        serialized = serialized[: self.settings.llm_max_evidence_chars]
        system = (
            "你是环境健康研究报告 Agent。只能使用提供的证据，不得虚构 PMID、PMCID、图谱关系、AQI 或概率。"
            "必须区分相关性与因果性，指出全文不可用、模型未训练或服务未配置等限制。"
            "输出中文，包含：结论、实时暴露、文献全文证据、知识图谱、风险预测、局限与建议。"
            "风险结果仅用于科研筛查，不作诊断或个体医疗建议。"
        )
        user = f"用户问题：{question}\n\n结构化证据：\n{serialized}"
        return self.complete(system, user)
