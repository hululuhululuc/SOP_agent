from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.llm.model_client import ModelClient, ModelClientError
from app.llm.prompts import QUERY_EXPANSION_SYSTEM_PROMPT, QUERY_EXPANSION_USER_PROMPT

_INTENTS = {"troubleshooting", "incident_response", "monitoring", "unknown"}


@dataclass(slots=True)
class QueryExpansionResult:
    intent: str
    expanded_queries: list[str]
    keywords: list[str]


def _fallback(query: str) -> QueryExpansionResult:
    return QueryExpansionResult(intent="unknown", expanded_queries=[query], keywords=[])


def _extract_json_blob(text: str) -> str | None:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        return m.group(0)
    return None


def _clean_query_text(value: str) -> str:
    value = re.sub(r"\bSOP-\d+\b", "", value, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", value).strip()


def _coerce_result(payload: dict, original_query: str) -> QueryExpansionResult:
    intent = str(payload.get("intent", "unknown")).strip()
    if intent not in _INTENTS:
        intent = "unknown"

    expanded_raw = payload.get("expanded_queries", [])
    if not isinstance(expanded_raw, list):
        expanded_raw = []
    expanded: list[str] = []
    for item in expanded_raw:
        if not isinstance(item, str):
            continue
        q = _clean_query_text(item)
        if q and q not in expanded:
            expanded.append(q)
    if original_query not in expanded:
        expanded.insert(0, original_query)
    expanded = expanded[:8]

    keywords_raw = payload.get("keywords", [])
    if not isinstance(keywords_raw, list):
        keywords_raw = []
    keywords = []
    for kw in keywords_raw:
        if isinstance(kw, str):
            cleaned = _clean_query_text(kw)
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)

    return QueryExpansionResult(intent=intent, expanded_queries=expanded, keywords=keywords[:8])


def expand_query(model_client: ModelClient, query: str) -> QueryExpansionResult:
    query = query.strip()
    if not query:
        return _fallback(query)

    try:
        content = model_client.chat_completion(
            system_prompt=QUERY_EXPANSION_SYSTEM_PROMPT,
            user_prompt=QUERY_EXPANSION_USER_PROMPT.format(query=query),
            temperature=0.2,
            max_tokens=500,
        )
    except ModelClientError:
        return _fallback(query)

    blob = _extract_json_blob(content)
    if not blob:
        return _fallback(query)
    try:
        payload = json.loads(blob)
        if not isinstance(payload, dict):
            return _fallback(query)
        return _coerce_result(payload, query)
    except json.JSONDecodeError:
        return _fallback(query)

