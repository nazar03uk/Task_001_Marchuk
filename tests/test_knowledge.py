"""Тести бази знань ChromaDB: ≥8 документів і JSON-вихід RAG-tool."""

from __future__ import annotations

import json

from knowledge import DOCUMENTS, knowledge_document_count, knowledge_search


def test_knowledge_base_has_at_least_eight_documents() -> None:
    assert len(DOCUMENTS) >= 8
    assert knowledge_document_count() >= 8


def test_knowledge_search_returns_json_hits() -> None:
    payload = json.loads(
        knowledge_search.invoke({"query": "правила в'їзду до країн ЄС"})
    )
    assert payload["status"] == "ok"
    assert payload["data"]["hits"]
    joined = " ".join(hit["text"] for hit in payload["data"]["hits"]).lower()
    assert "шенген" in joined or "паспорт" in joined or "в'їзд" in joined or "віз" in joined
