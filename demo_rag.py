"""Демонстрація agentic RAG: агент сам вирішує, коли звертатися до бази знань."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from knowledge import DOCUMENTS, knowledge_document_count
from react_agent import build_react_agent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUTPUT = Path(__file__).resolve().parent / "demo_outputs" / "rag.json"

RAG_QUERY = (
    "Які правила в'їзду до Іспанії для громадянина України і як працює "
    "місцевий транспорт у Барселоні? Це довідкове питання, не рахуй бюджет."
)
TOOL_QUERY = "Сконвертуй 200 EUR у гривні."


def main() -> None:
    agent = build_react_agent()
    rag_result = agent.run(RAG_QUERY)
    tool_result = agent.run(TOOL_QUERY)
    report = {
        "documents_in_code": len(DOCUMENTS),
        "documents_in_chroma": knowledge_document_count(),
        "rag_query": {
            "query": RAG_QUERY,
            "tool_calls": rag_result["tool_calls"],
            "used_knowledge_search": "knowledge_search" in rag_result["tool_calls"],
            "answer": rag_result["answer"],
        },
        "tool_query": {
            "query": TOOL_QUERY,
            "tool_calls": tool_result["tool_calls"],
            "used_knowledge_search": "knowledge_search" in tool_result["tool_calls"],
            "used_currency_converter": "currency_converter" in tool_result["tool_calls"],
            "answer": tool_result["answer"],
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
