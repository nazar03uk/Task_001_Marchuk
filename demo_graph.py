"""Бонус: візуалізація графів агента через draw_mermaid()."""

from __future__ import annotations

import sys
from pathlib import Path

from hitl import build_hitl_graph
from plan_execute import build_graph
from react_agent import build_react_agent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUTPUT = Path(__file__).resolve().parent / "demo_outputs" / "graphs.md"


class DummyLLM:
    """Порожня модель лише для компіляції графа без API-ключа."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        raise RuntimeError("DummyLLM не викликається під час візуалізації.")

    def with_structured_output(self, schema, **kwargs):
        return self


def main() -> None:
    react = build_react_agent(llm=DummyLLM())
    pe_graph = build_graph().compile()
    hitl_graph = build_hitl_graph(llm=DummyLLM()).compile()

    content = "\n".join(
        [
            "# Графи агентів",
            "",
            "## ReAct",
            "```mermaid",
            react.app.get_graph().draw_mermaid(),
            "```",
            "",
            "## Plan-and-Execute",
            "```mermaid",
            pe_graph.get_graph().draw_mermaid(),
            "```",
            "",
            "## HITL",
            "```mermaid",
            hitl_graph.get_graph().draw_mermaid(),
            "```",
            "",
        ]
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(content, encoding="utf-8")
    print(content)
    print(f"Збережено: {OUTPUT}")


if __name__ == "__main__":
    main()
