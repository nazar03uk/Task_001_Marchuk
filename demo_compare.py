"""Бонус: числове порівняння ReAct vs Plan-and-Execute на одній задачі."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from plan_execute import run_plan_execute
from react_agent import build_react_agent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUTPUT = Path(__file__).resolve().parent / "demo_outputs" / "compare.json"
QUERY = (
    "Сплануй триденну подорож до Барселони для двох осіб: з'ясуй погоду на 2026-06-10, "
    "знайди 5 визначних місць, порахуй приблизний бюджет у гривнях, "
    "запропонуй маршрут по днях."
)


def _quality_score(text: str) -> int:
    """Груба евристика якості: чи відповідь покриває ключові частини задачі."""
    lowered = text.lower()
    checks = [
        "барселон" in lowered,
        "погод" in lowered or "°" in text or "c" in lowered,
        "sagrada" in lowered or "готич" in lowered or "boqueria" in lowered or "пікассо" in lowered,
        "грн" in lowered or "uah" in lowered or "грив" in lowered,
        "день" in lowered or "маршрут" in lowered,
    ]
    return sum(1 for item in checks if item)


def main() -> None:
    react = build_react_agent()
    react_result = react.run(QUERY)

    thread_id = f"compare-pe-{int(time.time())}"
    pe_result = run_plan_execute(QUERY, thread_id=thread_id)
    pe_answer = "\n".join(pe_result.get("results") or [])
    if pe_result.get("messages"):
        pe_answer = pe_answer or str(pe_result["messages"][-1].content)

    report = {
        "query": QUERY,
        "react": {
            "steps": react_result["step_count"],
            "tool_calls": len(react_result["tool_calls"]),
            "elapsed_ms": react_result["elapsed_ms"],
            "quality_score_0_5": _quality_score(react_result["answer"]),
            "answer_preview": react_result["answer"][:700],
        },
        "plan_and_execute": {
            "plan_steps": len(pe_result.get("plan") or []),
            "executed_steps": len(pe_result.get("results") or []),
            "elapsed_ms": pe_result.get("elapsed_ms"),
            "quality_score_0_5": _quality_score(pe_answer),
            "answer_preview": pe_answer[:700],
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
