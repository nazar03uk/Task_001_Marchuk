"""Демонстрація Plan-and-Execute на задачі варіанту 1."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from plan_execute import LOGGER, run_plan_execute

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "demo_outputs" / "plan_execute.json"
TRAJECTORY = ROOT / "trajectory_plan_execute.json"
QUERY = (
    "Сплануй триденну подорож до Барселони для двох осіб: з'ясуй погоду, "
    "знайди 5 визначних місць, порахуй приблизний бюджет у гривнях, "
    "запропонуй маршрут по днях. Дати: 2026-06-10 — 2026-06-13."
)


def main() -> None:
    thread_id = f"plan-execute-{int(time.time())}"
    result = run_plan_execute(QUERY, thread_id=thread_id)
    LOGGER.save(TRAJECTORY)
    report = {
        "query": QUERY,
        "thread_id": thread_id,
        "goal": result.get("goal"),
        "plan": result.get("plan"),
        "results": result.get("results"),
        "completed": result.get("completed"),
        "elapsed_ms": result.get("elapsed_ms"),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
