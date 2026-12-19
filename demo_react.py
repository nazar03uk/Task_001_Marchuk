"""Демонстрація ReAct-агента і запис trajectory.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from react_agent import build_react_agent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
TRAJECTORY = ROOT / "trajectory.json"
OUTPUT = ROOT / "demo_outputs" / "react.json"
QUERY = (
    "Яка погода в Барселоні 2026-06-10 і які 5 визначних місць варто побачити? "
    "Порахуй відстань від Києва до Барселони."
)


def main() -> None:
    agent = build_react_agent()
    result = agent.run(QUERY)
    agent.logger.save(TRAJECTORY)
    report = {
        "query": QUERY,
        "answer": result["answer"],
        "tool_calls": result["tool_calls"],
        "step_count": result["step_count"],
        "stop_reason": result["stop_reason"],
        "elapsed_ms": result["elapsed_ms"],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
