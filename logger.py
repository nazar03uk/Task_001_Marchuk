"""Логування траєкторії виконання агента у JSON."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _truncate(value: Any, limit: int = 800) -> str:
    """Обрізати поле, щоб trajectory.json лишався читабельним."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > limit:
        return text[:limit] + "…"
    return text


class TrajectoryLogger:
    """Зберігає кожен крок графа: agent, tools, planner, executor, replanner."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.start_time = time.monotonic()
        self.query: str = ""
        self.stop_reason: str = "completed"

    def reset(self, query: str = "") -> None:
        """Почати нову траєкторію для чергового запиту."""
        self.steps = []
        self.start_time = time.monotonic()
        self.query = query
        self.stop_reason = "completed"

    def log_step(
        self,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: list[Any] | None = None,
        duration_ms: int = 0,
    ) -> None:
        """Додати один крок виконання."""
        self.steps.append(
            {
                "step_number": step_number,
                "node_name": node_name,
                "input": _truncate(input_data),
                "output": _truncate(output_data),
                "tool_calls": tool_calls or [],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "duration_ms": int(duration_ms),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Серіалізувати траєкторію в словник."""
        return {
            "query": self.query,
            "stop_reason": self.stop_reason,
            "total_steps": len(self.steps),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "trajectory": self.steps,
        }

    def save(self, filepath: str | Path) -> None:
        """Записати траєкторію у JSON-файл з кирилицею."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, ensure_ascii=False, indent=2)
        print(f"Trajectory saved: {path} ({len(self.steps)} steps)")
