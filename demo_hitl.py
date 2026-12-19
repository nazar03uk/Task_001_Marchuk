"""Демонстрація HITL: interrupt_before, approve та reject."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from hitl import (
    compile_hitl_app,
    open_hitl_saver,
    pending_tool_call,
    reject_risky_action,
)
from react_agent import _message_text
from tools import BOOKING_LOG, reset_booking_log

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUTPUT = Path(__file__).resolve().parent / "demo_outputs" / "hitl.json"
BOOK_QUERY = (
    "Підтверди бронювання готелю Hotel Arts Barcelona: dates 2026-06-10/2026-06-13, "
    "total_cost 620 EUR. Виклич booking_confirm саме з цими параметрами."
)


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def run_approve(app, thread_id: str) -> dict:
    """Зупинитися перед risky_tools і затвердити операцію через invoke(None)."""
    reset_booking_log()
    config = _config(thread_id)
    app.invoke({"messages": [HumanMessage(content=BOOK_QUERY)]}, config=config)
    snapshot = app.get_state(config)
    pending = pending_tool_call(snapshot)
    print("=" * 72)
    print(f"APPROVE thread_id={thread_id}")
    print(f"next={snapshot.next}")
    print(f"pending={pending}")
    print(f"бронювань до рішення: {len(BOOKING_LOG)}")

    if pending is None or "risky_tools" not in snapshot.next:
        return {
            "scenario": "approve",
            "interrupted": False,
            "next": list(snapshot.next),
            "booking_log": list(BOOKING_LOG),
            "error": "Граф не зупинився на interrupt_before=['risky_tools']",
        }

    resumed = app.invoke(None, config=config)
    last = resumed["messages"][-1]
    report = {
        "scenario": "approve",
        "interrupted": True,
        "next_before_resume": list(snapshot.next),
        "pending": pending,
        "booking_executed": len(BOOKING_LOG) > 0,
        "booking_log": list(BOOKING_LOG),
        "final_answer": _message_text(last),
    }
    print(f"Бронювання виконано: {report['booking_executed']}")
    return report


def run_reject(app, thread_id: str) -> dict:
    """Зупинитися перед risky_tools і відхилити операцію."""
    reset_booking_log()
    config = _config(thread_id)
    app.invoke({"messages": [HumanMessage(content=BOOK_QUERY)]}, config=config)
    snapshot = app.get_state(config)
    pending = pending_tool_call(snapshot)
    print("=" * 72)
    print(f"REJECT thread_id={thread_id}")
    print(f"next={snapshot.next}")
    print(f"pending={pending}")

    if pending is None or "risky_tools" not in snapshot.next:
        return {
            "scenario": "reject",
            "interrupted": False,
            "next": list(snapshot.next),
            "booking_log": list(BOOKING_LOG),
            "error": "Граф не зупинився на interrupt_before=['risky_tools']",
        }

    resumed = reject_risky_action(app, config, reason="Занадто дорого, бронювання скасовано")
    last = resumed["messages"][-1]
    report = {
        "scenario": "reject",
        "interrupted": True,
        "next_before_resume": list(snapshot.next),
        "pending": pending,
        "booking_executed": len(BOOKING_LOG) > 0,
        "booking_log": list(BOOKING_LOG),
        "final_answer": _message_text(last),
    }
    print(f"Бронювання виконано: {report['booking_executed']}")
    return report


def main() -> None:
    conn, saver = open_hitl_saver()
    try:
        app = compile_hitl_app(saver)
        stamp = int(time.time())
        reports = [
            run_approve(app, f"hitl-approve-{stamp}"),
            run_reject(app, f"hitl-reject-{stamp}"),
        ]
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nЗбережено: {OUTPUT}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
