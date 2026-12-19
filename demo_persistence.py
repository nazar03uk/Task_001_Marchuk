"""Демонстрація SqliteSaver: збереження, відновлення після переривання, get_state()."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from plan_execute import (
    DEFAULT_DB_PATH,
    compile_app,
    initial_state,
    open_sqlite_saver,
    thread_config,
)
from react_agent import SYSTEM_PROMPT, _message_text, build_react_agent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "demo_outputs" / "persistence.json"
REACT_DB = ROOT / "react_state.db"
QUERY_A = (
    "Сплануй поїздку до Лісабона на 2 дні: погода на 2026-06-10, "
    "музеї і приблизний бюджет для однієї людини."
)
QUERY_B = "Яка погода в Празі 2026-06-11?"


def _public_state(values: dict) -> dict:
    """Залишити лише поля, потрібні для звіту про відновлення."""
    return {
        "goal": values.get("goal"),
        "plan": values.get("plan"),
        "current_step": values.get("current_step"),
        "results": values.get("results"),
        "completed": values.get("completed"),
        "message_count": len(values.get("messages") or []),
    }


def stop_mid_plan(thread_id: str) -> dict:
    """Перший запуск: виконати частину плану і зупинитися до завершення."""
    conn, saver = open_sqlite_saver(DEFAULT_DB_PATH)
    app = compile_app(checkpointer=saver)
    config = thread_config(thread_id)

    for event in app.stream(initial_state(QUERY_A), config=config, stream_mode="values"):
        if int(event.get("current_step") or 0) >= 1 and not event.get("completed"):
            break

    snapshot = app.get_state(config)
    report = {
        "phase": "stopped_mid_plan",
        "thread_id": thread_id,
        "db_path": str(DEFAULT_DB_PATH),
        "state": _public_state(snapshot.values),
        "next": list(snapshot.next),
        "get_state_ok": snapshot.values.get("goal") is not None,
    }
    print("Після зупинки посеред плану:")
    print(json.dumps(report["state"], ensure_ascii=False, indent=2))
    print(f"get_state().next = {report['next']}")
    conn.close()
    return report


def restore_after_restart(thread_id: str) -> dict:
    """Другий запуск: новий процес/з'єднання, той самий thread_id."""
    conn, saver = open_sqlite_saver(DEFAULT_DB_PATH)
    app = compile_app(checkpointer=saver)
    config = thread_config(thread_id)

    restored = app.get_state(config)
    print("\nВідновлений стан після переривання:")
    print(json.dumps(_public_state(restored.values), ensure_ascii=False, indent=2))

    continued = app.invoke(None, config=config)
    report = {
        "phase": "restored_and_continued",
        "thread_id": thread_id,
        "restored_before_continue": _public_state(restored.values),
        "state_after_continue": _public_state(continued),
        "get_state_next_after_restore": list(restored.next),
    }
    print("\nПісля продовження:")
    print(json.dumps(report["state_after_continue"], ensure_ascii=False, indent=2))
    conn.close()
    return report


def persist_between_queries(thread_id: str) -> dict:
    """Два запити в одному thread_id: другий бачить історію через get_state()."""
    import sqlite3

    conn = sqlite3.connect(str(REACT_DB), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    agent = build_react_agent(checkpointer=saver)
    config = {"configurable": {"thread_id": thread_id}}

    first = agent.app.invoke(
        {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content="Запам'ятай: я планую поїздку до Відня."),
            ],
            "step_count": 0,
            "started_at": time.monotonic(),
            "stop_reason": "completed",
        },
        config=config,
    )
    after_first = agent.app.get_state(config)

    second = agent.app.invoke(
        {
            "messages": [HumanMessage(content="Яке місто я щойно назвав?")],
            "step_count": after_first.values.get("step_count", 0),
            "started_at": time.monotonic(),
            "stop_reason": "completed",
        },
        config=config,
    )
    after_second = agent.app.get_state(config)
    answer = _message_text(second["messages"][-1])
    report = {
        "phase": "persist_between_queries",
        "thread_id": thread_id,
        "messages_after_first": len(after_first.values.get("messages") or []),
        "messages_after_second": len(after_second.values.get("messages") or []),
        "second_answer": answer,
        "remembered_city": "віден" in answer.lower() or "vienna" in answer.lower(),
        "first_message_count": len(first.get("messages") or []),
    }
    print("\nЗбереження між запитами:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    conn.close()
    return report


def independent_thread(thread_a: str, thread_b: str) -> dict:
    """Новий thread_id має чистий стан і не бачить попередню сесію."""
    conn, saver = open_sqlite_saver(DEFAULT_DB_PATH)
    app = compile_app(checkpointer=saver)
    state_a = app.get_state(thread_config(thread_a))
    state_b = app.get_state(thread_config(thread_b))
    report = {
        "phase": "independent_threads",
        "thread_a_goal": (state_a.values or {}).get("goal"),
        "thread_b_goal": (state_b.values or {}).get("goal"),
        "thread_b_empty": not (state_b.values or {}).get("goal"),
        "independent": (state_a.values or {}).get("goal") != (state_b.values or {}).get("goal"),
    }
    print("\nНезалежність thread_id:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    conn.close()
    return report


def main() -> None:
    stamp = int(time.time())
    thread_a = f"session-persist-{stamp}"
    thread_b = f"session-other-{stamp}"
    reports = [
        stop_mid_plan(thread_a),
        restore_after_restart(thread_a),
        persist_between_queries(f"react-persist-{stamp}"),
        independent_thread(thread_a, thread_b),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено: {OUTPUT}")
    print(f"SQLite файл: {DEFAULT_DB_PATH} exists={DEFAULT_DB_PATH.exists()}")


if __name__ == "__main__":
    main()
