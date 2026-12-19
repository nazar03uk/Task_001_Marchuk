"""Human-in-the-Loop: interrupt_before на вузлі ризикового booking_confirm.

Безпечні tools і ризиковий tool розведені по окремих вузлах.
Граф компілюється з interrupt_before=["risky_tools"] і SqliteSaver.
Approve продовжує виконання через invoke(None).
Reject підставляє ToolMessage про відмову, і бронювання не виконується.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing import Annotated, TypedDict

from knowledge import knowledge_search
from llm import get_llm
from tools import RISKY_TOOL_NAMES, SAFE_TOOLS, booking_confirm

ROOT = Path(__file__).resolve().parent
HITL_DB_PATH = ROOT / "hitl_state.db"

HITL_SAFE_TOOLS = [*SAFE_TOOLS, knowledge_search]
HITL_ALL_TOOLS = [*HITL_SAFE_TOOLS, booking_confirm]

HITL_PROMPT = """Ти — туристичний асистент Travel Planner.
Відповідай українською.
Можеш користуватися безпечними tools і knowledge_search.
Інструмент booking_confirm ризиковий: викликай його лише якщо користувач явно просить
підтвердити бронювання готелю. Система зупиниться і запитає оператора.
Параметри бронювання бери лише з запиту користувача, нічого не вигадуй.
"""


class HitlState(TypedDict):
    """Стан HITL-графа."""

    messages: Annotated[list, add_messages]


def _tool_name(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("name") or "")
    return str(getattr(call, "name", "") or "")


def _tool_id(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("id") or "")
    return str(getattr(call, "id", "") or "")


def is_risky_tool(state: HitlState) -> Literal["safe_tools", "risky_tools", "__end__"]:
    """Маршрутизатор: ризиковий tool → окремий вузол, інакше безпечні tools або кінець."""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return "__end__"
    for call in tool_calls:
        if _tool_name(call) in RISKY_TOOL_NAMES:
            return "risky_tools"
    return "safe_tools"


def build_hitl_graph(llm: Any | None = None) -> StateGraph:
    """Зібрати граф agent → safe_tools | risky_tools."""
    model = llm or get_llm()
    llm_with_tools = model.bind_tools(HITL_ALL_TOOLS)

    def agent_node(state: HitlState) -> dict[str, Any]:
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=HITL_PROMPT), *messages]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(HitlState)
    graph.add_node("agent", agent_node)
    graph.add_node("safe_tools", ToolNode(HITL_SAFE_TOOLS, handle_tool_errors=True))
    graph.add_node("risky_tools", ToolNode([booking_confirm], handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        is_risky_tool,
        {"safe_tools": "safe_tools", "risky_tools": "risky_tools", "__end__": END},
    )
    graph.add_edge("safe_tools", "agent")
    graph.add_edge("risky_tools", "agent")
    return graph


def open_hitl_saver(db_path: str | Path = HITL_DB_PATH) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Відкрити SqliteSaver для HITL-сесій."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


def compile_hitl_app(checkpointer: SqliteSaver, llm: Any | None = None):
    """Скомпілювати HITL-граф з interrupt_before на ризиковому вузлі."""
    graph = build_hitl_graph(llm=llm)
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["risky_tools"],
    )


def pending_tool_call(snapshot: Any) -> dict[str, Any] | None:
    """Дістати ризиковий tool_call, перед яким зупинився граф."""
    messages = (snapshot.values or {}).get("messages") or []
    if not messages:
        return None
    last = messages[-1]
    for call in getattr(last, "tool_calls", None) or []:
        name = _tool_name(call)
        if name in RISKY_TOOL_NAMES:
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
            return {"name": name, "args": args or {}, "id": _tool_id(call)}
    return None


def reject_risky_action(app: Any, config: dict[str, Any], reason: str) -> dict[str, Any]:
    """Відхилити ризикову дію: підставити ToolMessage і продовжити як після tools."""
    snapshot = app.get_state(config)
    pending = pending_tool_call(snapshot)
    if pending is None:
        raise RuntimeError("Немає ризикового виклику для відхилення.")
    rejection = ToolMessage(
        content=f"Операцію відхилено оператором: {reason}",
        tool_call_id=pending["id"],
        name=pending["name"],
    )
    # as_node="risky_tools" означає, що вузол уже «відпрацював» відмовою, а не бронюванням.
    app.update_state(config, {"messages": [rejection]}, as_node="risky_tools")
    return app.invoke(None, config=config)
