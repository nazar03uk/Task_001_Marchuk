"""Plan-and-Execute агент: planner → executor → replanner.

Planner складає план через structured output Plan.
Executor виконує один крок вкладеним ReAct-агентом.
Replanner вирішує: continue / replan / finish через ReplanDecision.
"""

from __future__ import annotations

import operator
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from llm import get_llm, structured_output
from logger import TrajectoryLogger
from react_agent import build_react_agent

ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "agent_state.db"


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(
        description=(
            "Список конкретних кроків. Кожен крок має містити дію і очікуваний tool: "
            "weather_lookup, currency_converter, attraction_search, budget_calculator, "
            "distance_calculator або knowledge_search"
        )
    )


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=наступний крок, replan=змінити залишок плану, finish=завершити"
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Новий список ЗАЛИШКОВИХ кроків, лише якщо action=replan",
    )
    reasoning: str = Field(description="Коротке пояснення рішення українською")


class PlanExecuteState(TypedDict):
    """Стан графа Plan-and-Execute."""

    messages: Annotated[list, operator.add]
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool
    goal: str
    replan_count: int


def initial_state(query: str) -> PlanExecuteState:
    """Початковий стан для нового запиту користувача."""
    return {
        "messages": [HumanMessage(content=query)],
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "goal": "",
        "replan_count": 0,
    }


def _message_text(message: Any) -> str:
    """Дістати текст повідомлення незалежно від формату content."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content or "")


def _invoke_with_retry(runnable: Any, payload: Any, attempts: int = 4) -> Any:
    """Повторити виклик LLM, якщо провайдер тимчасово обмежив квоту."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return runnable.invoke(payload)
        except Exception as exc:  # noqa: BLE001 — ловимо мережеві/квотні збої провайдера
            last_error = exc
            text = str(exc).lower()
            retryable = any(
                marker in text
                for marker in ("429", "resource_exhausted", "rate", "timeout", "503")
            )
            if not retryable or attempt == attempts:
                raise
            time.sleep(8 * attempt)
    raise RuntimeError(f"LLM недоступний: {last_error}")


_LLM = None
_PLANNER = None
_REPLANNER = None
_EXECUTOR = None
LOGGER = TrajectoryLogger()


def _ensure_llms() -> None:
    """Ліниво створити LLM, щоб імпорт модуля не вимагав ключа під час unit-тестів."""
    global _LLM, _PLANNER, _REPLANNER, _EXECUTOR
    if _LLM is None:
        _LLM = get_llm()
        _PLANNER = structured_output(_LLM, Plan)
        _REPLANNER = structured_output(_LLM, ReplanDecision)
        # Вкладений ReAct має власний логер, щоб не стирати траєкторію Plan-and-Execute.
        _EXECUTOR = build_react_agent(llm=_LLM, max_steps=10, logger=TrajectoryLogger())


def planner_node(state: PlanExecuteState) -> dict[str, Any]:
    """Згенерувати повний план задачі через with_structured_output(Plan)."""
    _ensure_llms()
    started = time.monotonic()
    user_msg = _message_text(state["messages"][0]) if state.get("messages") else ""
    prompt = (
        "Ти планувальник туристичного агента Travel Planner (Європа).\n"
        f"Запит користувача: {user_msg}\n"
        "Склади план із 3–6 конкретних кроків. Кожен крок має бути виконуваним "
        "одним інструментом і містити його назву.\n"
        "Доступні tools:\n"
        "- weather_lookup — погода;\n"
        "- attraction_search — визначні місця;\n"
        "- budget_calculator — підсумок бюджету;\n"
        "- currency_converter — конвертація, зокрема в гривні;\n"
        "- distance_calculator — відстань між містами;\n"
        "- knowledge_search — гіди, правила в'їзду, місцевий транспорт, поради.\n"
        "Не додавай бронювання, якщо користувач цього не просив.\n"
        "Якщо запит просить маршрут по днях, останнім кроком обов'язково додай: "
        "'Скласти маршрут по днях на основі попередніх результатів'.\n"
        "Поверни goal і steps."
    )
    plan = _invoke_with_retry(_PLANNER, prompt)
    steps = [step.strip() for step in plan.steps if str(step).strip()]
    if not steps:
        steps = [f"Обробити запит користувача: {user_msg}"]
    LOGGER.log_step(
        step_number=1,
        node_name="planner",
        input_data=user_msg,
        output_data={"goal": plan.goal, "steps": steps},
        duration_ms=int((time.monotonic() - started) * 1000),
    )
    return {
        "goal": plan.goal,
        "plan": steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "replan_count": 0,
        "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан: {steps}")],
    }


def executor_node(state: PlanExecuteState) -> dict[str, Any]:
    """Виконати поточний крок плану вкладеним ReAct-агентом."""
    _ensure_llms()
    started = time.monotonic()
    step_idx = int(state.get("current_step") or 0)
    plan = list(state.get("plan") or [])

    if step_idx >= len(plan):
        return {"completed": True}

    current_step = plan[step_idx]
    user_msg = _message_text(state["messages"][0]) if state.get("messages") else ""
    query = (
        "Ти виконавець одного кроку плану туристичного агента.\n"
        f"Запит користувача: {user_msg}\n"
        f"Ціль: {state.get('goal', '')}\n"
        f"Поточний крок {step_idx + 1}/{len(plan)}: {current_step}\n"
        f"Попередні результати: {state.get('results')}\n"
        "Параметри tool бери ЛИШЕ з запиту користувача і тексту кроку. "
        "Не вигадуй дати, ціни чи кількість людей. "
        "Якщо крок — скласти маршрут або підсумок, не вигадуй факти: "
        "спирайся на попередні результати і за потреби knowledge_search. "
        "Інакше виклич потрібний tool або knowledge_search і коротко підсумуй результат кроку."
    )
    react_result = _EXECUTOR.run(query)
    answer = react_result.get("answer") or "Крок виконано без текстової відповіді."
    tools_used = react_result.get("tool_calls") or []
    tools_note = f" [tools: {', '.join(tools_used)}]" if tools_used else " [tools: none]"
    text = f"Крок {step_idx + 1}: {answer}{tools_note}"
    previous = list(state.get("results") or [])
    LOGGER.log_step(
        step_number=step_idx + 2,
        node_name="executor",
        input_data=current_step,
        output_data=text,
        tool_calls=tools_used,
        duration_ms=int((time.monotonic() - started) * 1000),
    )
    return {
        "current_step": step_idx + 1,
        "results": [*previous, text],
        "messages": [AIMessage(content=text)],
    }


def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
    """Оцінити прогрес і повернути continue / replan / finish."""
    _ensure_llms()
    started = time.monotonic()
    plan = list(state.get("plan") or [])
    step_idx = int(state.get("current_step") or 0)
    results = list(state.get("results") or [])
    replan_count = int(state.get("replan_count") or 0)

    if state.get("completed"):
        return {"completed": True}

    if step_idx >= len(plan):
        return {
            "completed": True,
            "messages": [AIMessage(content="Усі кроки плану виконано.")],
        }

    remaining = plan[step_idx:]
    prompt = (
        "Ти replanner туристичного Plan-and-Execute агента.\n"
        f"Ціль: {state.get('goal', '')}\n"
        f"Повний план: {plan}\n"
        f"Виконано кроків: {step_idx}/{len(plan)}\n"
        f"Результати: {results}\n"
        f"Залишилось: {remaining}\n"
        f"Кількість перепланувань: {replan_count}\n"
        "Правила рішення:\n"
        "- finish — лише якщо ціль уже досягнута і подальші кроки не потрібні;\n"
        "- replan — якщо крок провалився або план застарів;\n"
        "- continue — якщо ціль ще не досягнута і залишкові кроки досі актуальні.\n"
        "Не став finish, поки є невиконані обов'язкові кроки і ціль не закрита.\n"
        "Якщо replan_count >= 3, обирай continue або finish.\n"
        "Поверни action, reasoning і updated_steps (для replan — лише залишкові кроки)."
    )
    decision = _invoke_with_retry(_REPLANNER, prompt)
    LOGGER.log_step(
        step_number=step_idx + 2,
        node_name="replanner",
        input_data={"plan": plan, "results": results},
        output_data=decision.model_dump() if hasattr(decision, "model_dump") else str(decision),
        duration_ms=int((time.monotonic() - started) * 1000),
    )

    if decision.action == "finish":
        return {
            "completed": True,
            "messages": [AIMessage(content=f"Завершено: {decision.reasoning}")],
        }

    if decision.action == "replan" and decision.updated_steps and replan_count < 3:
        new_steps = [step.strip() for step in decision.updated_steps if str(step).strip()]
        if new_steps:
            return {
                "plan": new_steps,
                "current_step": 0,
                "replan_count": replan_count + 1,
                "messages": [
                    AIMessage(
                        content=f"Переплановано: {decision.reasoning}. Новий план: {new_steps}"
                    )
                ],
            }

    return {
        "messages": [AIMessage(content=f"Продовжуємо план: {decision.reasoning}")],
    }


def route_after_executor(state: PlanExecuteState) -> Literal["replanner", "__end__"]:
    """Після executor: replanner або кінець."""
    if state.get("completed"):
        return "__end__"
    return "replanner"


def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    """Після replanner: наступний крок або завершення."""
    if state.get("completed"):
        return "__end__"
    return "executor"


def build_graph() -> StateGraph:
    """Зібрати граф START → planner → executor → replanner."""
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", route_after_executor)
    graph.add_conditional_edges("replanner", route_after_replanner)
    return graph


def open_sqlite_saver(db_path: str | Path = DEFAULT_DB_PATH) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Відкрити файловий SqliteSaver. Файл, не :memory:, щоб стан переживав рестарт."""
    path = Path(db_path)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


def compile_app(checkpointer: SqliteSaver | None = None, db_path: str | Path = DEFAULT_DB_PATH):
    """Скомпілювати граф. Для persistence потрібен checkpointer."""
    graph = build_graph()
    if checkpointer is None:
        conn, saver = open_sqlite_saver(db_path)
        app = graph.compile(checkpointer=saver)
        app._sqlite_conn = conn  # type: ignore[attr-defined]
        return app
    return graph.compile(checkpointer=checkpointer)


def thread_config(thread_id: str) -> dict[str, Any]:
    """Конфіг сесії LangGraph."""
    return {"configurable": {"thread_id": thread_id}}


def run_plan_execute(query: str, thread_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Запустити Plan-and-Execute і повернути фінальний стан."""
    LOGGER.reset(query=query)
    conn, saver = open_sqlite_saver(db_path)
    try:
        app = compile_app(checkpointer=saver)
        started = time.monotonic()
        result = app.invoke(initial_state(query), config=thread_config(thread_id))
        result["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        result["trajectory"] = LOGGER.to_dict()
        return result
    finally:
        conn.close()
