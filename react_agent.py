"""LangGraph ReAct-агент: цикл LLM–tools–LLM із захисними механізмами."""

from __future__ import annotations

import json
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from knowledge import knowledge_search
from logger import TrajectoryLogger
from safety import (
    LOOP_MAX_REPEATS,
    MAX_STEPS,
    TIMEOUT_SECONDS,
    LoopDetector,
    TimeoutExceeded,
    check_timeout,
    is_max_steps_reached,
)
from tools import SAFE_TOOLS

SYSTEM_PROMPT = """Ти — туристичний асистент Travel Planner для подорожей Європою.
Відповідай українською мовою.

У тебе є інструменти:
- weather_lookup — mock-прогноз погоди;
- currency_converter — конвертація валют;
- attraction_search — визначні місця;
- budget_calculator — підсумок бюджету;
- distance_calculator — відстань між містами;
- knowledge_search — база знань: гіди, правила в'їзду до ЄС, транспорт, поради.

Правила:
1. Якщо потрібні факти (погода, ціни, відстань, пам'ятки) — спочатку виклич відповідний tool.
2. Якщо питання довідкове (в'їзд, гіди, місцевий транспорт, що взяти) — виклич knowledge_search.
3. Сам вирішуй, чи потрібен RAG: не шукай у базі знань, якщо достатньо операційного tool.
3a. Якщо knowledge_search повернув status=ok, відповідай лише на основі hits і не стверджуй, що база недоступна.
4. Не вигадуй ціни, відстані й прогноз: бери їх лише з результатів інструментів.
5. Якщо tool повернув status=error, спробуй альтернативу: knowledge_search або інший tool.
6. Не підтверджуй бронювання: booking_confirm у цьому графі недоступний.
7. Коли даних достатньо, дай фінальну відповідь без нових tool calls.
"""

REACT_TOOLS = [*SAFE_TOOLS, knowledge_search]

# Якщо основний tool повернув помилку — автоматично пробуємо альтернативу.
FALLBACKS: dict[str, str] = {
    "weather_lookup": "knowledge_search",
    "attraction_search": "knowledge_search",
    "distance_calculator": "knowledge_search",
    "currency_converter": "knowledge_search",
    "budget_calculator": "knowledge_search",
}


class AgentState(TypedDict):
    """Стан графа, який передається між вузлами."""

    messages: Annotated[list, add_messages]
    step_count: int
    started_at: float
    stop_reason: str


def _message_text(message: Any) -> str:
    """Дістати текст повідомлення незалежно від формату content."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return "\n".join(parts)
    return str(content or "")


def _serialize_tool_calls(message: Any) -> list[dict[str, Any]]:
    """Нормалізувати tool_calls з AIMessage у список словників."""
    raw_calls = getattr(message, "tool_calls", None) or []
    serialized = []
    for call in raw_calls:
        if isinstance(call, dict):
            serialized.append(
                {
                    "name": call.get("name"),
                    "args": call.get("args") or {},
                    "id": call.get("id"),
                }
            )
        else:
            serialized.append(
                {
                    "name": getattr(call, "name", None),
                    "args": getattr(call, "args", {}) or {},
                    "id": getattr(call, "id", None),
                }
            )
    return serialized


def _tool_status(payload: str) -> str:
    """Прочитати status із JSON-відповіді tool."""
    try:
        data = json.loads(payload)
        return str(data.get("status", ""))
    except Exception:
        return ""


def _tool_failed(payload: str) -> bool:
    """Визначити помилку tool навіть якщо відповідь не є чистим JSON."""
    if _tool_status(payload) == "error":
        return True
    lowered = payload.lower()
    return lowered.startswith("error") or "validation error" in lowered


def _invoke_with_retry(runnable: Any, payload: Any, attempts: int = 4) -> Any:
    """Повторити виклик LLM, якщо free-tier тимчасово обмежив кількість запитів."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return runnable.invoke(payload)
        except Exception as exc:  # noqa: BLE001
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


class TravelReActAgent:
    """Збирає граф, захисні механізми, fallback і логер в один runner."""

    def __init__(
        self,
        llm: Any,
        tools: list | None = None,
        max_steps: int = MAX_STEPS,
        timeout_seconds: float = TIMEOUT_SECONDS,
        loop_max_repeats: int = LOOP_MAX_REPEATS,
        logger: TrajectoryLogger | None = None,
        checkpointer: Any | None = None,
        enable_fallback: bool = True,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.tools = tools or REACT_TOOLS
        self.tools_by_name = {item.name: item for item in self.tools}
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.logger = logger or TrajectoryLogger()
        self.loop_detector = LoopDetector(max_repeats=loop_max_repeats)
        self.enable_fallback = enable_fallback
        self.system_prompt = system_prompt
        self.llm_with_tools = llm.bind_tools(self.tools)
        self.tool_node = ToolNode(self.tools, handle_tool_errors=True)
        self.app = self._build_graph(checkpointer)

    def _build_graph(self, checkpointer: Any | None):
        """Побудувати StateGraph: agent → tools → agent."""
        graph = StateGraph(AgentState)
        graph.add_node("agent", self.agent_node)
        graph.add_node("tools", self.tools_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            self.should_continue,
            {"tools": "tools", "end": END},
        )
        graph.add_edge("tools", "agent")
        if checkpointer is None:
            return graph.compile()
        return graph.compile(checkpointer=checkpointer)

    def agent_node(self, state: AgentState) -> dict[str, Any]:
        """Вузол LLM: перевіряє ліміти і вирішує, чи викликати tool."""
        started = time.monotonic()
        step = state.get("step_count", 0)
        started_at = state.get("started_at") or time.monotonic()

        try:
            check_timeout(started_at, self.timeout_seconds)
        except TimeoutExceeded as exc:
            message = AIMessage(
                content=f"{exc} Часткова відповідь: виконання зупинено після {step} кроків."
            )
            self.logger.stop_reason = "timeout"
            self.logger.log_step(
                step_number=step + 1,
                node_name="agent",
                input_data=_message_text(state["messages"][-1]),
                output_data=message.content,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            return {"messages": [message], "step_count": step, "stop_reason": "timeout"}

        if is_max_steps_reached(step, self.max_steps):
            message = AIMessage(
                content=(
                    f"Досягнуто ліміт кроків ({self.max_steps}). "
                    f"Часткова відповідь: оброблено {step} крок(ів)."
                )
            )
            self.logger.stop_reason = "max_steps"
            self.logger.log_step(
                step_number=step + 1,
                node_name="agent",
                input_data=_message_text(state["messages"][-1]),
                output_data=message.content,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            return {"messages": [message], "step_count": step, "stop_reason": "max_steps"}

        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=self.system_prompt), *messages]

        response = _invoke_with_retry(self.llm_with_tools, messages)
        tool_calls = _serialize_tool_calls(response)

        if tool_calls and self.loop_detector.check_tool_calls(tool_calls):
            message = AIMessage(
                content=(
                    "Виявлено зациклення: той самий інструмент викликається "
                    f"з однаковими аргументами {self.loop_detector.max_repeats} рази поспіль. "
                    "Зупиняю виконання і повертаю часткову відповідь."
                )
            )
            self.logger.stop_reason = "loop_detected"
            self.logger.log_step(
                step_number=step + 1,
                node_name="agent",
                input_data=_message_text(state["messages"][-1]),
                output_data=message.content,
                tool_calls=tool_calls,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            return {
                "messages": [message],
                "step_count": step + 1,
                "stop_reason": "loop_detected",
            }

        self.logger.log_step(
            step_number=step + 1,
            node_name="agent",
            input_data=_message_text(state["messages"][-1]),
            output_data=_message_text(response) or json.dumps(tool_calls, ensure_ascii=False),
            tool_calls=tool_calls,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return {
            "messages": [response],
            "step_count": step + 1,
            "stop_reason": "completed",
        }

    def tools_node(self, state: AgentState) -> dict[str, Any]:
        """Виконати tools і за потреби застосувати fallback."""
        started = time.monotonic()
        last = state["messages"][-1]
        tool_calls = _serialize_tool_calls(last)
        result = self.tool_node.invoke(state)
        tool_messages = list(result.get("messages", []))

        if self.enable_fallback:
            tool_messages = self._apply_fallback(tool_calls, tool_messages)

        output_preview = " | ".join(_message_text(msg) for msg in tool_messages)
        self.logger.log_step(
            step_number=state.get("step_count", 0),
            node_name="tools",
            input_data=tool_calls,
            output_data=output_preview,
            tool_calls=tool_calls,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return {"messages": tool_messages}

    def _apply_fallback(
        self,
        tool_calls: list[dict[str, Any]],
        tool_messages: list[Any],
    ) -> list[Any]:
        """Якщо tool повернув помилку — додати результат альтернативного пошуку."""
        updated: list[Any] = []
        for call, message in zip(tool_calls, tool_messages):
            name = call.get("name") or ""
            payload = _message_text(message)
            if not _tool_failed(payload):
                updated.append(message)
                continue
            fallback_name = FALLBACKS.get(name)
            fallback_tool = self.tools_by_name.get(fallback_name or "")
            if fallback_tool is None:
                updated.append(message)
                continue
            args = call.get("args") or {}
            query = " ".join(str(value) for value in args.values()) or name
            try:
                fallback_result = fallback_tool.invoke({"query": query})
            except Exception as exc:  # noqa: BLE001
                fallback_result = json.dumps(
                    {"status": "error", "error": str(exc)},
                    ensure_ascii=False,
                )
            # Дописуємо fallback у той самий ToolMessage, щоб не ламати tool_call_id.
            updated.append(
                ToolMessage(
                    content=(
                        f"{payload}\nFallback після помилки {name}: "
                        f"{fallback_name} -> {fallback_result}"
                    ),
                    tool_call_id=getattr(message, "tool_call_id", call.get("id") or name),
                    name=name,
                )
            )
        if len(tool_messages) > len(tool_calls):
            updated.extend(tool_messages[len(tool_calls) :])
        return updated

    def should_continue(self, state: AgentState) -> Literal["tools", "end"]:
        """Router: є tool_calls і немає стоп-причини → tools, інакше кінець."""
        stop_reason = state.get("stop_reason") or "completed"
        if stop_reason in {"max_steps", "timeout", "loop_detected"}:
            return "end"
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return "end"

    def run(
        self,
        query: str,
        thread_id: str | None = None,
        history: list | None = None,
    ) -> dict[str, Any]:
        """Запустити агента на одному запиті й повернути підсумок."""
        self.loop_detector.reset()
        self.logger.reset(query=query)
        started_at = time.monotonic()
        messages = [SystemMessage(content=self.system_prompt)]
        if history:
            messages.extend(history)
        messages.append(HumanMessage(content=query))
        initial_state: AgentState = {
            "messages": messages,
            "step_count": 0,
            "started_at": started_at,
            "stop_reason": "completed",
        }
        config = {"configurable": {"thread_id": thread_id}} if thread_id else None
        result = self.app.invoke(initial_state, config=config) if config else self.app.invoke(initial_state)
        tool_calls: list[str] = []
        detailed_calls: list[dict[str, Any]] = []
        for message in result.get("messages", []):
            for call in _serialize_tool_calls(message):
                name = call.get("name") or "unknown"
                tool_calls.append(name)
                detailed_calls.append(call)

        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        answer = _message_text(result["messages"][-1])
        return {
            "query": query,
            "messages": result.get("messages", []),
            "answer": answer,
            "step_count": result.get("step_count", 0),
            "tool_calls": tool_calls,
            "tool_calls_detailed": detailed_calls,
            "stop_reason": result.get("stop_reason") or self.logger.stop_reason,
            "elapsed_ms": elapsed_ms,
            "trajectory": self.logger.to_dict(),
        }


def build_react_agent(llm: Any | None = None, **kwargs: Any) -> TravelReActAgent:
    """Фабрика агента: якщо llm не передано, бере модель з оточення."""
    if llm is None:
        from llm import get_llm

        llm = get_llm()
    return TravelReActAgent(llm=llm, **kwargs)
