"""Базовий тест ReAct-циклу на фейковій LLM без мережевих викликів."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from react_agent import TravelReActAgent
from safety import LoopDetector, is_max_steps_reached


class ScriptedLLM:
    """Підміна LLM: спочатку tool call, потім фінальна відповідь."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def bind_tools(self, tools: list[Any]) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        message = self.responses[self.calls]
        self.calls += 1
        return message


def test_react_cycle_calls_tool_then_answers() -> None:
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "weather_lookup",
                        "args": {"city": "Барселона", "date": "2026-06-10"},
                        "id": "call_weather_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="У Барселоні 10 червня близько 24°C, сонячно."),
        ]
    )
    agent = TravelReActAgent(llm=llm, enable_fallback=False)
    result = agent.run("Яка погода в Барселоні 2026-06-10?")
    assert "weather_lookup" in result["tool_calls"]
    assert result["stop_reason"] == "completed"
    assert "24" in result["answer"] or "Барселон" in result["answer"]
    assert result["trajectory"]["total_steps"] >= 2


def test_loop_detector_stops_repeated_calls() -> None:
    detector = LoopDetector(max_repeats=3)
    args = {"city": "Барселона", "date": "2026-06-10"}
    assert detector.check("weather_lookup", args) is False
    assert detector.check("weather_lookup", args) is False
    assert detector.check("weather_lookup", args) is True


def test_max_steps_guard() -> None:
    assert is_max_steps_reached(10, 10) is True
    assert is_max_steps_reached(9, 10) is False


def test_fallback_after_tool_error() -> None:
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "weather_lookup",
                        "args": {"city": "Токіо", "date": "2026-06-10"},
                        "id": "call_weather_bad",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Основний прогноз недоступний, використано довідкову інформацію."),
        ]
    )
    agent = TravelReActAgent(llm=llm, enable_fallback=True)
    result = agent.run("Яка погода в Токіо 2026-06-10?")
    trajectory_text = str(result["trajectory"])
    assert "weather_lookup" in result["tool_calls"]
    assert "Fallback" in trajectory_text or "knowledge_search" in trajectory_text
