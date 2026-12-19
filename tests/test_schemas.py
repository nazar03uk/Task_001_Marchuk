"""Валідація Pydantic-схем: коректні та некоректні входи (≥5 тестів)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from knowledge import KnowledgeSearchInput
from plan_execute import Plan, ReplanDecision
from tools import (
    AttractionSearchInput,
    BookingConfirmInput,
    BudgetCalculatorInput,
    CurrencyConverterInput,
    DistanceCalculatorInput,
    WeatherLookupInput,
)


def test_weather_schema_accepts_valid_input() -> None:
    payload = WeatherLookupInput(city="Barcelona", date="2026-06-10")
    assert payload.city == "Барселона"
    assert payload.date == "2026-06-10"


def test_weather_schema_rejects_bad_date() -> None:
    with pytest.raises(ValidationError) as exc:
        WeatherLookupInput(city="Барселона", date="10-06-2026")
    assert "YYYY-MM-DD" in str(exc.value)


def test_currency_schema_rejects_negative_amount() -> None:
    with pytest.raises(ValidationError) as exc:
        CurrencyConverterInput(amount=-10, from_currency="EUR", to_currency="UAH")
    assert "більшою за 0" in str(exc.value)


def test_currency_schema_rejects_unknown_code() -> None:
    with pytest.raises(ValidationError) as exc:
        CurrencyConverterInput(amount=100, from_currency="BTC", to_currency="UAH")
    assert "не підтримується" in str(exc.value)


def test_attraction_schema_rejects_bad_limit() -> None:
    with pytest.raises(ValidationError) as exc:
        AttractionSearchInput(city="Лісабон", category="museum", limit=0)
    assert "від 1 до 8" in str(exc.value)


def test_budget_schema_rejects_empty_items() -> None:
    with pytest.raises(ValidationError) as exc:
        BudgetCalculatorInput(items=[], currency="EUR")
    assert "порожнім" in str(exc.value)


def test_budget_schema_rejects_negative_cost() -> None:
    with pytest.raises(ValidationError) as exc:
        BudgetCalculatorInput(items=[{"name": "готель", "cost": -5}], currency="EUR")
    assert "від'ємною" in str(exc.value)


def test_distance_schema_rejects_same_cities() -> None:
    with pytest.raises(ValidationError) as exc:
        DistanceCalculatorInput(origin="Париж", destination="Paris")
    assert "відрізнятися" in str(exc.value)


def test_booking_schema_rejects_inverted_dates() -> None:
    with pytest.raises(ValidationError) as exc:
        BookingConfirmInput(
            hotel="Hotel Arts",
            dates="2026-06-13/2026-06-10",
            total_cost=400,
        )
    assert "пізніше" in str(exc.value)


def test_knowledge_schema_rejects_short_query() -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchInput(query="ok")


def test_plan_and_replan_models() -> None:
    plan = Plan(goal="Спланувати Барселону", steps=["weather_lookup", "attraction_search"])
    decision = ReplanDecision(action="continue", reasoning="Кроки ще актуальні")
    assert plan.goal.startswith("Спланувати")
    assert decision.action == "continue"
