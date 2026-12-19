"""Тести інструментів: JSON {status, data/error} і коректні обчислення."""

from __future__ import annotations

import json

from tools import (
    BOOKING_LOG,
    attraction_search,
    booking_confirm,
    budget_calculator,
    currency_converter,
    distance_calculator,
    reset_booking_log,
    weather_lookup,
)


def _parse(raw: str) -> dict:
    payload = json.loads(raw)
    assert "status" in payload
    return payload


def test_weather_lookup_returns_ok_json() -> None:
    payload = _parse(weather_lookup.invoke({"city": "Barcelona", "date": "2026-06-10"}))
    assert payload["status"] == "ok"
    assert payload["data"]["city"] == "Барселона"
    assert "temp_c" in payload["data"]


def test_weather_lookup_returns_error_json_for_unknown_city() -> None:
    payload = _parse(weather_lookup.invoke({"city": "Токіо", "date": "2026-06-10"}))
    assert payload["status"] == "error"
    assert "не підтримується" in payload["error"]


def test_currency_converter_eur_to_uah() -> None:
    payload = _parse(
        currency_converter.invoke(
            {"amount": 100, "from_currency": "EUR", "to_currency": "UAH"}
        )
    )
    assert payload["status"] == "ok"
    assert payload["data"]["converted"] == 4550.0


def test_attraction_search_barcelona_limit() -> None:
    payload = _parse(
        attraction_search.invoke({"city": "Барселона", "category": "all", "limit": 5})
    )
    assert payload["status"] == "ok"
    assert len(payload["data"]["attractions"]) == 5


def test_budget_calculator_sums_items() -> None:
    payload = _parse(
        budget_calculator.invoke(
            {
                "items": [
                    {"name": "готель", "cost": 240},
                    {"name": "їжа", "cost": 90},
                ],
                "currency": "EUR",
            }
        )
    )
    assert payload["status"] == "ok"
    assert payload["data"]["total"] == 330


def test_distance_calculator_kyiv_barcelona() -> None:
    payload = _parse(
        distance_calculator.invoke({"origin": "Київ", "destination": "Барселона"})
    )
    assert payload["status"] == "ok"
    assert payload["data"]["distance_km"] > 1000


def test_booking_confirm_writes_log() -> None:
    reset_booking_log()
    payload = _parse(
        booking_confirm.invoke(
            {
                "hotel": "Hotel Arts Barcelona",
                "dates": "2026-06-10/2026-06-13",
                "total_cost": 620,
                "currency": "EUR",
            }
        )
    )
    assert payload["status"] == "ok"
    assert payload["data"]["status"] == "confirmed"
    assert len(BOOKING_LOG) == 1
    reset_booking_log()
