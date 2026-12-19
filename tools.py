"""Доменні інструменти Travel Planner з Pydantic v2 валідацією.

Кожен tool має:
- BaseModel із Field(description=...) — LLM читає опис під час вибору інструмента;
- field_validator — відхиляє некоректні входи зрозумілим повідомленням;
- JSON-вихід стандартної структури {status, data/error}.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Підтримувані міста Європи (канонічні назви українською).
SUPPORTED_CITIES = (
    "Барселона",
    "Лісабон",
    "Париж",
    "Рим",
    "Мадрид",
    "Прага",
    "Відень",
    "Амстердам",
    "Київ",
)

CITY_ALIASES: dict[str, str] = {
    "барселона": "Барселона",
    "barcelona": "Барселона",
    "лісабон": "Лісабон",
    "лисабон": "Лісабон",
    "lisbon": "Лісабон",
    "lisboa": "Лісабон",
    "париж": "Париж",
    "paris": "Париж",
    "рим": "Рим",
    "rome": "Рим",
    "roma": "Рим",
    "мадрид": "Мадрид",
    "madrid": "Мадрид",
    "прага": "Прага",
    "prague": "Прага",
    "praha": "Прага",
    "відень": "Відень",
    "вена": "Відень",
    "vienna": "Відень",
    "wien": "Відень",
    "амстердам": "Амстердам",
    "amsterdam": "Амстердам",
    "київ": "Київ",
    "киев": "Київ",
    "kyiv": "Київ",
    "kiev": "Київ",
}

ATTRACTION_CATEGORIES = ("history", "nature", "food", "museum", "architecture", "all")
SUPPORTED_CURRENCIES = ("UAH", "EUR", "USD", "GBP", "PLN", "CZK")

# Скільки одиниць валюти дають за 1 EUR (навчальні mock-курси).
UNITS_PER_EUR: dict[str, float] = {
    "EUR": 1.0,
    "USD": 1.08,
    "UAH": 45.50,
    "GBP": 0.85,
    "PLN": 4.30,
    "CZK": 25.00,
}

CITY_COORDS: dict[str, tuple[float, float]] = {
    "Барселона": (41.3874, 2.1686),
    "Лісабон": (38.7223, -9.1393),
    "Париж": (48.8566, 2.3522),
    "Рим": (41.9028, 12.4964),
    "Мадрид": (40.4168, -3.7038),
    "Прага": (50.0755, 14.4378),
    "Відень": (48.2082, 16.3738),
    "Амстердам": (52.3676, 4.9041),
    "Київ": (50.4501, 30.5234),
}

WEATHER_DATA: dict[str, dict[str, Any]] = {
    "Барселона": {"temp_c": 24, "condition": "Сонячно", "wind_ms": 4, "rain_chance": 10},
    "Лісабон": {"temp_c": 22, "condition": "Мінлива хмарність", "wind_ms": 6, "rain_chance": 20},
    "Париж": {"temp_c": 16, "condition": "Хмарно", "wind_ms": 5, "rain_chance": 40},
    "Рим": {"temp_c": 23, "condition": "Ясно", "wind_ms": 3, "rain_chance": 5},
    "Мадрид": {"temp_c": 26, "condition": "Спекотно", "wind_ms": 3, "rain_chance": 5},
    "Прага": {"temp_c": 14, "condition": "Дощ", "wind_ms": 4, "rain_chance": 70},
    "Відень": {"temp_c": 15, "condition": "Хмарно", "wind_ms": 5, "rain_chance": 35},
    "Амстердам": {"temp_c": 13, "condition": "Мряка", "wind_ms": 7, "rain_chance": 60},
    "Київ": {"temp_c": 8, "condition": "Хмарно", "wind_ms": 5, "rain_chance": 30},
}

ATTRACTIONS_DATA: dict[str, list[dict[str, Any]]] = {
    "Барселона": [
        {"name": "Sagrada Familia", "category": "architecture", "hours": 2, "price_eur": 26},
        {"name": "Park Güell", "category": "architecture", "hours": 2, "price_eur": 10},
        {"name": "Готичний квартал", "category": "history", "hours": 2, "price_eur": 0},
        {"name": "Casa Batlló", "category": "architecture", "hours": 1, "price_eur": 35},
        {"name": "Ринок La Boqueria", "category": "food", "hours": 1, "price_eur": 0},
        {"name": "Пляж Barceloneta", "category": "nature", "hours": 2, "price_eur": 0},
        {"name": "Музей Пікассо", "category": "museum", "hours": 2, "price_eur": 14},
    ],
    "Лісабон": [
        {"name": "Беленська вежа", "category": "history", "hours": 1, "price_eur": 8},
        {"name": "Монастир Жеронімуш", "category": "history", "hours": 2, "price_eur": 12},
        {"name": "Трамвай 28", "category": "architecture", "hours": 1, "price_eur": 3},
        {"name": "Альфама", "category": "history", "hours": 2, "price_eur": 0},
        {"name": "Time Out Market", "category": "food", "hours": 1, "price_eur": 0},
        {"name": "Океанаріум", "category": "museum", "hours": 2, "price_eur": 25},
    ],
    "Париж": [
        {"name": "Лувр", "category": "museum", "hours": 3, "price_eur": 22},
        {"name": "Ейфелева вежа", "category": "architecture", "hours": 2, "price_eur": 29},
        {"name": "Нотр-Дам / острів Сіте", "category": "history", "hours": 1, "price_eur": 0},
        {"name": "Монмартр", "category": "history", "hours": 2, "price_eur": 0},
        {"name": "Люксембурзький сад", "category": "nature", "hours": 1, "price_eur": 0},
    ],
    "Рим": [
        {"name": "Колізей", "category": "history", "hours": 2, "price_eur": 18},
        {"name": "Ватиканські музеї", "category": "museum", "hours": 3, "price_eur": 20},
        {"name": "Фонтан Треві", "category": "architecture", "hours": 1, "price_eur": 0},
        {"name": "Трастевере", "category": "food", "hours": 2, "price_eur": 0},
        {"name": "Вілла Боргезе", "category": "nature", "hours": 2, "price_eur": 0},
    ],
    "Мадрид": [
        {"name": "Прадо", "category": "museum", "hours": 3, "price_eur": 15},
        {"name": "Королівський палац", "category": "history", "hours": 2, "price_eur": 14},
        {"name": "Парк Ретиро", "category": "nature", "hours": 2, "price_eur": 0},
        {"name": "Ринок Сан-Мігель", "category": "food", "hours": 1, "price_eur": 0},
        {"name": "Пласа-Майор", "category": "architecture", "hours": 1, "price_eur": 0},
    ],
    "Прага": [
        {"name": "Празький град", "category": "history", "hours": 3, "price_eur": 12},
        {"name": "Карлів міст", "category": "architecture", "hours": 1, "price_eur": 0},
        {"name": "Староміська площа", "category": "history", "hours": 1, "price_eur": 0},
        {"name": "Єврейський квартал", "category": "museum", "hours": 2, "price_eur": 14},
        {"name": "Петршин пагорб", "category": "nature", "hours": 2, "price_eur": 0},
    ],
    "Відень": [
        {"name": "Шенбрунн", "category": "history", "hours": 3, "price_eur": 22},
        {"name": "Собор Святого Стефана", "category": "architecture", "hours": 1, "price_eur": 6},
        {"name": "Музей історії мистецтв", "category": "museum", "hours": 2, "price_eur": 18},
        {"name": "Нашмаркт", "category": "food", "hours": 1, "price_eur": 0},
        {"name": "Пратер", "category": "nature", "hours": 2, "price_eur": 0},
    ],
    "Амстердам": [
        {"name": "Рейксмузей", "category": "museum", "hours": 3, "price_eur": 22},
        {"name": "Будинок Анни Франк", "category": "history", "hours": 2, "price_eur": 16},
        {"name": "Канали / круїз", "category": "architecture", "hours": 1, "price_eur": 18},
        {"name": "Вонделпарк", "category": "nature", "hours": 2, "price_eur": 0},
        {"name": "Альберт-Кейп ринок", "category": "food", "hours": 1, "price_eur": 0},
    ],
    "Київ": [
        {"name": "Софійський собор", "category": "history", "hours": 2, "price_eur": 4},
        {"name": "Києво-Печерська лавра", "category": "history", "hours": 3, "price_eur": 6},
        {"name": "Андріївський узвіз", "category": "architecture", "hours": 1, "price_eur": 0},
    ],
}

# Журнал підтверджених бронювань — потрібен для HITL approve/reject.
BOOKING_LOG: list[dict[str, Any]] = []


def ok(data: Any) -> str:
    """Успішна JSON-відповідь інструмента."""
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def err(message: str) -> str:
    """JSON-відповідь з помилкою."""
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def reset_booking_log() -> None:
    """Очистити журнал бронювань перед демонстраційним сценарієм."""
    BOOKING_LOG.clear()


def normalize_city(value: str) -> str:
    """Повертає канонічну назву міста або кидає ValueError."""
    key = value.strip().lower().replace("’", "'")
    if key in CITY_ALIASES:
        return CITY_ALIASES[key]
    supported = ", ".join(SUPPORTED_CITIES)
    raise ValueError(f"Місто '{value}' не підтримується. Доступні міста: {supported}.")


def _validate_city_field(value: str) -> str:
    """Спільна перевірка назви міста для схем."""
    if not value or len(value.strip()) < 2:
        raise ValueError("Назва міста повинна містити мінімум 2 символи")
    return normalize_city(value)


def _validate_iso_date(value: str) -> str:
    """Перевірити дату у форматі YYYY-MM-DD."""
    text = value.strip()
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Дата має бути у форматі YYYY-MM-DD") from exc
    return text


def _haversine_km(origin: str, destination: str) -> float:
    """Відстань між містами за координатами (mock, км)."""
    lat1, lon1 = CITY_COORDS[origin]
    lat2, lon2 = CITY_COORDS[destination]
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return round(2 * radius * math.asin(math.sqrt(a)), 1)


# ── Pydantic-схеми ───────────────────────────────────────────────


class WeatherLookupInput(BaseModel):
    """Параметри прогнозу погоди."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    city: str = Field(description="Місто призначення, наприклад Barcelona або Барселона")
    date: str = Field(description="Дата прогнозу у форматі YYYY-MM-DD")

    @field_validator("city")
    @classmethod
    def city_supported(cls, value: str) -> str:
        return _validate_city_field(value)

    @field_validator("date")
    @classmethod
    def date_iso(cls, value: str) -> str:
        return _validate_iso_date(value)


class CurrencyConverterInput(BaseModel):
    """Параметри конвертації валют."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    amount: float = Field(description="Сума для конвертації, має бути додатною")
    from_currency: str = Field(description="Код вихідної валюти ISO, наприклад EUR")
    to_currency: str = Field(description="Код цільової валюти ISO, наприклад UAH")

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума має бути більшою за 0")
        if value > 1_000_000:
            raise ValueError("Сума занадто велика для навчального конвертера")
        return round(float(value), 2)

    @field_validator("from_currency", "to_currency")
    @classmethod
    def currency_iso(cls, value: str) -> str:
        code = value.strip().upper()
        if code not in SUPPORTED_CURRENCIES:
            allowed = ", ".join(SUPPORTED_CURRENCIES)
            raise ValueError(f"Валюта '{value}' не підтримується. Доступні: {allowed}")
        return code

    @model_validator(mode="after")
    def currencies_differ_or_same(self) -> "CurrencyConverterInput":
        # Однакові валюти дозволені: tool просто поверне ту саму суму.
        return self


class AttractionSearchInput(BaseModel):
    """Параметри пошуку визначних місць."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    city: str = Field(description="Місто пошуку")
    category: Literal["history", "nature", "food", "museum", "architecture", "all"] = Field(
        default="all",
        description="Категорія: history, nature, food, museum, architecture або all",
    )
    limit: int = Field(default=5, description="Скільки місць повернути, від 1 до 8")

    @field_validator("city")
    @classmethod
    def city_supported(cls, value: str) -> str:
        return _validate_city_field(value)

    @field_validator("limit")
    @classmethod
    def limit_range(cls, value: int) -> int:
        if value < 1 or value > 8:
            raise ValueError("limit має бути від 1 до 8")
        return value


class BudgetItem(BaseModel):
    """Одна стаття бюджету."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(description="Назва витрати, наприклад 'готель 3 ночі'")
    cost: float = Field(description="Вартість статті у вибраній валюті")

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("Назва статті бюджету має містити мінімум 2 символи")
        return value.strip()

    @field_validator("cost")
    @classmethod
    def cost_non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("Вартість не може бути від'ємною")
        return round(float(value), 2)


class BudgetCalculatorInput(BaseModel):
    """Параметри підрахунку бюджету."""

    model_config = ConfigDict(extra="forbid")

    items: list[BudgetItem] = Field(description="Список витрат: [{name, cost}, ...]")
    currency: str = Field(default="EUR", description="Валюта статей бюджету")

    @field_validator("items")
    @classmethod
    def items_not_empty(cls, value: list[BudgetItem]) -> list[BudgetItem]:
        if not value:
            raise ValueError("Список items не може бути порожнім")
        if len(value) > 30:
            raise ValueError("Занадто багато статей бюджету (максимум 30)")
        return value

    @field_validator("currency")
    @classmethod
    def currency_iso(cls, value: str) -> str:
        code = value.strip().upper()
        if code not in SUPPORTED_CURRENCIES:
            raise ValueError(f"Валюта '{value}' не підтримується")
        return code


class DistanceCalculatorInput(BaseModel):
    """Параметри розрахунку відстані між містами."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    origin: str = Field(description="Місто відправлення")
    destination: str = Field(description="Місто призначення")

    @field_validator("origin", "destination")
    @classmethod
    def city_supported(cls, value: str) -> str:
        return _validate_city_field(value)

    @model_validator(mode="after")
    def cities_differ(self) -> "DistanceCalculatorInput":
        if self.origin == self.destination:
            raise ValueError("Міста відправлення і призначення мають відрізнятися")
        return self


class BookingConfirmInput(BaseModel):
    """Параметри ризикового підтвердження бронювання."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    hotel: str = Field(description="Назва готелю")
    dates: str = Field(description="Період проживання у форматі YYYY-MM-DD/YYYY-MM-DD")
    total_cost: float = Field(description="Повна сума бронювання")
    currency: str = Field(default="EUR", description="Валюта суми")

    @field_validator("hotel")
    @classmethod
    def hotel_not_empty(cls, value: str) -> str:
        if len(value.strip()) < 3:
            raise ValueError("Назва готелю має містити мінімум 3 символи")
        if re.search(r"[<>{}]", value):
            raise ValueError("Назва готелю містить недопустимі символи")
        return value.strip()

    @field_validator("dates")
    @classmethod
    def dates_range(cls, value: str) -> str:
        parts = [part.strip() for part in value.split("/")]
        if len(parts) != 2:
            raise ValueError("dates має бути у форматі YYYY-MM-DD/YYYY-MM-DD")
        start = _validate_iso_date(parts[0])
        end = _validate_iso_date(parts[1])
        if datetime.strptime(end, "%Y-%m-%d") <= datetime.strptime(start, "%Y-%m-%d"):
            raise ValueError("Дата виїзду має бути пізніше дати заїзду")
        return f"{start}/{end}"

    @field_validator("total_cost")
    @classmethod
    def cost_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума бронювання має бути більшою за 0")
        return round(float(value), 2)

    @field_validator("currency")
    @classmethod
    def currency_iso(cls, value: str) -> str:
        code = value.strip().upper()
        if code not in SUPPORTED_CURRENCIES:
            raise ValueError(f"Валюта '{value}' не підтримується")
        return code


# ── Tools ────────────────────────────────────────────────────────


@tool(args_schema=WeatherLookupInput)
def weather_lookup(city: str, date: str) -> str:
    """Повертає mock-прогноз погоди в місті на дату.

    Викликайте, коли потрібна температура, опади або порада щодо одягу.
    Не використовуйте для правил в'їзду чи гідів містами — для цього є knowledge_search.
    """
    try:
        payload = WeatherLookupInput(city=city, date=date)
        weather = WEATHER_DATA[payload.city]
        return ok(
            {
                "city": payload.city,
                "date": payload.date,
                "temp_c": weather["temp_c"],
                "condition": weather["condition"],
                "wind_ms": weather["wind_ms"],
                "rain_chance": weather["rain_chance"],
                "source": "mock",
            }
        )
    except Exception as exc:  # noqa: BLE001 — помилка має дійти до агента як JSON
        return err(str(exc))


@tool(args_schema=CurrencyConverterInput)
def currency_converter(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертує суму між підтримуваними валютами за mock-курсом.

    Викликайте, коли бюджет або ціни треба показати в іншій валюті, зокрема в гривнях.
    """
    try:
        payload = CurrencyConverterInput(
            amount=amount,
            from_currency=from_currency,
            to_currency=to_currency,
        )
        amount_eur = payload.amount / UNITS_PER_EUR[payload.from_currency]
        converted = round(amount_eur * UNITS_PER_EUR[payload.to_currency], 2)
        rate = round(UNITS_PER_EUR[payload.to_currency] / UNITS_PER_EUR[payload.from_currency], 6)
        return ok(
            {
                "amount": payload.amount,
                "from_currency": payload.from_currency,
                "to_currency": payload.to_currency,
                "converted": converted,
                "rate": rate,
                "source": "mock",
            }
        )
    except Exception as exc:  # noqa: BLE001
        return err(str(exc))


@tool(args_schema=AttractionSearchInput)
def attraction_search(city: str, category: str = "all", limit: int = 5) -> str:
    """Шукає визначні місця міста в mock-базі.

    Викликайте, коли треба скласти список пам'яток, музеїв, їжі чи архітектури.
    """
    try:
        payload = AttractionSearchInput(city=city, category=category, limit=limit)
        items = ATTRACTIONS_DATA[payload.city]
        if payload.category != "all":
            items = [item for item in items if item["category"] == payload.category]
        selected = items[: payload.limit]
        if not selected:
            return err(
                f"У місті {payload.city} немає місць категорії '{payload.category}'."
            )
        return ok({"city": payload.city, "category": payload.category, "attractions": selected})
    except Exception as exc:  # noqa: BLE001
        return err(str(exc))


@tool(args_schema=BudgetCalculatorInput)
def budget_calculator(items: list[dict[str, Any]], currency: str = "EUR") -> str:
    """Підсумовує статті бюджету подорожі.

    Викликайте після того, як зібрано ціни на житло, квитки, їжу та транспорт.
    """
    try:
        payload = BudgetCalculatorInput(items=items, currency=currency)
        total = round(sum(item.cost for item in payload.items), 2)
        return ok(
            {
                "currency": payload.currency,
                "items": [item.model_dump() for item in payload.items],
                "total": total,
                "count": len(payload.items),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return err(str(exc))


@tool(args_schema=DistanceCalculatorInput)
def distance_calculator(origin: str, destination: str) -> str:
    """Повертає mock-відстань між двома містами в кілометрах.

    Викликайте, коли треба оцінити переліт або час у дорозі.
    """
    try:
        payload = DistanceCalculatorInput(origin=origin, destination=destination)
        km = _haversine_km(payload.origin, payload.destination)
        hours = round(km / 750, 1)  # приблизна швидкість літака
        return ok(
            {
                "origin": payload.origin,
                "destination": payload.destination,
                "distance_km": km,
                "approx_flight_hours": hours,
                "source": "mock-haversine",
            }
        )
    except Exception as exc:  # noqa: BLE001
        return err(str(exc))


@tool(args_schema=BookingConfirmInput)
def booking_confirm(
    hotel: str,
    dates: str,
    total_cost: float,
    currency: str = "EUR",
) -> str:
    """Підтверджує бронювання готелю. РИЗИКОВИЙ інструмент: лише після HITL.

    Не викликайте цей tool, якщо користувач не просив забронювати житло.
    """
    try:
        payload = BookingConfirmInput(
            hotel=hotel,
            dates=dates,
            total_cost=total_cost,
            currency=currency,
        )
        record = {
            "booking_id": f"BK-{len(BOOKING_LOG) + 1:04d}",
            "hotel": payload.hotel,
            "dates": payload.dates,
            "total_cost": payload.total_cost,
            "currency": payload.currency,
            "status": "confirmed",
        }
        BOOKING_LOG.append(record)
        return ok(record)
    except Exception as exc:  # noqa: BLE001
        return err(str(exc))


def _validation_error_json(exc: Exception) -> str:
    """Повернути помилку валідації у стандартному JSON, а не як виняток."""
    return err(str(exc))


SAFE_TOOLS = [
    weather_lookup,
    currency_converter,
    attraction_search,
    budget_calculator,
    distance_calculator,
]
RISKY_TOOLS = [booking_confirm]
RISKY_TOOL_NAMES = {item.name for item in RISKY_TOOLS}
ALL_DOMAIN_TOOLS = [*SAFE_TOOLS, *RISKY_TOOLS]

# LangChain валідує args_schema до входу в функцію, тому JSON-помилку ставимо тут.
for _tool in ALL_DOMAIN_TOOLS:
    _tool.handle_validation_error = _validation_error_json
