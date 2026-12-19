"""Підключення LLM-провайдера через LangChain."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Шукаємо .env поруч із модулем, навіть якщо скрипт запущено з іншої директорії.
load_dotenv(Path(__file__).resolve().parent / ".env")


def _provider() -> str:
    return os.getenv("LLM_PROVIDER", "google").strip().lower()


def get_model_name() -> str:
    """Повернути назву моделі з оточення або дефолт провайдера."""
    explicit = os.getenv("LLM_MODEL", "").strip()
    if explicit:
        return explicit
    defaults = {
        # 3.8-flash на free tier має лише ~20 запитів/добу; 3.5-flash-lite вистачає для практики.
        "google": "gemini-3.5-flash-lite",
        "openai": "gpt-5.2",
        "mistral": "mistral-large-latest",
        "ollama": "qwen3",
    }
    return defaults.get(_provider(), "gemini-3.5-flash-lite")


def get_llm() -> Any:
    """Створити чат-модель обраного провайдера.

    Для Gemini 3 температуру не змінюємо: значення нижче 1.0 можуть
    спричиняти зациклення, а частина моделей має фіксований sampling.
    """
    provider = _provider()
    model = get_model_name()

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Не знайдено GOOGLE_API_KEY або GEMINI_API_KEY. "
                "Скопіюйте .env.example у .env і вставте ключ."
            )
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Не знайдено OPENAI_API_KEY.")
        return ChatOpenAI(model=model, temperature=0.1)

    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI

        if not os.getenv("MISTRAL_API_KEY"):
            raise RuntimeError("Не знайдено MISTRAL_API_KEY.")
        return ChatMistralAI(model=model, temperature=0.1)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=0.1)

    raise ValueError(
        f"Невідомий LLM_PROVIDER='{provider}'. "
        "Допустимі значення: google, openai, mistral, ollama."
    )


def structured_output(llm: Any, schema: type) -> Any:
    """Structured output: для Gemini надійніше function_calling."""
    try:
        return llm.with_structured_output(schema, method="function_calling")
    except TypeError:
        return llm.with_structured_output(schema)
