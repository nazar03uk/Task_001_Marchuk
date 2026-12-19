"""База знань туристичного домену на ChromaDB і RAG-tool knowledge_search.

Agentic RAG: агент сам вирішує, коли викликати knowledge_search.
Для обчислень і дій лишаються звичайні tools (погода, валюта, бюджет, відстань).
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tools import err, ok

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
DOCS_DIR = Path(__file__).resolve().parent / "knowledge_docs"
COLLECTION_NAME = "europe_travel_knowledge"
# Багатомовна модель краще шукає українські запити, ніж дефолтна all-MiniLM-L6-v2.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# ≥8 змістовних документів: гіди, в'їзд до ЄС, поради, транспорт.
DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_barcelona_guide",
        "title": "Путівник Барселоною",
        "text": (
            "Барселона поєднує модернізм Гауді, готичний квартал і середземноморське узбережжя. "
            "Sagrada Familia і Park Güell краще бронювати онлайн заздалегідь. "
            "Готичний квартал і El Born зручно оглядати пішки. На три дні закладайте "
            "один день на архітектуру Гауді, один на старе місто і один на море або Монжуїк."
        ),
    },
    {
        "id": "doc_lisbon_guide",
        "title": "Путівник Лісабоном",
        "text": (
            "Лісабон стоїть на пагорбах: зручні трамвай 28, фунікулери і піші маршрути Альфамою. "
            "Обов'язкові точки — Белен, Жеронімуш і оглядові майданчики. "
            "Вітер з Атлантики робить вечори прохолоднішими, ніж удень. "
            "Для короткої поїздки достатньо двох-трьох днів без далеких виїздів."
        ),
    },
    {
        "id": "doc_eu_entry",
        "title": "Правила в'їзду до країн ЄС",
        "text": (
            "Громадянам України для короткострокового в'їзду до країн Шенгену зазвичай потрібні "
            "закордонний паспорт, біометричні дані та підтвердження мети поїздки. "
            "Безвізовий режим не скасовує вимоги щодо страхування, коштів і зворотного квитка. "
            "Правила можуть змінюватися, тому перед виїздом варто перевірити офіційні джерела "
            "консульства країни призначення. Зберігайте копії документів окремо від оригіналів."
        ),
    },
    {
        "id": "doc_schengen_tips",
        "title": "Поради мандрівникам у Шенгені",
        "text": (
            "На кордоні можуть попросити бронювання житла, маршрут і фінансове забезпечення. "
            "Медичне страхування має покривати невідкладну допомогу на весь період перебування. "
            "Не перевищуйте дозволений строк безвізу. У великих містах тримайте документи "
            "в готелі, а з собою — копію паспорта і контакти житла офлайн."
        ),
    },
    {
        "id": "doc_local_transport_barcelona",
        "title": "Місцевий транспорт Барселони",
        "text": (
            "У Барселоні зручні метро, автобуси TMB і приміські потяги Rodalies. "
            "Картка T-casual вигідна для кількох поїздок за день. З аеропорту El Prat "
            "до центру курсують Aerobus і метро L9. У старому місті часто швидше йти пішки, "
            "ніж чекати транспорт. Нічні автобуси Nitbus працюють після закриття метро."
        ),
    },
    {
        "id": "doc_local_transport_lisbon",
        "title": "Місцевий транспорт Лісабона",
        "text": (
            "У Лісабоні працюють метро, автобуси Carris, трамваї і пороми через Тежу. "
            "Картка Viva Viagem підходить для більшості видів транспорту. "
            "Трамвай 28 популярний серед туристів і часто переповнений — краще їхати зранку. "
            "Від аеропорту до центру можна дістатися метро або автобусом Aerobus."
        ),
    },
    {
        "id": "doc_traveler_tips",
        "title": "Загальні поради мандрівникам",
        "text": (
            "Перед поїздкою звірте сезон, місцеві свята і години роботи музеїв. "
            "У туристичних районах стежте за кишеньковими крадіжками в метро і на ринках. "
            "Бронювання з безкоштовним скасуванням дає гнучкість, якщо зміниться дата. "
            "Закладайте резерв 10–15% бюджету на непередбачені витрати."
        ),
    },
    {
        "id": "doc_packing_europe",
        "title": "Що взяти в міську подорож Європою",
        "text": (
            "Для міжсезоння беріть демісезонну куртку, зручне взуття і компактну парасолю. "
            "У храмах доречний одяг, що закриває плечі. Павербанк і офлайн-мапа корисні "
            "під час довгих прогулянок. Ліки першої потреби краще везти з собою. "
            "Адаптер для розеток залежить від країни: у більшості континентальної Європи тип C/F."
        ),
    },
    {
        "id": "doc_hotel_booking_risk",
        "title": "Ризики автоматичного бронювання",
        "text": (
            "Підтвердження бронювання — незворотна або штрафна дія: після confirm можуть "
            "списати оплату чи утримати депозит. Перед оплатою звірте дати, кількість гостей, "
            "умови скасування і повну суму. Агент не повинен підтверджувати бронь без людини, "
            "якщо ціна різко відрізняється від попередньої оцінки бюджету."
        ),
    },
    {
        "id": "doc_currency_tips",
        "title": "Валюта і оплата в подорожі",
        "text": (
            "В Іспанії, Португалії, Франції, Італії, Австрії та Нідерландах основна валюта — євро. "
            "У Чехії поширена крона, але картки приймають майже всюди. "
            "Готівку краще знімати в банкоматах банків, а не в туристичних обмінниках. "
            "Для українського мандрівника зручно рахувати бюджет і в євро, і в гривнях."
        ),
    },
]


class KnowledgeSearchInput(BaseModel):
    """Параметри пошуку в базі знань."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(
        description="Пошуковий запит, наприклад 'правила в'їзду до Іспанії' або 'транспорт Барселони'"
    )

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, value: str) -> str:
        if len(value.strip()) < 3:
            raise ValueError("Пошуковий запит має містити мінімум 3 символи")
        return value.strip()


def export_documents() -> None:
    """Зберегти документи бази знань окремими файлами для здачі роботи."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for doc in DOCUMENTS:
        path = DOCS_DIR / f"{doc['id']}.md"
        path.write_text(f"# {doc['title']}\n\n{doc['text']}\n", encoding="utf-8")


def get_knowledge_base():
    """Відкрити або створити persistent-колекцію ChromaDB і завантажити документи."""
    export_documents()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    collection = client.get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=embedding_fn,
    )
    existing = set(collection.get().get("ids") or [])
    missing = [doc for doc in DOCUMENTS if doc["id"] not in existing]
    if missing:
        collection.add(
            documents=[doc["text"] for doc in missing],
            ids=[doc["id"] for doc in missing],
            metadatas=[{"title": doc["title"]} for doc in missing],
        )
    return collection


# Колекція ініціалізується ліниво, щоб unit-тести схем не тягнули embeddings без потреби.
_KNOWLEDGE_BASE = None


def knowledge_base():
    """Повернути singleton колекції ChromaDB."""
    global _KNOWLEDGE_BASE
    if _KNOWLEDGE_BASE is None:
        _KNOWLEDGE_BASE = get_knowledge_base()
    return _KNOWLEDGE_BASE


@tool(args_schema=KnowledgeSearchInput)
def knowledge_search(query: str) -> str:
    """Пошук довідкової інформації у базі знань туристичного домену.

    Використовуйте цей інструмент, коли потрібні правила в'їзду до ЄС, гіди містами,
    поради мандрівникам, місцевий транспорт або ризики бронювання.
    НЕ використовуйте його для прогнозу погоди, конвертації валют, точного бюджету
    чи відстані між містами — для цього є weather_lookup, currency_converter,
    budget_calculator і distance_calculator.
    """
    try:
        payload = KnowledgeSearchInput(query=query)
        results = knowledge_base().query(query_texts=[payload.query], n_results=3)
        docs = results.get("documents", [[]])[0]
        ids = results.get("ids", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        if not docs:
            return err("У базі знань нічого не знайдено.")
        hits = []
        for doc_id, text, meta in zip(ids, docs, metas):
            hits.append(
                {
                    "id": doc_id,
                    "title": (meta or {}).get("title", doc_id),
                    "text": text,
                }
            )
        return ok({"query": payload.query, "hits": hits})
    except Exception as exc:  # noqa: BLE001
        return err(str(exc))


knowledge_search.handle_validation_error = lambda exc: err(str(exc))


def knowledge_document_count() -> int:
    """Кількість документів у колекції — для перевірок і README."""
    return int(knowledge_base().count())
