"""Зібрати ноутбук здачі Task_001_Марчук_1.ipynb з комірок і збережених демо."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Task_001_Марчук_1.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    md(
        "# Практичне завдання №1\n"
        "**Студент:** Марчук Назар  \n"
        "**Варіант:** 1 — Travel Planner  \n"
        "**Файл:** `Task_001_Марчук_1.ipynb`\n\n"
        "Ноутбук використовує модулі цієї папки. Live-комірки можна запускати повторно, "
        "а збережені результати демо вже лежать у `demo_outputs/` і `trajectory.json`."
    ),
    md("## 1. Підготовка середовища"),
    code(
        "from pathlib import Path\n"
        "import json, os, sys\n"
        "HERE = Path('.').resolve()\n"
        "if not (HERE / 'tools.py').exists() and (HERE / 'task_001_travel_planner' / 'tools.py').exists():\n"
        "    HERE = HERE / 'task_001_travel_planner'\n"
        "os.chdir(HERE)\n"
        "if str(HERE) not in sys.path:\n"
        "    sys.path.insert(0, str(HERE))\n"
        "print('Робоча папка:', HERE)"
    ),
    md("## 2. Інструменти з Pydantic-схемами і JSON-виходом"),
    code(
        "from tools import weather_lookup, currency_converter, attraction_search, budget_calculator, distance_calculator\n"
        "print(weather_lookup.invoke({'city': 'Barcelona', 'date': '2026-06-10'}))\n"
        "print(currency_converter.invoke({'amount': 100, 'from_currency': 'EUR', 'to_currency': 'UAH'}))\n"
        "print(attraction_search.invoke({'city': 'Барселона', 'category': 'all', 'limit': 5}))\n"
        "print(budget_calculator.invoke({'items': [{'name': 'готель', 'cost': 240}, {'name': 'їжа', 'cost': 90}], 'currency': 'EUR'}))\n"
        "print(distance_calculator.invoke({'origin': 'Київ', 'destination': 'Барселона'}))\n"
        "print(weather_lookup.invoke({'city': 'Токіо', 'date': '2026-06-10'}))"
    ),
    md("## 3. База знань ChromaDB (≥8 документів) і RAG-tool"),
    code(
        "from knowledge import DOCUMENTS, knowledge_document_count, knowledge_search\n"
        "print('Документів у коді:', len(DOCUMENTS))\n"
        "print('Документів у Chroma:', knowledge_document_count())\n"
        "print(knowledge_search.invoke({'query': \"правила в'їзду до країн ЄС\"}))"
    ),
    md("## 4. Тести pytest"),
    code(
        "import subprocess, sys\n"
        "result = subprocess.run([sys.executable, '-m', 'pytest', '-v'], capture_output=True, text=True)\n"
        "print(result.stdout)\n"
        "print(result.stderr)\n"
        "print('exit_code:', result.returncode)"
    ),
    md("## 5. Збережена траєкторія ReAct"),
    code(
        "print(Path('trajectory.json').read_text(encoding='utf-8'))\n"
        "print(Path('demo_outputs/react.json').read_text(encoding='utf-8'))"
    ),
    md("## 6. Збережений Plan-and-Execute на задачі варіанту"),
    code("print(Path('demo_outputs/plan_execute.json').read_text(encoding='utf-8'))"),
    md("## 7. Agentic RAG: агент сам вирішує, коли шукати в базі знань"),
    code("print(Path('demo_outputs/rag.json').read_text(encoding='utf-8'))"),
    md("## 8. Checkpointer: збереження, відновлення, get_state()"),
    code("print(Path('demo_outputs/persistence.json').read_text(encoding='utf-8'))"),
    md("## 9. Human-in-the-loop: interrupt_before, approve і reject"),
    code("print(Path('demo_outputs/hitl.json').read_text(encoding='utf-8'))"),
    md(
        "## 10. Необов'язковий повторний live-запуск\n"
        "Ці комірки знову викликають LLM. Запускайте їх лише за потреби."
    ),
    code(
        "# from react_agent import build_react_agent\n"
        "# agent = build_react_agent()\n"
        "# print(agent.run('Яка погода в Барселоні 2026-06-10?')['answer'])\n"
        "print('Live-запуск вимкнено: див. збережені demo_outputs і trajectory.json')"
    ),
    md(
        "## Аналітичні питання варіанту\n"
        "Відповіді наведені в `README.md`."
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {OUTPUT}")
