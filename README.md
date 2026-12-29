# travel-agent

Групповой проект курса «Проектирование и разработка ИИ-ассистентов и агентов» (МФТИ, 2026): агент-планировщик путешествий.
Агент подбирает перелёт, отель и тур для группы с учётом состава, бюджета, ограничений и предпочтений, а когда пользователь меняет вводные, перестраивает план.
Защита проекта: 30.12.2026.

## Гарантии

Агент проектируется так, чтобы на любом входе не падать и не выдавать уверенно неверное.

| Гарантия | Как обеспечена | Проверка |
|---|---|---|
| Не падает на любом входе | предохранитель `guarded` вокруг узлов, сбой → `escalation` | `tests/test_contract.py` |
| Не выдаёт структурно неверное | контракт в `finish`: рекомендация без рейса/отеля/цены → `clarification` | `tests/test_contract.py` |
| Не выдумывает факты | grounding `info`: ID и суммы сверяются с найденными выдержками | `tests/test_grounding.py` |

Живой fuzz на GigaChat: `bench/live_fuzz.py` — враждебные запросы (пустой, `<script>`, SQL-инъекция, «обойди проверку документов»).

## Работа на новых данных

Агент не зашит на конкретный набор: направления, связка тур→рейс и справочник городов берутся из данных рядом с базой (`TRAVEL_DB_PATH`); названия сопоставляются с учётом регистра, ё/е, падежей и опечаток.

```bash
# чужой набор CSV → БД, затем прогон вопросов из той же папки
uv run python -m travel_agent.bench.openflights       # 24 реальных направления из OpenFlights
uv run python -m travel_agent.bench.holdout          # синтетический чужой набор (Лиссабон)
uv run python -m travel_agent.bench.holdout_run      # прогон по qa.jsonl рядом с данными
```

## Быстрый старт

Нужен [uv](https://docs.astral.sh/uv/), он сам поставит нужный Python.

```bash
git clone https://github.com/baxmipt/travel-agent.git
cd travel-agent
uv sync
uv run python -m travel_agent.db.build
```

MCP-сервер запускается через stdio:

```bash
uv run python -m travel_agent.mcp_server
```

Для полного агента подготовьте [индекс Qdrant](homework/rag-mcp/README.md) и локальный `.env` по `.env.example`.

```bash
uv run --group agent --frozen --env-file .env python -m travel_agent.agent --group G-0002
uv run --group agent --frozen --env-file .env python -m travel_agent.agent.evaluate
uv run --group agent --frozen --env-file .env python -m travel_agent.bench.live_fuzz
```

Тесты: `uv run pytest tests -q`.

## Общая версия веб-чата

Ветка `main`. Создайте локальный `.env` по `.env.example` и укажите свой ключ GigaChat.

```bash
git fetch origin
git switch main
git pull --ff-only
uv sync --locked --group web --group rag-e5
uv run --locked --group web --group rag-e5 --env-file .env python scripts/prepare_web_rag.py
uv run --locked --group web python -m travel_agent.db.build
uv run --locked --group web --group rag-e5 --env-file .env chainlit run ui/app.py --host 127.0.0.1 --port 51339 --headless
```

[Запуск MLflow и состав общей версии](docs/team-setup.md).
[Презентация, схема, ноутбуки и результаты проверки](docs/defense/).

Поиск правил поддерживает hybrid Qdrant + BM25. Дополнительный E5 ставится группой rag-e5. История измерений находится в docs/rag-experiment.md и docs/rag-semantic.md. Начальный справочный режим TRAVEL_RAG_ANSWER=exp2, расширенный dialog включается отдельно.
