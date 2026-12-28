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

## Поиск по правилам поездок

По умолчанию агент использует `hybrid` из [эксперимента exp2](docs/rag-semantic.md).
Он объединяет поиск по разделам через Qdrant MCP и BM25, а для одиночного вопроса дополнительно ищет отдельные пункты.
GigaChat выбирает цитаты и отдельным вызовом проверяет их применимость. При нехватке данных агент указывает, на какую часть вопроса нет ответа.
При подборе поездки поиск уточняет ссылки на правила. Выбор предложений и расчёт цены остаются в коде планировщика.

Переменная `TRAVEL_RAG_MODE` поддерживает режимы `hybrid`, `qdrant`, `bm25` и `bm25_e5`.
При недоступности Qdrant агент использует локальный поиск. Для поиска по пунктам без весов E5 доступен BM25.
Чтобы воспроизвести полную конфигурацию на новой машине, после [настройки Qdrant](homework/rag-mcp/README.md)
один раз загрузите закреплённую версию E5 в локальный кэш проекта. В подготовленной копии веса уже есть.

```bash
uv run --group agent --group rag-e5 --frozen python -c "from travel_agent.rag.embeddings import E5_MODEL, E5_REVISION; from huggingface_hub import snapshot_download; snapshot_download(E5_MODEL, revision=E5_REVISION, cache_dir='.runtime/hf/hub', allow_patterns=['*.json', '*.model', 'model.safetensors'])"
```

Для запуска агента и проверки на тестовых запросах используются одни и те же группы зависимостей.

```bash
uv run --group agent --group rag-e5 --frozen --env-file .env python -m travel_agent.agent --group G-0002
uv run --group agent --group rag-e5 --frozen --env-file .env python -m travel_agent.agent.evaluate
uv run --group agent --group rag-e5 --frozen --env-file .env python -m travel_agent.bench.live_fuzz
```

Локальные тесты без обращений к GigaChat запускаются командой `uv run --frozen --group agent --group rag-e5 python -m pytest -q`.

История проверок RAG включает [сравнение методов поиска](docs/rag-experiment.md), [живую генерацию](docs/rag-live.md),
[проверку цитат](docs/rag-grounding.md), [составные вопросы](docs/rag-compound.md) и [поиск по пунктам](docs/rag-recovery.md).
