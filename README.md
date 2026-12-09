# travel-agent

Групповой проект курса «Проектирование и разработка ИИ-ассистентов и агентов» (МФТИ, 2026): агент-планировщик путешествий.
Агент подбирает перелёт, отель и тур для группы с учётом состава, бюджета, ограничений и предпочтений, а когда пользователь меняет вводные, перестраивает план.
Защита проекта: 10.12.2026.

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
```
