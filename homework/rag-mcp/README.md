# ДЗ RAG и MCP

Qdrant MCP 0.9.0, клиент 2.3.0, stdio, протокол 2026-07-28. FastEmbed `paraphrase-multilingual-MiniLM-L12-v2`, 384 измерения, top-3.

```bash
git clone https://github.com/qdrant/mcp-server-qdrant.git vendor/qdrant-mcp
git -C vendor/qdrant-mcp checkout 9cfd5f1584e4de45517c335c2bb69f7a53e44055
uv sync --project vendor/qdrant-mcp --frozen --no-dev
uv run --frozen python homework/rag-mcp/ingest.py
uv run --frozen python homework/rag-mcp/search_demo.py "Ночной прилёт для семьи с детьми"
test -f .env || cp .env.example .env
uv sync --group homework-agent --frozen
uv run --group homework-agent --env-file .env python homework/rag-mcp/agent_demo.py "Ночной прилёт для семьи с детьми"
```

Перед запуском агента заполните `GIGACHAT_CREDENTIALS` и `GIGACHAT_MODEL` в `.env`.
При ошибке сертификата укажите путь к корневому сертификату в `GIGACHAT_CA_BUNDLE_FILE`.
Для переиндексации добавьте `--reset`.
