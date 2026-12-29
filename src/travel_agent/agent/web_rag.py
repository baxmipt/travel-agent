"""Локальный канал Chainlit → узел knowledge. Одна строка JSON на вопрос и ответ."""

import asyncio
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

from travel_agent.agent import mcp_clients

from travel_agent.agent.graph import SESSION_TOKEN_LIMIT
from travel_agent.agent.runtime import open_agent


async def respond(graph, request):
    query = request["query"].strip()
    spent = request["spent_tokens"]
    if not query or not isinstance(spent, int) or spent < 0:
        raise ValueError("Invalid request")
    if spent >= SESSION_TOKEN_LIMIT:
        return {"answer": {}, "steps": [{"step": "session_limit"}], "spent_tokens": spent}
    state = await graph.ainvoke({"turn": {"query": query}, "spent_tokens": spent})
    return {key: state[key] for key in ("answer", "steps", "spent_tokens")}


async def main():
    # Only this isolated Chainlit worker may use a second local index.
    if index := os.getenv("TRAVEL_QDRANT_PATH"):
        mcp_clients.QDRANT_PATH = Path(index).resolve()
    # Keep diagnostic output from dependencies out of the protocol.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        async with open_agent(knowledge_only=True) as (graph, _):
            while line := await asyncio.to_thread(sys.stdin.readline):
                try:
                    reply = await respond(graph, json.loads(line))
                except Exception as exc:
                    print(f"Web RAG failed ({type(exc).__name__})", file=sys.stderr)
                    reply = {"error": "knowledge_unavailable"}
                print(json.dumps(reply, ensure_ascii=False), file=output, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
