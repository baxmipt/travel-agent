import os
from contextlib import asynccontextmanager

from travel_agent.agent.graph import build_graph
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.prompts import ParsedIntent


class MissingCredentials(ValueError):
    pass


@asynccontextmanager
async def open_agent(mode: str = "graph"):
    credentials = os.environ.get("GIGACHAT_CREDENTIALS", "").strip()
    if not credentials:
        raise MissingCredentials("Укажите GIGACHAT_CREDENTIALS в локальном .env или окружении.")

    from langchain_gigachat import GigaChat

    model = GigaChat(
        credentials=credentials,
        model=os.environ.get("GIGACHAT_MODEL") or "GigaChat-2",
        ca_bundle_file=os.environ.get("GIGACHAT_CA_BUNDLE_FILE") or None,
        temperature=0.01,
        timeout=30,
    )
    try:
        async with ToolClients(db_path=os.environ.get("TRAVEL_DB_PATH")) as tools:
            if mode == "agent":
                from travel_agent.agent.react import build_agent_graph
                yield build_agent_graph(model, tools), tools
            else:
                intent_model = model.with_structured_output(ParsedIntent, include_raw=True)
                yield build_graph(model, tools, intent_model=intent_model), tools
    finally:
        await model._client.aclose()


async def run_turn(graph, query: str, group_id: str | None, thread_id: str):
    turn = {"query": query}
    if group_id:
        turn["group_id"] = group_id
    return await graph.ainvoke({"turn": turn}, {"configurable": {"thread_id": thread_id}})
