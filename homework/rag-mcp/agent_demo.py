import argparse
import asyncio

from deepagents import create_deep_agent
from langchain.mcp import MCPAdapter
from lab import make_model

from mcp_config import mcp_config


async def run(query: str) -> None:
    model = make_model()
    try:
        async with MCPAdapter(mcp_config()) as adapter:
            tools = await adapter.list_tools()
            search_tool = next(
                tool for tool in tools if tool.name.endswith("qdrant-find")
            )
            agent = create_deep_agent(
                model=model,
                tools=[search_tool],
                system_prompt=(
                    f"Вызови {search_tool.name} для запроса пользователя. "
                    "Верни top-3 фрагмента, document_id, chunk_id и source."
                ),
            )
            result = await agent.ainvoke({"messages": [("user", query)]})
            for message in result["messages"]:
                message.pretty_print()
    finally:
        await model._client.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    asyncio.run(run(parser.parse_args().query))
