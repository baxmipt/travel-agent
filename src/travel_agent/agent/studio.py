from contextlib import asynccontextmanager

from langgraph_sdk.runtime import ServerRuntime

from travel_agent.agent.graph import build_graph
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.runtime import open_agent


@asynccontextmanager
async def make_graph(runtime: ServerRuntime):
    """Expose the Travel-agent graph to LangGraph Studio."""
    if runtime.execution_runtime is None:
        yield build_graph(None, ToolClients())
        return

    async with open_agent() as (graph, _):
        yield graph
