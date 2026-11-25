from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from travel_agent.db.build import DB_PATH
from travel_agent.db.tools import get_group as get_group_data
from travel_agent.db.tools import search_options as search_options_data

mcp = MCPServer("travel-agent")


@mcp.tool(description="Получить группу, участников и их предпочтения")
def get_group(group_id: str) -> dict[str, object]:
    try:
        return get_group_data(group_id, db_path=DB_PATH)
    except (ValueError, FileNotFoundError) as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description="Найти рейсы, отели, туры и пары рейс с отелем для группы")
def search_options(group_id: str, changes: dict | None = None) -> dict[str, object]:
    try:
        return search_options_data(group_id, changes, db_path=DB_PATH)
    except (ValueError, FileNotFoundError) as exc:
        raise ToolError(str(exc)) from exc


if __name__ == "__main__":
    mcp.run()
