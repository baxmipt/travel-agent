import pytest
from mcp import Client

from travel_agent.db.build import build
from travel_agent import mcp_server


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "travelers.sqlite"
    build(path)
    monkeypatch.setattr(mcp_server, "DB_PATH", path)
    return path


@pytest.mark.anyio
async def test_mcp_exposes_two_tools(db_path):
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        tools = await client.list_tools()
        assert {tool.name for tool in tools.tools} == {"get_group", "search_options"}
        group = await client.call_tool("get_group", {"group_id": "G-0001"})
        assert group.is_error is False
        assert group.structured_content["group_id"] == "G-0001"
        assert len(group.structured_content["members"]) == 3


@pytest.mark.anyio
async def test_mcp_search_returns_over_budget_options(db_path):
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        result = await client.call_tool(
            "search_options",
            {"group_id": "G-0005", "changes": {"budget_rub": 200000}},
        )
        assert result.is_error is False
        options = result.structured_content["trip_options"]
        expensive = next(
            option for option in options
            if option["flight_id"] == "FL-510" and option["hotel_id"] == "HT-402"
        )
        assert expensive["total_price_rub"] == 235000
        assert expensive["within_budget"] is False


@pytest.mark.anyio
async def test_mcp_reports_input_errors(db_path):
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        result = await client.call_tool("get_group", {"group_id": "G-9999"})
        assert result.is_error is True
        assert "Unknown group_id" in result.content[0].text
