"""The MCP server, tested through a real MCP client connected in memory."""
import anyio
import pytest
from mcp.client.client import Client

from analyst import config
from analyst.mcp_server import server


@pytest.fixture
def point_at_test_db(warehouse, monkeypatch):
    monkeypatch.setattr(config, "WAREHOUSE", warehouse["path"])


def _text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def _session(calls):
    async with Client(server) as client:
        names = sorted(t.name for t in (await client.list_tools()).tools)
        outs = [_text(await client.call_tool(n, args)) for n, args in calls]
    return names, outs


def run(calls):
    return anyio.run(_session, calls)


def test_tools_are_listed(point_at_test_db):
    names, _ = run([])
    assert names == ["describe_table", "list_tables", "run_sql"]


def test_run_sql_over_mcp(point_at_test_db):
    _, (out,) = run([("run_sql", {"sql": "SELECT count(*) AS n FROM sales"})])
    assert "n\n7" in out.replace("\r", "")


def test_guardrail_applies_over_mcp(point_at_test_db):
    _, (out,) = run([("run_sql", {"sql": "DROP TABLE sales"})])
    assert "Blocked by guardrail" in out


def test_describe_table_over_mcp(point_at_test_db):
    _, (out,) = run([("describe_table", {"name": "sales"})])
    assert "revenue" in out
