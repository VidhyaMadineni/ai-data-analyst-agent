"""MCP server: exposes the warehouse's read-only tools to any MCP client (Claude Desktop, Cursor, VS Code,
or another agent). The same guardrail applies: SELECT only, row limit, no file/network access.

Run:   python -m analyst.mcp_server            (stdio transport, what desktop clients expect)
"""
from mcp.server import MCPServer

from analyst.agent import tools

server = MCPServer(
    name="retail-warehouse",
    instructions="Read-only access to a UK online retailer's sales warehouse (Dec 2009 - Dec 2011, GBP). "
                 "Call list_tables first, then describe_table, then run_sql with a SELECT query.\n" + tools.DATA_NOTES,
)


@server.tool(description="List the warehouse tables and views with a one-line meaning for each.")
def list_tables() -> str:
    return tools.list_tables()


@server.tool(description="Show the columns, types and 3 example rows of one table or view.")
def describe_table(name: str) -> str:
    return tools.describe_table(name)


@server.tool(description="Run ONE read-only SQL SELECT (DuckDB dialect). Returns CSV, at most 200 rows. "
                         "Writes, file access and settings are blocked.")
def run_sql(sql: str) -> str:
    result = tools.run_sql(sql)
    return f"SQL executed:\n{result.sql}\n\n{result.as_text(max_rows=200)}"


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
