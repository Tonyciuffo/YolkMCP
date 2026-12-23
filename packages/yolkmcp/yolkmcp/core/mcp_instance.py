from typing import Any
from mcp.server import MCPServer


def _strip_titles(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_titles(v) for k, v in obj.items() if k != "title"}
    if isinstance(obj, list):
        return [_strip_titles(x) for x in obj]
    return obj


class CompactMCPServer(MCPServer):
    """MCPServer variant that removes redundant Pydantic 'title' fields from tool schemas."""

    async def list_tools(self) -> list:
        tools = await super().list_tools()
        for t in tools:
            if getattr(t, "input_schema", None):
                t.input_schema = _strip_titles(t.input_schema)
        return tools


# Initialize the global MCP server instance
mcp = CompactMCPServer("YolkMCP")
