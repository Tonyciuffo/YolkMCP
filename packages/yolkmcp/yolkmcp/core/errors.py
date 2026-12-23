"""Centralized error formatting for MCP tools.

All tools should return error messages in the format:
    "Error: {message}"

Use `tool_error()` to ensure consistency.
"""


def tool_error(message: str) -> str:
    """Return a standardized error string for MCP tools.

    Args:
        message: Human-readable error description.

    Returns:
        Formatted error string: "Error: {message}"
    """
    return f"Error: {message}"