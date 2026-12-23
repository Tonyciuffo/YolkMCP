from __future__ import annotations

import json

from yolkmcp_studio.core.cloud_engine import get_cloud_client
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import resolve_project_root
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def cloud_status(
    project_root: str,
    provider: str = "higgsfield",
    days: int = 7,
) -> str:
    """Check cloud provider connectivity, project .env credentials, and USD usage/balance.

    Read-only (zero credits spent). Reads credentials strictly from {project_root}/.env.
    Higgsfield reports USD spend per model (/models/usage); AtlasCloud reports /public/v1/balance.

    Args:
        project_root: Project root path. REQUIRED.
        provider: Cloud provider: 'higgsfield' (default) or 'atlascloud'.
        days: Lookback window in days for usage reporting (1..90). Default 7.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    try:
        client = get_cloud_client(provider)
    except ValueError as e:
        return tool_error(str(e))

    if not isinstance(days, int) or isinstance(days, bool) or not (1 <= days <= 90):
        return tool_error(f"days must be an integer 1-90, got {days}.")

    try:
        data = client.status(project_root_path, days=days)
    except client.ProviderError as e:
        return json.dumps({
            "status": "down",
            "provider": client.ENGINE_NAME,
            "error": str(e),
        })

    return json.dumps(data)
