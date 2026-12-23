import json

from yolkmcp.core.errors import tool_error
from yolkmcp.core.mcp_instance import mcp
from yolkmcp_studio.core import comfyui_client

# Inputs worth surfacing for a render: the values that decide the result. Everything else
# in a graph is structure, and a whole graph dump buries the five lines that matter.
NOTABLE_INPUTS = (
    "value",          # PrimitiveStringMultiline prompt
    "prompt",
    "text",
    "image",
    "seed",
    "steps",
    "cfg",
    "width",
    "height",
    "ref_boost",
    "ref_boost_a",
    "fit_mode",
    "multiplier",
    "per_layer_weights",
    "grounding_px",
    "denoise",
    "guidance",
    "filename_prefix",
    "positive",
    "negative",
    "lora_name",
    "strength_model",
)

MAX_VALUE_CHARS = 220


def _summarize_graph(prompt: dict) -> dict:
    """Flatten the submitted graph into {node_id: {input: value}} for notable inputs."""
    nodes = prompt[2] if isinstance(prompt, list) and len(prompt) > 2 else {}
    if not isinstance(nodes, dict):
        return {}
    summary = {}
    for node_id, node in nodes.items():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        picked = {}
        for key in NOTABLE_INPUTS:
            if key not in inputs:
                continue
            value = inputs[key]
            if isinstance(value, (str, int, float, bool)):
                text = str(value)
                picked[key] = text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "…"
            else:
                picked[key] = value
        if picked:
            summary[node_id] = {"class_type": node.get("class_type", "?"), "inputs": picked}
    return summary


def _summarize_outputs(outputs: dict) -> list:
    files = []
    for node_output in outputs.values():
        for kind in ("images", "gifs"):
            for item in node_output.get(kind, []):
                files.append(item.get("filename", "?"))
    return files


def _summarize_error(status: dict) -> dict:
    for message in status.get("messages", []):
        if not isinstance(message, list) or not message:
            continue
        if message[0] == "execution_error":
            detail = message[1]
            return {
                "node_id": detail.get("node_id"),
                "node_type": detail.get("node_type"),
                "exception": str(detail.get("exception_message", ""))[:MAX_VALUE_CHARS],
            }
        if message[0] == "execution_interrupted":
            return {"interrupted": True}
    return {}


@mcp.tool()
def comfyui_history(limit: int = 5) -> str:
    """Read recent executed runs from ComfyUI's server history (submitted seed, references, node errors).

    Takes no project_root.

    Args:
        limit: Recent entries to return, oldest first (<=0 returns all). Default 5.

    Returns:
        JSON string with a runs array (prompt_id, status, completed, graph, outputs, error).
    """
    if not comfyui_client.is_healthy():
        return tool_error("ComfyUI is not reachable. Check if it is running.")

    try:
        entries = comfyui_client.recent_history(limit)
    except Exception as e:
        return tool_error(f"History unavailable: {e}")

    runs = []
    for prompt_id, entry in entries:
        status = entry.get("status", {})
        runs.append({
            "prompt_id": prompt_id,
            "status": status.get("status_str", "unknown"),
            "completed": bool(status.get("completed")),
            "graph": _summarize_graph(entry.get("prompt", {})),
            "outputs": _summarize_outputs(entry.get("outputs", {})),
            "error": _summarize_error(status),
        })

    return json.dumps({"status": "success", "count": len(runs), "runs": runs})