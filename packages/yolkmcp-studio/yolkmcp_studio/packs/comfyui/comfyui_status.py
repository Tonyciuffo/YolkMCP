import json

from yolkmcp.core.mcp_instance import mcp
from yolkmcp_studio.core import comfyui_client


@mcp.tool()
def comfyui_status() -> str:
    """Check ComfyUI server status: health, queue, GPU, VRAM.

    Returns:
        JSON string with status "ok" (system info, queue, GPUs)
        or status "down" (error detail) — always parseable JSON.
    """
    try:
        health = comfyui_client.health_check()
    except ConnectionError as e:
        return json.dumps({"status": "down", "error": str(e)})

    try:
        queue = comfyui_client.queue_status()
    except Exception:
        queue = {"running": [], "pending": []}

    system = health.get("system", {})
    devices = health.get("devices", [])

    gpu_info = []
    for dev in devices:
        gpu_info.append({
            "name": dev.get("name", "unknown"),
            "vram_total_mb": round(dev.get("vram_total", 0) / 1048576),
            "vram_free_mb": round(dev.get("vram_free", 0) / 1048576),
        })

    return json.dumps({
        "status": "ok",
        "comfyui_version": system.get("comfyui_version", "unknown"),
        "python_version": system.get("python_version", "unknown"),
        "pytorch_version": system.get("pytorch_version", "unknown"),
        "ram_total_gb": round(system.get("ram_total", 0) / 1073741824, 1),
        "ram_free_gb": round(system.get("ram_free", 0) / 1073741824, 1),
        "gpus": gpu_info,
        "queue_running": len(queue.get("running", [])),
        "queue_pending": len(queue.get("pending", [])),
    })
