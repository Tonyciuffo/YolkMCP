from __future__ import annotations

import json
import time
import uuid
import mimetypes
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

from yolkmcp.core.load_config import get_config


def get_base_url() -> str:
    """Return configured ComfyUI base URL (reads lazily from active config)."""
    return str(get_config().get("comfyui", {}).get("base_url", "http://127.0.0.1:8188")).rstrip("/")


def _read_poll_profile(
    timeout_cfg: dict, profile: str, default: tuple[int | float, int]
) -> tuple[int | float, int]:
    """Read (poll_interval, max_attempts) for a profile from config, falling back if malformed."""
    raw = timeout_cfg.get(profile)
    if isinstance(raw, dict):
        interval = raw.get("poll_interval", default[0])
        attempts = raw.get("max_attempts", default[1])
        if (
            isinstance(interval, (int, float))
            and not isinstance(interval, bool)
            and isinstance(attempts, int)
            and not isinstance(attempts, bool)
            and interval > 0
            and attempts > 0
        ):
            return interval, attempts
    return default


def get_poll_profiles() -> dict[str, tuple[int | float, int]]:
    """Return active polling profiles from config: {'image': (sec, attempts), 'video': ...}."""
    timeout_cfg = get_config().get("comfyui", {}).get("timeout", {})
    if not isinstance(timeout_cfg, dict):
        timeout_cfg = {}
    return {
        "image": _read_poll_profile(timeout_cfg, "image", (5, 180)),
        "video": _read_poll_profile(timeout_cfg, "video", (10, 240)),
    }


def __getattr__(name: str):
    if name == "BASE_URL":
        return get_base_url()
    if name == "POLL_PROFILES":
        return get_poll_profiles()
    if name == "DEFAULT_POLL_INTERVAL":
        return get_poll_profiles()["image"][0]
    if name == "DEFAULT_MAX_ATTEMPTS":
        return get_poll_profiles()["image"][1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


VALID_UNLOAD_POLICIES = ("never", "video", "heavy", "always")
HEAVY_RENDER_MIN_PIXELS = 3_000_000


def resolve_unload_policy(cfg: dict | None = None) -> str:
    """Return validated comfyui.unload_after_render policy ('never' | 'video' | 'heavy' | 'always')."""
    root = cfg if cfg is not None else get_config()
    comfy_cfg = root.get("comfyui", {}) if isinstance(root, dict) else {}
    raw = comfy_cfg.get("unload_after_render", "never") if isinstance(comfy_cfg, dict) else "never"
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in VALID_UNLOAD_POLICIES:
            return normalized
    return "never"


# ==========================================
# HEALTH & STATUS
# ==========================================
def health_check() -> dict:
    """Check if ComfyUI is alive and get system info.

    Returns dict with keys: status, system, devices.
    Raises ConnectionError if ComfyUI is unreachable.
    """
    try:
        data = _http_get("/system_stats", timeout=10)
        return {
            "status": "ok",
            "system": data.get("system", {}),
            "devices": data.get("devices", []),
        }
    except Exception as e:
        raise ConnectionError(f"ComfyUI unreachable: {e}")


def queue_status() -> dict:
    """Get ComfyUI queue status.

    Returns dict with keys: running, pending.
    """
    data = _http_get("/queue", timeout=10)
    return {
        "running": data.get("queue_running", []),
        "pending": data.get("queue_pending", []),
    }


def is_healthy() -> bool:
    """Quick health check — returns True if ComfyUI is reachable."""
    try:
        health_check()
        return True
    except Exception:
        return False


# ==========================================
# HISTORY
# ==========================================
def recent_history(limit: int = 5) -> list:
    """Return the last `limit` [prompt_id, entry] pairs from /history.

    Lets a caller verify what the server actually executed — the submitted graph values,
    not the values the client intended to send.

    Args:
        limit: Maximum entries to return, most recent last. <=0 returns everything.

    Returns:
        List of (prompt_id, entry) tuples.
    """
    data = _http_get("/history", timeout=30)
    items = list(data.items())
    return items[-limit:] if limit and limit > 0 else items


# ==========================================
# UPLOAD / DELETE
# ==========================================
def _upload_multipart_bytes(file_data: bytes, filename: str, content_type: str) -> str:
    """Upload raw image bytes to ComfyUI /upload/image with 3-attempt exponential backoff."""
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + file_data + f"\r\n--{boundary}--\r\n".encode()

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            req = urllib.request.Request(
                f"{get_base_url()}/upload/image",
                data=body,
                method="POST",
            )
            req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read())
                return result["name"]
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(2 ** attempt)


def upload_image(file_path: Path) -> str:
    """Upload an image to ComfyUI input/ via API.

    Returns the prefixed filename (e.g. "a1b2c345_photo.jpg").
    30s timeout, 3 attempts with exponential backoff.
    """
    filename = f"{uuid.uuid4().hex[:8]}_{file_path.name}"
    content_type = mimetypes.guess_type(str(file_path))[0] or "image/png"
    with open(file_path, "rb") as f:
        file_data = f.read()
    return _upload_multipart_bytes(file_data, filename, content_type)


def upload_image_bytes(
    data: bytes, filename: str = "image.png", content_type: str = "image/png"
) -> str:
    """Upload in-memory image bytes to ComfyUI input/ via API.

    Returns the prefixed filename (e.g. "a1b2c345_mask.png").
    """
    prefixed = f"{uuid.uuid4().hex[:8]}_{filename}"
    return _upload_multipart_bytes(data, prefixed, content_type)

# ==========================================
# SUBMIT
# ==========================================
def submit_workflow(workflow: dict, max_attempts: int = 3) -> str:
    """Submit a workflow to ComfyUI. Returns prompt_id.

    Retries up to max_attempts times with exponential backoff.
    """
    data = json.dumps({"prompt": workflow}).encode("utf-8")

    for attempt in range(max_attempts):
        try:
            result = _http_post("/prompt", data, timeout=30)
            return result["prompt_id"]
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(2 ** attempt)


# ==========================================
# POLLING
# ==========================================
def poll_result(prompt_id: str, asset_type: str = "image") -> dict:
    """Poll ComfyUI history until the workflow completes.

    Uses adaptive polling from config.yaml (`comfyui.timeout.{image|video}`).

    Returns the first output dict with keys: filename, subfolder, type.
    Raises TimeoutError if workflow does not complete in time.
    """
    profiles = get_poll_profiles()
    poll_interval, max_attempts = profiles.get(asset_type, profiles["image"])

    for attempt in range(max_attempts):
        history = None
        try:
            history = _http_get(f"/history/{prompt_id}", timeout=30)
        except Exception:
            pass

        if history and prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            for message in status.get("messages", []):
                if isinstance(message, list) and message:
                    if message[0] == "execution_error":
                        detail = message[1] if len(message) > 1 and isinstance(message[1], dict) else {}
                        node_type = detail.get("node_type", "unknown")
                        exc_msg = detail.get("exception_message", "")
                        raise RuntimeError(
                            f"ComfyUI execution error in node '{node_type}': {exc_msg}"
                        )
                    if message[0] == "execution_interrupted":
                        raise RuntimeError("ComfyUI execution was interrupted")

            if status.get("status_str") == "error":
                raise RuntimeError("ComfyUI execution failed with status 'error'")

            outputs = entry.get("outputs", {})
            for node_output in outputs.values():
                if "images" in node_output:
                    return node_output["images"][0]
                if "videos" in node_output:
                    return node_output["videos"][0]
                if "gifs" in node_output:
                    return node_output["gifs"][0]

        time.sleep(poll_interval)

    total_time = poll_interval * max_attempts
    raise TimeoutError(
        f"ComfyUI did not complete render after {total_time}s "
        f"(prompt_id={prompt_id}, asset_type={asset_type})"
    )


# ==========================================
# DOWNLOAD
# ==========================================
def download_image(image_info: dict, dest_path: str):
    """Download a rendered image from ComfyUI output/ to dest_path."""
    filename = image_info["filename"]
    subfolder = image_info.get("subfolder", "")
    img_type = image_info.get("type", "output")

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    url = (
        f"{get_base_url()}/view"
        f"?filename={urllib.parse.quote(filename)}"
        f"&subfolder={urllib.parse.quote(subfolder)}"
        f"&type={urllib.parse.quote(img_type)}"
    )
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=60) as response:
        dest.write_bytes(response.read())


# ==========================================
# MEMORY
# ==========================================
def free_memory(unload_models: bool = True, free_cache: bool = True, timeout: int = 15) -> bool:
    """Ask ComfyUI to unload models and/or free execution cache via POST /free.

    ComfyUI's /free endpoint returns 200 OK with an empty body (not JSON).
    Best-effort: returns False on network/HTTP/timeout failure so a completed render is unaffected.
    """
    payload = json.dumps(
        {"unload_models": bool(unload_models), "free_memory": bool(free_cache)}
    ).encode("utf-8")
    req = urllib.request.Request(f"{get_base_url()}/free", data=payload, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            response.read()
            status = getattr(response, "status", None)
            return True if status is None else (200 <= status < 300)
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


# ==========================================
# HTTP HELPERS
# ==========================================
def _http_get(endpoint: str, timeout: int = 30) -> dict:
    """GET request to ComfyUI API. Returns parsed JSON."""
    req = urllib.request.Request(f"{get_base_url()}{endpoint}")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def _http_post(endpoint: str, data: bytes, timeout: int = 30) -> dict:
    """POST request to ComfyUI API. Returns parsed JSON."""
    req = urllib.request.Request(f"{get_base_url()}{endpoint}", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())
