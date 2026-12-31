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
DEFAULT_RENDER_LIMITS: dict[str, int] = {
    "max_image_pixels": 16_800_000,
    "max_ref_pixels": 16_800_000,
    "max_video_pixels": 8_300_000,
    "max_video_seconds": 30,
}


def resolve_render_limits(cfg: dict | None = None) -> dict[str, int]:
    """Return validated comfyui.limits budget dict (0 disables a limit; invalid falls back to default)."""
    limits = dict(DEFAULT_RENDER_LIMITS)
    root = cfg if cfg is not None else get_config()
    comfy_cfg = root.get("comfyui", {}) if isinstance(root, dict) else {}
    raw = comfy_cfg.get("limits") if isinstance(comfy_cfg, dict) else None
    if isinstance(raw, dict):
        for key in DEFAULT_RENDER_LIMITS:
            val = raw.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                limits[key] = val
    return limits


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


def resolve_heavy_min_pixels(cfg: dict | None = None) -> int:
    """Return configured comfyui.heavy_min_pixels threshold, falling back to HEAVY_RENDER_MIN_PIXELS."""
    root = cfg if cfg is not None else get_config()
    comfy_cfg = root.get("comfyui", {}) if isinstance(root, dict) else {}
    raw = comfy_cfg.get("heavy_min_pixels") if isinstance(comfy_cfg, dict) else None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return HEAVY_RENDER_MIN_PIXELS


def should_unload_for_job(
    policy: str,
    asset_type: str,
    job_pixels: int,
    heavy_min_pixels: int = HEAVY_RENDER_MIN_PIXELS,
) -> bool:
    """Return True when `policy` requires releasing VRAM for this job (SSoT predicate)."""
    if policy == "always":
        return True
    if policy == "video":
        return asset_type == "video"
    if policy == "heavy":
        return asset_type == "video" or job_pixels >= heavy_min_pixels
    return False


def resolve_peer_handoff(cfg: dict | None = None) -> dict[str, str] | None:
    """Return peer LLM VRAM handoff config dict, or None when disabled/invalid."""
    comfy_cfg = (cfg if cfg is not None else get_config()).get("comfyui", {})
    if not isinstance(comfy_cfg, dict):
        return None
    raw_policy = comfy_cfg.get("pre_render_unload_policy", "never")
    policy = raw_policy.strip().lower() if isinstance(raw_policy, str) else "never"
    raw_url = comfy_cfg.get("pre_render_unload_url", "")
    url = raw_url.strip().rstrip("/") if isinstance(raw_url, str) else ""
    if policy not in VALID_UNLOAD_POLICIES or policy == "never" or not url.startswith(("http://", "https://")):
        return None
    model = str(comfy_cfg.get("pre_render_unload_model") or "auto").strip() or "auto"
    slot_cache = str(comfy_cfg.get("pre_render_slot_cache") or "").strip()
    return {"policy": policy, "base_url": url, "model": model, "slot_cache": slot_cache}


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
                for key in ("images", "videos", "gifs"):
                    items = node_output.get(key)
                    if items and items[0].get("type", "output") == "output":
                        return items[0]
            if status.get("completed") or status.get("status_str") == "success":
                raise RuntimeError(
                    f"ComfyUI workflow completed without a Save* output node (prompt_id={prompt_id})"
                )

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
def _post_json_best_effort(url: str, body: dict, timeout: int) -> bool:
    """Best-effort JSON POST returning True on 2xx responses (empty body allowed)."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            response.read()
            status = getattr(response, "status", None)
            return True if status is None else (200 <= status < 300)
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def free_memory(unload_models: bool = True, free_cache: bool = True, timeout: int = 15) -> bool:
    """Ask ComfyUI to unload models and/or free execution cache via POST /free."""
    return _post_json_best_effort(
        f"{get_base_url()}/free",
        {"unload_models": bool(unload_models), "free_memory": bool(free_cache)},
        timeout=timeout,
    )


def _peer_model_status(base_url: str, model: str, timeout: int = 5) -> str | None:
    """Return router model status value (e.g. 'unloaded'/'loaded') or None if unreachable."""
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base_url}/models"), timeout=timeout) as response:
            data = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        return None
    for entry in data.get("data", []) if isinstance(data, dict) else []:
        if isinstance(entry, dict) and entry.get("id") == model:
            st = entry.get("status")
            if isinstance(st, dict) and isinstance(st.get("value"), str):
                return st["value"].strip().lower()
    return None


def peer_release_vram(
    handoff: dict[str, str],
    timeout: int = 15,
    unload_wait_s: float = 15.0,
    poll_interval_s: float = 0.25,
) -> dict[str, bool]:
    """Fail-open save KV slot (optional) and unload a peer LLM router before heavy ComfyUI renders."""
    base_url, model, slot_cache = handoff["base_url"], handoff["model"], handoff.get("slot_cache", "")
    slot_saved = bool(slot_cache) and _post_json_best_effort(
        f"{base_url}/slots/0?action=save", {"filename": slot_cache, "model": model}, timeout=timeout
    )
    unloaded = _post_json_best_effort(
        f"{base_url}/models/unload", {"model": model}, timeout=timeout
    )
    if unloaded and unload_wait_s > 0:
        deadline = time.monotonic() + unload_wait_s
        while time.monotonic() < deadline:
            status = _peer_model_status(base_url, model)
            if status is None or status == "unloaded":
                break
            time.sleep(poll_interval_s)
    return {"unloaded": unloaded, "slot_saved": slot_saved}


def peer_restore_vram(handoff: dict[str, str], timeout: int = 120) -> bool:
    """Fail-open restore a previously saved KV slot on a peer LLM router (also auto-loads weights)."""
    slot_cache = handoff.get("slot_cache", "")
    if not slot_cache:
        return False
    return _post_json_best_effort(
        f"{handoff['base_url']}/slots/0?action=restore",
        {"filename": slot_cache, "model": handoff["model"]},
        timeout=timeout,
    )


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
