"""Higgsfield Cloud API client, presigned S3 upload, and request builders."""
from __future__ import annotations

import base64
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import http.client
import json
import mimetypes
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

from yolkmcp_studio.core.cloud_client import (
    CloudProviderError,
    MEDIA_MIME_BY_EXT as _MIME_BY_EXT,
    NOT_FOUND_GRACE,
    SEEDANCE_RESOLUTIONS as RESOLUTIONS_SEEDANCE,
    http_json_request,
    poll_until_done,
    stream_download,
)
from yolkmcp.core.io_manager import read_project_env_key, resolve_project_root
from yolkmcp.core.load_config import get_config

ENGINE_NAME = "higgsfield"
PROVIDER_LABEL = "Higgsfield"


def _higgsfield_cfg() -> dict[str, Any]:
    return get_config().get("higgsfield", {})


def get_base_url() -> str:
    return str(_higgsfield_cfg().get("base_url", "https://api.higgsfield.ai")).rstrip("/")


def get_key_var() -> str:
    return str(_higgsfield_cfg().get("api_key_env", "HIGGSFIELD_API_KEY"))


def get_poll_interval() -> int | float:
    return _higgsfield_cfg().get("timeout", {}).get("poll_interval", 10)


def get_max_attempts() -> int:
    return int(_higgsfield_cfg().get("timeout", {}).get("max_attempts", 180))


def __getattr__(name: str):
    if name == "BASE_URL":
        return get_base_url()
    if name == "KEY_VAR":
        return get_key_var()
    if name == "POLL_INTERVAL":
        return get_poll_interval()
    if name == "MAX_ATTEMPTS":
        return get_max_attempts()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

MODEL_MINIMAX_HS_I2V = "minimax/h3-highspeed/image-to-video"
MODEL_MINIMAX_HS_T2V = "minimax/h3-highspeed/text-to-video"
MODEL_MINIMAX_HS_R2V = "minimax/h3-highspeed/reference-to-video"
MODEL_MINIMAX_2K_I2V = "minimax/h3/image-to-video"
MODEL_MINIMAX_2K_T2V = "minimax/h3/text-to-video"
MODEL_MINIMAX_2K_R2V = "minimax/h3/reference-to-video"

RESOLUTIONS_MINIMAX = ("480P", "768P", "2K")
DURATION_MIN_MINIMAX_HS = 4
DURATION_MIN_MINIMAX_2K = 5
DURATION_MAX_MINIMAX = 15

# Live-verified Seedance 2.5 routes on api.higgsfield.ai (2026-12-01/02):
#   - reference-to-video / video-edit / video-extend all accept boolean `draft` (480p preview)
#   - finalize-draft upgrades a completed draft_id to 1080p within 7 days
MODEL_SEEDANCE_R2V = "bytedance/seedance-2.5/reference-to-video"
MODEL_SEEDANCE_VIDEO_EDIT = "bytedance/seedance-2.5/video-edit"
MODEL_SEEDANCE_VIDEO_EXTEND = "bytedance/seedance-2.5/video-extend"
MODEL_SEEDANCE_FINALIZE_DRAFT = "bytedance/seedance-2.5/finalize-draft"
RESOLUTIONS_SEEDANCE_FINALIZE = ("1080p",)

_SEEDANCE_MODELS = {
    "reference": MODEL_SEEDANCE_R2V,
    "edit": MODEL_SEEDANCE_VIDEO_EDIT,
    "extend": MODEL_SEEDANCE_VIDEO_EXTEND,
}
_MINIMAX_MODELS = {
    (False, "t2v"): MODEL_MINIMAX_HS_T2V,
    (False, "i2v"): MODEL_MINIMAX_HS_I2V,
    (False, "r2v"): MODEL_MINIMAX_HS_R2V,
    (True, "t2v"): MODEL_MINIMAX_2K_T2V,
    (True, "i2v"): MODEL_MINIMAX_2K_I2V,
    (True, "r2v"): MODEL_MINIMAX_2K_R2V,
}

STATUS_DONE = ("completed",)
STATUS_FAILED = ("failed", "nsfw", "canceled", "cancelled")


class HiggsfieldError(CloudProviderError):
    """Higgsfield Cloud API failure carrying HTTP status code and terminal flag."""


ProviderError = HiggsfieldError


def api_key(project_root: str | Path) -> str:
    """Return KEY_VAR strictly from `{project_root}/.env` (`<KEY_ID>:<KEY_SECRET>`)."""
    try:
        root = resolve_project_root(project_root)
    except ValueError as e:
        raise HiggsfieldError(str(e)) from e

    key_var = get_key_var()
    key = read_project_env_key(root, key_var).strip()
    env_file = root / ".env"
    if not key:
        raise HiggsfieldError(
            f"{key_var} is not set in {env_file}. "
            f"Put {key_var}=<KEY_ID>:<KEY_SECRET> in {{project_root}}/.env ({env_file})."
        )
    key_id, sep, key_secret = key.partition(":")
    if not sep or not key_id.strip() or not key_secret.strip():
        raise HiggsfieldError(f"{key_var} in {env_file} must have format '<KEY_ID>:<KEY_SECRET>'.")
    return key


def _request(
    method: str,
    path: str,
    project_root: str | Path,
    payload: dict | None = None,
    timeout: int = 60,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    clean_path = path if path.startswith("/") else f"/{path}"
    headers = {"Authorization": f"Key {api_key(project_root)}"}
    if extra_headers:
        headers.update(extra_headers)
    return http_json_request(
        method,
        f"{get_base_url()}{clean_path}",
        headers=headers,
        error_cls=HiggsfieldError,
        payload=payload,
        timeout=timeout,
        label=f"{method} {clean_path}",
    )


def upload_bytes(
    raw_bytes: bytes, content_type: str, project_root: str | Path, timeout: int = 120
) -> str:
    """Upload raw media bytes via Higgsfield presigned URL and return the public URL."""
    meta = _request("POST", "/files/generate-upload-url", project_root, payload={"content_type": content_type})
    upload_url = meta.get("upload_url") if isinstance(meta, dict) else None
    public_url = meta.get("public_url") if isinstance(meta, dict) else None
    if not upload_url or not public_url:
        keys = sorted(meta.keys()) if isinstance(meta, dict) else []
        raise HiggsfieldError(f"generate-upload-url returned incomplete response (keys={keys})")

    headers = dict(meta.get("upload_headers") or {})
    if not any(k.lower() == "content-type" for k in headers):
        headers["Content-Type"] = content_type

    put_req = urllib.request.Request(upload_url, data=raw_bytes, method="PUT")
    for hk, hv in headers.items():
        put_req.add_header(hk, hv)
    try:
        with urllib.request.urlopen(put_req, timeout=timeout) as resp:
            if resp.status >= 400:
                raise HiggsfieldError(f"presigned upload failed: HTTP {resp.status}", code=resp.status)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        raise HiggsfieldError(f"presigned upload failed: HTTP {e.code}: {body}", code=e.code) from e
    except urllib.error.URLError as e:
        raise HiggsfieldError(f"presigned upload failed: {type(e.reason).__name__}: {e.reason}") from e
    except (TimeoutError, OSError, http.client.HTTPException) as e:
        raise HiggsfieldError(f"presigned upload failed: {type(e).__name__}: {e}") from e
    return str(public_url)


def upload_file(path: Path, project_root: str | Path) -> str:
    """Upload a local media file verbatim (preserving RGBA alpha) and return its public URL."""
    ext = path.suffix.lower()
    content_type = _MIME_BY_EXT.get(ext) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return upload_bytes(path.read_bytes(), content_type, project_root)


def upload_data_uri(data_uri: str, project_root: str | Path) -> str:
    """Decode a `data:<mime>;base64,<payload>` URI and upload it to obtain a public URL."""
    try:
        header, b64 = data_uri.strip().split(",", 1)
    except ValueError as e:
        raise HiggsfieldError(f"malformed data URI: {e}") from e
    header_clean = header.strip()
    if not header_clean.lower().startswith("data:") or ";base64" not in header_clean.lower():
        raise HiggsfieldError("data URI must use 'data:<mime>;base64,<payload>' format")
    mime = header_clean[5:].split(";", 1)[0].strip().lower() or "application/octet-stream"
    try:
        raw = base64.b64decode(re.sub(r"\s+", "", b64), validate=True)
    except Exception as e:
        raise HiggsfieldError(f"failed to decode base64 data URI: {e}") from e
    if not raw:
        raise HiggsfieldError("base64 data URI decoded to empty bytes")
    return upload_bytes(raw, mime, project_root)


def _upload_reference(path: Path | None, remote_value: str, project_root: Path) -> str:
    if path is not None:
        return upload_file(path, project_root)
    cleaned = (remote_value or "").strip()
    if cleaned.lower().startswith("data:"):
        return upload_data_uri(cleaned, project_root)
    return cleaned


def _attach_media(
    body: dict[str, Any],
    items: list[tuple[str, Path | None, str]],
    project_root: Path,
    *,
    primary_video: bool = False,
) -> None:
    buckets: dict[str, list[str]] = {"image": [], "video": [], "audio": []}
    for kind, path, remote in items:
        buckets[kind].append(_upload_reference(path, remote, project_root))
    if buckets["image"]:
        body["image_urls"] = buckets["image"]
    if primary_video and buckets["video"]:
        body["video_url"] = buckets["video"][0]
        if len(buckets["video"]) > 1:
            body["video_urls"] = buckets["video"][1:]
    elif buckets["video"]:
        body["video_urls"] = buckets["video"]
    if buckets["audio"]:
        body["audio_urls"] = buckets["audio"]


def _extract_outputs(data: dict) -> list[str]:
    """Normalize Higgsfield status payload outputs into a flat list of URL strings."""
    urls: list[str] = []
    video = data.get("video")
    if isinstance(video, dict) and isinstance(video.get("url"), str) and video["url"].strip():
        urls.append(video["url"].strip())
    elif isinstance(video, str) and video.strip():
        urls.append(video.strip())
    for key in ("images", "outputs"):
        items = data.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            u = item.strip() if isinstance(item, str) else (
                item["url"].strip() if isinstance(item, dict) and isinstance(item.get("url"), str) else ""
            )
            if u and u not in urls:
                urls.append(u)
    return urls


def submit(payload: dict, project_root: str | Path) -> str:
    """Start a generation on `/{payload['model']}` and return its request_id."""
    body = dict(payload)
    model_path = str(body.pop("model", "")).strip().lstrip("/")
    if not model_path:
        raise HiggsfieldError("submit payload must include a non-empty 'model' route")
    result = _request(
        "POST",
        f"/{model_path}",
        project_root,
        payload=body,
        extra_headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    nested = result.get("data") if isinstance(result, dict) else None
    request_id = (
        (result.get("request_id") or result.get("id")) if isinstance(result, dict) else None
    ) or (nested.get("id") if isinstance(nested, dict) else None)
    if not request_id:
        raise HiggsfieldError(f"submit returned no request_id: {json.dumps(result)[:300]}")
    return str(request_id)


def poll(request_id: str, project_root: str | Path) -> dict:
    """Fetch `/requests/{request_id}/status` and normalize output URLs."""
    quoted = urllib.parse.quote(str(request_id).strip(), safe="")
    result = _request("GET", f"/requests/{quoted}/status", project_root)
    data = dict(result) if isinstance(result, dict) else {}
    data["outputs"] = _extract_outputs(data)
    return data


def wait(request_id: str, project_root: str | Path) -> dict:
    """Poll until the request completes or fails."""
    return poll_until_done(
        request_id,
        lambda: poll(request_id, project_root),
        sleep_fn=lambda s: time.sleep(s),
        max_attempts=get_max_attempts(),
        poll_interval=get_poll_interval(),
        status_done=STATUS_DONE,
        status_failed=STATUS_FAILED,
        error_cls=HiggsfieldError,
        not_found_grace=NOT_FOUND_GRACE,
        id_label="request_id",
    )


def download(url: str, destination_path: str | Path, timeout: int = 300) -> Path:
    """Stream a completed Higgsfield asset to disk via a `.part` temp file."""
    return stream_download(url, destination_path, error_cls=HiggsfieldError, timeout=timeout)


def usage(project_root: str | Path, start: str, end: str, timeframe: str = "day") -> dict:
    """Query read-only USD spend via `GET /models/usage`."""
    qs = urllib.parse.urlencode({"start": start, "end": end, "timeframe": timeframe, "expand": "time_series"})
    return _request("GET", f"/models/usage?{qs}", project_root)


def status(project_root: str | Path, days: int = 7) -> dict:
    """Verify Higgsfield credentials and summarize USD spend over the last `days` days."""
    now = datetime.now(timezone.utc)
    start_dt = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    raw = usage(project_root, start=start_iso, end=end_iso, timeframe="day")
    by_model: dict[str, dict] = {}
    total_cost = 0.0
    currency = "USD"
    try:
        for entry in raw.get("time_series") or []:
            for row in entry.get("results") or []:
                model = str(row.get("model") or "unknown")
                qty = int(float(row.get("quantity") or 0))
                cost = float(row.get("cost") or 0.0)
                if row.get("currency"):
                    currency = str(row["currency"])
                total_cost += cost
                agg = by_model.setdefault(model, {"model": model, "quantity": 0, "cost_usd": 0.0})
                agg["quantity"] += qty
                agg["cost_usd"] = round(agg["cost_usd"] + cost, 6)
    except (AttributeError, TypeError, ValueError) as e:
        raise HiggsfieldError(f"malformed /models/usage response: {e}") from e

    return {
        "status": "ok",
        "provider": ENGINE_NAME,
        "currency": currency,
        "window": {"start": start_iso, "end": end_iso, "days": days},
        "total_cost_usd": round(total_cost, 6),
        "models": sorted(by_model.values(), key=lambda m: -m["cost_usd"]),
    }


def build_minimax_request(
    *,
    prompt: str,
    items: list[tuple[str, Path | None, str]],
    resolution: str,
    duration: int,
    project_root: Path,
) -> tuple[str, Callable[[], dict[str, Any]]]:
    """Validate Higgsfield MiniMax args and return `(model, lazy_payload_builder)`."""
    if resolution not in RESOLUTIONS_MINIMAX:
        raise ValueError(
            f"unknown resolution '{resolution}' for higgsfield. Valid: {', '.join(RESOLUTIONS_MINIMAX)}"
        )
    is_2k = resolution == "2K"
    dur_min = DURATION_MIN_MINIMAX_2K if is_2k else DURATION_MIN_MINIMAX_HS
    if not isinstance(duration, int) or isinstance(duration, bool) or not (dur_min <= duration <= DURATION_MAX_MINIMAX):
        raise ValueError(
            f"duration must be an integer {dur_min}-{DURATION_MAX_MINIMAX} for higgsfield "
            f"minimax ({resolution}), got {duration}."
        )

    use_r2v = any(k != "image" for k, _, _ in items) or len(items) > 2
    mode = "r2v" if use_r2v else ("i2v" if items else "t2v")
    model = _MINIMAX_MODELS[(is_2k, mode)]

    def _build() -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "resolution": resolution,
            "duration": duration,
        }
        if use_r2v:
            _attach_media(body, items, project_root)
        else:
            if len(items) >= 1:
                body["image_url"] = _upload_reference(items[0][1], items[0][2], project_root)
            if len(items) == 2:
                body["end_image_url"] = _upload_reference(items[1][1], items[1][2], project_root)
        return body

    return model, _build


def build_seedance_request(
    *,
    prompt: str,
    items: list[tuple[str, Path | None, str]],
    resolution: str,
    duration: int,
    ratio: str,
    resolved_task: str,
    generate_audio: bool,
    return_last_frame: bool,  # noqa: ARG001 - Higgsfield extracts last frame locally in cloud_engine
    draft: bool,
    draft_id: str,
    project_root: Path,
) -> tuple[str, Callable[[], dict[str, Any]]]:
    """Validate Higgsfield Seedance args and return `(model, lazy_payload_builder)`."""
    if draft_id:
        if resolution not in RESOLUTIONS_SEEDANCE_FINALIZE:
            raise ValueError(
                f"draft finalization on higgsfield requires resolution in "
                f"{', '.join(RESOLUTIONS_SEEDANCE_FINALIZE)} (got '{resolution}')."
            )
        model = MODEL_SEEDANCE_FINALIZE_DRAFT

        def _build_finalize() -> dict[str, Any]:
            return {"model": model, "draft_id": draft_id, "resolution": resolution}

        return model, _build_finalize

    if not draft and resolution not in RESOLUTIONS_SEEDANCE:
        raise ValueError(
            f"unknown resolution '{resolution}' for higgsfield. Valid: {', '.join(RESOLUTIONS_SEEDANCE)}"
        )
    model = _SEEDANCE_MODELS[resolved_task]

    def _build() -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "resolution": "480p" if draft else resolution,
            "generate_audio": generate_audio,
        }
        if draft:
            body["draft"] = True
        if resolved_task != "edit":
            body["duration"] = duration
        if resolved_task == "reference" and ratio:
            body["aspect_ratio"] = ratio
        _attach_media(body, items, project_root, primary_video=resolved_task in ("edit", "extend"))
        return body

    return model, _build
