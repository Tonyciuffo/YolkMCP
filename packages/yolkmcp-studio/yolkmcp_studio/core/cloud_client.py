"""Shared cloud client primitives: JSON HTTP transport, polling, download, media MIME, and limits.

Layer-0 base module (zero imports from provider adapters, cloud_engine, or tools) enforcing an
acyclic DAG and SSoT across AtlasCloud, Higgsfield, and future cloud video providers.
"""
from __future__ import annotations

import base64
from collections.abc import Callable
import http.client
import json
import mimetypes
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

from yolkmcp.core.source_utils import encode_image

USER_AGENT = "YolkMCP/1.0 (MCP media server; +https://opencode.ai)"
NOT_FOUND_GRACE = 6

VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".webm")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac")

MEDIA_MIME_BY_EXT: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}

# Shared model-family limits (MiniMax H3 & ByteDance Seedance 2.5)
MINIMAX_MAX_IMAGES = 9
MINIMAX_MAX_VIDEOS = 3
MINIMAX_MAX_AUDIOS = 3
MINIMAX_MAX_TOTAL = 12

SEEDANCE_RESOLUTIONS = ("480p", "720p", "1080p")
SEEDANCE_DURATION_MIN = 4
SEEDANCE_DURATION_MAX = 30
SEEDANCE_REF_MIN_PX = 300
SEEDANCE_REF_MAX_PX = 6000
SEEDANCE_MAX_IMAGES = 30
SEEDANCE_MAX_VIDEOS = 10
SEEDANCE_MAX_AUDIOS = 10
SEEDANCE_MAX_TOTAL = 50
SEEDANCE_TASKS = ("auto", "reference", "edit", "extend")


class CloudProviderError(RuntimeError):
    """Base error for cloud media provider failures, carrying HTTP code and terminal flag."""

    def __init__(self, message: str, code: int | None = None, terminal: bool = False):
        super().__init__(message)
        self.code = code
        self.terminal = terminal


def classify_media_kind(value: str, path: Path | None = None) -> str:
    """Classify a reference as 'image', 'video', or 'audio' from MIME or file extension."""
    raw = (value or "").strip()
    if raw.lower().startswith("data:"):
        mime = raw[5:].split(",", 1)[0].split(";", 1)[0].strip().lower()
        if mime.startswith("image/"):
            return "image"
        if mime.startswith("video/"):
            return "video"
        if mime.startswith("audio/"):
            return "audio"
        raise ValueError(f"unsupported data URI media type '{mime or '<empty>'}'")
    target = path.name.lower() if path is not None else raw.split("?")[0].split("#")[0].lower()
    if target.endswith(IMAGE_EXTENSIONS):
        return "image"
    if target.endswith(VIDEO_EXTENSIONS):
        return "video"
    if target.endswith(AUDIO_EXTENSIONS):
        return "audio"
    if path is not None:
        supported = ", ".join(IMAGE_EXTENSIONS + VIDEO_EXTENSIONS + AUDIO_EXTENSIONS)
        raise ValueError(
            f"unsupported media file extension '{path.suffix or '<none>'}' for {path.name}. "
            f"Supported: {supported}"
        )
    return "image"


def encode_media_file(path: Path) -> str:
    """Encode a local image, video, or audio file to a base64 data URI without re-encoding."""
    if classify_media_kind(str(path), path) == "image":
        return encode_image(path)
    ext = path.suffix.lower()
    mime = MEDIA_MIME_BY_EXT.get(ext) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def http_json_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    error_cls: type[CloudProviderError],
    payload: dict | None = None,
    timeout: int = 60,
    label: str = "",
) -> dict:
    """Execute an authenticated JSON HTTP request and wrap all transport/parse errors."""
    tag = label or f"{method} {url}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("User-Agent", USER_AGENT)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:400]
        raise error_cls(f"{tag} failed: HTTP {e.code}: {body}", code=e.code) from e
    except urllib.error.URLError as e:
        raise error_cls(f"{tag} failed: {type(e.reason).__name__}: {e.reason}") from e
    except (TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError) as e:
        raise error_cls(f"{tag} failed: {type(e).__name__}: {e}") from e


def stream_download(
    url: str,
    destination_path: str | Path,
    *,
    error_cls: type[CloudProviderError],
    timeout: int = 120,
) -> Path:
    """Stream a remote asset to disk via an atomic `.part` temp file."""
    dest = Path(destination_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response, open(tmp, "wb") as fh:
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                fh.write(chunk)
        os.replace(tmp, dest)
    except urllib.error.HTTPError as e:
        if tmp.exists():
            tmp.unlink()
        raise error_cls(f"download failed: HTTP {e.code}", code=e.code) from e
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        raise error_cls(f"download failed for {url}: {type(e).__name__}: {e}") from e
    return dest


def poll_until_done(
    request_id: str,
    poll_fn: Callable[[], dict[str, Any]],
    *,
    sleep_fn: Callable[[float], Any],
    max_attempts: int,
    poll_interval: int | float,
    status_done: tuple[str, ...],
    status_failed: tuple[str, ...],
    error_cls: type[CloudProviderError],
    not_found_grace: int = NOT_FOUND_GRACE,
    id_label: str = "prediction",
) -> dict[str, Any]:
    """Poll an async cloud job until completion, terminal failure, or timeout."""
    grace = 0
    for _ in range(max_attempts):
        try:
            data = poll_fn()
        except error_cls as e:
            if e.code == 404 and grace < not_found_grace:
                grace += 1
                sleep_fn(poll_interval)
                continue
            raise
        status = str(data.get("status") or "").lower()
        if status in status_done:
            if not data.get("outputs"):
                raise error_cls(f"{request_id} reported {status} but returned no output URL")
            return data
        if status in status_failed:
            reason = data.get("error") or data.get("detail") or f"generation failed ({status})"
            raise error_cls(str(reason), terminal=True)
        sleep_fn(poll_interval)
    raise error_cls(
        f"generation did not finish after {poll_interval * max_attempts}s ({id_label} {request_id})"
    )
