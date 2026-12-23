"""AtlasCloud API client and request builders for MiniMax H3 and Seedance 2.5."""
from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import time
from typing import Any
import urllib.parse

from yolkmcp_studio.core.cloud_client import (
    CloudProviderError,
    NOT_FOUND_GRACE,
    SEEDANCE_RESOLUTIONS as RESOLUTIONS_SEEDANCE,
    encode_media_file,
    http_json_request,
    poll_until_done,
    stream_download,
)
from yolkmcp.core.io_manager import read_project_env_key, resolve_project_root
from yolkmcp.core.load_config import get_config

ENGINE_NAME = "atlascloud"
PROVIDER_LABEL = "AtlasCloud"


def _atlas_cfg() -> dict[str, Any]:
    return get_config().get("atlascloud", {})


def get_base_url() -> str:
    return str(_atlas_cfg().get("base_url", "https://api.atlascloud.ai/api/v1")).rstrip("/")


def get_key_var() -> str:
    return str(_atlas_cfg().get("api_key_env", "ATLASCLOUD_API_KEY"))


def get_poll_interval() -> int | float:
    return _atlas_cfg().get("timeout", {}).get("poll_interval", 10)


def get_max_attempts() -> int:
    return int(_atlas_cfg().get("timeout", {}).get("max_attempts", 180))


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

MODEL_STANDARD = "minimax/h3/image-to-video"
MODEL_MINIMAX_R2V = "minimax/h3/reference-to-video"
DEFAULT_MODEL = MODEL_STANDARD

RESOLUTIONS = ("480P", "768P", "2K", "1080p-esr", "1440p-esr", "4k-esr")
DURATION_MIN = 4
DURATION_MAX = 15

MODEL_SEEDANCE_R2I = "bytedance/seedance-2.5/reference-to-video"
MODEL_SEEDANCE_DRAFT_COMPLETE = "bytedance/seedance-2.5/draft-complete"
RESOLUTIONS_SEEDANCE_FINALIZE = ("1080p", "4k")

STATUS_DONE = ("completed",)
STATUS_FAILED = ("failed", "canceled", "cancelled")


class AtlasCloudError(CloudProviderError):
    """AtlasCloud API failure carrying HTTP status code and terminal flag."""


ProviderError = AtlasCloudError


def api_key(project_root: str | Path) -> str:
    """Return KEY_VAR strictly from `{project_root}/.env` (project-scoped billing)."""
    try:
        root = resolve_project_root(project_root)
    except ValueError as e:
        raise AtlasCloudError(str(e)) from e

    key_var = get_key_var()
    key = read_project_env_key(root, key_var).strip()
    if not key:
        env_file = root / ".env"
        raise AtlasCloudError(
            f"{key_var} is not set in {env_file}. "
            f"Put {key_var}=<value> in {{project_root}}/.env ({env_file})."
        )
    return key


def _request(
    method: str,
    path: str,
    project_root: str | Path,
    payload: dict | None = None,
    timeout: int = 60,
    base_url: str | None = None,
) -> dict:
    resolved_base = get_base_url() if base_url is None else base_url
    url = f"{resolved_base.rstrip('/')}{path}"
    return http_json_request(
        method,
        url,
        headers={"Authorization": f"Bearer {api_key(project_root)}"},
        error_cls=AtlasCloudError,
        payload=payload,
        timeout=timeout,
        label=f"{method} {path}",
    )


def submit(payload: dict, project_root: str | Path) -> str:
    """Start a generation and return its prediction id."""
    result = _request("POST", "/model/generateVideo", project_root, payload=payload)
    data = result.get("data") if isinstance(result, dict) else None
    prediction_id = data.get("id") if isinstance(data, dict) else None
    if not prediction_id:
        raise AtlasCloudError(f"submit returned no prediction id: {json.dumps(result)[:300]}")
    return str(prediction_id)


def poll(prediction_id: str, project_root: str | Path) -> dict:
    """Return the prediction's data block as the API last reported it."""
    quoted = urllib.parse.quote(str(prediction_id).strip(), safe="")
    result = _request("GET", f"/model/prediction/{quoted}", project_root)
    data = result.get("data") if isinstance(result, dict) else None
    return data if isinstance(data, dict) else {}


def wait(prediction_id: str, project_root: str | Path) -> dict:
    """Poll until the prediction completes or fails."""
    return poll_until_done(
        prediction_id,
        lambda: poll(prediction_id, project_root),
        sleep_fn=lambda s: time.sleep(s),
        max_attempts=get_max_attempts(),
        poll_interval=get_poll_interval(),
        status_done=STATUS_DONE,
        status_failed=STATUS_FAILED,
        error_cls=AtlasCloudError,
        not_found_grace=NOT_FOUND_GRACE,
        id_label="prediction",
    )


def download(url: str, destination_path: str | Path, timeout: int = 120) -> Path:
    """Stream the generated asset to destination_path via an atomic `.part` temp file."""
    return stream_download(url, destination_path, error_cls=AtlasCloudError, timeout=timeout)


def status(project_root: str | Path, days: int = 7) -> dict:  # noqa: ARG001 - uniform signature
    """Verify AtlasCloud credentials and query read-only `/public/v1/balance`."""
    origin = get_base_url().split("/api/v1")[0].rstrip("/")
    balance = _request("GET", "/public/v1/balance", project_root, timeout=30, base_url=origin)
    return {"status": "ok", "provider": ENGINE_NAME, "balance": balance}


def _resolve_value(path: Path | None, remote: str) -> str:
    return encode_media_file(path) if path is not None else remote


def build_minimax_request(
    *,
    prompt: str,
    items: list[tuple[str, Path | None, str]],
    resolution: str,
    duration: int,
    project_root: Path,  # noqa: ARG001 - uniform adapter signature
) -> tuple[str, Callable[[], dict[str, Any]]]:
    """Validate AtlasCloud MiniMax args and return `(model, lazy_payload_builder)`."""
    if resolution not in RESOLUTIONS:
        raise ValueError(f"unknown resolution '{resolution}' for atlascloud. Valid: {', '.join(RESOLUTIONS)}")
    if not isinstance(duration, int) or isinstance(duration, bool) or not (DURATION_MIN <= duration <= DURATION_MAX):
        raise ValueError(f"duration must be an integer {DURATION_MIN}-{DURATION_MAX}, got {duration}.")

    use_r2v = any(k != "image" for k, _, _ in items) or len(items) > 2
    model = MODEL_MINIMAX_R2V if use_r2v else DEFAULT_MODEL

    def _build() -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "resolution": resolution,
            "duration": duration,
            "ratio": "adaptive",
            "prompt_expansion": False,
        }
        if use_r2v:
            body["refers"] = [{"url": _resolve_value(p, r), "type": k} for k, p, r in items]
        else:
            if len(items) >= 1:
                body["image"] = _resolve_value(items[0][1], items[0][2])
            if len(items) == 2:
                body["end_image"] = _resolve_value(items[1][1], items[1][2])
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
    return_last_frame: bool,
    draft: bool,
    draft_id: str,
    project_root: Path,  # noqa: ARG001 - uniform adapter signature
) -> tuple[str, Callable[[], dict[str, Any]]]:
    """Validate AtlasCloud Seedance args and return `(model, lazy_payload_builder)`."""
    if draft_id:
        if resolution not in RESOLUTIONS_SEEDANCE_FINALIZE:
            raise ValueError(
                f"draft finalization on atlascloud requires resolution in "
                f"{', '.join(RESOLUTIONS_SEEDANCE_FINALIZE)} (got '{resolution}')."
            )
        model = MODEL_SEEDANCE_DRAFT_COMPLETE

        def _build_finalize() -> dict[str, Any]:
            return {
                "model": model,
                "draft_id": draft_id,
                "resolution": resolution,
                "output_format": "mp4",
                "return_last_frame": return_last_frame,
            }

        return model, _build_finalize

    if not draft and resolution not in RESOLUTIONS_SEEDANCE:
        raise ValueError(
            f"unknown resolution '{resolution}' for atlascloud. Valid: {', '.join(RESOLUTIONS_SEEDANCE)}"
        )
    model = MODEL_SEEDANCE_R2I

    def _build() -> dict[str, Any]:
        buckets: dict[str, list[str]] = {"image": [], "video": [], "audio": []}
        for kind, path, remote in items:
            buckets[kind].append(_resolve_value(path, remote))
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "resolution": "480p" if draft else resolution,
            "omni_reference_task_type": resolved_task,
            "generate_audio": generate_audio,
            "return_last_frame": return_last_frame,
            "output_format": "mp4",
        }
        if draft:
            body["draft"] = True
        if resolved_task == "edit":
            body["duration"] = -1
            body["ratio"] = "adaptive"
        elif resolved_task == "extend":
            body["duration"] = duration
            body["ratio"] = "adaptive"
        else:
            body["duration"] = duration
            if ratio:
                body["ratio"] = ratio
        if buckets["image"]:
            body["reference_images"] = buckets["image"]
        if buckets["video"]:
            body["reference_videos"] = buckets["video"]
        if buckets["audio"]:
            body["reference_audios"] = buckets["audio"]
        return body

    return model, _build
