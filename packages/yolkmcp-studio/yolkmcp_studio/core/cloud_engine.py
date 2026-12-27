"""Cloud video execution engine and provider-agnostic reference/lifecycle utilities.

Single owner of provider lookup (`atlascloud`, `higgsfield`), multimodal reference
parsing/validation, `.prediction` duplicate-submit guard, output classification,
local last-frame extraction, and structured `.seed` provenance persistence.
"""
from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
from typing import Any

from yolkmcp_studio.core import atlascloud_client, higgsfield_client
from yolkmcp_studio.core.cloud_client import (
    IMAGE_EXTENSIONS,
    SEEDANCE_REF_MAX_PX,
    SEEDANCE_REF_MIN_PX,
    VIDEO_EXTENSIONS,
    classify_media_kind,
)
from yolkmcp.core.errors import tool_error
from yolkmcp.core.source_utils import classify_source, is_remote_source, probe_video_info_ffprobe
from yolkmcp.core.io_manager import resolve_path
from yolkmcp_studio.core.sheet_io import build_path

_CLOUD_META_KEYS = ("prompt", "model", "references", "params")

PROVIDERS: dict[str, Any] = {
    "atlascloud": atlascloud_client,
    "higgsfield": higgsfield_client,
}
VALID_PROVIDERS: tuple[str, ...] = tuple(PROVIDERS.keys())


def get_cloud_client(provider: str) -> Any:
    """Resolve a provider name ('atlascloud' | 'higgsfield') to its client module."""
    key = (provider or "").strip().lower()
    client = PROVIDERS.get(key)
    if client is None:
        raise ValueError(f"unknown provider '{provider}'. Valid: {', '.join(VALID_PROVIDERS)}")
    return client


def validate_cloud_reference(value: str, project_root: Path, label: str) -> tuple[Path | None, str]:
    """Validate and classify a reference without encoding or uploading."""
    cleaned = (value or "").strip()
    if not cleaned:
        return None, ""
    if is_remote_source(cleaned):
        return None, cleaned
    if classify_source(cleaned) == "blob":
        raise ValueError(f"{label}: 'blob:' URLs are not transportable. Pass a data URI or an http(s) URL.")
    try:
        path = resolve_path(cleaned, str(project_root))
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from e
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path, ""


def check_reference_size(
    path: Path,
    min_px: int = SEEDANCE_REF_MIN_PX,
    max_px: int = SEEDANCE_REF_MAX_PX,
) -> str:
    """Validate local image dimensions against the provider's pixel window (300-6000px)."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            width, height = im.size
    except Exception as e:  # noqa: BLE001 - unreadable file is reported to the caller
        return f"reference {path.name} could not be read as an image: {e}"
    if not (min_px <= width <= max_px and min_px <= height <= max_px):
        return f"reference {path.name} is {width}x{height}px; the API accepts {min_px}-{max_px}px per side"
    return ""


def validate_multimodal_refs(
    refs: list[str],
    project_root: Path,
    *,
    check_image_size: bool,
    max_images: int,
    max_videos: int,
    max_audios: int,
    max_total: int,
    require_visual: bool = False,
    min_px: int = SEEDANCE_REF_MIN_PX,
    max_px: int = SEEDANCE_REF_MAX_PX,
) -> tuple[list[tuple[str, Path | None, str]], str]:
    """Validate and classify references into `(kind, local_path, remote_val)` tuples."""
    if len(refs) > max_total:
        return [], f"{len(refs)} references given; the API accepts at most {max_total} total."

    items: list[tuple[str, Path | None, str]] = []
    counts = {"image": 0, "video": 0, "audio": 0}
    try:
        for index, ref in enumerate(refs, start=1):
            path, remote = validate_cloud_reference(ref, project_root, f"references[{index}]")
            kind = classify_media_kind(ref, path)
            if check_image_size and kind == "image" and path is not None:
                problem = check_reference_size(path, min_px=min_px, max_px=max_px)
                if problem:
                    return [], problem
            counts[kind] += 1
            items.append((kind, path, remote))
    except (FileNotFoundError, ValueError) as e:
        return [], str(e)

    if counts["image"] > max_images:
        return [], f"{counts['image']} image references given; max is {max_images}."
    if counts["video"] > max_videos:
        return [], f"{counts['video']} video references given; max is {max_videos}."
    if counts["audio"] > max_audios:
        return [], f"{counts['audio']} audio references given; max is {max_audios}."
    if require_visual and items and counts["image"] == 0 and counts["video"] == 0:
        return [], "audio-only references are not supported; include at least one image or video."
    return items, ""


def classify_cloud_outputs(outputs: list) -> tuple[str, str]:
    """Split returned output URLs by file extension into `(video_url, last_frame_url)`."""
    video = ""
    frame = ""
    for url in outputs:
        if not isinstance(url, str):
            continue
        clean = url.split("?")[0].split("#")[0].lower()
        if not video and clean.endswith(VIDEO_EXTENSIONS):
            video = url
        elif not frame and clean.endswith(IMAGE_EXTENSIONS):
            frame = url
    return video, frame


def duplicate_submit_guard(
    destination_path: Path, sidecar: Path, prediction_id: str, force: bool
) -> str:
    """Return a refusal message if submitting would double-bill or overwrite a paid render."""
    if prediction_id or force:
        return ""
    if sidecar.exists():
        existing = sidecar.read_text(encoding="utf-8").strip()
        if existing:
            return (
                f"a prediction for {destination_path.name} is already on record: {existing}\n"
                f"Collect it with prediction_id={existing} — that is not billed again — or "
                f"pass force=True to submit a new job and pay for it."
            )
    if destination_path.exists():
        size = destination_path.stat().st_size
        return (
            f"{destination_path.name} already exists ({size:,} bytes).\n"
            f"Pass force=True to overwrite it with a new billed job, or give a different "
            f"name/view so the two renders can sit side by side."
        )
    return ""


def _extract_last_frame_from_video(video_path: Path, output_path: Path) -> bool:
    """Extract the final decodable frame of a local MP4 to PNG when provider omits one.

    Uses OpenCV when installed; falls back cleanly to ffmpeg CLI when running in a
    lightweight `[cloud]` environment without `opencv-python`.
    """
    try:
        import cv2
    except ImportError:
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False
        output_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-sseof",
                "-0.5",
                "-i",
                str(video_path),
                "-update",
                "1",
                "-frames:v",
                "1",
                str(output_path),
            ],
            capture_output=True,
            timeout=30,
        )
        return proc.returncode == 0 and output_path.is_file()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        last_frame = None
        if frame_count > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count - 1))
            ok, frame = cap.read()
            if ok and frame is not None:
                last_frame = frame
        if last_frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                last_frame = frame
        if last_frame is None:
            return False
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(output_path), last_frame))
    finally:
        cap.release()


def _parse_provider_cost(data: dict[str, Any], provider_label: str) -> tuple[float | None, str]:
    """Extract numeric cost from provider completion data and format the report line."""
    raw_price = next(
        (c for c in (data.get("price"), data.get("cost")) if c is not None and c != "" and not isinstance(c, bool)),
        None,
    )
    cost_val: float | None = None
    if raw_price is not None:
        try:
            parsed = float(raw_price)
            if math.isfinite(parsed):
                cost_val = parsed
        except (ValueError, TypeError):
            cost_val = None
    if cost_val is not None:
        return cost_val, f"Cost: ${cost_val:.6g} ({provider_label} billed)"
    if raw_price is not None:
        return None, f"Cost: {raw_price} ({provider_label} billed)"
    return None, "Cost: unreported by provider"


def _persist_cloud_seed(
    destination_path: Path,
    *,
    engine: str,
    tool: str,
    cost_val: float | None,
    prediction_id: str,
    video_info: dict[str, Any],
    extra_meta: dict[str, Any] | None,
) -> None:
    """Write structured `.seed` sidecar, clearing any stale prior-job sidecar on overwrite."""
    try:
        from yolkmcp.core.io_manager import read_seed_sidecar, sidecar_path, write_seed_sidecar_json

        existing_seed = read_seed_sidecar(destination_path)
        if existing_seed and existing_seed.get("prediction_id") != prediction_id:
            old_sc = sidecar_path(destination_path)
            if old_sc.exists():
                old_sc.unlink()
        merged_extra: dict[str, Any] = {k: v for k, v in video_info.items() if v > 0}
        if extra_meta:
            for key in _CLOUD_META_KEYS:
                val = extra_meta.get(key)
                if val is not None and val != "" and val != [] and val != {}:
                    merged_extra[key] = val
        write_seed_sidecar_json(
            destination_path,
            engine=engine,
            tool=tool,
            cost=cost_val,
            prediction_id=prediction_id,
            extra=merged_extra or None,
            reset_qa=True,
        )
    except Exception:
        pass


def execute_cloud_video_job(
    payload: dict | Callable[[], dict],
    name: str,
    view: str,
    project_root: Path,
    prediction_id: str,
    force: bool,
    settings_summary: str,
    collect_last_frame: bool = False,
    tool: str = "",
    extra_meta: dict[str, Any] | None = None,
    provider: str = "atlascloud",
    is_draft: bool = False,
) -> str:
    """Run the cloud video lifecycle: guard, lazy payload eval, submit/wait, download, `.seed`."""
    try:
        client = get_cloud_client(provider)
        destination_path = Path(build_path(name, view, "vid", project_root))
        last_frame_path = None
        if collect_last_frame:
            frame_stem = f"{name}_lastframe" + (f"_{view}" if view else "")
            last_frame_path = Path(build_path(frame_stem, "", "img", project_root))
    except ValueError as e:
        return tool_error(str(e))

    prediction_id = (prediction_id or "").strip()
    sidecar = destination_path.with_suffix(".prediction")
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    refusal = duplicate_submit_guard(destination_path, sidecar, prediction_id, force)
    if refusal:
        return tool_error(refusal)

    try:
        if prediction_id:
            data = client.wait(prediction_id, project_root)
        else:
            resolved_payload = payload() if callable(payload) else payload
            prediction_id = client.submit(resolved_payload, project_root)
            sidecar.write_text(prediction_id, encoding="utf-8")
            data = client.wait(prediction_id, project_root)
    except client.ProviderError as e:
        if prediction_id:
            if getattr(e, "terminal", False):
                if sidecar.exists() and sidecar.read_text(encoding="utf-8").strip() == prediction_id:
                    sidecar.unlink()
                return tool_error(f"{e}\nprediction_id: {prediction_id} (terminal failure — .prediction cleared)")
            return tool_error(
                f"{e}\nprediction_id: {prediction_id}\n"
                f"(saved at {sidecar} — retry with prediction_id=..., provider='{client.ENGINE_NAME}')"
            )
        return tool_error(str(e))

    outputs = data.get("outputs") or []
    video_url, frame_url = classify_cloud_outputs(outputs)
    if not video_url:
        seen = ", ".join(str(o)[:90] for o in outputs) or "<none>"
        return tool_error(
            f"no video asset among the returned outputs, so nothing was written.\n"
            f"outputs: {seen}\nprediction_id: {prediction_id}"
        )

    try:
        client.download(video_url, destination_path)
    except client.ProviderError as e:
        return tool_error(
            f"{e}\nprediction_id: {prediction_id}\n"
            f"(saved at {sidecar} — retry with prediction_id=..., provider='{client.ENGINE_NAME}')"
        )

    try:
        from yolkmcp_studio.core.video_utils import probe_video_info

        video_info = probe_video_info(destination_path)
    except ImportError:
        video_info = probe_video_info_ffprobe(destination_path)
    w, h = int(video_info["width"]), int(video_info["height"])
    frames, fps = int(video_info.get("frames") or 0), float(video_info.get("fps") or 0.0)
    dim_suffix = f" ({w}x{h}, {frames}f @ {fps:g}fps)" if (w > 0 and h > 0 and frames > 0 and fps > 0) else (
        f" ({w}x{h})" if (w > 0 and h > 0) else ""
    )
    if destination_path.is_file() and (frames <= 0 or w <= 0 or h <= 0 or destination_path.stat().st_size < 1024):
        dim_suffix += " [WARN: empty/truncated video stream]"
    cost_val, cost_line = _parse_provider_cost(data, client.PROVIDER_LABEL)
    lines = [
        f"Video saved to: {destination_path}{dim_suffix}",
        f"Prediction: {prediction_id}",
    ]
    if is_draft:
        lines.append(f"Draft ID (finalize within 7 days): {prediction_id}")
    lines.extend([f"Remote: {video_url}", f"Settings: {settings_summary}", cost_line])

    if collect_last_frame and last_frame_path is not None:
        if frame_url:
            try:
                client.download(frame_url, last_frame_path)
                lines.append(f"Last frame saved to: {last_frame_path}")
            except client.ProviderError as e:
                lines.append(f"Last frame NOT saved ({e}); the mp4 above is complete.")
        elif _extract_last_frame_from_video(destination_path, last_frame_path):
            lines.append(f"Last frame saved to: {last_frame_path} (extracted from mp4)")
        else:
            lines.append("No last frame in the returned outputs; only the mp4 was collected.")

    if sidecar.exists():
        sidecar.unlink()

    _persist_cloud_seed(
        destination_path,
        engine=client.ENGINE_NAME,
        tool=tool,
        cost_val=cost_val,
        prediction_id=prediction_id,
        video_info=video_info,
        extra_meta=extra_meta,
    )
    return "\n".join(lines)
