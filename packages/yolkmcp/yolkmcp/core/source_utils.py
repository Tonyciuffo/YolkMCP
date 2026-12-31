"""Pure-stdlib media source classification and raw byte Data URI encoding (Layer 0).

Separated from `image_io.py` so stdlib/PIL-only packs (`cloud`, `docs`) never pull
`PIL`, `numpy`, or `cv2` merely to inspect URI schemes or Base64-encode local files.
"""
from __future__ import annotations

import base64
import json
import math
import mimetypes
from pathlib import Path
import shutil
import subprocess

SOURCE_DATA_URI = "data_uri"
SOURCE_URL = "url"
SOURCE_FILE_URI = "file_uri"
SOURCE_BLOB = "blob"
SOURCE_PATH_OR_BASE64 = "path_or_base64"

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".m4v", ".webm")
AUDIO_EXTENSIONS: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".ogg", ".flac")


def classify_media_extension(path: str | Path) -> str:
    """Return 'video', 'audio', 'image', or '' from a local path or URL string suffix."""
    text = str(path or "").strip()
    if not text:
        return ""
    suffix = Path(text.split("?", 1)[0].split("#", 1)[0]).suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in IMAGE_EXTENSIONS or suffix == ".bmp":
        return "image"
    return ""


def classify_source(value: str) -> str:
    """Classify a string that names an image/media source by its URI scheme.

    Returns one of ('data_uri', 'url', 'file_uri', 'blob', 'path_or_base64').
    Raises TypeError if value is not a string.
    """
    if not isinstance(value, str):
        raise TypeError(f"image source must be a string, got {type(value).__name__}")
    text = value.strip()
    if text.startswith("data:"):
        return SOURCE_DATA_URI
    if text.startswith(("http://", "https://")):
        return SOURCE_URL
    if text.startswith("file:"):
        return SOURCE_FILE_URI
    if text.startswith("blob:"):
        return SOURCE_BLOB
    return SOURCE_PATH_OR_BASE64


def is_remote_source(value: str) -> bool:
    """True when the source is already transportable as-is, with no local read."""
    return classify_source(value) in (SOURCE_DATA_URI, SOURCE_URL)


def is_uri_source(value: str) -> bool:
    """True when the string is already a URI (including `file:`) and should pass through untouched."""
    return classify_source(value) in (SOURCE_DATA_URI, SOURCE_URL, SOURCE_FILE_URI)


def encode_image(path: Path) -> str:
    """Encode a local image as a base64 data URI, byte for byte, preserving alpha."""
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _parse_ffprobe_rate(rate_str: str) -> float:
    """Parse an ffprobe rational frame rate string (e.g. '24000/1001' or '24/1')."""
    text = (rate_str or "").strip()
    if not text:
        return 0.0
    if "/" in text:
        num_s, _, den_s = text.partition("/")
        try:
            num, den = float(num_s), float(den_s)
            val = num / den if den != 0 else 0.0
        except ValueError:
            return 0.0
    else:
        try:
            val = float(text)
        except ValueError:
            return 0.0
    return round(val, 3) if math.isfinite(val) and val > 0 else 0.0


def probe_video_info_ffprobe(video_path: str | Path) -> dict[str, int | float]:
    """Stdlib-only video stream probe via `ffprobe`, zeroed if ffprobe/file unavailable."""
    empty: dict[str, int | float] = {"width": 0, "height": 0, "frames": 0, "fps": 0.0}
    p = Path(video_path)
    if not p.is_file():
        return empty
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return empty
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,duration",
                "-of",
                "json",
                str(p),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return empty
        payload = json.loads(proc.stdout or "{}")
        streams = payload.get("streams") or []
        if not streams:
            return empty
        st = streams[0]
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
        fps = _parse_ffprobe_rate(st.get("avg_frame_rate") or "") or _parse_ffprobe_rate(
            st.get("r_frame_rate") or ""
        )
        raw_frames = st.get("nb_frames")
        frames = int(raw_frames) if str(raw_frames or "").isdigit() else 0
        if frames <= 0 and fps > 0:
            try:
                dur = float(st.get("duration") or 0.0)
                if math.isfinite(dur) and dur > 0:
                    frames = int(round(dur * fps))
            except (TypeError, ValueError):
                frames = 0
        return {
            "width": w if w > 0 else 0,
            "height": h if h > 0 else 0,
            "frames": frames if frames > 0 else 0,
            "fps": fps,
        }
    except Exception:
        return empty
