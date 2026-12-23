"""Fetching a model file once, atomically, into the user cache directory.

Downloads beside the target (`.part`) and atomically renames only once every byte is on
disk, so a dropped transfer never leaves a truncated model behind. Model weights live in
the writable OS cache directory (never inside `site-packages`).
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

from yolkmcp.core.load_config import get_config
from yolkmcp.core.install_paths import get_model_cache_dir

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

POSE_LANDMARKER_FILENAME = "pose_landmarker_lite.task"
POSE_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"


def get_model_dir() -> Path:
    """Return the writable model cache directory (respects YOLKMCP_CACHE_DIR and paths.models)."""
    return get_model_cache_dir(get_config())


def get_yunet_path() -> Path:
    return get_model_dir() / YUNET_FILENAME


def get_sface_path() -> Path:
    return get_model_dir() / SFACE_FILENAME


def get_pose_landmarker_path() -> Path:
    return get_model_dir() / POSE_LANDMARKER_FILENAME


def ensure_model(path: Path, url: str) -> Path:
    """Return the model at `path`, fetching it from `url` the first time it is asked for.

    Args:
        path: Where the model belongs. Parent directories are created if absent.
        url: Where to fetch it from when the file is not already there.

    Returns:
        The path, which now exists.
    """
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        urllib.request.urlretrieve(url, str(partial))
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return path
