"""Biometric state management and character identity caching.

Extracts, stores, and compares facial embeddings (SFace 128-d unit vectors).
Heavy 128-d vectors live in `wip/*.seed` sidecars (never in `input/` or `logs/`);
`logs/char_{name}.json` carries only lightweight provenance mirrors pointing to
each anchor's `sidecar` `.seed`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
from typing import Any
import cv2
import numpy as np

from yolkmcp.core.errors import tool_error
from yolkmcp.core.source_utils import SOURCE_PATH_OR_BASE64, classify_source
from yolkmcp_studio.core.image_io import resolve_project_image
from yolkmcp.core.io_manager import (
    get_sidecar_bulk,
    normalize_posix,
    read_seed_sidecar,
    resolve_path,
    resolve_project_root,
    sidecar_path,
    write_seed_sidecar_json,
)
from yolkmcp.core.json_io import read_json_file, write_json_file
from yolkmcp.core.model_cache import SFACE_URL, YUNET_URL, ensure_model, get_sface_path, get_yunet_path

SFACE_SIZE = 112
SFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
MIN_FACE = 24

_detector = None
_recognizer = None
_models_lock = threading.Lock()


def get_face_models() -> tuple[object, object]:
    """Lazy initialize and cache the OpenCV YuNet detector and SFace recognizer."""
    global _detector, _recognizer
    if _detector is None or _recognizer is None:
        yunet_path = ensure_model(get_yunet_path(), YUNET_URL)
        sface_path = ensure_model(get_sface_path(), SFACE_URL)
        _detector = cv2.FaceDetectorYN_create(str(yunet_path), "", (320, 320), 0.6, 0.3, 5000)
        _recognizer = cv2.FaceRecognizerSF_create(str(sface_path), "")
    return _detector, _recognizer


def align_face(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """Warp five YuNet landmarks onto the SFace template with a similarity transform."""
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(landmarks, dtype=np.float32), SFACE_TEMPLATE, method=cv2.LMEDS
    )
    if matrix is None:
        return None
    return cv2.warpAffine(
        frame, matrix, (SFACE_SIZE, SFACE_SIZE),
        flags=cv2.INTER_LINEAR, borderValue=0.0,
    )


def _faces_locked(detector, recognizer, frame: np.ndarray) -> tuple[list, int]:
    """Embed every face in a BGR frame. The caller holds `_models_lock`."""
    height, width = frame.shape[:2]
    if height < MIN_FACE or width < MIN_FACE:
        return [], 0
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        return [], 0

    found = []
    for index in range(len(faces)):
        box = [int(round(v)) for v in faces[index][:4]]
        if box[2] < MIN_FACE or box[3] < MIN_FACE:
            continue
        aligned = align_face(frame, faces[index][4:14].reshape(5, 2))
        if aligned is None:
            continue
        embedding = recognizer.feature(aligned)[0]
        norm = float(np.linalg.norm(embedding))
        if norm == 0:
            continue
        found.append((embedding / norm, box))
    found.sort(key=lambda item: item[1][2] * item[1][3], reverse=True)
    return found, len(faces)


def embed_faces(image) -> tuple[list, int]:
    """Extract normalized 128-d SFace embeddings for all detected faces (largest first)."""
    detector, recognizer = get_face_models()
    frame = np.ascontiguousarray(np.array(image)[:, :, ::-1])
    with _models_lock:
        return _faces_locked(detector, recognizer, frame)


def why_faces_empty(count: int) -> str:
    """Describe whether zero faces were detected or all were smaller than MIN_FACE."""
    if count == 0:
        return "none detected"
    return f"{count} detected, none at least {MIN_FACE}px"


def xywh_to_ltrb(box_xywh: list[int] | None) -> list[int] | None:
    """Convert `[x, y, w, h]` face box into `[l, t, r, b]` matching inpaint/transform tools."""
    if not box_xywh or len(box_xywh) != 4:
        return None
    x, y, w, h = (int(v) for v in box_xywh)
    return [x, y, x + w, y + h]


def compute_face_delta(
    ref_xywh: list[int] | None,
    cand_xywh: list[int] | None,
) -> dict[str, Any] | None:
    """Compute candidate-vs-reference face scale ratio and center offset in pixels."""
    if not ref_xywh or not cand_xywh or len(ref_xywh) != 4 or len(cand_xywh) != 4:
        return None
    rx, ry, rw, rh = (float(v) for v in ref_xywh)
    cx, cy, cw, ch = (float(v) for v in cand_xywh)
    if rw <= 0 or rh <= 0 or cw <= 0 or ch <= 0:
        return None
    scale_ratio = round(math.sqrt((cw * ch) / (rw * rh)), 3)
    center_offset_px = [
        round((cx + cw / 2.0) - (rx + rw / 2.0), 1),
        round((cy + ch / 2.0) - (ry + rh / 2.0), 1),
    ]
    return {
        "scale_ratio": scale_ratio,
        "center_offset_px": center_offset_px,
    }


def resolve_face_input(
    value: str,
    project_root: Path,
    role: str,
    read_id_embedding: bool,
    *,
    image_resolver=None,
) -> tuple[list[tuple[np.ndarray, list[int] | None]], int, dict, bool, str | None]:
    """Resolve reference or candidate via named log ID, optional .seed sidecar, or pixel OpenCV."""
    bio_vec, bio_meta = load_character_biometric(project_root, value)
    if bio_vec is not None and bio_meta is not None:
        return (
            [(bio_vec, None)],
            1,
            {
                "source_type": "biometric_vector",
                "character": bio_meta.get("character"),
                "view": bio_meta.get("view"),
                "state_file": bio_meta.get("state_file"),
                "faces_detected": 1,
                "face_box_xywh": None,
                "face_box_ltrb": None,
            },
            False,
            None,
        )

    if read_id_embedding and classify_source(value) == SOURCE_PATH_OR_BASE64:
        try:
            local_path = resolve_path(value, str(project_root), is_file=True)
        except (FileNotFoundError, ValueError):
            local_path = None
        if local_path is not None:
            sc_vec, sc_meta = read_sidecar_biometric(local_path)
            if sc_vec is not None and sc_meta is not None:
                return (
                    [(sc_vec, None)],
                    1,
                    {
                        "source_type": "sidecar_biometric",
                        "sidecar": sc_meta.get("sidecar"),
                        "character": sc_meta.get("character"),
                        "view": sc_meta.get("view"),
                        "faces_detected": 1,
                        "face_box_xywh": None,
                        "face_box_ltrb": None,
                    },
                    True,
                    None,
                )

    resolver = image_resolver or resolve_project_image
    try:
        image = resolver(value, project_root)
    except Exception as e:
        return [], 0, {}, True, tool_error(f"Image resolution failed: {e}")

    try:
        faces, count = embed_faces(image)
        if not faces:
            return [], 0, {}, True, tool_error(
                f"no face found in the {role} image ({why_faces_empty(count)})"
            )
    except Exception as e:
        return [], 0, {}, True, tool_error(f"face comparison failed: {type(e).__name__}: {e}")

    return (
        faces,
        count,
        {
            "source_type": "image",
            "faces_detected": count,
            "face_box_xywh": faces[0][1],
            "face_box_ltrb": xywh_to_ltrb(faces[0][1]),
        },
        True,
        None,
    )

_TEMPLATE_PLACEHOLDER_LITERALS = {"YYYY-MM-DD", "TBD", "TODO", "NULL", "NONE", "N/A"}


def _is_template_placeholder(value: object) -> bool:
    """Return True when a frontmatter value is unset or holds a template placeholder."""
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped or "|" in stripped:
        return True
    if stripped.upper() in _TEMPLATE_PLACEHOLDER_LITERALS:
        return True
    if (
        re.search(r"\{\{[^}]+\}\}", stripped)
        or re.search(r"<[^<>]+>", stripped)
        or re.search(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}", stripped)
        or re.fullmatch(r"\[[^\[\]]+\]", stripped)
    ):
        return True
    return False


def _canonical_frontmatter(clean_name: str) -> dict[str, Any]:
    """Build the neutral default provenance envelope for a character state record."""
    return {
        "asset_id": f"char_{clean_name}",
        "asset_type": "char",
        "name": clean_name,
        "status": "WIP",
        "version": 1,
        "creation_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "path": "",
        "sheet": f"wip/char_{clean_name}_sheet.md",
        "dependencies": [],
        "metadata": {
            "engine": "",
            "seed": -1,
            "resolution": "",
            "prediction_id": "",
            "cost": 0,
        },
        "views": {},
        "audit_trail": [],
        "human_review": None,
    }


def _init_character_frontmatter(project_root: str | Path, clean_name: str) -> dict[str, Any]:
    """Initialize a new character log from .opencode/templates/00-frontmatter.json when present."""
    canonical = _canonical_frontmatter(clean_name)
    data: Any = {}
    try:
        data = read_json_file(".opencode/templates/00-frontmatter.json", project_root)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        data = {}
    if not isinstance(data, dict):
        data = {}

    if "type" in data and _is_template_placeholder(data["type"]):
        data.pop("type", None)

    for key, default_val in canonical.items():
        if key == "asset_type":
            data[key] = "char"
        elif key == "metadata":
            if isinstance(data.get("metadata"), dict):
                for mkey, mval in default_val.items():
                    if mkey not in data["metadata"] or _is_template_placeholder(data["metadata"][mkey]):
                        data["metadata"][mkey] = mval
            else:
                data["metadata"] = dict(default_val)
        elif key not in data or _is_template_placeholder(data[key]):
            data[key] = default_val

    return data


def _resolve_biometric_target(
    root: Path,
    clean_name: str,
    view: str,
    source_path: str,
) -> tuple[Path, str]:
    """Choose the wip/ sidecar media target and normalized source string without touching input/."""
    wip_dir = (root / "wip").resolve()
    default_media = wip_dir / f"char_{clean_name}_{view}.png"
    raw_src = (source_path or "").strip()
    if not raw_src:
        return default_media, ""

    if classify_source(raw_src) != SOURCE_PATH_OR_BASE64:
        return default_media, raw_src

    try:
        resolved_src = resolve_path(raw_src, root)
    except ValueError:
        return default_media, normalize_posix(raw_src)

    rel_src = normalize_posix(resolved_src.relative_to(root))
    if resolved_src.is_relative_to(wip_dir):
        return resolved_src, rel_src
    return default_media, rel_src


def _read_anchor_vector(root: Path, anchor: Any) -> np.ndarray | None:
    """Read a unit biometric vector from an anchor's wip/*.seed sidecar, with legacy inline fallback."""
    if not isinstance(anchor, dict):
        return None
    sidecar_rel = anchor.get("sidecar")
    if isinstance(sidecar_rel, str) and sidecar_rel.strip():
        try:
            sc_path = resolve_path(sidecar_rel, root)
        except ValueError:
            sc_path = None
        if sc_path is not None:
            sc_data = read_seed_sidecar(sc_path)
            sc_bio = get_sidecar_bulk(sc_data, "biometrics")
            if isinstance(sc_bio, dict):
                vec = sc_bio.get("vector")
                if isinstance(vec, list) and vec:
                    arr = np.array(vec, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    return (arr / norm) if norm > 0 else arr
    return None


def save_character_biometric(
    project_root: str | Path,
    character_name: str,
    view: str,
    embedding: np.ndarray,
    source_path: str = "",
) -> dict:
    """Save facial biometric vector to a wip/*.seed sidecar and update logs/char_{name}.json provenance.

    Vectors are never written into `input/` or `logs/char_{name}.json`.
    """
    from yolkmcp_studio.core.asset_checker import normalize_asset_name

    root = resolve_project_root(project_root)
    raw_name = (character_name or "").strip()
    if raw_name.lower().startswith("char_"):
        raw_name = raw_name[5:]
    clean_name = normalize_asset_name(raw_name, field="character_name")
    clean_view = normalize_asset_name(view, field="view")
    state_file = f"logs/char_{clean_name}.json"

    try:
        data = read_json_file(state_file, root)
    except FileNotFoundError:
        data = _init_character_frontmatter(root, clean_name)
    else:
        for key, default_val in _canonical_frontmatter(clean_name).items():
            data.setdefault(key, default_val)

    unit_vec = np.asarray(embedding, dtype=np.float32).copy()
    norm = float(np.linalg.norm(unit_vec))
    if norm > 0:
        unit_vec = unit_vec / norm
    vec_list = [round(float(v), 6) for v in unit_vec]
    now_iso = datetime.now(timezone.utc).isoformat()

    target_media, src_norm = _resolve_biometric_target(root, clean_name, clean_view, source_path)
    sc_file = sidecar_path(target_media)
    sidecar_rel = normalize_posix(sc_file.relative_to(root))

    write_seed_sidecar_json(
        target_media,
        extra={
            "bulk": {
                "biometrics": {
                    "engine": "opencv_sface",
                    "dimensions": int(unit_vec.shape[0]),
                    "character": clean_name,
                    "view": clean_view,
                    "source": src_norm,
                    "vector": vec_list,
                    "updated_at": now_iso,
                }
            }
        },
    )

    biometrics = data.get("biometrics")
    if not isinstance(biometrics, dict):
        biometrics = {}
        data["biometrics"] = biometrics
    biometrics["engine"] = "opencv_sface"
    biometrics["dimensions"] = int(unit_vec.shape[0])
    anchors = biometrics.get("anchors")
    if not isinstance(anchors, dict):
        anchors = {}
        biometrics["anchors"] = anchors

    anchors[clean_view] = {
        "source": src_norm,
        "sidecar": sidecar_rel,
        "updated_at": now_iso,
    }
    biometrics["updated_at"] = now_iso
    data["biometrics"] = biometrics

    write_json_file(state_file, data, root)
    return biometrics


def read_sidecar_biometric(
    media_path: str | Path,
) -> tuple[np.ndarray | None, dict | None]:
    """Read a normalized unit biometric vector directly from a media file's `.seed` sidecar.

    Returns `(unit_vec, meta_dict)` when `biometrics.vector` is valid and non-empty,
    or `(None, None)` if absent or malformed.
    """
    sc_data = read_seed_sidecar(media_path)
    if not isinstance(sc_data, dict):
        return None, None
    sc_bio = get_sidecar_bulk(sc_data, "biometrics")
    if not isinstance(sc_bio, dict):
        return None, None
    vec = sc_bio.get("vector")
    if not isinstance(vec, list) or not vec:
        return None, None
    try:
        arr = np.asarray(vec, dtype=np.float32)
    except (TypeError, ValueError):
        return None, None
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None, None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return None, None
    unit_vec = (arr / norm).astype(np.float32)
    meta: dict[str, Any] = {
        "source_type": "sidecar_biometric",
        "sidecar": normalize_posix(sidecar_path(media_path)),
        "character": sc_bio.get("character"),
        "view": sc_bio.get("view"),
        "engine": sc_bio.get("engine", "opencv_sface"),
    }
    return unit_vec, meta


def load_character_biometric(
    project_root: str | Path,
    reference_str: str,
) -> tuple[np.ndarray | None, dict | None]:
    """Load a registered character biometric vector from referenced wip/*.seed sidecars.

    Matches:
      - 'Elena' -> logs/char_Elena.json
      - 'char_Elena' -> logs/char_Elena.json
      - 'logs/char_Elena.json'
      - 'Elena:face_front_l' (specific view anchor)

    When no view is given, computes the unit centroid dynamically in numpy across
    all anchor sidecars (supporting legacy inline vectors read-only).
    """
    ref = reference_str.strip()
    if ref.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")) or ref.startswith(("http://", "https://", "data:")):
        return None, None

    root = resolve_project_root(project_root)
    view_requested = None
    if ":" in ref and not ref.endswith(".json"):
        ref_parts = ref.split(":", 1)
        ref = ref_parts[0]
        view_requested = ref_parts[1].strip()

    clean_name = ref.replace("logs/", "").replace(".json", "")
    if clean_name.lower().startswith("char_"):
        clean_name = clean_name[5:]
    candidate_file = f"logs/char_{clean_name}.json"

    try:
        data = read_json_file(candidate_file, root)
    except FileNotFoundError:
        return None, None

    bio = data.get("biometrics")
    if not isinstance(bio, dict):
        return None, None

    anchors = bio.get("anchors")
    if not isinstance(anchors, dict):
        anchors = {}

    # If specific view requested, check matching anchor
    if view_requested and view_requested in anchors:
        anchor = anchors[view_requested]
        vec = _read_anchor_vector(root, anchor)
        if vec is not None:
            meta: dict[str, Any] = {
                "character": clean_name,
                "view": view_requested,
                "engine": bio.get("engine", "opencv_sface"),
                "state_file": candidate_file,
            }
            if isinstance(anchor, dict) and anchor.get("sidecar"):
                meta["sidecar"] = anchor["sidecar"]
            return vec, meta
        return None, None

    # Otherwise compute unit centroid dynamically across all anchors
    if not view_requested and anchors:
        all_vectors = [
            v for v in (_read_anchor_vector(root, anchor) for anchor in anchors.values())
            if v is not None
        ]
        if all_vectors:
            mean_vec = np.mean(all_vectors, axis=0)
            mean_norm = float(np.linalg.norm(mean_vec))
            if mean_norm > 0:
                mean_vec = mean_vec / mean_norm
            return mean_vec.astype(np.float32), {
                "character": clean_name,
                "view": "centroid",
                "available_views": list(anchors.keys()),
                "engine": bio.get("engine", "opencv_sface"),
                "state_file": candidate_file,
            }

    return None, None
