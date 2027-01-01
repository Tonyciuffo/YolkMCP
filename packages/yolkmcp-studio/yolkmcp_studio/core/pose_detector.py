"""MediaPipe Pose Landmarker detector singleton and cache.

Single owner of the PoseLandmarker lifecycle in yolkmcp.core so tools and core modules
can share pose detection without inverted dependencies.
"""
from __future__ import annotations

import math
import threading
import cv2
import numpy as np

from yolkmcp.core.model_cache import (
    POSE_LANDMARKER_URL,
    YUNET_URL,
    ensure_model,
    get_pose_landmarker_path,
    get_yunet_path,
)

MODEL_URL = POSE_LANDMARKER_URL
DEFAULT_Z_SCALE = 0.65
VISIBILITY_THRESHOLD = 0.35

_detector = None
_detector_lock = threading.Lock()
_yunet = None
_yunet_lock = threading.Lock()


def get_pose_detector() -> vision.PoseLandmarker:
    """Lazy initialize and cache the shared MediaPipe PoseLandmarker instance."""
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision

                model_path = ensure_model(get_pose_landmarker_path(), MODEL_URL)
                base_options = python.BaseOptions(model_asset_path=str(model_path))
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    output_segmentation_masks=False,
                    num_poses=4,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                _detector = vision.PoseLandmarker.create_from_options(options)
    return _detector


def _detect_yunet_raw(rgb_np: np.ndarray) -> np.ndarray | None:
    """Run YuNet on an RGB ndarray; returns None if <100px or detector fails, else (N, 15) array."""
    global _yunet
    try:
        if rgb_np is None or rgb_np.ndim < 2:
            return None
        h, w = rgb_np.shape[:2]
        if h < 100 or w < 100:
            return None
        with _yunet_lock:
            if _yunet is None:
                yunet_path = ensure_model(get_yunet_path(), YUNET_URL)
                _yunet = cv2.FaceDetectorYN_create(str(yunet_path), "", (320, 320), 0.5, 0.3, 5000)
            bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
            _yunet.setInputSize((w, h))
            _, faces = _yunet.detect(bgr)
            if faces is None or len(faces) == 0:
                return np.empty((0, 15), dtype=np.float32)
            return faces
    except Exception:
        return None


def extract_primary_face_geometry(
    faces: np.ndarray | None, width: int, height: int
) -> dict | None:
    """Extract largest face bbox `[l, t, r, b]`, eye center XY/norm, and interpupillary px from YuNet rows."""
    if faces is None or len(faces) == 0 or width <= 0 or height <= 0:
        return None
    best = max(faces, key=lambda row: float(row[2]) * float(row[3]))
    x, y, fw, fh = (int(round(float(v))) for v in best[:4])
    rx, ry = float(best[4]), float(best[5])
    lx, ly = float(best[6]), float(best[7])
    cx = 0.5 * (rx + lx)
    cy = 0.5 * (ry + ly)
    return {
        "bbox_px": [x, y, x + fw, y + fh],
        "eye_center_xy": [round(cx, 1), round(cy, 1)],
        "eye_center_norm": [round(cx / width, 4), round(cy / height, 4)],
        "interpupil_px": round(math.hypot(lx - rx, ly - ry), 1),
    }


def detect_faces_count(rgb_np: np.ndarray) -> int | None:
    """Count faces in an RGB image via YuNet; returns None if image <100px or YuNet fails."""
    faces = _detect_yunet_raw(rgb_np)
    return None if faces is None else int(len(faces))


_DEFAULT_DETECT_FACES_COUNT = detect_faces_count


def calc_damped_yaw(p_left, p_right, z_scale: float = DEFAULT_Z_SCALE) -> float | None:
    """Calculate damped yaw angle in degrees from symmetrical landmarks (left & right)."""
    if p_left.visibility < VISIBILITY_THRESHOLD or p_right.visibility < VISIBILITY_THRESHOLD:
        return None
    dx = p_left.x - p_right.x
    dz = (p_left.z - p_right.z) * z_scale
    return round(math.degrees(math.atan2(dz, dx)), 1)


def yaw_to_turntable_deg(yaw: float | None) -> float | None:
    """Map signed yaw (- camera-left, + camera-right) to continuous top-down CW compass degrees [0, 360)."""
    if yaw is None:
        return None
    deg = round((360.0 - yaw) % 360.0, 1)
    return 0.0 if deg >= 360.0 else deg


def _mean_visible_y(*points) -> float | None:
    ys = [p.y for p in points if p.visibility >= VISIBILITY_THRESHOLD]
    return round(float(sum(ys) / len(ys)), 4) if ys else None


def evaluate_landmark_pose(
    lm,
    yunet_faces: int | None = None,
    z_scale: float = DEFAULT_Z_SCALE,
) -> dict:
    """Compute raw pose landmark coordinates, damped yaw/pitch angles, and continuous turntable compass degrees."""
    nose = lm[0]
    l_eye, r_eye = lm[2], lm[5]
    l_ear, r_ear = lm[7], lm[8]
    l_sh, r_sh = lm[11], lm[12]
    l_hip, r_hip = lm[23], lm[24]
    l_ankle, r_ankle = lm[27], lm[28]
    l_foot, r_foot = lm[31], lm[32]

    sh_yaw = calc_damped_yaw(l_sh, r_sh, z_scale)
    hip_yaw = calc_damped_yaw(l_hip, r_hip, z_scale)
    head_yaw = calc_damped_yaw(l_ear, r_ear, z_scale)

    sh_tt = yaw_to_turntable_deg(sh_yaw)
    hip_tt = yaw_to_turntable_deg(hip_yaw)
    head_tt = yaw_to_turntable_deg(head_yaw)

    pitch_deg: float | None = None
    if l_ear.visibility >= VISIBILITY_THRESHOLD and r_ear.visibility >= VISIBILITY_THRESHOLD:
        ear_y = 0.5 * (l_ear.y + r_ear.y)
        ear_span = max(0.05, abs(l_ear.x - r_ear.x))
        pitch_deg = round(math.degrees(math.atan2(nose.y - ear_y, ear_span)) * 0.5, 1)

    if hip_tt is not None:
        tt_candidates = (("shoulders", sh_tt), ("hips", hip_tt), ("head", head_tt))
    elif yunet_faces == 0:
        tt_candidates = (("shoulders", sh_tt), ("head", head_tt))
    else:
        tt_candidates = (("head", head_tt), ("shoulders", sh_tt))

    est_tt: float | None = None
    tt_source: str | None = None
    for source_name, deg in tt_candidates:
        if deg is not None:
            tt_source = source_name
            est_tt = deg
            break

    nose_y = round(float(nose.y), 4) if nose.visibility >= VISIBILITY_THRESHOLD else None
    nose_visibility = round(float(nose.visibility), 3)
    eye_line_y = _mean_visible_y(l_eye, r_eye) if yunet_faces != 0 else None
    shoulder_y = _mean_visible_y(l_sh, r_sh)
    hip_y = _mean_visible_y(l_hip, r_hip)
    feet_candidates = [p for p in (l_foot, r_foot, l_ankle, r_ankle) if p.visibility >= VISIBILITY_THRESHOLD]
    feet_y = round(float(max(p.y for p in feet_candidates)), 4) if feet_candidates else None
    body_span_y = round(feet_y - nose_y, 4) if (feet_y is not None and nose_y is not None) else None

    result = {
        "yunet_faces": yunet_faces,
        "landmarks": {
            "nose_y": nose_y,
            "nose_visibility": nose_visibility,
            "eye_line_y": eye_line_y,
            "shoulder_y": shoulder_y,
            "hip_y": hip_y,
            "feet_y": feet_y,
            "body_span_y": body_span_y,
        },
        "angles": {
            "z_scale": z_scale,
            "shoulder_yaw_degrees": sh_yaw,
            "hip_yaw_degrees": hip_yaw,
            "head_yaw_degrees": head_yaw,
            "shoulder_turntable_deg": sh_tt,
            "hip_turntable_deg": hip_tt,
            "head_turntable_deg": head_tt,
            "pitch_deg": pitch_deg,
            "estimated_turntable_deg": est_tt,
            "turntable_source": tt_source,
        },
    }
    if est_tt is not None and yunet_faces == 0 and hip_tt is None:
        result["note"] = (
            "upper_body_rear: yaw estimated from shoulder span; "
            "pair with visual check or compare_images on opposite views"
        )
    elif (
        hip_tt is None
        and head_tt is not None
        and sh_tt is not None
        and ((90.0 < head_tt < 270.0) or (90.0 < sh_tt < 270.0))
    ):
        spread = abs(compute_turntable_delta_deg(head_tt, sh_tt) or 0.0)
        if spread >= 25.0:
            result["note"] = (
                f"upper_body_rear_spread: head ({head_tt}°) and shoulders ({sh_tt}°) "
                f"diverge by {spread:.1f}° without hip anchor; verify angle visually"
            )
    return result


def compute_turntable_delta_deg(measured_deg: float | None, target_deg: float | None) -> float | None:
    """Return signed angular delta (measured - target) wrapped into (-180, 180], or None."""
    if measured_deg is None or target_deg is None:
        return None
    diff = (float(measured_deg) - float(target_deg) + 180.0) % 360.0 - 180.0
    if abs(diff + 180.0) < 1e-9:
        diff = 180.0
    return round(diff, 2)


def analyze_pose_image(image, target_deg: float | None = None) -> dict:
    """Run MediaPipe PoseLandmarker and YuNet face count on a PIL image (read-only)."""
    import mediapipe as mp

    detector = get_pose_detector()
    img_np = np.array(image.convert("RGB"))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
    with _detector_lock:
        detection_result = detector.detect(mp_image)

    h, w = img_np.shape[:2]
    if detect_faces_count is _DEFAULT_DETECT_FACES_COUNT:
        raw_faces = _detect_yunet_raw(img_np)
        yunet_faces = None if raw_faces is None else int(len(raw_faces))
        face_geometry = extract_primary_face_geometry(raw_faces, w, h)
    else:
        yunet_faces = detect_faces_count(img_np)
        face_geometry = None
    detected_count = len(detection_result.pose_landmarks) if detection_result.pose_landmarks else 0
    if detected_count == 0:
        res = {
            "status": "success",
            "landmarks_detected": False,
            "subjects_detected": 0,
            "landmarks_count": 0,
            "yunet_faces": yunet_faces,
            "face_geometry": face_geometry,
            "landmarks": {
                "nose_y": None,
                "nose_visibility": None,
                "eye_line_y": None,
                "shoulder_y": None,
                "hip_y": None,
                "feet_y": None,
                "body_span_y": None,
            },
            "angles": {
                "z_scale": DEFAULT_Z_SCALE,
                "shoulder_yaw_degrees": None,
                "hip_yaw_degrees": None,
                "head_yaw_degrees": None,
                "shoulder_turntable_deg": None,
                "hip_turntable_deg": None,
                "head_turntable_deg": None,
                "pitch_deg": None,
                "estimated_turntable_deg": None,
                "turntable_source": None,
            },
        }
        if target_deg is not None:
            norm_target = round(float(target_deg) % 360.0, 2)
            res["angles"]["target_deg"] = norm_target
            res["angles"]["delta_deg"] = compute_turntable_delta_deg(None, norm_target)
        return res

    all_poses = [
        {"id": p_idx, "landmarks_count": len(lm), **evaluate_landmark_pose(lm, yunet_faces=yunet_faces)}
        for p_idx, lm in enumerate(detection_result.pose_landmarks)
    ]
    primary = all_poses[0]
    res = {
        "status": "success",
        "landmarks_detected": True,
        "subjects_detected": detected_count,
        "landmarks_count": primary["landmarks_count"],
        "yunet_faces": yunet_faces,
        "face_geometry": face_geometry,
        "landmarks": primary["landmarks"],
        "angles": primary["angles"],
    }
    if "note" in primary:
        res["note"] = primary["note"]
    if target_deg is not None:
        norm_target = round(float(target_deg) % 360.0, 2)
        res["angles"]["target_deg"] = norm_target
        res["angles"]["delta_deg"] = compute_turntable_delta_deg(
            res["angles"]["estimated_turntable_deg"], norm_target
        )
    if detected_count > 1:
        res["poses"] = all_poses
    return res
