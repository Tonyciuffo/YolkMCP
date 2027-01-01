"""Inspection tools: compare_images, telemetry contrast, comfyui_history.

These back the quality check on a production run — a duplicated view, a grade drift, or a
render that did not receive the settings it was asked for.
"""

import json
import math

import numpy as np
import pytest
from PIL import Image

from yolkmcp_studio.core import comfyui_client, pose_detector
from yolkmcp_studio.packs.media2d import analyze_image as analyze_image_mod
from yolkmcp_studio.packs.vision import analyze_pose as pose_mod
from yolkmcp_studio.packs.media2d import compare_images as compare_mod
from yolkmcp_studio.packs.comfyui import comfyui_history as history_mod


def _write_image(path, pixels, size=(64, 48)):
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(path)
    return path


def _flat(value, size=(64, 48)):
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def _gradient(size=(64, 48), axis="horizontal"):
    length = size[0] if axis == "horizontal" else size[1]
    ramp = np.linspace(0, 255, length, dtype=np.uint8)
    plane = np.tile(ramp, (size[1], 1)) if axis == "horizontal" else np.tile(
        ramp.reshape(-1, 1), (1, size[0]))
    return np.stack([plane, plane, plane], axis=2)


class TestCompareImages:
    def test_identical_images_are_near_duplicates(self, tmp_path):
        a = _write_image(tmp_path / "a.png", _gradient())
        b = _write_image(tmp_path / "b.png", _gradient())
        out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path)))
        assert out["status"] == "success"
        assert out["ncc"] == 1.0
        assert out["mad_luma"] == 0.0

    def test_different_images_are_not_near_duplicates(self, tmp_path):
        """Same size, both structured, but uncorrelated — a different scene."""
        a = _write_image(tmp_path / "a.png", _gradient())
        b = _write_image(tmp_path / "b.png", _gradient(axis="vertical"))
        out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path)))
        assert out["ncc"] is not None
        assert out["ncc"] < 0.5

    def test_grade_shift_keeps_structure_separate(self, tmp_path):
        """A gain/offset grade change moves every pixel, so a raw difference would call
        it a different image. Structure must not be fooled by exposure drift."""
        a = _write_image(tmp_path / "a.png", _gradient())
        b = _write_image(tmp_path / "b.png", np.clip(_gradient() * 0.6 + 60, 0, 255))
        out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path)))
        assert out["mad_luma"] > 20, "the grade change is a real per-pixel difference"
        assert out["ncc"] is not None and out["ncc"] > 0.99, "same structure, so high correlation"
        assert out["luminance"]["a"]["mean"] != out["luminance"]["b"]["mean"]
        assert out["luminance"]["a"]["stddev"] != out["luminance"]["b"]["stddev"]

    def test_flat_image_has_no_structure_to_correlate(self, tmp_path):
        a = _write_image(tmp_path / "a.png", _flat(128))
        b = _write_image(tmp_path / "b.png", _flat(128))
        out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path)))
        assert out["ncc"] is None

    def test_size_mismatch_reported_not_hidden(self, tmp_path):
        a = _write_image(tmp_path / "a.png", _gradient())
        b = _write_image(tmp_path / "b.png", _gradient(size=(32, 24)))
        out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path)))
        assert out["same_size"] is False
        assert out["dimensions"] == {"a": "64x48", "b": "32x24"}

    def test_missing_file_returns_error_string(self, tmp_path):
        out = compare_mod.compare_images(
            str(tmp_path / "nope.png"), str(tmp_path / "nope2.png"),
            project_root=str(tmp_path))
        assert out.startswith("Error: Image resolution failed:")

    def test_tiny_sample_size_rejected(self, tmp_path):
        a = _write_image(tmp_path / "a.png", _gradient())
        out = compare_mod.compare_images(
            source_a=str(a), source_b=str(a), project_root=str(tmp_path), sample_size=4)
        assert out.startswith("Error: sample_size must be at least 8")

    def test_explicit_sample_size_reported_and_honored(self, tmp_path):
        a = _write_image(tmp_path / "a.png", _gradient(size=(128, 96)))
        b = _write_image(tmp_path / "b.png", _gradient(size=(128, 96)))
        out_default = json.loads(compare_mod.compare_images(
            source_a=str(a), source_b=str(b), project_root=str(tmp_path)))
        assert out_default["status"] == "success"
        assert out_default["sample_size"] == 256
        assert out_default["ncc"] == 1.0

        out_512 = json.loads(compare_mod.compare_images(
            source_a=str(a), source_b=str(b), project_root=str(tmp_path), sample_size=512))
        assert out_512["status"] == "success"
        assert out_512["sample_size"] == 512
        assert out_512["ncc"] == 1.0

    def test_region_normalized_and_pixel_crops_isolate_center(self, tmp_path):
        """E1: compare_images region supports 0..1 normalized and pixel 'l,t,r,b' boxes."""
        # Identical gradient inside [10:90, 10:90], opposing high-contrast borders outside
        grad = _gradient(size=(100, 100))
        arr_a = np.zeros((100, 100, 3), dtype=np.uint8)
        arr_b = np.full((100, 100, 3), 255, dtype=np.uint8)
        arr_a[10:90, 10:90] = grad[10:90, 10:90]
        arr_b[10:90, 10:90] = grad[10:90, 10:90]
        # Flip border gradient on b so full-frame NCC drops while center stays identical
        arr_b[:10, :] = 255
        arr_b[90:, :] = 0
        arr_a[:10, :] = 0
        arr_a[90:, :] = 255

        a = _write_image(tmp_path / "a.png", arr_a)
        b = _write_image(tmp_path / "b.png", arr_b)

        full = json.loads(compare_mod.compare_images(str(a), str(b), project_root=str(tmp_path)))
        assert full["mad_luma"] > 50.0

        norm_out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path), region="0.1,0.1,0.9,0.9"
        ))
        assert norm_out["status"] == "success"
        assert norm_out["region"] == "0.1,0.1,0.9,0.9"
        assert norm_out["crop_boxes"] == {"a": [10, 10, 90, 90], "b": [10, 10, 90, 90]}
        assert norm_out["dimensions"] == {"a": "80x80", "b": "80x80"}
        assert norm_out["ncc"] == 1.0
        assert norm_out["mad_luma"] == 0.0

        px_out = json.loads(compare_mod.compare_images(
            str(a), str(b), project_root=str(tmp_path), region="10,10,90,90"
        ))
        assert px_out["status"] == "success"
        assert px_out["region"] == "10,10,90,90"
        assert px_out["crop_boxes"] == {"a": [10, 10, 90, 90], "b": [10, 10, 90, 90]}
        assert px_out["ncc"] == 1.0
        assert px_out["mad_luma"] == 0.0

    def test_region_symbolic_primary_selector_via_bbox_utils(self, tmp_path):
        """compare_images supports symbolic @primary/@subject+10% on RGBA and rejects opaque RGB."""
        # Same gradient subject shifted to different coordinates on transparent RGBA backgrounds
        subj = np.clip(_gradient(size=(40, 40)), 0, 90)
        arr_a = np.zeros((100, 100, 4), dtype=np.uint8)
        arr_b = np.zeros((100, 100, 4), dtype=np.uint8)
        arr_a[10:50, 10:50, :3] = subj
        arr_a[10:50, 10:50, 3] = 255
        arr_b[40:80, 50:90, :3] = subj
        arr_b[40:80, 50:90, 3] = 255

        Image.fromarray(arr_a, mode="RGBA").save(tmp_path / "wip_a.png")
        Image.fromarray(arr_b, mode="RGBA").save(tmp_path / "wip_b.png")

        out = json.loads(compare_mod.compare_images(
            "wip_a.png", "wip_b.png", project_root=str(tmp_path), region="@primary"
        ))
        assert out["status"] == "success"
        assert out["region"] == "@primary"
        assert out["crop_boxes"]["a"] == [10, 10, 50, 50]
        assert out["crop_boxes"]["b"] == [50, 40, 90, 80]
        assert out["ncc"] == 1.0
        assert out["mad_luma"] == 0.0

        out_pad = json.loads(compare_mod.compare_images(
            "wip_a.png", "wip_b.png", project_root=str(tmp_path), region="@subject+10%"
        ))
        assert out_pad["status"] == "success"
        assert out_pad["crop_boxes"]["a"] == [6, 6, 54, 54]
        assert out_pad["crop_boxes"]["b"] == [46, 36, 94, 84]

        # Opaque RGB images return a clear error mentioning RGBA transparency
        rgb_a = np.full((100, 100, 3), 128, dtype=np.uint8)
        rgb_a[10:50, 10:50] = [220, 40, 40]
        _write_image(tmp_path / "opaque_a.png", rgb_a)
        err = compare_mod.compare_images(
            "opaque_a.png", "opaque_a.png", project_root=str(tmp_path), region="@primary"
        )
        assert err.startswith("Error:")
        assert "RGBA" in err and "transparency" in err

    @pytest.mark.parametrize(
        "bad_region",
        ["0.1,0.2,0.3", "a,b,c,d", "50,50,10,10", "@missing"],
    )
    def test_region_invalid_inputs_return_error(self, tmp_path, bad_region):
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        arr[16:48, 16:48] = [220, 40, 40]
        a = _write_image(tmp_path / "a.png", arr)
        out = compare_mod.compare_images(
            "a.png", "a.png", project_root=str(tmp_path), region=bad_region
        )
        assert out.startswith("Error:")



class TestTelemetryContrast:
    def test_contrast_reported(self, tmp_path):
        p = _write_image(tmp_path / "a.png", _gradient())
        out = json.loads(analyze_image_mod.analyze_image(
            str(p), project_root=str(tmp_path)))
        assert "contrast" in out["telemetry"]
        assert out["telemetry"]["contrast"] > 0

    def test_flat_image_has_zero_contrast(self, tmp_path):
        p = _write_image(tmp_path / "flat.png", _flat(128))
        out = json.loads(analyze_image_mod.analyze_image(
            str(p), project_root=str(tmp_path)))
        assert out["telemetry"]["contrast"] == 0.0
        assert out["subject_bounds"] is None
        assert out["boxes_source"] == "none"
        assert out["objects_count"] == 0

    def test_rgba_alpha_subject_bounds(self, tmp_path):
        # Create a 100x100 RGBA image with a 40x60 subject in the center
        # y: 20..79 (h=60), x: 30..69 (w=40)
        arr = np.zeros((100, 100, 4), dtype=np.uint8)
        arr[20:80, 30:70, :3] = 200
        arr[20:80, 30:70, 3] = 255  # fully opaque
        p = tmp_path / "cutout.png"
        Image.fromarray(arr).save(p)

        out = json.loads(analyze_image_mod.analyze_image(
            str(p), project_root=str(tmp_path)))
        assert out["boxes_source"] == "alpha_mask"
        assert out["objects_count"] == 1
        assert "objects" not in out
        b = out["subject_bounds"]
        assert b["subject_ratio"] == pytest.approx(0.24, abs=0.01)
        assert b["box_format"] == "[ymin, xmin, ymax, xmax]"
        assert b["box"] == [20, 30, 79, 69]
        assert b["box_dict"] == {"ymin": 20, "xmin": 30, "ymax": 79, "xmax": 69}
        assert b["margins_px"]["top"] == 20
        assert b["margins_px"]["bottom"] == 20
        assert b["margins_px"]["left"] == 30
        assert b["margins_px"]["right"] == 30
        assert b["normalized"]["height_ratio"] == 0.6
        assert b["normalized"]["width_ratio"] == 0.4

    def test_opaque_rgb_and_empty_alpha_return_none_subject_bounds(self, tmp_path):
        # Opaque RGB with contrasting subject, uniformly-255 RGBA, and empty alpha=0 RGBA
        rgb_arr = np.full((120, 100, 3), 128, dtype=np.uint8)
        rgb_arr[25:95, 30:70] = [220, 40, 40]
        rgb_p = tmp_path / "opaque_rgb.png"
        Image.fromarray(rgb_arr, mode="RGB").save(rgb_p)

        rgba_full = tmp_path / "opaque_rgba.png"
        Image.new("RGBA", (100, 100), (200, 60, 60, 255)).save(rgba_full)

        rgba_empty = tmp_path / "empty_alpha.png"
        Image.new("RGBA", (100, 100), (0, 0, 0, 0)).save(rgba_empty)

        for p in (rgb_p, rgba_full, rgba_empty):
            out = json.loads(analyze_image_mod.analyze_image(str(p), project_root=str(tmp_path)))
            assert out["status"] == "success"
            assert out["subject_bounds"] is None
            assert out["boxes_source"] == "none"
            assert out["objects_count"] == 0
            assert "objects" not in out
        assert list(tmp_path.rglob("*.seed")) == []

    def test_data_uri_and_base64_rgba_preserve_alpha(self, tmp_path):
        import base64
        import io
        from yolkmcp_studio.core.image_io import resolve_image_input

        arr = np.zeros((100, 100, 4), dtype=np.uint8)
        arr[20:80, 30:70] = [200, 80, 40, 255]
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        png_bytes = buf.getvalue()
        b64 = base64.b64encode(png_bytes).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"

        # resolve_image_input defaults to RGB and preserves RGBA when preserve_alpha=True
        for raw_in in (data_uri, b64, png_bytes):
            assert resolve_image_input(raw_in).mode == "RGB"
            assert resolve_image_input(raw_in, preserve_alpha=True).mode == "RGBA"

        # Uniformly-255 RGBA flattens to RGB even with preserve_alpha=True (no real transparency)
        opaque_rgba = Image.new("RGBA", (16, 16), (120, 80, 40, 255))
        assert resolve_image_input(opaque_rgba, preserve_alpha=True).mode == "RGB"

        # analyze_image preserves alpha through data URI input without touching disk
        out = json.loads(analyze_image_mod.analyze_image(data_uri, project_root=str(tmp_path)))
        assert out["status"] == "success"
        assert out["boxes_source"] == "alpha_mask"
        assert out["objects_count"] == 1
        assert out["subject_bounds"]["box"] == [20, 30, 79, 69]
        assert list(tmp_path.rglob("*.seed")) == []

    def test_analyze_image_compact_output_includes_objects_only_when_multiple(self, tmp_path):
        """V4.1 compact output omits duplicate boxes_sidecar and emits 'objects' only when objects_count > 1."""
        arr = np.zeros((100, 120, 4), dtype=np.uint8)
        # Two disconnected opaque alpha islands
        arr[10:50, 10:40] = [220, 40, 40, 255]
        arr[55:90, 70:110] = [40, 180, 220, 255]
        p = tmp_path / "two_objs.png"
        Image.fromarray(arr, mode="RGBA").save(p)

        out = json.loads(analyze_image_mod.analyze_image(str(p), project_root=str(tmp_path)))
        assert out["status"] == "success"
        assert "boxes_sidecar" not in out
        assert out["boxes_source"] == "alpha_mask"
        assert out["objects_count"] == 2
        assert "objects" in out and len(out["objects"]) == 2



ENTRY_OK = {
    "status": {"status_str": "success", "completed": True, "messages": []},
    "prompt": [0, "1", {
        "13": {"class_type": "PrimitiveStringMultiline",
               "inputs": {"value": "a strict ninety-degree profile"}},
        "5": {"class_type": "KSampler",
              "inputs": {"seed": 424242, "steps": 10, "cfg": 1,
                         "positive": ["17", 0], "latent_image": ["33", 0]}},
        "31": {"class_type": "Krea2EditModelPatch",
               "inputs": {"ref_boost": 0.75, "fit_mode": "fit"}},
        "17": {"class_type": "ConditioningKrea2Rebalance",
               "inputs": {"multiplier": 3.0}},
        "18": {"class_type": "LoadImage", "inputs": {"image": "abc_ref.png"}},
    }],
    "outputs": {"32": {"images": [{"filename": "char_x_face_side.png"}]}},
}

ENTRY_ERROR = {
    "status": {
        "status_str": "error",
        "completed": False,
        "messages": [["execution_error", {
            "node_id": "20", "node_type": "Krea2EditRebalance",
            "exception_message": "something went wrong in the encoder"}]],
    },
    "prompt": [0, "1", {}],
    "outputs": {},
}


class TestComfyuiHistory:
    def test_reports_submitted_graph_values(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            comfyui_client, "recent_history",
            lambda limit: [("pid-1", ENTRY_OK)])
        out = json.loads(history_mod.comfyui_history())
        assert out["status"] == "success"
        run = out["runs"][0]
        assert run["status"] == "success"
        assert run["graph"]["5"]["inputs"]["seed"] == "424242"
        assert run["graph"]["13"]["inputs"]["value"] == "a strict ninety-degree profile"
        assert run["graph"]["31"]["inputs"]["ref_boost"] == "0.75"
        assert run["graph"]["18"]["inputs"]["image"] == "abc_ref.png"
        assert run["outputs"] == ["char_x_face_side.png"]

    def test_reports_execution_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            comfyui_client, "recent_history",
            lambda limit: [("pid-2", ENTRY_ERROR)])
        run = json.loads(
            history_mod.comfyui_history())["runs"][0]
        assert run["status"] == "error"
        assert run["error"]["node_type"] == "Krea2EditRebalance"
        assert "encoder" in run["error"]["exception"]

    def test_long_values_truncated(self, monkeypatch, tmp_path):
        long_prompt = "x" * (history_mod.MAX_VALUE_CHARS + 50)
        entry = json.loads(json.dumps(ENTRY_OK))
        entry["prompt"][2]["13"]["inputs"]["value"] = long_prompt
        monkeypatch.setattr(
            comfyui_client, "recent_history", lambda limit: [("pid", entry)])
        run = json.loads(
            history_mod.comfyui_history())["runs"][0]
        value = run["graph"]["13"]["inputs"]["value"]
        assert len(value) <= history_mod.MAX_VALUE_CHARS + 1
        assert value.endswith("…")

    def test_server_down_returns_error_string(self, monkeypatch, tmp_path):
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)
        out = history_mod.comfyui_history()
        assert out.startswith("Error: ComfyUI is not reachable")

    def test_limit_passed_through(self, monkeypatch, tmp_path):
        seen = {}

        def fake(limit):
            seen["limit"] = limit
            return []

        monkeypatch.setattr(comfyui_client, "recent_history", fake)
        history_mod.comfyui_history(limit=3)
        assert seen["limit"] == 3


class _MockPoint:
    def __init__(self, x, y, z=0.0, visibility=0.9):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def _pair_at_turntable_deg(
    deg: float,
    y: float,
    z_scale: float = 0.65,
    span: float = 0.2,
    visibility: float = 0.9,
):
    """Build (p_left, p_right) landmarks whose calc_damped_yaw -> yaw_to_turntable_deg equals deg."""
    rad = math.radians(-deg)
    dx = span * math.cos(rad)
    dz_damped = 0.0 if deg % 180.0 == 0.0 else span * math.sin(rad)
    dz = dz_damped / z_scale
    p_left = _MockPoint(0.5 + 0.5 * dx, y, z=0.5 * dz, visibility=visibility)
    p_right = _MockPoint(0.5 - 0.5 * dx, y, z=-0.5 * dz, visibility=visibility)
    return p_left, p_right


def _make_pose_landmarks(
    shoulder_deg: float | None = 0.0,
    hip_deg: float | None = 0.0,
    head_deg: float | None = 0.0,
    nose_y: float = 0.18,
    nose_vis: float = 0.9,
    eye_ys: tuple[float, float] = (0.17, 0.19),
    shoulder_y: float = 0.35,
    hip_y: float = 0.55,
    ankle_y: float | None = 0.85,
    foot_y: float | None = 0.92,
    z_scale: float = 0.65,
):
    """Build a 33-landmark pose array with exact target compass degrees per axis."""
    lm = [_MockPoint(0.5, 0.5, visibility=0.1) for _ in range(33)]
    lm[0] = _MockPoint(0.5, nose_y, visibility=nose_vis)
    lm[2] = _MockPoint(0.54, eye_ys[0], visibility=0.9)
    lm[5] = _MockPoint(0.46, eye_ys[1], visibility=0.9)
    if head_deg is not None:
        lm[7], lm[8] = _pair_at_turntable_deg(head_deg, y=nose_y, z_scale=z_scale)
    if shoulder_deg is not None:
        lm[11], lm[12] = _pair_at_turntable_deg(shoulder_deg, y=shoulder_y, z_scale=z_scale)
    if hip_deg is not None:
        lm[23], lm[24] = _pair_at_turntable_deg(hip_deg, y=hip_y, z_scale=z_scale)
    if ankle_y is not None:
        lm[27] = _MockPoint(0.45, ankle_y, visibility=0.9)
        lm[28] = _MockPoint(0.55, ankle_y, visibility=0.9)
    if foot_y is not None:
        lm[31] = _MockPoint(0.45, foot_y, visibility=0.9)
        lm[32] = _MockPoint(0.55, foot_y, visibility=0.9)
    return lm


_LEGACY_POSE_KEYS = (
    "orientation",
    "framing",
    "framing_type",
    "weights",
    "head_in_frame",
    "feet_in_frame",
    "face_in_frame",
    "face_visible",
    "head_top_y_normalized",
    "eye_line_y_normalized",
)


class TestAnalyzePose:
    def test_missing_image_returns_clean_file_not_found(self, tmp_path):
        out = pose_mod.analyze_pose(
            str(tmp_path / "nonexistent.png"), project_root=str(tmp_path))
        assert out.startswith("Error: Image resolution failed:")
        assert "Image file not found" in out

    def test_flat_image_returns_no_landmarks_with_honest_schema(self, tmp_path):
        from yolkmcp_studio.core.pose_detector import DEFAULT_Z_SCALE

        p = _write_image(tmp_path / "blank.png", _flat(128, size=(128, 128)))
        out = json.loads(pose_mod.analyze_pose(
            str(p), project_root=str(tmp_path)))
        assert out["status"] == "success"
        assert out["landmarks_detected"] is False
        assert out["subjects_detected"] == 0
        assert out["landmarks_count"] == 0
        assert out["yunet_faces"] == 0
        assert out["landmarks"] == {
            "nose_y": None,
            "nose_visibility": None,
            "eye_line_y": None,
            "shoulder_y": None,
            "hip_y": None,
            "feet_y": None,
            "body_span_y": None,
        }
        assert out["angles"] == {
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
        }
        for legacy_key in _LEGACY_POSE_KEYS:
            assert legacy_key not in out

    def test_small_image_reports_none_yunet_faces_and_valid_schema(self, tmp_path):
        # < 100px image: YuNet returns None (never True/False), schema stays intact
        p = _write_image(tmp_path / "tiny.png", _gradient(size=(64, 64)))
        out = json.loads(pose_mod.analyze_pose(
            str(p), project_root=str(tmp_path)))
        assert out["status"] == "success"
        assert set(out.keys()) >= {
            "status",
            "landmarks_detected",
            "subjects_detected",
            "landmarks_count",
            "yunet_faces",
            "landmarks",
            "angles",
        }
        assert out["yunet_faces"] is None
        for legacy_key in _LEGACY_POSE_KEYS:
            assert legacy_key not in out

    def test_full_body_measurement_schema_and_shoulder_source(self, tmp_path, monkeypatch):
        # Full body with hips visible: shoulders at 60 deg, hips at 60 deg, head turned to 270 deg.
        # turntable_source must select "shoulders" while exposing both shoulder & head angles.
        mock_landmarks = _make_pose_landmarks(
            shoulder_deg=60.0,
            hip_deg=60.0,
            head_deg=270.0,
            nose_y=0.041,
            nose_vis=0.9,
            eye_ys=(0.03, 0.04),
            shoulder_y=0.2,
            hip_y=0.5,
            ankle_y=0.9,
            foot_y=0.95,
        )

        class _MockResult:
            pose_landmarks = [mock_landmarks]

        class _MockDetector:
            def detect(self, mp_img):
                return _MockResult()

        monkeypatch.setattr(pose_detector, "get_pose_detector", lambda: _MockDetector())
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 1)

        p = _write_image(tmp_path / "full_body.png", _gradient(size=(128, 128)))
        out = json.loads(pose_mod.analyze_pose(
            str(p), project_root=str(tmp_path)))
        assert out["status"] == "success"
        assert out["landmarks_detected"] is True
        assert out["subjects_detected"] == 1
        assert out["landmarks_count"] == 33
        assert out["yunet_faces"] == 1
        assert "poses" not in out

        lm = out["landmarks"]
        assert lm["nose_y"] == pytest.approx(0.041, abs=1e-4)
        assert lm["nose_visibility"] == pytest.approx(0.9, abs=1e-3)
        assert lm["eye_line_y"] == pytest.approx(0.035, abs=1e-4)
        assert lm["shoulder_y"] == pytest.approx(0.2, abs=1e-4)
        assert lm["hip_y"] == pytest.approx(0.5, abs=1e-4)
        assert lm["feet_y"] == pytest.approx(0.95, abs=1e-4)
        assert lm["body_span_y"] == pytest.approx(0.909, abs=1e-4)

        ang = out["angles"]
        assert ang["z_scale"] == 0.65
        assert ang["shoulder_yaw_degrees"] == pytest.approx(-60.0, abs=0.5)
        assert ang["hip_yaw_degrees"] == pytest.approx(-60.0, abs=0.5)
        assert ang["head_yaw_degrees"] == pytest.approx(90.0, abs=0.5)
        assert ang["shoulder_turntable_deg"] == pytest.approx(60.0, abs=0.5)
        assert ang["hip_turntable_deg"] == pytest.approx(60.0, abs=0.5)
        assert ang["head_turntable_deg"] == pytest.approx(270.0, abs=0.5)
        assert ang["pitch_deg"] == 0.0
        assert ang["estimated_turntable_deg"] == pytest.approx(60.0, abs=0.5)
        assert ang["turntable_source"] == "shoulders"

        for legacy_key in _LEGACY_POSE_KEYS:
            assert legacy_key not in out

    def test_close_up_without_hips_selects_head_turntable_source(self, tmp_path, monkeypatch):
        # Close-up (no hips): shoulders square (0 deg), head turned right (yaw +90 -> 270 deg).
        mock_landmarks = _make_pose_landmarks(
            shoulder_deg=0.0,
            hip_deg=None,
            head_deg=270.0,
            nose_y=0.30,
            shoulder_y=0.60,
            ankle_y=None,
            foot_y=None,
        )

        class _MockResult:
            pose_landmarks = [mock_landmarks]

        class _MockDetector:
            def detect(self, mp_img):
                return _MockResult()

        monkeypatch.setattr(pose_detector, "get_pose_detector", lambda: _MockDetector())
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 1)

        p = _write_image(tmp_path / "head_turn.png", _gradient(size=(128, 128)))
        out = json.loads(pose_mod.analyze_pose(
            str(p), project_root=str(tmp_path)))
        assert out["landmarks"]["hip_y"] is None
        assert out["landmarks"]["feet_y"] is None
        assert out["landmarks"]["body_span_y"] is None
        assert out["angles"]["hip_yaw_degrees"] is None
        assert out["angles"]["hip_turntable_deg"] is None
        assert out["angles"]["shoulder_turntable_deg"] == 0.0
        assert out["angles"]["head_yaw_degrees"] == pytest.approx(90.0, abs=0.5)
        assert out["angles"]["head_turntable_deg"] == pytest.approx(270.0, abs=0.5)
        assert out["angles"]["estimated_turntable_deg"] == pytest.approx(270.0, abs=0.5)
        assert out["angles"]["turntable_source"] == "head"

    def test_multi_subject_returns_poses_list(self, tmp_path, monkeypatch):
        lm0 = _make_pose_landmarks(shoulder_deg=60.0, hip_deg=60.0, head_deg=60.0)
        lm1 = _make_pose_landmarks(shoulder_deg=300.0, hip_deg=300.0, head_deg=300.0)

        class _MockResult:
            pose_landmarks = [lm0, lm1]

        class _MockDetector:
            def detect(self, mp_img):
                return _MockResult()

        monkeypatch.setattr(pose_detector, "get_pose_detector", lambda: _MockDetector())
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 2)

        p = _write_image(tmp_path / "two_people.png", _gradient(size=(128, 128)))
        out = json.loads(pose_mod.analyze_pose(str(p), project_root=str(tmp_path)))
        assert out["subjects_detected"] == 2
        assert out["yunet_faces"] == 2
        assert len(out["poses"]) == 2
        assert out["poses"][0]["id"] == 0
        assert out["poses"][1]["id"] == 1
        assert out["poses"][0]["angles"]["estimated_turntable_deg"] == pytest.approx(60.0, abs=0.5)
        assert out["poses"][1]["angles"]["estimated_turntable_deg"] == pytest.approx(300.0, abs=0.5)
        assert out["angles"] == out["poses"][0]["angles"]
        assert out["landmarks"] == out["poses"][0]["landmarks"]

    def test_analyze_pose_and_analyze_image_are_strictly_readonly(self, tmp_path, monkeypatch):
        """Calling analyze_pose and analyze_image on input/ref.png creates ZERO .seed files on disk."""
        lm = _make_pose_landmarks(shoulder_deg=60.0, hip_deg=60.0, head_deg=60.0)

        class _MockResult:
            pose_landmarks = [lm]

        class _MockDetector:
            def detect(self, mp_img):
                return _MockResult()

        monkeypatch.setattr(pose_detector, "get_pose_detector", lambda: _MockDetector())
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 1)

        input_dir = tmp_path / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        arr = np.full((128, 128, 3), 128, dtype=np.uint8)
        arr[20:108, 32:96] = [210, 60, 50]
        ref_path = _write_image(input_dir / "ref.png", arr)

        img_out = json.loads(analyze_image_mod.analyze_image("input/ref.png", project_root=str(tmp_path)))
        pose_out = json.loads(pose_mod.analyze_pose("input/ref.png", project_root=str(tmp_path)))

        assert img_out["status"] == "success"
        assert img_out["boxes_source"] == "none"
        assert img_out["subject_bounds"] is None
        assert pose_out["status"] == "success"
        assert pose_out["landmarks_detected"] is True
        assert list(tmp_path.rglob("*.seed")) == []
        assert not ref_path.with_suffix(".seed").exists()

        # RGBA cutout analysis is also strictly read-only
        rgba_arr = np.zeros((100, 100, 4), dtype=np.uint8)
        rgba_arr[20:80, 25:75] = [210, 60, 50, 255]
        Image.fromarray(rgba_arr, mode="RGBA").save(input_dir / "cutout.png")
        rgba_out = json.loads(analyze_image_mod.analyze_image("input/cutout.png", project_root=str(tmp_path)))
        assert rgba_out["boxes_source"] == "alpha_mask"
        assert list(tmp_path.rglob("*.seed")) == []

        # Existing .seed sidecars must also never be modified by either read-only tool
        existing_seed = ref_path.with_suffix(".seed")
        original_text = json.dumps({"seed": 4242, "engine": "comfyui"})
        existing_seed.write_text(original_text, encoding="utf-8")

        analyze_image_mod.analyze_image("input/ref.png", project_root=str(tmp_path))
        pose_mod.analyze_pose("input/ref.png", project_root=str(tmp_path))
        assert existing_seed.read_text(encoding="utf-8") == original_text


def test_detect_faces_count_contracts(monkeypatch):
    """detect_faces_count returns None on <100px or YuNet failure (never True), 0 on blank >=100px, int on detections."""
    from yolkmcp_studio.core import pose_detector

    # Small / invalid inputs -> None (strictly None, never bool)
    for bad_img in (
        None,
        np.zeros((64,), dtype=np.uint8),
        np.full((64, 64, 3), 128, dtype=np.uint8),
        np.full((99, 120, 3), 128, dtype=np.uint8),
        np.full((120, 99, 3), 128, dtype=np.uint8),
    ):
        res = pose_detector.detect_faces_count(bad_img)
        assert res is None

    # Blank >=100px image -> 0 (exact int 0)
    blank_res = pose_detector.detect_faces_count(np.full((128, 128, 3), 128, dtype=np.uint8))
    assert blank_res == 0
    assert type(blank_res) is int

    # YuNet runtime failure -> None (NEVER True)
    class _BrokenYuNet:
        def setInputSize(self, _size):
            raise RuntimeError("yunet failure")

    monkeypatch.setattr(pose_detector, "_yunet", _BrokenYuNet())
    fail_res = pose_detector.detect_faces_count(np.full((128, 128, 3), 128, dtype=np.uint8))
    assert fail_res is None
    assert fail_res is not True

    # YuNet initialization failure when _yunet is None -> None (NEVER True)
    monkeypatch.setattr(pose_detector, "_yunet", None)
    monkeypatch.setattr(pose_detector, "ensure_model", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline")))
    init_fail_res = pose_detector.detect_faces_count(np.full((128, 128, 3), 128, dtype=np.uint8))
    assert init_fail_res is None
    assert init_fail_res is not True

    # YuNet returning 2 face rows -> int 2
    class _TwoFacesYuNet:
        def setInputSize(self, _size):
            pass

        def detect(self, _bgr):
            return 1, np.zeros((2, 15), dtype=np.float32)

    monkeypatch.setattr(pose_detector, "_yunet", _TwoFacesYuNet())
    count_res = pose_detector.detect_faces_count(np.full((128, 128, 3), 128, dtype=np.uint8))
    assert count_res == 2
    assert type(count_res) is int


def test_extract_primary_face_geometry_and_analyze_pose_integration(monkeypatch):
    from PIL import Image
    from yolkmcp_studio.core import pose_detector

    assert pose_detector.extract_primary_face_geometry(None, 512, 512) is None
    assert pose_detector.extract_primary_face_geometry(np.empty((0, 15), dtype=np.float32), 512, 512) is None

    # Small background face + larger primary face
    rows = np.array(
        [
            [10, 10, 40, 40, 20, 22, 36, 22, 28, 30, 22, 36, 34, 36, 0.9],
            [100, 80, 200, 240, 160, 160, 240, 160, 200, 205, 170, 245, 230, 245, 0.98],
        ],
        dtype=np.float32,
    )
    geom = pose_detector.extract_primary_face_geometry(rows, 500, 400)
    assert geom == {
        "bbox_px": [100, 80, 300, 320],
        "eye_center_xy": [200.0, 160.0],
        "eye_center_norm": [0.4, 0.4],
        "interpupil_px": 80.0,
    }

    class _DummyDet:
        def detect(self, _mp_image):
            return type("Res", (), {"pose_landmarks": []})()

    class _DummyYuNet:
        def setInputSize(self, _size):
            pass

        def detect(self, _bgr):
            return 1, rows[1:2]

    monkeypatch.setattr(pose_detector, "get_pose_detector", lambda: _DummyDet())
    monkeypatch.setattr(pose_detector, "_yunet", _DummyYuNet())
    monkeypatch.setattr(pose_detector, "detect_faces_count", pose_detector._DEFAULT_DETECT_FACES_COUNT)
    res = pose_detector.analyze_pose_image(Image.new("RGB", (500, 400), (128, 128, 128)))
    assert res["yunet_faces"] == 1
    assert res["face_geometry"] == geom


@pytest.mark.parametrize(
    "yaw, expected_deg",
    [
        (None, None),
        (0.0, 0.0),
        (0.01, 0.0),
        (-60.0, 60.0),
        (-90.0, 90.0),
        (-135.0, 135.0),
        (180.0, 180.0),
        (-180.0, 180.0),
        (135.0, 225.0),
        (90.0, 270.0),
        (60.0, 300.0),
    ],
)
def test_yaw_to_turntable_deg_continuous_compass(yaw, expected_deg):
    from yolkmcp_studio.core.pose_detector import yaw_to_turntable_deg

    assert yaw_to_turntable_deg(yaw) == expected_deg


@pytest.mark.parametrize("target_deg", [0.0, 60.0, 135.0, 180.0, 225.0, 300.0])
def test_evaluate_landmark_pose_continuous_compass_all_quadrants(target_deg):
    """evaluate_landmark_pose preserves continuous 0..360 deg across all quadrants with ZERO 180-deg clamping."""
    from yolkmcp_studio.core.pose_detector import evaluate_landmark_pose

    lm = _make_pose_landmarks(
        shoulder_deg=target_deg,
        hip_deg=target_deg,
        head_deg=target_deg,
        eye_ys=(0.17, 0.19),
    )

    res_with_face = evaluate_landmark_pose(lm, yunet_faces=1)
    assert res_with_face["yunet_faces"] == 1
    assert res_with_face["landmarks"]["eye_line_y"] == pytest.approx(0.18, abs=1e-4)
    assert res_with_face["angles"]["shoulder_turntable_deg"] == pytest.approx(target_deg, abs=0.5)
    assert res_with_face["angles"]["hip_turntable_deg"] == pytest.approx(target_deg, abs=0.5)
    assert res_with_face["angles"]["head_turntable_deg"] == pytest.approx(target_deg, abs=0.5)
    assert res_with_face["angles"]["estimated_turntable_deg"] == pytest.approx(target_deg, abs=0.5)
    assert res_with_face["angles"]["turntable_source"] == "shoulders"

    # Even with yunet_faces=0 (e.g. rear 3/4 at 135 deg or 225 deg), compass angle is NOT clamped to 180.0 deg,
    # while eye_line_y is suppressed to None.
    res_no_face = evaluate_landmark_pose(lm, yunet_faces=0)
    assert res_no_face["yunet_faces"] == 0
    assert res_no_face["landmarks"]["eye_line_y"] is None
    assert res_no_face["angles"]["shoulder_turntable_deg"] == pytest.approx(target_deg, abs=0.5)
    assert res_no_face["angles"]["estimated_turntable_deg"] == pytest.approx(target_deg, abs=0.5)
    if target_deg in (135.0, 225.0):
        assert res_no_face["angles"]["estimated_turntable_deg"] != 180.0

    # When yunet_faces is None (e.g. <100px or YuNet error), eye_line_y stays measured (not suppressed)
    res_unknown_face = evaluate_landmark_pose(lm, yunet_faces=None)
    assert res_unknown_face["yunet_faces"] is None
    assert res_unknown_face["landmarks"]["eye_line_y"] == pytest.approx(0.18, abs=1e-4)


def test_evaluate_landmark_pose_turntable_source_and_visibility_edge_cases():
    """Verify turntable_source priority (full-body vs close-up) and low-visibility landmark handling."""
    from yolkmcp_studio.core.pose_detector import evaluate_landmark_pose

    # 1. Full body with hips: selects "shoulders" even when head is turned differently; exposes all 3 axes
    fb = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=60.0, hip_deg=75.0, head_deg=300.0),
        yunet_faces=1,
    )
    assert fb["angles"]["turntable_source"] == "shoulders"
    assert fb["angles"]["estimated_turntable_deg"] == pytest.approx(60.0, abs=0.5)
    assert fb["angles"]["shoulder_turntable_deg"] == pytest.approx(60.0, abs=0.5)
    assert fb["angles"]["hip_turntable_deg"] == pytest.approx(75.0, abs=0.5)
    assert fb["angles"]["head_turntable_deg"] == pytest.approx(300.0, abs=0.5)

    # 2. Full body with hips visible but shoulders occluded: falls back to "hips"
    fb_no_sh = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=None, hip_deg=225.0, head_deg=300.0),
        yunet_faces=0,
    )
    assert fb_no_sh["angles"]["turntable_source"] == "hips"
    assert fb_no_sh["angles"]["estimated_turntable_deg"] == pytest.approx(225.0, abs=0.5)
    assert fb_no_sh["angles"]["shoulder_turntable_deg"] is None

    # 3. Close-up without hips: selects "head" over shoulders while still exposing shoulder_turntable_deg
    cu = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=0.0, hip_deg=None, head_deg=300.0, ankle_y=None, foot_y=None),
        yunet_faces=1,
    )
    assert cu["angles"]["turntable_source"] == "head"
    assert cu["angles"]["estimated_turntable_deg"] == pytest.approx(300.0, abs=0.5)
    assert cu["angles"]["head_turntable_deg"] == pytest.approx(300.0, abs=0.5)
    assert cu["angles"]["shoulder_turntable_deg"] == 0.0
    assert cu["angles"]["hip_turntable_deg"] is None

    # 4. Close-up without hips or ears: falls back to "shoulders", pitch_deg is None
    cu_no_ears = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=135.0, hip_deg=None, head_deg=None, ankle_y=None, foot_y=None),
        yunet_faces=0,
    )
    assert cu_no_ears["angles"]["turntable_source"] == "shoulders"
    assert cu_no_ears["angles"]["estimated_turntable_deg"] == pytest.approx(135.0, abs=0.5)
    assert cu_no_ears["angles"]["pitch_deg"] is None

    # 5. Low nose visibility: nose_y and body_span_y are None, nose_visibility kept, angle NOT clamped to 180
    low_nose = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=135.0, hip_deg=135.0, head_deg=135.0, nose_vis=0.1),
        yunet_faces=0,
    )
    assert low_nose["landmarks"]["nose_y"] is None
    assert low_nose["landmarks"]["nose_visibility"] == 0.1
    assert low_nose["landmarks"]["body_span_y"] is None
    assert low_nose["angles"]["estimated_turntable_deg"] == pytest.approx(135.0, abs=0.5)

    # 6. Upper-body rear (yunet_faces=0, hip_deg=None) with both shoulders & head visible:
    # selects "shoulders" and emits additive note.
    rear_ub = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=140.0, hip_deg=None, head_deg=180.0, ankle_y=None, foot_y=None),
        yunet_faces=0,
    )
    assert rear_ub["angles"]["turntable_source"] == "shoulders"
    assert rear_ub["angles"]["estimated_turntable_deg"] == pytest.approx(140.0, abs=0.5)
    assert rear_ub["note"] == (
        "upper_body_rear: yaw estimated from shoulder span; "
        "pair with visual check or compare_images on opposite views"
    )
    assert "note" not in fb
    assert "note" not in cu

    # 6b. Upper-body rear with YuNet firing (yunet_faces=1) and head/shoulder divergence >= 25 deg
    rear_spread = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=233.7, hip_deg=None, head_deg=262.6, ankle_y=None, foot_y=None),
        yunet_faces=1,
    )
    assert rear_spread["angles"]["turntable_source"] == "head"
    assert "upper_body_rear_spread" in rear_spread["note"]

    # Coherent rear close-up (spread 21.3 deg < 25 deg) stays clean (no note)
    rear_ok = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=219.7, hip_deg=None, head_deg=241.0, ankle_y=None, foot_y=None),
        yunet_faces=1,
    )
    assert "note" not in rear_ok

    # 7. No visible symmetrical landmark pairs -> estimated_turntable_deg & turntable_source are None
    empty = evaluate_landmark_pose(
        _make_pose_landmarks(shoulder_deg=None, hip_deg=None, head_deg=None, ankle_y=None, foot_y=None),
        yunet_faces=0,
    )
    assert empty["angles"]["estimated_turntable_deg"] is None
    assert empty["angles"]["turntable_source"] is None
    assert empty["angles"]["pitch_deg"] is None
    assert "note" not in empty


class TestCalculateNcc:
    def test_identical_inputs(self):
        from yolkmcp_studio.core.image_transform_ops import calculate_ncc

        arr = np.linspace(0, 255, 100, dtype=np.uint8).reshape((10, 10))
        assert calculate_ncc(arr, arr) == 1.0

        im = Image.fromarray(arr)
        assert calculate_ncc(im, im) == 1.0

    def test_orthogonal_inputs(self):
        from yolkmcp_studio.core.image_transform_ops import calculate_ncc

        ramp_h = np.tile(np.linspace(0, 255, 20), (20, 1))
        ramp_v = np.tile(np.linspace(0, 255, 20).reshape(-1, 1), (1, 20))
        score = calculate_ncc(ramp_h, ramp_v)
        assert score is not None
        assert abs(score) < 0.1

    def test_flat_and_invalid_inputs(self):
        from yolkmcp_studio.core.image_transform_ops import calculate_ncc

        flat = np.full((10, 10), 128, dtype=np.uint8)
        varied = np.arange(100, dtype=np.uint8).reshape((10, 10))
        # Flat array has std = 0 -> None
        assert calculate_ncc(flat, varied) is None
        assert calculate_ncc(flat, flat) is None
        # None inputs or mismatched shapes
        assert calculate_ncc(None, varied) is None
        assert calculate_ncc(varied, None) is None
        mismatched = np.arange(50, dtype=np.uint8).reshape((5, 10))
        assert calculate_ncc(varied, mismatched) is None


class TestAnalyzePoseTargetDeg:
    @pytest.mark.parametrize(
        ("measured", "target", "expected"),
        [
            (135.0, 135.0, 0.0),
            (112.5, 135.0, -22.5),
            (160.0, 135.0, 25.0),
            (5.0, 355.0, 10.0),
            (355.0, 5.0, -10.0),
            (180.0, 0.0, 180.0),
            (0.0, 180.0, 180.0),
            (None, 135.0, None),
            (135.0, None, None),
        ],
    )
    def test_compute_turntable_delta_deg(self, measured, target, expected):
        assert pose_detector.compute_turntable_delta_deg(measured, target) == expected

    def test_analyze_pose_tool_target_deg_and_validation(self, tmp_path, monkeypatch):
        img_path = tmp_path / "p.png"
        Image.new("RGB", (64, 64), (120, 120, 120)).save(img_path)

        monkeypatch.setattr(
            pose_detector,
            "get_pose_detector",
            lambda: type("_D", (), {"detect": lambda _self, _mp: type("_R", (), {"pose_landmarks": [_make_pose_landmarks(shoulder_deg=115.0, hip_deg=115.0, head_deg=115.0)]})()})(),
        )
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 1)

        base = json.loads(pose_mod.analyze_pose(str(img_path), project_root=str(tmp_path)))
        assert "target_deg" not in base["angles"]
        assert "delta_deg" not in base["angles"]

        targeted = json.loads(pose_mod.analyze_pose(str(img_path), project_root=str(tmp_path), target_deg=135.0))
        assert targeted["angles"]["target_deg"] == 135.0
        assert targeted["angles"]["delta_deg"] == pytest.approx(
            pose_detector.compute_turntable_delta_deg(targeted["angles"]["estimated_turntable_deg"], 135.0),
            abs=0.01,
        )

        # No landmarks detected -> delta_deg is None when target_deg is passed
        monkeypatch.setattr(
            pose_detector,
            "get_pose_detector",
            lambda: type("_D", (), {"detect": lambda _self, _mp: type("_R", (), {"pose_landmarks": []})()})(),
        )
        empty = json.loads(pose_mod.analyze_pose(str(img_path), project_root=str(tmp_path), target_deg=365.0))
        assert empty["angles"]["target_deg"] == 5.0
        assert empty["angles"]["delta_deg"] is None

        # Non-finite target_deg rejected loudly
        assert pose_mod.analyze_pose(str(img_path), project_root=str(tmp_path), target_deg=float("nan")).startswith("Error:")
        assert pose_mod.analyze_pose(str(img_path), project_root=str(tmp_path), target_deg=float("inf")).startswith("Error:")

    def test_analyze_image_and_pose_persist_qa_into_existing_wip_seed(self, tmp_path, monkeypatch):
        from yolkmcp.core.io_manager import read_seed_sidecar, sidecar_path, write_seed_sidecar_json

        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        img_path = wip / "char_qa_test.png"
        ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        Image.fromarray(np.stack([ramp, ramp, ramp], axis=2), mode="RGB").save(img_path)
        write_seed_sidecar_json(img_path, 999, engine="comfyui")

        analyze_image_mod.analyze_image("wip/char_qa_test.png", project_root=str(tmp_path))
        qa_img = read_seed_sidecar(img_path)["qa"]["image"]
        assert "luma" in qa_img and "std" in qa_img and "sharpness" in qa_img

        monkeypatch.setattr(
            pose_detector,
            "get_pose_detector",
            lambda: type("_D", (), {"detect": lambda _self, _mp: type("_R", (), {"pose_landmarks": [_make_pose_landmarks(shoulder_deg=115.0, hip_deg=115.0, head_deg=115.0)]})()})(),
        )
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 1)
        pose_mod.analyze_pose("wip/char_qa_test.png", project_root=str(tmp_path), target_deg=135.0)
        qa_pose = read_seed_sidecar(img_path)["qa"]["pose"]
        assert qa_pose["target_deg"] == 135.0
        assert qa_pose["turntable_source"] == "shoulders"
        assert "delta_deg" in qa_pose and qa_pose["yunet_faces"] == 1
        assert "note" not in qa_pose

        # Upper-body rear (yunet_faces=0, no hips) records turntable_source + note in qa.pose
        monkeypatch.setattr(
            pose_detector,
            "get_pose_detector",
            lambda: type("_D", (), {"detect": lambda _self, _mp: type("_R", (), {"pose_landmarks": [_make_pose_landmarks(shoulder_deg=140.0, hip_deg=None, head_deg=180.0, ankle_y=None, foot_y=None)]})()})(),
        )
        monkeypatch.setattr(pose_detector, "detect_faces_count", lambda _arr: 0)
        pose_res = json.loads(pose_mod.analyze_pose("wip/char_qa_test.png", project_root=str(tmp_path)))
        assert pose_res["angles"]["turntable_source"] == "shoulders"
        assert "upper_body_rear" in pose_res["note"]
        qa_rear = read_seed_sidecar(img_path)["qa"]["pose"]
        assert qa_rear["turntable_source"] == "shoulders"
        assert qa_rear["note"] == pose_res["note"]

        # Image without existing .seed is left untouched
        no_sc = wip / "no_seed.png"
        Image.new("RGB", (32, 32), (80, 80, 80)).save(no_sc)
        analyze_image_mod.analyze_image("wip/no_seed.png", project_root=str(tmp_path))
        assert not sidecar_path(no_sc).exists()

