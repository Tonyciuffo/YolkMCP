"""Unit tests for yolkmcp_studio.core.bbox_utils: pure in-memory RGBA alpha bounding boxes,
contact baseline measurement, symbolic RGBA crop selectors, and import/read-only isolation.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolkmcp_studio.core import bbox_utils
from yolkmcp_studio.core.bbox_utils import (
    extract_image_boxes,
    format_subject_bounds,
    measure_alpha_boxes,
    parse_box_coords,
    parse_box_to_px,
    resolve_crop_box_selector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _save_rgba(path: Path, boxes: list[tuple[int, int, int, int]], size=(100, 100)) -> Path:
    """Create an RGBA cutout PNG with opaque red rectangles at each (l, t, r, b)."""
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    for l, t, r, b in boxes:
        arr[t:b, l:r] = [220, 40, 40, 255]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGBA").save(path)
    return path


def _save_palette_png(path: Path, size=(100, 100), box=(30, 20, 70, 60), transparent: bool = True) -> Path:
    """Create a palette-mode (P) PNG with or without a transparency index."""
    w, h = size
    l, t, r, b = box
    im = Image.new("P", (w, h), 0)
    im.putpalette([128, 128, 128, 220, 40, 40] + [0] * (254 * 3))
    for y in range(t, b):
        for x in range(l, r):
            im.putpixel((x, y), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if transparent:
        im.save(path, transparency=0)
    else:
        im.save(path)
    return path


class TestAlphaBoxes:
    def test_single_component_rgba_and_la_extract_exact_boxes(self, tmp_path):
        rgba_path = _save_rgba(tmp_path / "cutout.png", [(30, 20, 70, 60)], size=(100, 100))
        res = extract_image_boxes(rgba_path)

        assert res["image"] == "cutout.png"
        assert res["width"] == 100
        assert res["height"] == 100
        assert res["source"] == "alpha_mask"
        assert res["primary_subject"] == "subject_0"
        assert len(res["objects"]) == 1

        obj = res["objects"][0]
        assert obj["id"] == "subject_0"
        assert obj["role"] == "primary"
        assert obj["area_px"] == 1600
        assert obj["bbox_px"] == [30, 20, 70, 60]
        assert obj["bbox_norm"] == [0.3, 0.2, 0.7, 0.6]
        assert obj["size_px"] == [40, 40]
        assert obj["ground_y_px"] == 60
        assert obj["contact_y_px"] == 60
        assert obj["margins_px"] == {"left": 30, "top": 20, "right": 30, "bottom": 40}

        # LA mode with transparency also resolves via alpha_mask
        la_arr = np.zeros((100, 100, 2), dtype=np.uint8)
        la_arr[20:60, 30:70] = [200, 255]
        la_path = tmp_path / "cutout_la.png"
        Image.fromarray(la_arr, mode="LA").save(la_path)
        res_la = extract_image_boxes(la_path)
        assert res_la["source"] == "alpha_mask"
        assert res_la["objects"][0]["bbox_px"] == [30, 20, 70, 60]

    def test_multi_component_rgba_sorted_by_area_and_ignores_tiny_specks(self):
        arr = np.zeros((100, 100, 4), dtype=np.uint8)
        arr[65:85, 65:85] = [40, 180, 220, 255]   # 20x20 = 400 px (secondary)
        arr[10:50, 10:50] = [220, 40, 40, 255]    # 40x40 = 1600 px (primary)
        arr[0:5, 0:5] = [255, 255, 255, 255]      # 25 px (< 32 px threshold -> ignored)

        objs = measure_alpha_boxes(Image.fromarray(arr, mode="RGBA"))
        assert len(objs) == 2
        assert objs[0]["id"] == "subject_0"
        assert objs[0]["role"] == "primary"
        assert objs[0]["bbox_px"] == [10, 10, 50, 50]
        assert objs[0]["area_px"] == 1600
        assert objs[1]["id"] == "subject_1"
        assert objs[1]["role"] == "secondary_1"
        assert objs[1]["bbox_px"] == [65, 65, 85, 85]
        assert objs[1]["area_px"] == 400

    def test_contact_y_px_tracks_dark_hard_contact_above_translucent_shadow(self):
        arr = np.zeros((100, 100, 4), dtype=np.uint8)
        # Bright body y=20..71, dark opaque boots y=72..75 (luma=20, alpha=255),
        # soft translucent cast shadow y=76..80 (alpha=80 > ALPHA_THRESHOLD but <= 128).
        arr[20:72, 30:70] = [220, 180, 160, 255]
        arr[72:76, 35:65] = [20, 20, 20, 255]
        arr[76:80, 30:70] = [10, 10, 10, 80]

        objs = measure_alpha_boxes(Image.fromarray(arr, mode="RGBA"))
        assert len(objs) == 1
        assert objs[0]["bbox_px"] == [30, 20, 70, 80]
        assert objs[0]["ground_y_px"] == 80
        assert objs[0]["contact_y_px"] == 75

    def test_palette_png_with_and_without_transparency(self, tmp_path):
        with_t = _save_palette_png(tmp_path / "pal_trans.png", box=(25, 15, 75, 65), transparent=True)
        res_t = extract_image_boxes(with_t)
        assert res_t["source"] == "alpha_mask"
        assert res_t["primary_subject"] == "subject_0"
        assert res_t["objects"][0]["bbox_px"] == [25, 15, 75, 65]

        no_t = _save_palette_png(tmp_path / "pal_opaque.png", box=(25, 15, 75, 65), transparent=False)
        res_o = extract_image_boxes(no_t)
        assert res_o["source"] == "none"
        assert res_o["objects"] == []
        assert res_o["primary_subject"] == ""

    def test_opaque_rgb_uniform_255_rgba_and_empty_alpha_return_none(self, tmp_path):
        # Opaque RGB with contrasting foreground block -> no RGB heuristic, source="none"
        rgb_arr = np.full((100, 100, 3), 128, dtype=np.uint8)
        rgb_arr[25:75, 30:70] = [220, 40, 40]
        rgb_path = tmp_path / "opaque_rgb.png"
        Image.fromarray(rgb_arr, mode="RGB").save(rgb_path)

        # Uniformly-255 RGBA -> no real transparency, source="none"
        rgba_255 = np.full((100, 100, 4), (128, 128, 128, 255), dtype=np.uint8)
        rgba_255[25:75, 30:70] = (220, 40, 40, 255)
        rgba_255_path = tmp_path / "opaque_rgba.png"
        Image.fromarray(rgba_255, mode="RGBA").save(rgba_255_path)

        # Empty alpha=0 RGBA -> source="none"
        empty_path = tmp_path / "empty_alpha.png"
        Image.new("RGBA", (100, 100), (0, 0, 0, 0)).save(empty_path)

        for path in (rgb_path, rgba_255_path, empty_path):
            res = extract_image_boxes(path)
            assert res["source"] == "none"
            assert res["objects"] == []
            assert res["primary_subject"] == ""


class TestResolveCropBoxSelector:
    def test_resolves_rgba_primary_margin_and_secondary_selectors(self, tmp_path):
        img_path = _save_rgba(
            tmp_path / "multi.png",
            [(20, 30, 60, 70), (70, 10, 90, 30)],
            size=(100, 100),
        )
        assert resolve_crop_box_selector("@primary", img_path, 100, 100) == (20.0, 30.0, 60.0, 70.0)
        assert resolve_crop_box_selector("@subject", img_path, 100, 100) == (20.0, 30.0, 60.0, 70.0)
        # 40x40 box + 15% = 6px padding on all sides
        assert resolve_crop_box_selector("@subject+15%", img_path, 100, 100) == (14.0, 24.0, 66.0, 76.0)
        # Margin expansion is allowed outside image boundaries for downstream padding
        assert resolve_crop_box_selector("@primary+50%", img_path, 100, 100) == (0.0, 10.0, 80.0, 90.0)
        assert resolve_crop_box_selector("@subject_1", img_path, 100, 100) == (70.0, 10.0, 90.0, 30.0)
        assert resolve_crop_box_selector("@secondary_1", img_path, 100, 100) == (70.0, 10.0, 90.0, 30.0)

        # Non-symbolic or unknown selectors return None
        assert resolve_crop_box_selector("primary", img_path, 100, 100) is None
        assert resolve_crop_box_selector("@missing", img_path, 100, 100) is None
        assert not img_path.with_suffix(".seed").exists()

    def test_returns_none_on_opaque_rgb_uniform_rgba_and_missing_file(self, tmp_path):
        rgb_arr = np.full((100, 100, 3), 128, dtype=np.uint8)
        rgb_arr[20:60, 20:60] = [220, 40, 40]
        rgb_path = tmp_path / "opaque.png"
        Image.fromarray(rgb_arr, mode="RGB").save(rgb_path)

        opaque_rgba = tmp_path / "opaque_rgba.png"
        Image.new("RGBA", (100, 100), (200, 50, 50, 255)).save(opaque_rgba)

        assert resolve_crop_box_selector("@primary", rgb_path, 100, 100) is None
        assert resolve_crop_box_selector("@primary", opaque_rgba, 100, 100) is None
        assert resolve_crop_box_selector("@primary", tmp_path / "missing.png", 100, 100) is None


class TestIsolationAndReadOnly:
    def test_bbox_utils_never_imports_mediapipe_pose_or_io_manager(self):
        from yolkmcp_studio import STUDIO_PACKAGE_ROOT as PACKAGE_ROOT

        bbox_src = (PACKAGE_ROOT / "core" / "bbox_utils.py").read_text(encoding="utf-8")
        tree = ast.parse(bbox_src)

        forbidden_tokens = ("mediapipe", "pose_detector", "analyze_pose", "io_manager")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(tok in alias.name for tok in forbidden_tokens), (
                        f"Forbidden import in bbox_utils.py: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(tok in mod for tok in forbidden_tokens), (
                    f"Forbidden from-import in bbox_utils.py: {mod}"
                )
                for alias in node.names:
                    assert not any(tok in alias.name for tok in forbidden_tokens), (
                        f"Forbidden imported symbol in bbox_utils.py: {alias.name}"
                    )

        for attr_name, attr_val in vars(bbox_utils).items():
            assert not any(tok in attr_name for tok in forbidden_tokens), (
                f"Forbidden module attribute in bbox_utils: {attr_name}"
            )
            mod_name = getattr(attr_val, "__module__", "") or getattr(attr_val, "__name__", "")
            assert not any(tok in str(mod_name) for tok in forbidden_tokens), (
                f"Forbidden object origin in bbox_utils.{attr_name}: {mod_name}"
            )

    def test_extract_and_resolve_never_write_seed_sidecar(self, tmp_path):
        img_path = _save_rgba(tmp_path / "cutout.png", [(20, 20, 80, 80)])
        assert extract_image_boxes(img_path)["source"] == "alpha_mask"
        assert resolve_crop_box_selector("@primary+10%", img_path, 100, 100) is not None
        assert list(tmp_path.rglob("*.seed")) == []

    def test_only_pose_detector_and_analyze_pose_import_mediapipe(self):
        from yolkmcp_studio import STUDIO_PACKAGE_ROOT as PACKAGE_ROOT

        allowed_owners = {
            "core/pose_detector.py",
            "packs/vision/analyze_pose.py",
        }
        found_owners = set()
        for folder in (PACKAGE_ROOT / "core", PACKAGE_ROOT / "packs"):
            for py_file in sorted(folder.rglob("*.py")):
                rel = py_file.relative_to(PACKAGE_ROOT).as_posix()
                tree = ast.parse(py_file.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if "mediapipe" in alias.name or "pose_detector" in alias.name:
                                found_owners.add(rel)
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        if "mediapipe" in mod or "pose_detector" in mod:
                            found_owners.add(rel)

        assert found_owners == allowed_owners


class TestParseBoxCoordsAndToPx:
    def test_parse_box_coords_accepts_string_tuple_and_list(self):
        assert parse_box_coords("10, 20.5, 100, 200") == (10.0, 20.5, 100.0, 200.0)
        assert parse_box_coords((0.1, 0.2, 0.8, 0.9)) == (0.1, 0.2, 0.8, 0.9)
        assert parse_box_coords([1, 2, 3, 4]) == (1.0, 2.0, 3.0, 4.0)

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "1,2,3",
            "1,2,3,4,5",
            "a,b,c,d",
            "0,0,nan,10",
            "0,0,inf,10",
            (1, 2, 3),
            (True, 0, 10, 10),
            None,
        ],
    )
    def test_parse_box_coords_rejects_malformed(self, bad):
        with pytest.raises(ValueError):
            parse_box_coords(bad)

    def test_parse_box_to_px_normalized_and_pixels_and_clamp(self):
        # Normalized (0..1)
        assert parse_box_to_px("0.25,0.2,0.75,0.8", 200, 100) == (50, 20, 150, 80)
        # Pixel values
        assert parse_box_to_px("10, 15, 110, 65", 200, 100) == (10, 15, 110, 65)
        # Out of bounds preserved when clamp=False, clipped when clamp=True
        assert parse_box_to_px((-10, -5, 220, 120), 200, 100, clamp=False) == (-10, -5, 220, 120)
        assert parse_box_to_px((-10, -5, 220, 120), 200, 100, clamp=True) == (0, 0, 200, 100)

    @pytest.mark.parametrize(
        "box,w,h,clamp",
        [
            ("50,20,50,80", 200, 100, False),
            ("80,20,40,80", 200, 100, False),
            ("250,10,300,50", 200, 100, True),
            ("0,0,1,1", 0, 100, False),
            ("bad", 200, 100, False),
        ],
    )
    def test_parse_box_to_px_rejects_empty_inverted_or_bad_canvas(self, box, w, h, clamp):
        with pytest.raises(ValueError):
            parse_box_to_px(box, w, h, clamp=clamp)

    def test_format_subject_bounds_emits_ltrb_bbox_px_and_bbox_norm(self):
        bounds = format_subject_bounds(ymin=20, xmin=30, ymax=59, xmax=69, w=100, h=100, fg_ratio=0.16)
        assert bounds["box"] == [20, 30, 59, 69]
        assert bounds["bbox_px"] == [30, 20, 70, 60]
        assert bounds["bbox_norm"] == [0.3, 0.2, 0.7, 0.6]

        empty = format_subject_bounds(ymin=0, xmin=0, ymax=0, xmax=0, w=100, h=100, fg_ratio=0.0)
        assert empty["bbox_px"] == [0, 0, 0, 0]
        assert empty["bbox_norm"] == [0.0, 0.0, 0.0, 0.0]
