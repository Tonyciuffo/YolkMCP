"""Characterization tests for render_image_comfyui_removebg: workflow JSON mutation, path
construction and template validation, with the execution engine mocked out (no network).

Fixtures are generated here rather than committed, and deliberately generic — a
synthetic shape on a flat field. Nothing in this file belongs to any one project: the
tool is a general utility and the tests hold it to that.
"""
import inspect
import json
from pathlib import Path

import pytest
from PIL import Image

from yolkmcp_studio.core import comfyui_client, comfyui_engine as comfyui_render
from yolkmcp_studio.packs.comfyui.comfyui_removebg import (
    NODE_INVERT,
    NODE_LOAD_IMAGE,
    NODE_REMOVE,
    NODE_SAVE,
    NODE_SESSION,
    _load_workflow,
    render_image_comfyui_removebg,
)


def _source(tmp_path, name="subject.png"):
    """A generic source image: a red square on a flat grey field, written to disk."""
    path = tmp_path / name
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    for x in range(16, 48):
        for y in range(16, 48):
            img.putpixel((x, y), (200, 40, 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _capture_exec(monkeypatch):
    captured = {}

    def fake_exec(workflow, destination_path, seed=None, asset_type="image", tool="", metadata=None):
        captured["workflow"] = workflow
        captured["destination"] = destination_path
        captured["seed"] = seed
        captured["asset_type"] = asset_type
        captured["tool"] = tool
        captured["metadata"] = metadata
        return "Render completed. Saved to: somewhere"

    monkeypatch.setattr(comfyui_render, "execute_comfy_workflow", fake_exec)
    return captured


def _healthy(monkeypatch, uploaded="abc123_source.png"):
    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
    monkeypatch.setattr(comfyui_client, "upload_image", lambda p: uploaded)
    return uploaded


class TestWorkflowPatching:
    """Every writable field of the graph is addressed by node id, while node 2 (RemBGSession+)
    remains untouched JSON SSoT."""

    def test_signature_omits_model_and_providers(self):
        from yolkmcp_studio.packs.media2d.image_compose import image_compose

        removebg_params = inspect.signature(render_image_comfyui_removebg).parameters
        assert list(removebg_params) == ["source_path", "name", "project_root", "view"]
        assert "contact_shadow" not in removebg_params

        compose_params = inspect.signature(image_compose).parameters
        assert "contact_shadow" in compose_params
        assert compose_params["contact_shadow"].default is False

    def test_load_and_save_nodes_are_patched_and_session_is_json_ssot(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        src = _source(tmp_path)

        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        wf = cap["workflow"]
        assert wf[NODE_LOAD_IMAGE]["inputs"]["image"] == "abc123_source.png"
        assert wf[NODE_SESSION]["inputs"]["model"] == "isnet-general-use: general purpose"
        assert wf[NODE_SESSION]["inputs"]["providers"] == "CPU"
        assert wf[NODE_SAVE]["inputs"]["filename_prefix"] == "stk_widget"
        assert cap["tool"] == "render_image_comfyui_removebg"
        assert cap["metadata"]["workflow"]["file"] == "remBG_simple.json"
        assert cap["metadata"]["references"] == ["subject.png"]
        assert cap["metadata"]["params"]["model"] == "isnet-general-use: general purpose"
        assert out.startswith("Render completed.")

    def test_custom_json_ssot_session_settings_preserved_and_echoed(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        graph = _minimal_graph()
        graph[NODE_SESSION]["inputs"]["model"] = "sam"
        graph[NODE_SESSION]["inputs"]["providers"] = "CUDA"
        _install(tmp_path, graph)
        monkeypatch.setattr("yolkmcp_studio.packs.comfyui.comfyui_removebg.WORKFLOWS_DIR", tmp_path)
        src = _source(tmp_path)

        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        wf = cap["workflow"]
        assert wf[NODE_SESSION]["inputs"]["model"] == "sam"
        assert wf[NODE_SESSION]["inputs"]["providers"] == "CUDA"
        assert "Model: sam" in out
        assert "Provider: CUDA" in out

    def test_seed_is_none_because_the_graph_has_no_sampler(self, monkeypatch, tmp_path):
        """remBG_simple.json has no KSampler, so reporting a seed would be reporting a
        value the graph never consumed — the same seed on a later call would look
        reproducible when nothing is being sampled."""
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        src = _source(tmp_path)

        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        assert cap["seed"] is None
        assert "(Seed:" not in out

    def test_node_wiring_is_left_intact(self, monkeypatch, tmp_path):
        """The session is consumed by the remove node; rewiring it would silently
        disconnect the two."""
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        src = _source(tmp_path)

        render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        wf = cap["workflow"]
        assert wf[NODE_REMOVE]["inputs"]["rembg_session"] == [NODE_SESSION, 0]
        assert wf[NODE_REMOVE]["inputs"]["image"] == [NODE_LOAD_IMAGE, 0]

    def test_save_node_receives_the_inverted_mask(self, monkeypatch, tmp_path):
        """ImageRemoveBackground+ returns IMAGE and MASK as separate outputs, and the mask
        is the matte — but with inverted polarity relative to alpha. Measured on a real
        frame: the subject came out with its pixels intact and alpha 0, and the background
        came out alpha 255 with its RGB zeroed. That is a well-formed RGBA file that
        renders as a hole in the shape of the subject, which is worse than no alpha
        because nothing anywhere reports it.

        So the mask must reach the save node through the invert, and both halves of that
        are asserted: skipping the invert produces an inverted cut-out, and pointing the
        save node straight at the remove node produces one too.
        """
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        src = _source(tmp_path)

        render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        wf = cap["workflow"]
        assert wf[NODE_INVERT]["inputs"]["mask"] == [NODE_REMOVE, 1]
        assert wf[NODE_SAVE]["inputs"]["mask"] == [NODE_INVERT, 0]
        assert wf[NODE_SAVE]["inputs"]["images"] == [NODE_REMOVE, 0]

    def test_real_template_saves_through_the_alpha_node(self):
        """Guards the shipped template itself, not just the mocked graph."""
        workflow = _load_workflow()
        assert workflow[NODE_SAVE]["class_type"] == "SaveImageWithAlpha"
        assert workflow[NODE_INVERT]["class_type"] == "InvertMask"
        assert workflow[NODE_SAVE]["inputs"]["mask"] == [NODE_INVERT, 0]

    def test_settings_are_echoed_back(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        _capture_exec(monkeypatch)
        src = _source(tmp_path)

        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        assert "Model: isnet-general-use: general purpose" in out
        assert "Provider: CPU" in out


class TestPathConstruction:
    """Naming is owned by asset_registry.asset_filename, so view is what distinguishes
    two cuts of the same asset rather than the asset name."""

    def test_view_empty_lands_bare(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        src = _source(tmp_path)

        render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        assert cap["destination"].endswith("stk_widget.png")

    def test_view_is_appended(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        src = _source(tmp_path)

        render_image_comfyui_removebg(str(src), "widget", str(tmp_path), view="angle_45")

        assert cap["destination"].endswith("stk_widget_angle_45.png")

    def test_relative_source_resolves_against_project_root(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        cap = _capture_exec(monkeypatch)
        _source(tmp_path)

        out = render_image_comfyui_removebg("subject.png", "widget", str(tmp_path))

        assert not out.startswith("Error:")
        assert cap["workflow"][NODE_LOAD_IMAGE]["inputs"]["image"] == "abc123_source.png"


class TestTemplateValidation:
    """The node map is the tool's only coupling to the graph, so it is checked before
    anything is submitted. A graph edited in the ComfyUI UI must produce a named error
    instead of a silent mis-patch."""

    def test_real_template_loads(self):
        workflow = _load_workflow()
        assert workflow[NODE_LOAD_IMAGE]["class_type"] == "LoadImage"
        assert workflow[NODE_SESSION]["class_type"] == "RemBGSession+"
        assert workflow[NODE_REMOVE]["class_type"] == "ImageRemoveBackground+"

    def test_missing_template_is_named(self, monkeypatch, tmp_path):
        monkeypatch.setattr("yolkmcp_studio.packs.comfyui.comfyui_removebg.WORKFLOWS_DIR", tmp_path)

        with pytest.raises(ValueError, match="not found"):
            _load_workflow()

    def test_missing_node_is_named(self, monkeypatch, tmp_path):
        graph = json.loads(json.dumps(_minimal_graph()))
        del graph[NODE_SESSION]
        _install(tmp_path, graph)
        monkeypatch.setattr("yolkmcp_studio.packs.comfyui.comfyui_removebg.WORKFLOWS_DIR", tmp_path)

        out = render_image_comfyui_removebg(str(_source(tmp_path)), "widget", str(tmp_path))

        assert out.startswith("Error:")
        assert NODE_SESSION in out

    def test_retyped_node_is_named(self, monkeypatch, tmp_path):
        graph = json.loads(json.dumps(_minimal_graph()))
        graph[NODE_REMOVE]["class_type"] = "SaveImage"
        _install(tmp_path, graph)
        monkeypatch.setattr("yolkmcp_studio.packs.comfyui.comfyui_removebg.WORKFLOWS_DIR", tmp_path)

        out = render_image_comfyui_removebg(str(_source(tmp_path)), "widget", str(tmp_path))

        assert out.startswith("Error:")
        assert "expected 'ImageRemoveBackground+'" in out

    def test_invalid_json_is_named(self, monkeypatch, tmp_path):
        (tmp_path / "remBG_simple.json").write_text("{not json", encoding="utf-8")
        monkeypatch.setattr("yolkmcp_studio.packs.comfyui.comfyui_removebg.WORKFLOWS_DIR", tmp_path)

        out = render_image_comfyui_removebg(str(_source(tmp_path)), "widget", str(tmp_path))

        assert out.startswith("Error:")
        assert "not valid JSON" in out


def _minimal_graph():
    return {
        NODE_LOAD_IMAGE: {"inputs": {"image": "x.png"}, "class_type": "LoadImage"},
        NODE_SESSION: {"inputs": {"model": "u2net: general purpose", "providers": "CPU"},
                       "class_type": "RemBGSession+"},
        NODE_REMOVE: {"inputs": {"rembg_session": [NODE_SESSION, 0],
                                 "image": [NODE_LOAD_IMAGE, 0]},
                      "class_type": "ImageRemoveBackground+"},
        NODE_INVERT: {"inputs": {"mask": [NODE_REMOVE, 1]}, "class_type": "InvertMask"},
        NODE_SAVE: {"inputs": {"filename_prefix": "ComfyUI",
                                "images": [NODE_REMOVE, 0],
                                "mask": [NODE_INVERT, 0]},
                    "class_type": "SaveImageWithAlpha"},
    }


def _install(tmp_path, graph):
    (tmp_path / "remBG_simple.json").write_text(json.dumps(graph), encoding="utf-8")


class TestGuards:
    def test_missing_source_is_reported(self, monkeypatch, tmp_path):
        _healthy(monkeypatch)
        _capture_exec(monkeypatch)

        out = render_image_comfyui_removebg(str(tmp_path / "nope.png"), "widget", str(tmp_path))

        assert out.startswith("Error:")
        assert "not found" in out

    def test_source_outside_project_root_is_refused(self, monkeypatch, tmp_path):
        """resolve_path confines the read to project_root, the same guard the render
        tools apply to a reference: the tool must not become a way to read anywhere."""
        _healthy(monkeypatch)
        _capture_exec(monkeypatch)
        outside = _source(tmp_path.parent, "outside.png")
        root = tmp_path / "project"
        root.mkdir()

        out = render_image_comfyui_removebg(str(outside), "widget", str(root))

        assert out.startswith("Error:")

    def test_comfyui_down_is_reported_before_loading(self, monkeypatch, tmp_path):
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)
        _capture_exec(monkeypatch)
        src = _source(tmp_path)

        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        assert out.startswith("Error:")
        assert "ComfyUI is not reachable" in out

    def test_engine_error_is_passed_through_unchanged(self, monkeypatch, tmp_path):
        """A failure from the shared engine already carries its endpoint and cause;
        decorating it here would bury that."""
        _healthy(monkeypatch)
        monkeypatch.setattr(
            comfyui_render, "execute_comfy_workflow",
            lambda *a, **k: "Error: ComfyUI submit failed: URLError: down",
        )
        src = _source(tmp_path)

        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))

        assert out.startswith("Error: ComfyUI submit failed:")
        assert "Model:" not in out


def test_alpha_coverage_telemetry_reported_when_cutout_exists(monkeypatch, tmp_path):
    """When destination RGBA PNG exists, report continuous alpha_coverage_pct and alpha_bbox."""
    import numpy as np
    from PIL import Image

    _healthy(monkeypatch)
    src = _source(tmp_path)

    def fake_exec(workflow, destination_path, seed=None, asset_type="image", tool="", metadata=None):
        arr = np.zeros((100, 100, 4), dtype=np.uint8)
        arr[20:70, 25:75] = [200, 100, 50, 255]  # 50x50 = 25% coverage
        Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGBA").save(destination_path)
        return f"Render completed. Saved to: {destination_path}"

    monkeypatch.setattr(comfyui_render, "execute_comfy_workflow", fake_exec)
    out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))
    assert "Alpha coverage: 25.0%" in out
    assert "Alpha bbox: [0.25, 0.2, 0.75, 0.7]" in out


def test_comfyui_removebg_writes_stk_dims_and_never_mutates_source_seed(monkeypatch, tmp_path):
    """render_image_comfyui_removebg propagates seed + width/height into stk_*.seed (no bulk.boxes)
    and NEVER mutates the source .seed sidecar."""
    import numpy as np
    from yolkmcp.core.io_manager import read_seed_sidecar, write_seed_sidecar_json

    _healthy(monkeypatch)
    src = tmp_path / "wip" / "char_hero_body_34_l.png"
    src.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), (128, 128, 128)).save(src)

    write_seed_sidecar_json(
        src,
        seed=4242,
        engine="comfyui",
        tool="render_image_comfyui_flux3",
        extra={"width": 100, "height": 100},
    )
    src_seed_file = src.with_suffix(".seed")
    src_seed_before = src_seed_file.read_text(encoding="utf-8")

    def fake_exec(workflow, destination_path, seed=None, asset_type="image", tool="", metadata=None):
        arr = np.zeros((120, 100, 4), dtype=np.uint8)
        arr[20:100, 25:75] = [200, 100, 50, 255]
        Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGBA").save(destination_path)
        return f"Render completed. Saved to: {destination_path}"

    monkeypatch.setattr(comfyui_render, "execute_comfy_workflow", fake_exec)
    out = render_image_comfyui_removebg(
        "wip/char_hero_body_34_l.png", "hero", str(tmp_path), view="body_34_l"
    )
    assert not out.startswith("Error:")

    stk_path = tmp_path / "wip" / "stk_hero_body_34_l.png"
    stk_meta = read_seed_sidecar(stk_path)
    assert stk_meta["seed"] == 4242
    assert stk_meta["engine"] == "comfyui"
    assert stk_meta["tool"] == "render_image_comfyui_removebg"
    assert stk_meta["width"] == 100
    assert stk_meta["height"] == 120
    assert stk_meta["resolution"] == "100x120"
    assert "boxes" not in stk_meta.get("bulk", {})

    # Source .seed is byte-for-byte untouched
    assert src_seed_file.read_text(encoding="utf-8") == src_seed_before


class TestDecontaminateRgbaEdges:
    def test_bleeds_foreground_color_into_fringe_and_preserves_solid_and_alpha(self):
        import numpy as np
        from yolkmcp_studio.core.image_transform_ops import decontaminate_rgba_edges

        arr = np.full((20, 20, 4), (128, 128, 128, 0), dtype=np.uint8)
        # Solid red core (alpha=255)
        arr[8:12, 8:12] = (220, 20, 10, 255)
        # 1 px semi-transparent grey fringe around the core (alpha=128)
        arr[7, 8:12] = (128, 128, 128, 128)
        arr[12, 8:12] = (128, 128, 128, 128)
        arr[8:12, 7] = (128, 128, 128, 128)
        arr[8:12, 12] = (128, 128, 128, 128)

        img = Image.fromarray(arr, mode="RGBA")
        cleaned = decontaminate_rgba_edges(img, bleed_px=3, solid_alpha=240)
        assert cleaned is not img
        out = np.array(cleaned)

        # Solid RGB core and entire alpha channel stay bit-identical
        np.testing.assert_array_equal(out[8:12, 8:12, :3], arr[8:12, 8:12, :3])
        np.testing.assert_array_equal(out[:, :, 3], arr[:, :, 3])

        # 1 px semi-transparent fringe picks up foreground red
        np.testing.assert_array_equal(out[7, 9, :3], [220, 20, 10])
        np.testing.assert_array_equal(out[12, 9, :3], [220, 20, 10])

        # 2-3 px transparent edge (alpha=0) picks up foreground red
        np.testing.assert_array_equal(out[6, 9, :3], [220, 20, 10])
        np.testing.assert_array_equal(out[5, 9, :3], [220, 20, 10])

        # Pixels farther than bleed_px=3 remain untouched grey
        np.testing.assert_array_equal(out[4, 9, :3], [128, 128, 128])
        np.testing.assert_array_equal(out[0, 0, :3], [128, 128, 128])

    def test_opaque_and_transparent_and_non_positive_bleed_return_unchanged(self):
        from yolkmcp_studio.core.image_transform_ops import decontaminate_rgba_edges

        rgb_img = Image.new("RGB", (16, 16), (100, 120, 140))
        assert decontaminate_rgba_edges(rgb_img) is rgb_img

        opaque_rgba = Image.new("RGBA", (16, 16), (100, 120, 140, 255))
        assert decontaminate_rgba_edges(opaque_rgba) is opaque_rgba

        empty_rgba = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        assert decontaminate_rgba_edges(empty_rgba) is empty_rgba

        mixed_rgba = Image.new("RGBA", (16, 16), (128, 128, 128, 0))
        mixed_rgba.putpixel((8, 8), (200, 10, 10, 255))
        assert decontaminate_rgba_edges(mixed_rgba, bleed_px=0) is mixed_rgba

    def test_removebg_decontaminates_saved_cutout(self, monkeypatch, tmp_path):
        import numpy as np

        _healthy(monkeypatch)
        src = _source(tmp_path)

        def fake_exec(workflow, destination_path, seed=None, asset_type="image", tool="", metadata=None):
            arr = np.full((32, 32, 4), (128, 128, 128, 0), dtype=np.uint8)
            arr[12:20, 12:20] = (210, 30, 20, 255)
            arr[11, 12:20] = (128, 128, 128, 128)
            Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr, mode="RGBA").save(destination_path)
            return f"Render completed. Saved to: {destination_path}"

        monkeypatch.setattr(comfyui_render, "execute_comfy_workflow", fake_exec)
        out = render_image_comfyui_removebg(str(src), "widget", str(tmp_path))
        assert not out.startswith("Error:")

        dest = tmp_path / "wip" / "stk_widget.png"
        with Image.open(dest) as result_im:
            result_arr = np.array(result_im)
        np.testing.assert_array_equal(result_arr[11, 15, :3], [210, 30, 20])
        assert result_arr[11, 15, 3] == 128
        np.testing.assert_array_equal(result_arr[0, 0, :3], [128, 128, 128])
