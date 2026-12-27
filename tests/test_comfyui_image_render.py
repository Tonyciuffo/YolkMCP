"""Characterization tests for the render tools: workflow JSON mutation and
path construction, with the execution engine mocked out (no network)."""
import inspect
import urllib.error
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from yolkmcp_studio.core import comfyui_client, comfyui_engine
from yolkmcp.core.io_manager import get_sidecar_bulk, normalize_reference_paths, read_seed_sidecar
from yolkmcp_studio.packs.comfyui import comfyui_image_render as comfyui_render


def _capture_exec(monkeypatch):
    captured = {}

    def fake_exec(workflow, destination_path, seed, asset_type="image", tool="", metadata=None):
        captured["workflow"] = workflow
        captured["destination"] = destination_path
        captured["seed"] = seed
        captured["asset_type"] = asset_type
        captured["tool"] = tool
        captured["metadata"] = metadata
        return "OK"

    monkeypatch.setattr(comfyui_render, "execute_comfy_workflow", fake_exec)
    return captured


def _healthy_client(monkeypatch):
    """A client that answers every call, so one stage can be made to fail alone."""
    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
    monkeypatch.setattr(comfyui_client, "queue_status", lambda: {"running": [], "pending": []})
    monkeypatch.setattr(comfyui_client, "submit_workflow", lambda wf: "pid-1")
    monkeypatch.setattr(
        comfyui_client, "poll_result",
        lambda pid, asset_type="image": {"filename": "out.png", "subfolder": "", "type": "output"},
    )
    monkeypatch.setattr(comfyui_client, "download_image", lambda info, dest: None)
    monkeypatch.setattr(comfyui_client, "free_memory", lambda *args, **kwargs: True)


def _boom(monkeypatch, target, exc):
    def raiser(*args, **kwargs):
        raise exc

    monkeypatch.setattr(comfyui_client, target, raiser)


class TestExecuteComfyWorkflowTransport:
    """Every stage that touches the network returns a tool_error naming the endpoint.

    urllib raises URLError for anything that stops a request reaching ComfyUI, and
    HTTPError is a subclass of it. Unhandled they escape the tool and the MCP layer
    reports "Error executing tool <name>", which names neither the endpoint nor the
    cause: measured on this project, such a failure returns in ~2s with no run in
    /history, so the render never happens and there is nothing left to diagnose by.
    Each stage is failed on its own, because "returns a string" per stage is the
    contract and one aggregate assertion would not say which stage regressed.
    """

    WF = {"1": {"class_type": "UNETLoader"}}

    def test_healthy_path_succeeds(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = str(tmp_path / "wip" / "char_a_v.png")
        out = comfyui_render.execute_comfy_workflow(self.WF, dest, 42)
        assert out == f"Render completed. Saved to: {dest} (Seed: 42)"

    def test_seed_is_optional_for_graphs_without_a_sampler(self, monkeypatch, tmp_path):
        """remBG's workflow has no KSampler. Printing a seed there would advertise
        reproducibility the run does not have, so the label is omitted rather than
        showing a number the graph never consumed."""
        _healthy_client(monkeypatch)
        dest = str(tmp_path / "wip" / "img_a.png")
        out = comfyui_render.execute_comfy_workflow(self.WF, dest)
        assert out == f"Render completed. Saved to: {dest}"

    def test_healthy_path_appends_dimensions_and_writes_tool_sidecar(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "char_a_v.png"

        def _write_png(_info, destination_path):
            Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
            ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (32, 1))
            rgb = np.stack([ramp, ramp, ramp], axis=2)
            Image.fromarray(rgb, mode="RGB").save(destination_path)

        monkeypatch.setattr(comfyui_client, "download_image", _write_png)
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(dest), 42, tool="render_image_comfyui_krea2"
        )
        assert out.startswith(f"Render completed. Saved to: {dest} (64x32, luma=")
        assert "std=" in out and "[WARN" not in out and out.endswith("(Seed: 42)")
        meta = read_seed_sidecar(dest)
        assert meta["seed"] == 42
        assert meta["engine"] == "comfyui"
        assert meta["tool"] == "render_image_comfyui_krea2"
        assert meta["width"] == 64
        assert meta["height"] == 32
        assert meta["resolution"] == "64x32"
        assert meta["qa"]["image"]["luma"] > 100
        assert meta["qa"]["image"]["std"] > 50
        assert "boxes" not in meta.get("bulk", {})
        assert "telemetry" not in meta

    def test_rerender_clears_stale_qa_sections(self, monkeypatch, tmp_path):
        from yolkmcp.core.io_manager import write_seed_sidecar_json

        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "char_rerender.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_seed_sidecar_json(
            dest,
            1,
            engine="comfyui",
            extra={"qa": {"faces": {"cosine": 0.42}, "pose": {"delta_deg": -15.0}}},
        )

        def _write_png(_info, destination_path):
            ramp = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
            rgb = np.stack([ramp, ramp, ramp], axis=2)
            Image.fromarray(rgb, mode="RGB").save(destination_path)

        monkeypatch.setattr(comfyui_client, "download_image", _write_png)
        comfyui_render.execute_comfy_workflow(
            self.WF, str(dest), 2, tool="render_image_comfyui_flux3"
        )
        meta = read_seed_sidecar(dest)
        assert "faces" not in meta["qa"]
        assert "pose" not in meta["qa"]
        assert "image" in meta["qa"]

    def test_flat_image_emits_warn_flag_and_records_telemetry(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "img_blank.png"

        def _write_blank(_info, destination_path):
            Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 32), (0, 0, 0)).save(destination_path)

        monkeypatch.setattr(comfyui_client, "download_image", _write_blank)
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(dest), 7, tool="render_image_comfyui_flux3"
        )
        assert "(64x32, luma=0.0, std=0.0) [WARN: flat/blank output] (Seed: 7)" in out
        meta = read_seed_sidecar(dest)
        assert meta["qa"]["image"] == {"luma": 0.0, "std": 0.0}

    def test_truncated_video_emits_warn_flag(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "vid_tiny.mp4"

        def _write_tiny(_info, destination_path):
            p = Path(destination_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"bad")

        monkeypatch.setattr(comfyui_client, "download_image", _write_tiny)
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(dest), 11, asset_type="video", tool="render_video_comfyui_ltx25_a2v"
        )
        assert "[WARN: empty/truncated video stream]" in out

    def test_healthy_video_path_appends_dimensions_and_writes_tool_sidecar(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "vid_a_take1.mp4"

        def _write_mp4(_info, destination_path):
            p = Path(destination_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
            writer.write(np.full((120, 160, 3), 64, dtype=np.uint8))
            writer.release()

        monkeypatch.setattr(comfyui_client, "download_image", _write_mp4)
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(dest), 99, asset_type="video", tool="render_video_comfyui_ltx25_a2v"
        )
        assert out == f"Render completed. Saved to: {dest} (160x120, 1f @ 24fps) (Seed: 99)"
        meta = read_seed_sidecar(dest)
        assert meta["seed"] == 99
        assert meta["tool"] == "render_video_comfyui_ltx25_a2v"

    def test_execute_comfy_workflow_persists_repro_metadata_in_seed_sidecar(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "char_hero_face_34_l.png"
        wf_fp = comfyui_engine.workflow_fingerprint("a2i_flux3.json")
        ref_rel = normalize_reference_paths(
            [
                str(tmp_path / "input" / "hero.png"),
                "wip/char_hero_ref.png",
                "https://example.invalid/ref.png",
                "data:image/png;base64,AAAA",
            ],
            tmp_path,
        )
        assert ref_rel == ["input/hero.png", "wip/char_hero_ref.png", "https://example.invalid/ref.png"]
        assert all(not r.startswith("data:") for r in ref_rel)

        out = comfyui_render.execute_comfy_workflow(
            self.WF,
            str(dest),
            42,
            tool="render_image_comfyui_flux3",
            metadata={
                "prompt": "Studio portrait 85mm",
                "workflow": wf_fp,
                "references": ref_rel,
                "params": {"width": 1024, "height": 1024, "steps": 16},
                "ignored_key": "should_not_persist",
            },
        )
        assert out == f"Render completed. Saved to: {dest} (Seed: 42)"
        meta = read_seed_sidecar(dest)
        assert meta["bulk"]["prompt"] == "Studio portrait 85mm"
        assert get_sidecar_bulk(meta, "prompt") == "Studio portrait 85mm"
        assert meta["workflow"] == wf_fp
        assert len(meta["workflow"]["sha256"]) == 12
        assert meta["references"] == ["input/hero.png", "wip/char_hero_ref.png", "https://example.invalid/ref.png"]
        assert meta["params"] == {"width": 1024, "height": 1024, "steps": 16}
        assert "ignored_key" not in meta

    def test_non_media_file_omits_dimensions_gracefully(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = tmp_path / "wip" / "char_bad.png"

        def _write_bad(_info, destination_path):
            Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
            Path(destination_path).write_bytes(b"not-a-valid-png")

        monkeypatch.setattr(comfyui_client, "download_image", _write_bad)
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(dest), 42, tool="render_image_comfyui_krea2"
        )
        assert out == f"Render completed. Saved to: {dest} (Seed: 42)"

    def test_queue_probe_failure_returns_error(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        _boom(monkeypatch, "queue_status", urllib.error.URLError("connection reset"))
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(tmp_path / "wip" / "a.png"), 1)
        assert out.startswith("Error: ComfyUI queue probe failed:")
        assert "URLError" in out

    def test_submit_failure_returns_error(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        _boom(monkeypatch, "submit_workflow", urllib.error.URLError("connection reset"))
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(tmp_path / "wip" / "a.png"), 1)
        assert out.startswith("Error: ComfyUI submit failed:")

    def test_download_failure_returns_error(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        _boom(monkeypatch, "download_image", urllib.error.HTTPError(
            "http://x/view", 404, "Not Found", None, None))
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(tmp_path / "wip" / "a.png"), 1)
        assert out.startswith("Error: ComfyUI download failed:")

    def test_prompt_rejection_is_reported_as_submit(self, monkeypatch, tmp_path):
        """A 400 from /prompt is a rejected graph, not an outage, and it is the case
        that carried no information at all: submit_workflow retries three times, so
        ComfyUI logs three validation failures while the client reports one opaque
        tool error. HTTPError must land on the same handler as a dead socket."""
        _healthy_client(monkeypatch)
        _boom(monkeypatch, "submit_workflow", urllib.error.HTTPError(
            "http://x/prompt", 400, "Bad Request", None, None))
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(tmp_path / "wip" / "a.png"), 1)
        assert out.startswith("Error: ComfyUI submit failed:")
        assert "HTTPError" in out

    def test_poll_timeout_still_reported_as_timeout(self, monkeypatch, tmp_path):
        """The existing timeout path must survive the new clause: socket.timeout is an
        alias of TimeoutError in Python 3.10+, and poll_result re-polls transport
        errors internally, so it is the only exception it raises."""
        _healthy_client(monkeypatch)
        _boom(monkeypatch, "poll_result", TimeoutError("did not complete"))
        out = comfyui_render.execute_comfy_workflow(
            self.WF, str(tmp_path / "wip" / "a.png"), 1)
        assert out.startswith("Error: ")
        assert "did not complete" in out


class TestBuildPath:
    def test_char_face(self):
        p = comfyui_render.build_path("subject", "face_34_l", "char", "C:/proj")
        assert p == str(Path("C:/proj") / "wip" / "char_subject_face_34_l.png")

    def test_sb_scene(self):
        p = comfyui_render.build_path("board", "scene_1", "sb", "C:/proj")
        assert Path(p) == Path("C:/proj") / "wip" / "sb_board_scene_1.png"

    def test_no_view(self):
        p = comfyui_render.build_path("x", "", "img", "C:/proj")
        assert Path(p) == Path("C:/proj") / "wip" / "img_x.png"

    def test_traversal_rejected_with_value_error(self):
        for bad_name, bad_view in (
            ("../../etc", "face_34_l"),
            ("hero", "a/b"),
            (r"D:\AI\wip\hero", "face_34_l"),
            ("hero", ".."),
        ):
            with pytest.raises(ValueError):
                comfyui_render.build_path(bad_name, bad_view, "char", "C:/proj")

    def test_spaces_normalized_to_snake_case(self):
        p = comfyui_render.build_path("Elena di Sparta", "Face 34 L", "char", "C:/proj")
        assert Path(p) == Path("C:/proj") / "wip" / "char_elena_di_sparta_face_34_l.png"


def _find_dangling_links(workflow: dict) -> list[str]:
    return [
        f"{node_id}.{name} -> node {value[0]}"
        for node_id, node in workflow.items()
        for name, value in node.get("inputs", {}).items()
        if isinstance(value, list) and len(value) >= 2 and isinstance(value[0], str)
        and value[0] not in workflow
    ]


class TestRenderImageComfyuiKrea2:
    """Unified Krea2 Turbo All-to-Image (a2i_krea2.json): T2I (0 refs) and single-ref R2I (1 ref)."""

    def test_t2i_mode_pops_r2i_nodes_and_sets_metadata(self, monkeypatch, tmp_path):
        captured = _capture_exec(monkeypatch)
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="TEST PROMPT", name="subject", view="face_34_l", asset_type="char",
            seed=42, steps=10, cfg=1.5, project_root=str(tmp_path),
        )
        assert result == "OK"
        wf = captured["workflow"]
        assert wf["10"]["inputs"]["value"] == "TEST PROMPT"
        assert wf["11"]["inputs"]["value"] == 1024
        assert wf["12"]["inputs"]["value"] == 1024
        assert wf["13"]["inputs"]["value"] == 10
        assert wf["14"]["inputs"]["value"] == 42
        assert wf["15"]["inputs"]["value"] == 1.5
        assert wf["16"]["inputs"]["value"] is False
        assert wf["17"]["inputs"]["value"] is False
        for popped in ("30", "31", "32", "40", "41", "42", "43"):
            assert popped not in wf, f"node {popped} should be popped on T2I rebalance=False"
        assert wf["51"]["inputs"]["positive"] == ["20", 0]
        assert wf["51"]["inputs"]["negative"] == ["21", 0]
        assert wf["53"]["inputs"]["filename_prefix"] == "char_subject_face_34_l"
        assert _find_dangling_links(wf) == []

        assert captured["destination"] == str(tmp_path / "wip" / "char_subject_face_34_l.png")
        assert captured["tool"] == "render_image_comfyui_krea2"
        meta = captured["metadata"]
        assert meta["prompt"] == "TEST PROMPT"
        assert meta["workflow"]["file"] == "a2i_krea2.json"
        assert len(meta["workflow"]["sha256"]) == 12
        assert meta["references"] == []
        assert meta["params"] == {
            "width": 1024,
            "height": 1024,
            "steps": 10,
            "cfg": 1.5,
            "rebalance": False,
            "asset_type": "char",
            "view": "face_34_l",
        }

    def test_t2i_mode_with_rebalance_true_keeps_rebalance_nodes(self, monkeypatch, tmp_path):
        captured = _capture_exec(monkeypatch)
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="REBALANCED T2I", name="subject", view="face_34_l",
            seed=7, rebalance=True, project_root=str(tmp_path),
        )
        assert result == "OK"
        wf = captured["workflow"]
        assert wf["16"]["inputs"]["value"] is False
        assert wf["17"]["inputs"]["value"] is True
        for popped in ("30", "31", "32", "40", "41"):
            assert popped not in wf
        assert wf["42"]["inputs"]["conditioning"] == ["20", 0]
        assert wf["43"]["inputs"]["on_false"] == ["20", 0]
        assert wf["51"]["inputs"]["positive"] == ["43", 0]
        assert wf["51"]["inputs"]["negative"] == ["21", 0]
        assert _find_dangling_links(wf) == []
        assert captured["metadata"]["params"]["rebalance"] is True

    @pytest.mark.parametrize("as_list", [False, True])
    def test_r2i_mode_uploads_single_ref_and_wires_graph(self, monkeypatch, tmp_path, as_list):
        uploaded = []
        monkeypatch.setattr(
            comfyui_client, "upload_image",
            lambda p: uploaded.append(p) or f"uploaded_{p.name}",
        )
        captured = _capture_exec(monkeypatch)
        ref = tmp_path / "input" / "hero.png"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b"png")

        refs_arg = ["input/hero.png"] if as_list else "input/hero.png"
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="GREENHOUSE PROMPT", name="greenhouse", references=refs_arg,
            view="detail_1", asset_type="loc", width=1024, height=1024,
            seed=42, project_root=str(tmp_path),
        )
        assert result == "OK"
        assert uploaded == [ref.resolve()]

        wf = captured["workflow"]
        assert wf["10"]["inputs"]["value"] == "GREENHOUSE PROMPT"
        assert wf["16"]["inputs"]["value"] is True
        assert wf["17"]["inputs"]["value"] is False
        assert wf["30"]["inputs"]["image"] == "uploaded_hero.png"
        assert wf["31"]["inputs"]["grounding_px"] == 768
        assert wf["32"]["inputs"]["prompt"] == ""
        assert wf["51"]["inputs"]["positive"] == ["40", 0]
        assert wf["51"]["inputs"]["negative"] == ["41", 0]
        assert "42" not in wf and "43" not in wf
        assert wf["53"]["inputs"]["filename_prefix"] == "loc_greenhouse_detail_1"
        assert _find_dangling_links(wf) == []

        meta = captured["metadata"]
        assert captured["tool"] == "render_image_comfyui_krea2"
        assert meta["workflow"]["file"] == "a2i_krea2.json"
        assert len(meta["workflow"]["sha256"]) == 12
        assert meta["references"] == ["input/hero.png"]
        assert meta["params"]["rebalance"] is False

    def test_r2i_mode_with_rebalance_true_preserves_calibrated_defaults(self, monkeypatch, tmp_path):
        captured = _capture_exec(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference", lambda p, pr: "mock_ref.png")
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="a", references="input/a.png", view="v",
            seed=1, rebalance=True, project_root=str(tmp_path),
        )
        assert result == "OK"
        wf = captured["workflow"]
        assert wf["16"]["inputs"]["value"] is True
        assert wf["17"]["inputs"]["value"] is True
        assert wf["42"]["inputs"]["conditioning"] == ["40", 0]
        assert wf["42"]["inputs"]["multiplier"] == 1.0
        assert wf["42"]["inputs"]["per_layer_weights"] == "1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.5,5.0,1.1,4.0,1.0"
        assert wf["43"]["inputs"]["on_false"] == ["40", 0]
        assert wf["51"]["inputs"]["positive"] == ["43", 0]
        assert _find_dangling_links(wf) == []
        assert captured["metadata"]["params"]["rebalance"] is True

    def test_linear_prompt_default_img_no_sheet_auto_read_and_slot_guard(self, monkeypatch, tmp_path):
        """V4.1 linear route: required explicit prompt, default asset_type='img', zero .md reading/override."""
        captured = _capture_exec(monkeypatch)

        # Even if a .md sheet with Reference Image and view prompts exists, Krea2 never reads it
        sheet = tmp_path / "wip" / "char_hero_sheet.md"
        sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet.write_text(
            "# hero\n\n- **Name:** hero\n- **Reference Image:** input/hero_anchor.png\n\n"
            "## Face - Prompt\n- **Face 3/4 left view:** Sheet prompt that must NOT be auto-read.\n",
            encoding="utf-8",
        )

        # Empty or whitespace prompt is rejected (no .md fallback)
        for bad_prompt in ("", "   "):
            err_empty = comfyui_render.render_image_comfyui_krea2(
                prompt=bad_prompt, name="hero", view="face_34_l",
                asset_type="char", seed=12, project_root=str(tmp_path),
            )
            assert err_empty == "Error: prompt is required."

        # Unresolved slot is rejected
        err_slot = comfyui_render.render_image_comfyui_krea2(
            prompt="Portrait with [Insert view prompt]", name="hero",
            seed=12, project_root=str(tmp_path),
        )
        assert err_slot.startswith("Error:")
        assert "unresolved slot" in err_slot

        # Default asset_type='img' routes to wip/img_{name}.png and stays pure T2I when references=None
        res = comfyui_render.render_image_comfyui_krea2(
            prompt="  Explicit studio portrait  ", name="hero",
            seed=12, project_root=str(tmp_path),
        )
        assert res == "OK"
        assert captured["destination"] == str(tmp_path / "wip" / "img_hero.png")
        assert captured["workflow"]["10"]["inputs"]["value"] == "Explicit studio portrait"
        assert captured["workflow"]["16"]["inputs"]["value"] is False
        assert captured["metadata"]["references"] == []
        assert captured["metadata"]["params"]["asset_type"] == "img"
        assert captured["workflow"]["11"]["inputs"]["value"] == 1024
        assert captured["workflow"]["12"]["inputs"]["value"] == 1024

    @pytest.mark.parametrize("multi_refs", [["a.png", "b.png"], "a.png, b.png", ["a.png", "b.png", "c.png"]])
    def test_refuses_more_than_one_reference(self, tmp_path, multi_refs):
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="a", references=multi_refs,
            view="scene_1", asset_type="sb", seed=1, project_root=str(tmp_path),
        )
        assert result.startswith("Error:")
        assert "accepts 0 or 1 reference" in result
        assert "render_image_comfyui_flux3" in result
        assert "canvas_compose" in result

    def test_custom_dimensions_and_registry_fallback(self, monkeypatch, tmp_path):
        captured = _capture_exec(monkeypatch)
        comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="a", view="body_front_l", asset_type="char", seed=1, project_root=str(tmp_path),
        )
        assert captured["workflow"]["11"]["inputs"]["value"] == 768
        assert captured["workflow"]["12"]["inputs"]["value"] == 1280

        comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="a", view="body_front_l", asset_type="char", width=832, height=1216,
            seed=1, project_root=str(tmp_path),
        )
        assert captured["workflow"]["11"]["inputs"]["value"] == 832
        assert captured["workflow"]["12"]["inputs"]["value"] == 1216

    def test_random_seed_when_negative(self, monkeypatch, tmp_path):
        captured = _capture_exec(monkeypatch)
        comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="a", view="v", seed=-1, project_root=str(tmp_path),
        )
        seed = captured["seed"]
        assert seed != -1
        assert captured["workflow"]["14"]["inputs"]["value"] == seed

    def test_absolute_reference_inside_project_root_works(self, monkeypatch, tmp_path):
        uploaded = []
        monkeypatch.setattr(
            comfyui_client, "upload_image",
            lambda p: uploaded.append(p) or "mock_ref.png",
        )
        _capture_exec(monkeypatch)
        ref = tmp_path / "ref.png"
        ref.write_bytes(b"png")
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="n", references=str(ref), view="face_34_l", seed=1,
            project_root=str(tmp_path),
        )
        assert result == "OK"
        assert uploaded == [ref.resolve()]

    def test_reference_outside_project_root_is_rejected(self, tmp_path):
        outside = tmp_path.parent / "outside_ref.png"
        outside.write_bytes(b"png")
        project = tmp_path / "project"
        project.mkdir()
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="n", references=str(outside), view="face_34_l", seed=1,
            project_root=str(project),
        )
        assert result.startswith("Error:")

    def test_missing_reference_reports_not_found(self, monkeypatch, tmp_path):
        _capture_exec(monkeypatch)
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="n", references="input/nope.jpg", view="face_34_l", seed=1,
            project_root=str(tmp_path),
        )
        assert result.startswith("Error: Reference not found:")

    def test_health_check_before_upload(self, monkeypatch, tmp_path):
        """With ComfyUI down, R2I fails fast without attempting any upload."""
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)

        def must_not_upload(path, project_root=None):
            raise AssertionError("upload attempted before health check")

        monkeypatch.setattr(comfyui_render, "resolve_reference", must_not_upload)
        ref = tmp_path / "ref.png"
        ref.write_bytes(b"png")
        result = comfyui_render.render_image_comfyui_krea2(
            prompt="p", name="a", references=str(ref),
            view="v", seed=1, project_root=str(tmp_path),
        )
        assert result == "Error: ComfyUI is not reachable. Check if it is running."


class TestRenderImageComfyuiFlux3:
    """FLUX 3 Klein All-to-Image (a2i_flux3.json): unified T2I and R2I.

    Two things the graph depends on and neither would notice breaking. The output canvas has to
    come from the empty latent rather than the reference, or the render takes the reference's
    shape and a portrait can never become a full-length figure. And the reference slots are flat
    keys on the inputs dict, so a second reference added as a nested dict is a key the node never
    reads: the render succeeds and silently uses one reference while claiming two.
    """

    def _call(self, view="body_rear_r", asset_type="char", **kwargs):
        return comfyui_render.render_image_comfyui_flux3(
            prompt="P", name="odysseus", references=["a.png", "b.png"],
            view=view, asset_type=asset_type, seed=7, project_root="/p", **kwargs)

    def test_no_node_reference_is_dangling(self, monkeypatch):
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")
        self._call()
        workflow = captured["workflow"]
        dangling = [
            f"{node_id}.{name} -> node {value[0]}"
            for node_id, node in workflow.items()
            for name, value in node.get("inputs", {}).items()
            if isinstance(value, list) and len(value) >= 2 and isinstance(value[0], str)
            and value[0] not in workflow
        ]
        assert dangling == [], f"the graph points at nodes it does not have: {dangling}"

    def test_the_canvas_comes_from_the_empty_latent_not_the_reference(self, monkeypatch):
        """The whole point of this route: a portrait can become a full-length figure.

        Taking the latent from the reference makes the output take the reference's shape, which is
        the defect the empty latent exists to prevent.
        """
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")
        self._call()
        workflow = captured["workflow"]
        sampler = next(n for n, v in workflow.items() if v.get("class_type") == "KSampler")
        # KSampler (188) gets latent from RepeatLatentBatch (183) which gets from EmptyFlux2LatentImage (187)
        assert workflow[sampler]["inputs"]["latent_image"] == ["183", 0], (
            "the canvas must come from the empty latent, not from the reference")

    def test_a_second_reference_gets_a_loader_and_a_flat_slot(self, monkeypatch):
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")
        self._call()
        workflow = captured["workflow"]
        # ReferenceMultiLatent is now node 181
        slots = {k: v for k, v in workflow["181"]["inputs"].items() if k.startswith("images.image")}
        assert slots["images.image1"] == ["301", 0], (
            "the second reference must be a flat images.imageN key; a nested dict is a key the "
            "node never reads")
        assert workflow["301"]["class_type"] == "LoadImage"

    def test_dimensions_come_from_the_registry_for_the_view(self, monkeypatch):
        """Body views are 3:5, not square. Both EmptyFlux2LatentImage (187) and
        ModelSamplingFlux (186) must receive the target view dimensions."""
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")
        self._call()
        workflow = captured["workflow"]
        assert workflow["187"]["inputs"]["width"] == 768
        assert workflow["187"]["inputs"]["height"] == 1280
        assert workflow["186"]["inputs"]["width"] == 768
        assert workflow["186"]["inputs"]["height"] == 1280
        assert workflow["218"]["inputs"]["value"] == 768
        assert workflow["219"]["inputs"]["value"] == 1280
        assert "184" not in workflow
        assert "191" not in workflow
        assert workflow["185"]["class_type"] == "ComfyMathExpression"
        assert workflow["185"]["inputs"]["values.a"] == ["218", 0]
        assert workflow["185"]["inputs"]["values.b"] == ["219", 0]
        assert workflow["185"]["inputs"]["values.c"] == ["192", 0]
        assert "a * b / 256" in workflow["185"]["inputs"]["expression"]
        assert workflow["186"]["inputs"]["max_shift"] == ["185", 0]
        assert workflow["186"]["inputs"]["base_shift"] == ["185", 0]
        assert workflow["192"]["inputs"]["value"] == 16
        assert workflow["188"]["inputs"]["steps"] == ["192", 0]
        assert workflow["181"]["inputs"]["resolution"] == "resize"

    def test_an_unknown_view_falls_back_to_a_square_canvas(self, monkeypatch):
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")
        self._call(view="")
        workflow = captured["workflow"]
        assert workflow["187"]["inputs"]["width"] == 1024
        assert workflow["187"]["inputs"]["height"] == 1024
        assert workflow["186"]["inputs"]["width"] == 1024
        assert workflow["186"]["inputs"]["height"] == 1024
        assert workflow["181"]["inputs"]["resolution.megapixels"] == 0.5

    def test_canvas_render_upsizes_reference_megapixels_to_2(self, monkeypatch):
        """Multi-megapixel >=2 MP canvases split a 3.0 MP reference budget across N refs (capped at 2.0)."""
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")

        # Single ref on >=2 MP canvas -> capped at 2.0 MP
        comfyui_render.render_image_comfyui_flux3(
            prompt="P", name="odysseus", references=["a.png"],
            view="face_grid", asset_type="char", width=2048, height=2048, seed=7, project_root="/p",
        )
        workflow = captured["workflow"]
        assert workflow["187"]["inputs"]["width"] == 2048
        assert workflow["187"]["inputs"]["height"] == 2048
        assert workflow["181"]["class_type"] == "ReferenceMultiLatent"
        assert workflow["181"]["inputs"]["images.image0"] == ["226", 0]
        assert workflow["226"]["inputs"]["image"] == "mock_a.png"
        assert workflow["181"]["inputs"]["resolution.megapixels"] == 2.0

        # 2, 3, 4 refs on >=2 MP canvas -> 1.5, 1.0, 0.75 MP
        for refs, expected_mp in (
            (["a.png", "b.png"], 1.5),
            (["a.png", "b.png", "c.png"], 1.0),
            (["a.png", "b.png", "c.png", "d.png"], 0.75),
        ):
            comfyui_render.render_image_comfyui_flux3(
                prompt="P", name="odysseus", references=refs,
                view="face_grid", asset_type="char", width=2048, height=2048, seed=7, project_root="/p",
            )
            assert captured["workflow"]["181"]["inputs"]["resolution.megapixels"] == expected_mp

        # Exact 2_000_000 px threshold boundary: 1_999_000 stays 0.5 MP, 2_000_000 bumps to 2.0 MP (single ref)
        comfyui_render.render_image_comfyui_flux3(
            prompt="P", name="odysseus", references=["a.png"],
            view="custom_sub", asset_type="char", width=1000, height=1999, seed=7, project_root="/p",
        )
        assert captured["workflow"]["181"]["inputs"]["resolution.megapixels"] == 0.5
        comfyui_render.render_image_comfyui_flux3(
            prompt="P", name="odysseus", references=["a.png"],
            view="custom_exact", asset_type="char", width=1000, height=2000, seed=7, project_root="/p",
        )
        assert captured["workflow"]["181"]["inputs"]["resolution.megapixels"] == 2.0

    def test_use_distilled_switch_and_empirical_mu_expression(self, monkeypatch):
        """use_distilled toggles node 225 (GGUF Q4_K_M vs Base nvfp4), recorded in params; node 185 computes BFL mu."""
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        monkeypatch.setattr(comfyui_render, "resolve_reference",
                            lambda p, pr: f"mock_{Path(p).name}")

        # Default use_distilled=True -> GGUF Q4_K_M branch
        self._call()
        wf_dist = captured["workflow"]
        assert wf_dist["225"]["class_type"] == "ComfySwitchNode"
        assert wf_dist["225"]["inputs"]["switch"] is True
        assert wf_dist["225"]["inputs"]["on_true"] == ["224", 0]
        assert wf_dist["224"]["class_type"] == "UnetLoaderGGUF"
        assert wf_dist["225"]["inputs"]["on_false"] == ["177", 0]
        assert wf_dist["177"]["class_type"] == "UNETLoader"
        assert wf_dist["186"]["class_type"] == "ModelSamplingFlux"
        assert wf_dist["186"]["inputs"]["model"] == ["225", 0]
        assert captured["metadata"]["params"]["use_distilled"] is True

        # Explicit use_distilled=False -> Base nvfp4 branch
        self._call(use_distilled=False)
        assert captured["workflow"]["225"]["inputs"]["switch"] is False
        assert captured["metadata"]["params"]["use_distilled"] is False

        # Evaluate native BFL compute_empirical_mu expression on both branches (seq_len <= 4300 and > 4300)
        expr = wf_dist["185"]["inputs"]["expression"]
        mu_1mp = eval(expr, {"__builtins__": {}}, {"a": 1024, "b": 1024, "c": 16})
        mu_4mp = eval(expr, {"__builtins__": {}}, {"a": 2048, "b": 2048, "c": 16})
        assert 0.5 < mu_1mp < mu_4mp < 5.0
        assert mu_4mp == pytest.approx(0.00016927 * (2048 * 2048 / 256) + 0.45666666, rel=1e-6)

    def test_linear_prompt_default_img_no_sheet_auto_read_and_slot_guard(self, monkeypatch, tmp_path):
        """V4.1 linear route: required explicit prompt, default asset_type='img', zero .md reading."""
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)

        sheet = tmp_path / "wip" / "char_hero_sheet.md"
        sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet.write_text(
            "# hero\n\n- **Name:** hero\n- **Reference Image:** input/hero.png\n\n"
            "## Face - Prompt\n- **Face 3/4 left view:** Sheet prompt ignored.\n",
            encoding="utf-8",
        )

        for bad_prompt in ("", "   "):
            err = comfyui_render.render_image_comfyui_flux3(
                prompt=bad_prompt, name="hero", view="face_34_l",
                asset_type="char", project_root=str(tmp_path),
            )
            assert err == "Error: prompt is required."

        err_slot = comfyui_render.render_image_comfyui_flux3(
            prompt="[Insert view prompt]", name="hero", project_root=str(tmp_path),
        )
        assert err_slot.startswith("Error:")
        assert "unresolved slot" in err_slot

        res = comfyui_render.render_image_comfyui_flux3(
            prompt="  A crisp brass compass  ", name="compass", seed=42, project_root=str(tmp_path),
        )
        assert res == "OK"
        assert captured["destination"] == str(tmp_path / "wip" / "img_compass.png")
        assert captured["workflow"]["178"]["inputs"]["text"] == "A crisp brass compass"
        assert captured["workflow"]["209"]["inputs"]["value"] is False
        assert captured["metadata"]["references"] == []
        assert captured["metadata"]["params"]["asset_type"] == "img"

    def test_t2i_mode_when_references_empty(self, monkeypatch):
        """When references is empty, T2I mode connects KSampler directly to prompt encoder
        and removes unused R2I nodes so ComfyUI never validates LoadImage."""
        captured = _capture_exec(monkeypatch)
        _healthy_client(monkeypatch)
        comfyui_render.render_image_comfyui_flux3(
            prompt="A majestic lion", name="lion", references=[],
            view="wide", asset_type="loc", seed=42, project_root="/p",
        )
        wf = captured["workflow"]
        assert wf["209"]["inputs"]["value"] is False
        assert wf["188"]["inputs"]["positive"] == ["178", 0]
        assert wf["188"]["inputs"]["negative"] == ["179", 0]
        assert "181" not in wf
        assert "226" not in wf
        assert captured["tool"] == "render_image_comfyui_flux3"


class TestParamSurface:
    """Denoise, grounding_px, and Krea2 rebalance tuning are workflow-owned."""

    def test_denoise_and_grounding_px_workflow_owned(self):
        from inspect import signature
        for fn in (
            comfyui_render.render_image_comfyui_flux3,
            comfyui_render.render_image_comfyui_krea2,
        ):
            params = signature(fn).parameters
            assert "denoise" not in params, fn.__name__
            assert "grounding_px" not in params, fn.__name__

    def test_v3_image_render_parameter_hygiene(self):
        from inspect import Parameter, signature

        for fn in (
            comfyui_render.render_image_comfyui_flux3,
            comfyui_render.render_image_comfyui_krea2,
        ):
            params = signature(fn).parameters
            param_names = list(params.keys())
            assert param_names[0] == "prompt", fn.__name__
            assert params["prompt"].default is Parameter.empty, fn.__name__
            assert params["asset_type"].default == "img", fn.__name__
            assert "width" in params and "height" in params
            assert "output_width" not in params and "output_height" not in params
            assert "rebalance_multiplier" not in params
            assert "rebalance_weights" not in params
            assert "references" in params
            for legacy in ("reference_1", "reference_2", "reference_3"):
                assert legacy not in params

        assert "alpha" not in signature(comfyui_render.render_image_comfyui_flux3).parameters
        krea_params = signature(comfyui_render.render_image_comfyui_krea2).parameters
        assert "rebalance" in krea_params
        assert krea_params["rebalance"].default is False


class TestA2IKrea2Topology:
    """Verify the active unified a2i_krea2.json graph topology."""

    GRAPH = "a2i_krea2.json"

    def _graph(self):
        import json
        from yolkmcp_studio import STUDIO_WORKFLOWS_DIR as WORKFLOWS_DIR
        return json.loads((WORKFLOWS_DIR / self.GRAPH).read_text(encoding="utf-8"))

    def test_single_loadimage_feeds_both_grounded_encoders(self):
        graph = self._graph()
        loaders = [nid for nid, node in graph.items() if node.get("class_type") == "LoadImage"]
        assert loaders == ["30"]
        assert graph["31"]["class_type"] == "Krea2EditGroundedEncode"
        assert graph["32"]["class_type"] == "Krea2EditGroundedEncode"
        assert graph["31"]["inputs"]["image"] == ["30", 0]
        assert graph["32"]["inputs"]["image"] == ["30", 0]

    def test_switches_and_sampler_wiring(self):
        graph = self._graph()
        assert graph["20"]["class_type"] == "CLIPTextEncode"
        assert graph["20"]["inputs"]["text"] == ["10", 0]
        assert graph["21"]["class_type"] == "ConditioningZeroOut"
        assert graph["21"]["inputs"]["conditioning"] == ["20", 0]
        assert graph["42"]["class_type"] == "ConditioningKrea2Rebalance"
        assert graph["42"]["inputs"]["conditioning"] == ["40", 0]
        assert graph["43"]["class_type"] == "ComfySwitchNode"
        assert graph["40"]["inputs"]["switch"] == ["16", 0]
        assert graph["40"]["inputs"]["on_false"] == ["20", 0]
        assert graph["40"]["inputs"]["on_true"] == ["31", 0]
        assert graph["41"]["inputs"]["switch"] == ["16", 0]
        assert graph["41"]["inputs"]["on_false"] == ["21", 0]
        assert graph["41"]["inputs"]["on_true"] == ["32", 0]
        assert graph["43"]["inputs"]["switch"] == ["17", 0]
        assert graph["43"]["inputs"]["on_false"] == ["40", 0]
        assert graph["43"]["inputs"]["on_true"] == ["42", 0]
        assert graph["51"]["inputs"]["positive"] == ["43", 0]
        assert graph["51"]["inputs"]["negative"] == ["41", 0]


class TestSeedReportedOnEveryReturnPath:
    """The seed is the handle a run is repeated with, so it is reported wherever the run
    stops. `seed` defaults to -1 on render tools, which means random: a run that
    stops before producing an image has still consumed a seed, and a retry that cannot
    name it renders a different image from the same prompt. The seed reached the tool
    already resolved - `resolve_seed` runs in the tool, not in the engine - so every path
    here starts from a value the engine only has to carry.

    Each failure is injected on its own, for the reason the transport class above gives:
    one assertion per stage says which stage stopped reporting.
    """

    WF = {"1": {"class_type": "UNETLoader"}}
    SEED = 810001

    def _stops_at(self, monkeypatch, tmp_path, stage):
        _healthy_client(monkeypatch)
        if stage == 'health':
            monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)
        elif stage == 'probe':
            _boom(monkeypatch, "queue_status", urllib.error.URLError("reset"))
        elif stage == 'queue_full':
            monkeypatch.setattr(
                comfyui_client, "queue_status",
                lambda: {"running": ["a", "b"], "pending": []})
        elif stage == 'submit':
            _boom(monkeypatch, "submit_workflow", urllib.error.URLError("reset"))
        elif stage == 'poll':
            _boom(monkeypatch, "poll_result", TimeoutError("did not complete"))
        elif stage == 'download':
            _boom(monkeypatch, "download_image", urllib.error.HTTPError(
                "http://x/view", 404, "Not Found", None, None))
        else:
            raise AssertionError(f"stage '{stage}' is not one this test injects")
        dest = str(tmp_path / "wip" / "char_a_face_34_l.png")
        return comfyui_render.execute_comfy_workflow(self.WF, dest, self.SEED)

    @pytest.mark.parametrize(
        'stage', ['health', 'probe', 'queue_full', 'submit', 'poll', 'download'])
    def test_failure_still_names_the_seed(self, monkeypatch, tmp_path, stage):
        out = self._stops_at(monkeypatch, tmp_path, stage)
        assert f"(Seed: {self.SEED})" in out, (
            f"a run stopped at '{stage}' without naming its seed: {out}")

    def test_success_names_the_seed(self, monkeypatch, tmp_path):
        _healthy_client(monkeypatch)
        dest = str(tmp_path / "wip" / "char_a_face_34_l.png")
        out = comfyui_render.execute_comfy_workflow(self.WF, dest, self.SEED)
        assert f"(Seed: {self.SEED})" in out

    def test_a_graph_without_a_sampler_names_no_seed(self, monkeypatch, tmp_path):
        """remBG's workflow consumes no seed, so a number beside it would advertise a
        reproducibility the run does not have."""
        _healthy_client(monkeypatch)
        dest = str(tmp_path / "wip" / "img_a.png")
        out = comfyui_render.execute_comfy_workflow(self.WF, dest)
        assert "Seed" not in out
