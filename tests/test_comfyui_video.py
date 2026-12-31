import inspect
from pathlib import Path
import pytest

import cv2
import numpy as np
import yaml

from yolkmcp_studio.core import comfyui_client, comfyui_engine
from yolkmcp_studio.core.asset_checker import AssetSheet
from yolkmcp_studio.core.edit_comfyui_workflow import (
    LTX_A2V_PASS2_NODES as _A2V_PASS2_NODES,
    LTX_KEYFRAMES_PASS2_NODES as _KEYFRAMES_PASS2_NODES,
    MINIMAX_PASS2_NODES as _MINIMAX_PASS2_NODES,
    align_minimax_frames,
    validate_workflow_links,
)
from yolkmcp.core.io_manager import get_sidecar_bulk, read_seed_sidecar
from yolkmcp.core.install_paths import DEFAULT_CONFIG_PATH
from yolkmcp_studio.packs.comfyui.comfyui_video_render import (
    render_video_comfyui_ltx25_a2v,
    render_video_comfyui_ltx25_keyframes,
    render_video_comfyui_minimax_a2v,
    render_video_comfyui_minimax_keyframes,
)


@pytest.fixture
def fake_execute(monkeypatch):
    """Intercept execute_comfy_workflow and record passed arguments."""
    captured = {}

    def _mock_execute(workflow, destination_path, seed, asset_type="image", tool="", metadata=None):
        captured["workflow"] = workflow
        captured["destination_path"] = destination_path
        captured["seed"] = seed
        captured["asset_type"] = asset_type
        captured["tool"] = tool
        captured["metadata"] = metadata
        return f"Render completed. Saved to: {destination_path} (Seed: {seed})"

    monkeypatch.setattr(
        "yolkmcp_studio.packs.comfyui.comfyui_video_render.execute_comfy_workflow",
        _mock_execute,
    )
    return captured


@pytest.fixture
def fake_upload(monkeypatch):
    """Intercept upload_image and record passed path."""
    uploaded = {}

    def _mock_upload(path):
        uploaded["path"] = path
        return f"uploaded_{path.name}"

    monkeypatch.setattr(comfyui_client, "upload_image", _mock_upload)
    return uploaded


def _mock_real_video_client(monkeypatch):
    """Mock ComfyUI network calls so execute_comfy_workflow writes a real .mp4 + .seed sidecar."""
    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
    monkeypatch.setattr(comfyui_client, "queue_status", lambda: {"running": [], "pending": []})
    monkeypatch.setattr(comfyui_client, "submit_workflow", lambda _wf: "pid-vid-seed")
    monkeypatch.setattr(
        comfyui_client,
        "poll_result",
        lambda _pid, asset_type="image": {"filename": "out.mp4", "subfolder": "", "type": "output"},
    )

    def _write_mp4(_info, destination_path):
        p = Path(destination_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
        for _ in range(4):
            writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
        writer.release()

    monkeypatch.setattr(comfyui_client, "download_image", _write_mp4)
    monkeypatch.setattr(comfyui_client, "free_memory", lambda *args, **kwargs: True)


def _find_dangling_links(workflow: dict) -> list[str]:
    return [
        f"{nid}.{k} -> {v[0]}"
        for nid, node in workflow.items()
        for k, v in node.get("inputs", {}).items()
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)
        and v[0] not in workflow
    ]


class TestRenderVideoComfyuiLTX25A2V:
    """Unified LTX-2.5 All-to-Video (a2v_ltx_2.5.json): T2V (0 refs) and single-frame I2V (1 ref)."""

    def test_requires_valid_project_root(self):
        res = render_video_comfyui_ltx25_a2v(
            prompt="A car driving fast",
            name="car_test",
            project_root="",
        )
        assert res.startswith("Error: project_root is required")

    @pytest.mark.parametrize("empty_refs", [None, [], "", "   "])
    def test_t2v_mode_bypasses_and_prunes_i2v_nodes_with_metadata(self, tmp_path, fake_execute, empty_refs):
        res = render_video_comfyui_ltx25_a2v(
            prompt="A hunter in the snow",
            name="hunter_shot",
            project_root=str(tmp_path),
            references=empty_refs,
            width=1920,
            height=1080,
            duration=8,
            frame_rate=30,
            seed=42,
            view="take1",
        )
        assert "Render completed" in res
        assert fake_execute["asset_type"] == "video"
        assert fake_execute["tool"] == "render_video_comfyui_ltx25_a2v"
        assert fake_execute["seed"] == 42
        assert fake_execute["destination_path"].replace("\\", "/").endswith(
            "wip/vid_hunter_shot_take1.mp4"
        )

        wf = fake_execute["workflow"]
        assert wf["398:363"]["inputs"]["value"] is True
        assert wf["398:377"]["inputs"]["video_latent"] == ["398:356", 0]
        assert wf["398:340"]["inputs"]["video_latent"] == ["398:348", 0]
        assert wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
        assert wf["398:341"]["inputs"]["sampler_name"] == "euler"
        for popped in ("395", "398:351", "398:350", "398:357", "398:349"):
            assert popped not in wf, f"node {popped} should be popped in T2V mode"
        assert _find_dangling_links(wf) == []

        assert wf["398:376"]["inputs"]["value"] == "A hunter in the snow"
        assert wf["398:364"]["inputs"]["text"] == ["398:376", 0]
        assert wf["398:362"]["inputs"]["value"] == 8
        assert wf["398:361"]["inputs"]["value"] == 30
        assert wf["398:372"]["inputs"]["value"] == 1920
        assert wf["398:360"]["inputs"]["value"] == 1080
        assert wf["398:339"]["inputs"]["noise_seed"] == 42
        assert wf["75"]["inputs"]["filename_prefix"] == "vid_hunter_shot_take1"

        meta = fake_execute["metadata"]
        assert meta["prompt"] == "A hunter in the snow"
        assert meta["workflow"]["file"] == "a2v_ltx_2.5.json"
        assert len(meta["workflow"]["sha256"]) == 12
        assert meta["references"] == []
        assert meta["params"] == {
            "width": 1920,
            "height": 1080,
            "duration": 8,
            "frame_rate": 30,
            "view": "take1",
            "two_pass": True,
        }

    def test_default_dimensions_are_1280x704(self, tmp_path, fake_execute):
        render_video_comfyui_ltx25_a2v(
            prompt="Static test",
            name="def_h",
            project_root=str(tmp_path),
            seed=1,
        )
        wf = fake_execute["workflow"]
        assert wf["398:372"]["inputs"]["value"] == 1280
        assert wf["398:360"]["inputs"]["value"] == 704

    def test_random_seed_generated_when_negative_one(self, tmp_path, fake_execute):
        render_video_comfyui_ltx25_a2v(
            prompt="Random shot",
            name="rnd_test",
            project_root=str(tmp_path),
            seed=-1,
        )
        assert fake_execute["seed"] > 0
        assert fake_execute["workflow"]["398:339"]["inputs"]["noise_seed"] == fake_execute["seed"]

    def test_i2v_fails_if_reference_missing(self, tmp_path):
        res = render_video_comfyui_ltx25_a2v(
            prompt="Animate this photo",
            name="photo_anim",
            references="input/non_existent.png",
            project_root=str(tmp_path),
        )
        assert res.startswith("Error:")
        assert "not found" in res.lower()

    @pytest.mark.parametrize("multi_refs", [["a.png", "b.png"], "a.png, b.png", ["a.png", "b.png", "c.png"]])
    def test_refuses_more_than_one_reference_directing_to_keyframes(self, tmp_path, multi_refs):
        res = render_video_comfyui_ltx25_a2v(
            prompt="Animate this photo",
            name="photo_anim",
            references=multi_refs,
            project_root=str(tmp_path),
        )
        assert res.startswith("Error:")
        assert "accepts 0 or 1 reference" in res
        assert "render_video_comfyui_ltx25_keyframes" in res

    @pytest.mark.parametrize("as_list", [False, True])
    def test_i2v_uploads_reference_mutates_workflow_and_sets_metadata(
        self, tmp_path, fake_execute, fake_upload, as_list
    ):
        input_dir = tmp_path / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        frame_file = input_dir / "start_frame.png"
        frame_file.write_bytes(b"dummy_image_data")
        refs = ["input/start_frame.png"] if as_list else "input/start_frame.png"

        res = render_video_comfyui_ltx25_a2v(
            prompt="The cyborg smiles",
            name="cyborg_shot",
            references=refs,
            project_root=str(tmp_path),
            duration=4,
            frame_rate=24,
            seed=12345,
            view="take2",
        )
        assert "Render completed" in res
        assert fake_execute["asset_type"] == "video"
        assert fake_execute["tool"] == "render_video_comfyui_ltx25_a2v"
        assert fake_execute["seed"] == 12345
        assert fake_execute["destination_path"].replace("\\", "/").endswith(
            "wip/vid_cyborg_shot_take2.mp4"
        )
        assert fake_upload["path"] == frame_file

        wf = fake_execute["workflow"]
        assert wf["395"]["inputs"]["image"] == "uploaded_start_frame.png"
        assert wf["398:363"]["inputs"]["value"] is False
        assert wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
        assert wf["398:341"]["inputs"]["sampler_name"] == "euler"
        for kept in ("395", "398:351", "398:350", "398:357", "398:349"):
            assert kept in wf
        assert _find_dangling_links(wf) == []
        assert wf["398:376"]["inputs"]["value"] == "The cyborg smiles"
        assert wf["398:364"]["inputs"]["text"] == ["398:376", 0]
        assert wf["398:362"]["inputs"]["value"] == 4
        assert wf["398:361"]["inputs"]["value"] == 24
        assert wf["398:372"]["inputs"]["value"] == 1280
        assert wf["398:360"]["inputs"]["value"] == 704
        assert wf["398:339"]["inputs"]["noise_seed"] == 12345
        assert wf["75"]["inputs"]["filename_prefix"] == "vid_cyborg_shot_take2"

        meta = fake_execute["metadata"]
        assert meta["prompt"] == "The cyborg smiles"
        assert meta["workflow"]["file"] == "a2v_ltx_2.5.json"
        assert len(meta["workflow"]["sha256"]) == 12
        assert meta["references"] == ["input/start_frame.png"]
        assert meta["params"] == {
            "width": 1280,
            "height": 704,
            "duration": 4,
            "frame_rate": 24,
            "view": "take2",
            "two_pass": True,
        }

    @pytest.mark.parametrize("is_i2v", [False, True])
    @pytest.mark.parametrize("two_pass", [False, True])
    def test_two_pass_toggle_t2v_and_i2v_rewires_and_prunes_cleanly(
        self, tmp_path, fake_execute, fake_upload, is_i2v, two_pass
    ):
        refs = None
        if is_i2v:
            input_dir = tmp_path / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            (input_dir / "start.png").write_bytes(b"png")
            refs = "input/start.png"

        res = render_video_comfyui_ltx25_a2v(
            prompt="Camera pushes forward through mist",
            name="mist_shot",
            references=refs,
            project_root=str(tmp_path),
            seed=909,
            two_pass=two_pass,
        )
        assert "Render completed" in res
        wf = fake_execute["workflow"]
        assert _find_dangling_links(wf) == []
        assert wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
        assert fake_execute["metadata"]["params"]["two_pass"] is two_pass

        if two_pass:
            expected_present = set(_A2V_PASS2_NODES) - (set() if is_i2v else {"398:349"})
            for nid in expected_present:
                assert nid in wf, f"Pass 2 node {nid} missing when two_pass=True"
            assert wf["398:341"]["inputs"]["sampler_name"] == "euler"
            assert wf["398:374"]["inputs"]["samples"] == ["398:369", 0]
            assert wf["398:358"]["inputs"]["samples"] == ["398:369", 1]
        else:
            for nid in _A2V_PASS2_NODES:
                assert nid not in wf, f"Pass 2 node {nid} must be removed when two_pass=False"
            assert wf["398:374"]["inputs"]["samples"] == ["398:367", 0]
            assert wf["398:358"]["inputs"]["samples"] == ["398:367", 1]
            if is_i2v:
                for p1_i2v in ("395", "398:351", "398:350", "398:357"):
                    assert p1_i2v in wf
            else:
                for t2v_pruned in ("395", "398:351", "398:350", "398:357"):
                    assert t2v_pruned not in wf

    @pytest.mark.parametrize("two_pass", [False, True])
    def test_two_pass_persisted_in_seed_sidecar(self, tmp_path, monkeypatch, two_pass):
        _mock_real_video_client(monkeypatch)
        res = render_video_comfyui_ltx25_a2v(
            prompt="Draft snow scene",
            name="snow_seed",
            project_root=str(tmp_path),
            seed=313,
            view=f"tp_{int(two_pass)}",
            two_pass=two_pass,
        )
        assert "Render completed" in res
        dest = tmp_path / "wip" / f"vid_snow_seed_tp_{int(two_pass)}.mp4"
        meta = read_seed_sidecar(dest)
        assert meta["tool"] == "render_video_comfyui_ltx25_a2v"
        assert meta["workflow"]["file"] == "a2v_ltx_2.5.json"
        assert meta["params"]["two_pass"] is two_pass


class TestRenderVideoComfyuiLTX25Keyframes:
    def test_signature_linear_prompt_and_omits_legacy_params(self):
        params = inspect.signature(render_video_comfyui_ltx25_keyframes).parameters
        assert list(params.keys())[0] == "prompt"
        assert params["prompt"].default is inspect.Parameter.empty
        assert params["two_pass"].default is True
        assert "asset_type" not in params
        assert "guide_strength_mid" not in params

        a2v_params = inspect.signature(render_video_comfyui_ltx25_a2v).parameters
        assert a2v_params["two_pass"].default is True

    def test_requires_valid_project_root(self):
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Turntable rotation",
            name="turntable_test",
            references=["ref1.png", "ref2.png"],
            project_root="",
        )
        assert res.startswith("Error: project_root is required")

    def test_rejects_single_reference(self, tmp_path):
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Turntable rotation",
            name="turntable_test",
            references=["ref1.png"],
            project_root=str(tmp_path),
        )
        assert "needs at least 2 entries" in res

    def test_keyframe_count_bounds_2_to_8_open_and_loop(self, tmp_path, fake_execute, fake_upload):
        """Enforces 2..8 keyframe bounds: up to 8 open (loop=False), up to 7 open-initial when loop=True."""
        # Open sequence: 8 keyframes succeed (stations 0..7 -> kg4..kg7), 9 rejected
        refs_8 = self._create_wip_refs(tmp_path, count=8)
        res_8 = render_video_comfyui_ltx25_keyframes(
            prompt="Eight keyframe sequence",
            name="seq8",
            references=refs_8,
            loop=False,
            project_root=str(tmp_path),
            seed=11,
        )
        assert "Render completed" in res_8
        wf8 = fake_execute["workflow"]
        for idx in range(4, 8):
            assert f"kg{idx}a" in wf8 and f"kg{idx}b" in wf8
        assert _find_dangling_links(wf8) == []

        refs_9 = self._create_wip_refs(tmp_path, count=9)
        err_9 = render_video_comfyui_ltx25_keyframes(
            prompt="Too many keyframes",
            name="seq9",
            references=refs_9,
            loop=False,
            project_root=str(tmp_path),
        )
        assert err_9.startswith("Error:")
        assert "at most 8" in err_9

        # Closed loop: 7 distinct keyframes -> 8 stations succeed; 8 distinct rejected; 8 pre-closed succeed
        refs_7 = self._create_wip_refs(tmp_path, count=7)
        res_7_loop = render_video_comfyui_ltx25_keyframes(
            prompt="Seven-station closed loop",
            name="loop7",
            references=refs_7,
            loop=True,
            project_root=str(tmp_path),
            seed=12,
        )
        assert "Render completed" in res_7_loop
        assert len(fake_execute["metadata"]["params"]["strengths"]) == 8
        assert fake_execute["metadata"]["params"]["strengths"][-1] == 0.85
        assert _find_dangling_links(fake_execute["workflow"]) == []

        err_8_loop = render_video_comfyui_ltx25_keyframes(
            prompt="Too many loop keyframes",
            name="loop8",
            references=refs_8,
            loop=True,
            project_root=str(tmp_path),
        )
        assert err_8_loop.startswith("Error:")
        assert "at most 7" in err_8_loop

        pre_closed_8 = refs_7 + [refs_7[0]]
        res_pre8 = render_video_comfyui_ltx25_keyframes(
            prompt="Pre-closed eight-station loop",
            name="pre8",
            references=pre_closed_8,
            loop=True,
            project_root=str(tmp_path),
            seed=13,
        )
        assert "Render completed" in res_pre8
        assert _find_dangling_links(fake_execute["workflow"]) == []

    @pytest.mark.parametrize("as_csv", [False, True])
    def test_loop_true_extends_3refs_to_4stations_closed_loop(self, tmp_path, fake_execute, fake_upload, as_csv):
        wip_dir = tmp_path / "wip"
        wip_dir.mkdir(parents=True, exist_ok=True)
        for r in ["r0.png", "r1.png", "r2.png"]:
            (wip_dir / r).write_bytes(b"data")

        refs = "wip/r0.png, wip/r1.png, wip/r2.png" if as_csv else ["wip/r0.png", "wip/r1.png", "wip/r2.png"]
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Elena turntable 360",
            name="elena",
            references=refs,
            project_root=str(tmp_path),
            loop=True,
            duration=5,
            frame_rate=24,
            seed=42,
            view="body_turntable",
        )
        assert "Render completed" in res
        assert fake_execute["tool"] == "render_video_comfyui_ltx25_keyframes"
        assert fake_execute["metadata"]["workflow"]["file"] == "keyframes_ltx_2.5.json"
        assert len(fake_execute["metadata"]["workflow"]["sha256"]) == 12
        assert fake_execute["metadata"]["params"]["two_pass"] is True
        assert fake_execute["metadata"]["params"]["strengths"] == [1.0, 0.65, 0.65, 0.85]
        wf = fake_execute["workflow"]
        assert wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
        assert wf["398:341"]["inputs"]["sampler_name"] == "euler"

        # Check guide stations across the 2 passes
        # 3 refs with loop=True became 4 stations: r0, r1, r2, r0
        assert wf["504"]["inputs"]["frame_idx"] == 0
        assert wf["514"]["inputs"]["frame_idx"] == 40
        assert wf["524"]["inputs"]["frame_idx"] == 80
        assert wf["534"]["inputs"]["frame_idx"] == 120

        # Start pinned at 1.0, middle at 0.65, loop closing station at 0.85
        assert wf["504"]["inputs"]["strength"] == 1.0
        assert wf["514"]["inputs"]["strength"] == 0.65
        assert wf["524"]["inputs"]["strength"] == 0.65
        assert wf["534"]["inputs"]["strength"] == 0.85

        # Pass 2 matches pass 1
        assert wf["604"]["inputs"]["frame_idx"] == 0
        assert wf["634"]["inputs"]["frame_idx"] == 120
        assert wf["604"]["inputs"]["strength"] == 1.0
        assert wf["634"]["inputs"]["strength"] == 0.85

    def test_loop_false_keeps_exact_references_and_prunes_stations(self, tmp_path, fake_execute, fake_upload):
        wip_dir = tmp_path / "wip"
        wip_dir.mkdir(parents=True, exist_ok=True)
        for r in ["f_start.png", "f_mid.png", "f_end.png"]:
            (wip_dir / r).write_bytes(b"data")

        res = render_video_comfyui_ltx25_keyframes(
            prompt="Elena face sweep left to right",
            name="elena",
            references=["wip/f_start.png", "wip/f_mid.png", "wip/f_end.png"],
            project_root=str(tmp_path),
            loop=False,
            duration=5,
            frame_rate=24,
            seed=42,
            view="face_sweep",
        )
        assert "Render completed" in res
        assert fake_execute["tool"] == "render_video_comfyui_ltx25_keyframes"
        assert fake_execute["metadata"]["workflow"]["file"] == "keyframes_ltx_2.5.json"
        assert len(fake_execute["metadata"]["workflow"]["sha256"]) == 12
        assert fake_execute["metadata"]["params"]["strengths"] == [1.0, 0.65, 1.0]
        wf = fake_execute["workflow"]

        # 3 refs with loop=False leaves exactly 3 stations (station 4 was pruned)
        assert "534" not in wf
        assert "634" not in wf
        assert wf["504"]["inputs"]["frame_idx"] == 0
        assert wf["514"]["inputs"]["frame_idx"] == 60
        assert wf["524"]["inputs"]["frame_idx"] == 120
        assert wf["504"]["inputs"]["strength"] == 1.0
        assert wf["514"]["inputs"]["strength"] == 0.65
        assert wf["524"]["inputs"]["strength"] == 1.0
        assert wf["624"]["inputs"]["strength"] == 1.0

        # Consumers of pass1 and pass2 tails now point to 524 and 624
        assert wf["540"]["inputs"]["positive"][0] == "524"
        assert wf["540"]["inputs"]["negative"][0] == "524"
        assert wf["640"]["inputs"]["positive"][0] == "624"
        assert wf["640"]["inputs"]["negative"][0] == "624"

    @pytest.mark.parametrize(
        "ref_names,loop,expected_strengths",
        [
            (["r0.png", "r0.png"], True, [1.0, 0.85]),
            (["r0.png", "r1.png"], True, [1.0, 0.65, 0.85]),
            (["r0.png", "r1.png", "r2.png"], True, [1.0, 0.65, 0.65, 0.85]),
            (["r0.png", "r1.png", "r2.png", "r3.png"], True, [1.0, 0.65, 0.65, 0.65, 0.85]),
            (["r0.png", "r1.png"], False, [1.0, 1.0]),
            (["r0.png", "r1.png", "r2.png"], False, [1.0, 0.65, 1.0]),
            (["r0.png", "r1.png", "r2.png", "r3.png"], False, [1.0, 0.65, 0.65, 1.0]),
        ],
    )
    def test_default_closing_strength_loop_true_vs_loop_false(
        self, tmp_path, fake_execute, fake_upload, ref_names, loop, expected_strengths
    ):
        wip_dir = tmp_path / "wip"
        wip_dir.mkdir(parents=True, exist_ok=True)
        for name in set(ref_names):
            (wip_dir / name).write_bytes(b"data")

        res = render_video_comfyui_ltx25_keyframes(
            prompt="Smooth turnaround cadence test",
            name="strength_case",
            references=[f"wip/{n}" for n in ref_names],
            project_root=str(tmp_path),
            loop=loop,
            seed=42,
        )
        assert "Render completed" in res
        assert fake_execute["metadata"]["params"]["strengths"] == expected_strengths

        wf = fake_execute["workflow"]
        pass1_ids = ["504", "514", "524", "534"] + [f"kg{i}a" for i in range(4, len(expected_strengths))]
        pass2_ids = ["604", "614", "624", "634"] + [f"kg{i}b" for i in range(4, len(expected_strengths))]
        actual_p1 = [wf[pass1_ids[i]]["inputs"]["strength"] for i in range(len(expected_strengths))]
        actual_p2 = [wf[pass2_ids[i]]["inputs"]["strength"] for i in range(len(expected_strengths))]
        assert actual_p1 == expected_strengths
        assert actual_p2 == expected_strengths
        assert _find_dangling_links(wf) == []

    def test_explicit_strengths_override_default_closing_strength(self, tmp_path, fake_execute, fake_upload):
        refs = self._create_wip_refs(tmp_path, count=2)
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Explicit strength override",
            name="override_test",
            references=refs,
            strengths=[0.95, 0.5, 0.75],
            loop=True,
            project_root=str(tmp_path),
            seed=7,
        )
        assert "Render completed" in res
        assert fake_execute["metadata"]["params"]["strengths"] == [0.95, 0.5, 0.75]
        wf = fake_execute["workflow"]
        assert wf["504"]["inputs"]["strength"] == 0.95
        assert wf["514"]["inputs"]["strength"] == 0.5
        assert wf["524"]["inputs"]["strength"] == 0.75
        assert wf["624"]["inputs"]["strength"] == 0.75

    def test_clones_station_chain_beyond_4_stations_cleanly(self, tmp_path, fake_execute, fake_upload):
        wip_dir = tmp_path / "wip"
        wip_dir.mkdir(parents=True, exist_ok=True)
        refs = [f"r{i}.png" for i in range(5)]
        for r in refs:
            (wip_dir / r).write_bytes(b"data")

        res = render_video_comfyui_ltx25_keyframes(
            prompt="5-keyframe multi-step motion",
            name="action",
            references=[f"wip/{r}" for r in refs],
            project_root=str(tmp_path),
            loop=False,
            duration=5,
            frame_rate=24,
            seed=42,
        )
        assert "Render completed" in res
        assert fake_execute["tool"] == "render_video_comfyui_ltx25_keyframes"
        assert fake_execute["metadata"]["workflow"]["file"] == "keyframes_ltx_2.5.json"
        assert len(fake_execute["metadata"]["workflow"]["sha256"]) == 12
        wf = fake_execute["workflow"]

        # Station 4 (index 4) was cloned as kg4a and kg4b
        assert "kg4a" in wf
        assert "kg4b" in wf

        # Verify correct slot wiring on cloned nodes
        assert wf["kg4a"]["inputs"]["positive"] == ["534", 0]
        assert wf["kg4a"]["inputs"]["negative"] == ["534", 1]
        assert wf["kg4a"]["inputs"]["latent"] == ["534", 2]

        assert wf["kg4b"]["inputs"]["positive"] == ["634", 0]
        assert wf["kg4b"]["inputs"]["negative"] == ["634", 1]
        assert wf["kg4b"]["inputs"]["latent"] == ["634", 2]

        assert _find_dangling_links(wf) == []

    @pytest.mark.parametrize("ref_count", [2, 3, 4, 5])
    @pytest.mark.parametrize("loop", [False, True])
    @pytest.mark.parametrize("two_pass", [False, True])
    def test_two_pass_toggle_across_station_counts_and_loop_modes(
        self, tmp_path, fake_execute, fake_upload, ref_count, loop, two_pass
    ):
        refs = self._create_wip_refs(tmp_path, count=ref_count)
        total_stations = ref_count + (1 if loop else 0)

        res = render_video_comfyui_ltx25_keyframes(
            prompt="Controlled motion across keyframes",
            name="tp_kf",
            references=refs,
            project_root=str(tmp_path),
            loop=loop,
            seed=777,
            two_pass=two_pass,
        )
        assert "Render completed" in res
        wf = fake_execute["workflow"]
        assert _find_dangling_links(wf) == []
        assert wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
        assert wf["398:339"]["inputs"]["noise_seed"] == 777
        assert fake_execute["metadata"]["params"]["two_pass"] is two_pass

        expected_last_p1 = (
            ["504", "514", "524", "534"][total_stations - 1]
            if total_stations <= 4
            else f"kg{total_stations - 1}a"
        )
        assert wf["540"]["inputs"]["positive"][0] == expected_last_p1
        assert wf["540"]["inputs"]["negative"][0] == expected_last_p1

        if two_pass:
            assert wf["398:341"]["inputs"]["sampler_name"] == "euler"
            assert wf["398:338"]["inputs"]["noise_seed"] == 777
            assert wf["398:374"]["inputs"]["samples"] == ["640", 2]
            assert wf["398:358"]["inputs"]["samples"] == ["398:369", 1]
            for extra_idx in range(4, total_stations):
                assert f"kg{extra_idx}a" in wf
                assert f"kg{extra_idx}b" in wf
        else:
            for nid in _KEYFRAMES_PASS2_NODES:
                assert nid not in wf, f"Pass 2 node {nid} must be removed when two_pass=False"
            assert not any(nid.startswith("kg") and nid.endswith("b") for nid in wf)
            for extra_idx in range(4, total_stations):
                assert f"kg{extra_idx}a" in wf
            assert wf["398:374"]["inputs"]["samples"] == ["540", 2]
            assert wf["398:358"]["inputs"]["samples"] == ["398:367", 1]

    @pytest.mark.parametrize("two_pass", [False, True])
    def test_two_pass_persisted_in_seed_sidecar(self, tmp_path, monkeypatch, fake_upload, two_pass):
        _mock_real_video_client(monkeypatch)
        refs = self._create_wip_refs(tmp_path, count=3)
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Turntable draft persistence",
            name="hero_kf",
            references=refs,
            project_root=str(tmp_path),
            loop=True,
            seed=414,
            view=f"tp_{int(two_pass)}",
            two_pass=two_pass,
        )
        assert "Render completed" in res
        dest = tmp_path / "wip" / f"vid_hero_kf_tp_{int(two_pass)}.mp4"
        meta = read_seed_sidecar(dest)
        assert meta["tool"] == "render_video_comfyui_ltx25_keyframes"
        assert meta["workflow"]["file"] == "keyframes_ltx_2.5.json"
        assert meta["params"]["two_pass"] is two_pass
        assert meta["params"]["strengths"] == [1.0, 0.65, 0.65, 0.85]

    @staticmethod
    def _create_wip_refs(tmp_path: Path, count: int = 3) -> list[str]:
        wip_dir = tmp_path / "wip"
        wip_dir.mkdir(parents=True, exist_ok=True)
        refs = []
        for idx in range(count):
            rel = f"wip/ref_{idx}.png"
            (tmp_path / rel).write_bytes(b"data")
            refs.append(rel)
        return refs

    @pytest.mark.parametrize("empty_prompt", ["", "   "])
    def test_linear_empty_prompt_returns_error(self, tmp_path, empty_prompt):
        refs = self._create_wip_refs(tmp_path, count=2)
        res = render_video_comfyui_ltx25_keyframes(
            prompt=empty_prompt,
            name="standalone_test",
            references=refs,
            project_root=str(tmp_path),
        )
        assert res.startswith("Error:")
        assert "prompt is required" in res

    @pytest.mark.parametrize("bad_prompt", ["[Insert motion description]", "{turntable_prompt}", "Orbit {{angle}}"])
    def test_linear_rejects_unresolved_slot(self, tmp_path, bad_prompt):
        refs = self._create_wip_refs(tmp_path, count=2)
        res = render_video_comfyui_ltx25_keyframes(
            prompt=bad_prompt,
            name="standalone_test",
            references=refs,
            project_root=str(tmp_path),
        )
        assert res.startswith("Error:")
        assert "unresolved slot" in res

    def test_linear_sends_verbatim_prompt_without_scaffold_or_sheet_lookup(
        self, tmp_path, monkeypatch, fake_execute, fake_upload
    ):
        refs = self._create_wip_refs(tmp_path, count=2)
        (tmp_path / "wip" / "char_hero_sheet.md").write_text(
            "# hero\n\n## Turntable\n- **Body Turntable:** Should never be read\n",
            encoding="utf-8",
        )

        def _forbid_lookup(*args, **kwargs):
            raise AssertionError("Keyframes render must not perform asset sheet lookup")

        monkeypatch.setattr(AssetSheet, "load", classmethod(_forbid_lookup))

        res = render_video_comfyui_ltx25_keyframes(
            prompt="  Tracking shot through foggy pine forest  ",
            name="hero",
            references=refs,
            project_root=str(tmp_path),
            view="body_turntable",
            seed=77,
        )
        assert "Render completed" in res
        assert fake_execute["tool"] == "render_video_comfyui_ltx25_keyframes"
        assert fake_execute["metadata"]["workflow"]["file"] == "keyframes_ltx_2.5.json"
        assert len(fake_execute["metadata"]["workflow"]["sha256"]) == 12
        wf = fake_execute["workflow"]
        assert wf["398:376"]["inputs"]["value"] == "Tracking shot through foggy pine forest"
        assert wf["398:364"]["inputs"]["text"] == ["398:376", 0]
        assert "Static locked-off camera" not in wf["398:376"]["inputs"]["value"]
        assert "{turntable_prompt}" not in wf["398:376"]["inputs"]["value"]
        assert "Should never be read" not in wf["398:376"]["inputs"]["value"]

    def test_pre_closed_loop_preserves_station_count_and_custom_positions(
        self, tmp_path, fake_execute, monkeypatch
    ):
        wip_dir = tmp_path / "wip"
        wip_dir.mkdir(parents=True, exist_ok=True)
        for r in ["r0.png", "r1.png"]:
            (wip_dir / r).write_bytes(b"data")

        uploaded_names = []

        def _unique_upload(path):
            name = f"up_{len(uploaded_names)}_{path.name}"
            uploaded_names.append(name)
            return name

        monkeypatch.setattr(comfyui_client, "upload_image", _unique_upload)

        res = render_video_comfyui_ltx25_keyframes(
            prompt="Smooth turnaround",
            name="elena",
            references=["wip/r0.png", "wip/r1.png", "wip/r0.png"],
            project_root=str(tmp_path),
            loop=True,
            frame_positions=[0, 50, 120],
            duration=5,
            frame_rate=24,
            seed=42,
        )
        assert "Render completed" in res
        assert len(uploaded_names) == 2

        wf = fake_execute["workflow"]
        assert "534" not in wf
        assert "634" not in wf
        assert wf["501"]["inputs"]["image"] == "up_0_r0.png"
        assert wf["511"]["inputs"]["image"] == "up_1_r1.png"
        assert wf["521"]["inputs"]["image"] == "up_0_r0.png"
        assert wf["504"]["inputs"]["frame_idx"] == 0
        assert wf["514"]["inputs"]["frame_idx"] == 50
        assert wf["524"]["inputs"]["frame_idx"] == 120
        assert fake_execute["metadata"]["params"]["strengths"] == [1.0, 0.65, 0.85]

    @pytest.mark.parametrize("duration,frame_rate", [(0, 24), (-1, 24), (5, 0), (5, -24)])
    def test_rejects_non_positive_duration_or_frame_rate(self, tmp_path, duration, frame_rate):
        refs = self._create_wip_refs(tmp_path, count=2)
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Smooth turnaround",
            name="elena",
            references=refs,
            project_root=str(tmp_path),
            duration=duration,
            frame_rate=frame_rate,
        )
        assert res.startswith("Error:")
        assert "positive integers" in res

    def test_loads_keyframes_workflow_template_and_records_metadata(self, tmp_path, monkeypatch, fake_execute, fake_upload):
        refs = self._create_wip_refs(tmp_path, count=2)
        loaded_files = []
        real_load = comfyui_engine.load_workflow

        def spy_load(filename, *args, **kwargs):
            loaded_files.append(filename)
            return real_load(filename, *args, **kwargs)

        monkeypatch.setattr("yolkmcp_studio.packs.comfyui.comfyui_video_render.load_workflow", spy_load)
        res = render_video_comfyui_ltx25_keyframes(
            prompt="Smooth camera pan",
            name="pan_shot",
            references=refs,
            project_root=str(tmp_path),
            seed=55,
        )
        assert "Render completed" in res
        assert loaded_files == ["keyframes_ltx_2.5.json"]
        assert fake_execute["metadata"]["workflow"]["file"] == "keyframes_ltx_2.5.json"
        assert len(fake_execute["metadata"]["workflow"]["sha256"]) == 12


class TestComfyUIVideoEngineAndConfig:
    @pytest.mark.parametrize("workflow_file", ["a2v_ltx_2.5.json", "keyframes_ltx_2.5.json"])
    def test_ltx25_workflow_templates_pin_pass1_euler_ancestral_and_pass2_euler(self, workflow_file):
        """Both LTX-2.5 workflows use euler_ancestral on Pass 1 (398:352) and euler on Pass 2 (398:341)."""
        wf = comfyui_engine.load_workflow(workflow_file)
        assert wf["398:352"]["class_type"] == "KSamplerSelect"
        assert wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
        assert wf["398:344"]["inputs"]["sampler"] == ["398:352", 0]

        assert wf["398:341"]["class_type"] == "KSamplerSelect"
        assert wf["398:341"]["inputs"]["sampler_name"] == "euler"
        assert wf["398:368"]["inputs"]["sampler"] == ["398:341", 0]
        assert _find_dangling_links(wf) == []

    @pytest.mark.parametrize("workflow_file", ["a2v_ltx_2.5.json", "keyframes_ltx_2.5.json"])
    def test_ltx25_workflow_templates_pin_32px_and_8k_plus_1_temporal_math(self, workflow_file):
        """Both LTX-2.5 workflows enforce 32-px half-res rounding and 8k+1 temporal VAE frame length natively."""
        wf = comfyui_engine.load_workflow(workflow_file)
        assert wf["398:353"]["class_type"] == "ComfyMathExpression"
        assert wf["398:353"]["inputs"]["expression"] == "(round(a / 32) * 32) / 2"
        assert wf["398:353"]["inputs"]["values.a"] == ["398:372", 0]

        assert wf["398:355"]["class_type"] == "ComfyMathExpression"
        assert wf["398:355"]["inputs"]["expression"] == "(round(a / 32) * 32) / 2"
        assert wf["398:355"]["inputs"]["values.a"] == ["398:360", 0]

        assert wf["398:378"]["class_type"] == "ComfyMathExpression"
        assert wf["398:378"]["inputs"]["expression"] == "a * b + 1"
        assert wf["398:378"]["inputs"]["values.a"] == ["398:362", 0]
        assert wf["398:378"]["inputs"]["values.b"] == ["398:361", 0]

        assert wf["398:356"]["class_type"] == "EmptyLTXVLatentVideo"
        assert wf["398:356"]["inputs"]["width"] == ["398:353", 1]
        assert wf["398:356"]["inputs"]["height"] == ["398:355", 1]
        assert wf["398:356"]["inputs"]["length"] == ["398:378", 1]
        assert wf["398:366"]["inputs"]["frames_number"] == ["398:378", 1]

        # Calibrated 24fps durations (5s=121f, 8s=193f) satisfy 8k+1 temporal VAE cadence
        len_expr = wf["398:378"]["inputs"]["expression"]
        for dur in (5, 8):
            frames = eval(len_expr, {"__builtins__": {}}, {"a": dur, "b": 24})
            assert (frames - 1) % 8 == 0

    def test_video_render_writes_stream_telemetry_into_seed_sidecar(self, tmp_path, monkeypatch):
        """execute_comfy_workflow(asset_type='video') probes width/height/frames/fps into wip/vid_*.seed."""
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        monkeypatch.setattr(comfyui_client, "queue_status", lambda: {"running": [], "pending": []})
        monkeypatch.setattr(comfyui_client, "submit_workflow", lambda _wf: "pid-vid-1")
        monkeypatch.setattr(
            comfyui_client,
            "poll_result",
            lambda _pid, asset_type="image": {"filename": "out.mp4", "subfolder": "", "type": "output"},
        )

        def _write_mp4(_info, destination_path):
            p = Path(destination_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
            for _ in range(6):
                writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
            writer.release()

        monkeypatch.setattr(comfyui_client, "download_image", _write_mp4)
        monkeypatch.setattr(comfyui_client, "free_memory", lambda *args, **kwargs: True)
        dest = tmp_path / "wip" / "vid_hero_turn.mp4"
        out = comfyui_engine.execute_comfy_workflow(
            {"1": {"class_type": "Dummy"}},
            str(dest),
            seed=777,
            asset_type="video",
            tool="render_video_comfyui_ltx25_keyframes",
            metadata={
                "prompt": "Smooth 360 turn",
                "workflow": {"file": "keyframes_ltx_2.5.json", "sha256": "0123456789ab"},
                "references": ["wip/r0.png", "wip/r1.png"],
                "params": {"duration": 5, "frame_rate": 24, "loop": True, "two_pass": True},
            },
        )
        assert out == f"Render completed. Saved to: {dest} (160x120, 6f @ 24fps) (Seed: 777)"
        meta = read_seed_sidecar(dest)
        assert meta["seed"] == 777
        assert meta["engine"] == "comfyui"
        assert meta["tool"] == "render_video_comfyui_ltx25_keyframes"
        assert meta["width"] == 160
        assert meta["height"] == 120
        assert meta["resolution"] == "160x120"
        assert meta["frames"] == 6
        assert meta["fps"] == 24.0
        assert meta["bulk"]["prompt"] == "Smooth 360 turn"
        assert get_sidecar_bulk(meta, "prompt") == "Smooth 360 turn"
        assert meta["workflow"] == {"file": "keyframes_ltx_2.5.json", "sha256": "0123456789ab"}
        assert meta["references"] == ["wip/r0.png", "wip/r1.png"]
        assert meta["params"] == {"duration": 5, "frame_rate": 24, "loop": True, "two_pass": True}

    def test_comfyui_client_reads_poll_profiles_from_config_yaml(self):
        cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        timeout_cfg = cfg["comfyui"]["timeout"]
        expected_image = (timeout_cfg["image"]["poll_interval"], timeout_cfg["image"]["max_attempts"])
        expected_video = (timeout_cfg["video"]["poll_interval"], timeout_cfg["video"]["max_attempts"])
        assert comfyui_client.POLL_PROFILES["image"] == expected_image
        assert comfyui_client.POLL_PROFILES["video"] == expected_video
        assert comfyui_client.DEFAULT_POLL_INTERVAL == expected_image[0]
        assert comfyui_client.DEFAULT_MAX_ATTEMPTS == expected_image[1]

        # Profile reader respects custom dicts and falls back safely on invalid values
        custom = {"image": {"poll_interval": 2.5, "max_attempts": 10}, "video": {"poll_interval": True, "max_attempts": -1}}
        assert comfyui_client._read_poll_profile(custom, "image", (5, 180)) == (2.5, 10)
        assert comfyui_client._read_poll_profile(custom, "video", (10, 180)) == (10, 180)

    def test_keyframes_and_a2v_docstrings_document_routing_and_defaults(self):
        a2v_doc = render_video_comfyui_ltx25_a2v.__doc__ or ""
        kf_doc = render_video_comfyui_ltx25_keyframes.__doc__ or ""
        assert "t2v" in a2v_doc.lower()
        assert "i2v" in a2v_doc.lower()
        assert "First+Last" in a2v_doc
        assert "render_video_comfyui_ltx25_keyframes" in a2v_doc
        assert "two_pass" in a2v_doc
        assert "First+Last" in kf_doc
        assert "render_video_comfyui_ltx25_a2v" in kf_doc
        assert "loop=False" in kf_doc
        assert "0.65" in kf_doc
        assert "0.85" in kf_doc
        assert "two_pass" in kf_doc

        mm_a2v_doc = render_video_comfyui_minimax_a2v.__doc__ or ""
        mm_kf_doc = render_video_comfyui_minimax_keyframes.__doc__ or ""
        assert "a2v_minimax_h3.json" in mm_a2v_doc
        assert "<Picture 1..N>" in mm_a2v_doc
        assert "render_video_comfyui_minimax_keyframes" in mm_a2v_doc
        assert "two_pass" in mm_a2v_doc
        assert "keyframes_minimax_h3.json" in mm_kf_doc
        assert "First+Last" in mm_kf_doc
        assert "render_video_comfyui_minimax_a2v" in mm_kf_doc
        assert "two_pass" in mm_kf_doc

    def test_execute_comfy_workflow_rejects_dangling_links_before_http(self, tmp_path, monkeypatch):
        """execute_comfy_workflow runs validate_workflow_links before writing sidecars or calling ComfyUI."""
        def _forbid(*args, **kwargs):
            raise AssertionError("HTTP calls must not run when workflow has dangling links")

        monkeypatch.setattr(comfyui_client, "is_healthy", _forbid)
        monkeypatch.setattr(comfyui_client, "submit_workflow", _forbid)
        dest = tmp_path / "wip" / "vid_broken.mp4"
        out = comfyui_engine.execute_comfy_workflow(
            {"10": {"class_type": "SaveVideo", "inputs": {"video": ["999", 0]}}},
            str(dest),
            seed=42,
            asset_type="video",
        )
        assert out == "Error: Workflow graph has dangling links: 10.video -> missing 999 (Seed: 42)"
        assert not dest.with_suffix(".seed").exists()

    def test_poll_result_requires_output_type_and_rejects_preview_only(self, monkeypatch):
        """LoadVideo emits an earlier `type: 'input'` preview entry; poll_result only accepts `type: 'output'`."""
        histories = {
            "pid-mixed": {
                "pid-mixed": {
                    "status": {"status_str": "success", "messages": []},
                    "outputs": {
                        "50": {"images": [{"filename": "ref_half.mp4", "subfolder": "", "type": "input"}]},
                        "35": {"images": [{"filename": "render_hd.mp4", "subfolder": "", "type": "output"}]},
                    },
                }
            },
            "pid-temp-only": {
                "pid-temp-only": {
                    "status": {"status_str": "success", "messages": []},
                    "outputs": {
                        "12": {"images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}]},
                    },
                }
            },
        }
        monkeypatch.setattr(comfyui_client, "_http_get", lambda ep, timeout=30: histories[ep.rsplit("/", 1)[-1]])
        assert comfyui_client.poll_result("pid-mixed", asset_type="video")["filename"] == "render_hd.mp4"
        with pytest.raises(RuntimeError, match=r"without a Save\* output node"):
            comfyui_client.poll_result("pid-temp-only", asset_type="image")


class TestRenderVideoComfyuiMinimaxA2V:
    """Local ComfyUI MiniMax H3 parallel route (a2v_minimax_h3.json): T2V (0 refs) and R2V (1..9 refs)."""

    def test_align_minimax_frames_follows_17k_plus_5_grid(self):
        assert align_minimax_frames(1) == 5
        assert align_minimax_frames(5) == 5
        assert align_minimax_frames(72) == 73
        assert align_minimax_frames(120) == 124
        assert align_minimax_frames(192) == 192

    def test_requires_valid_project_root_and_positive_dimensions(self, tmp_path):
        assert render_video_comfyui_minimax_a2v(
            prompt="Cinematic shot", name="mm_test", project_root=""
        ).startswith("Error: project_root is required")
        assert render_video_comfyui_minimax_a2v(
            prompt="Cinematic shot", name="mm_test", project_root=str(tmp_path), width=16
        ).startswith("Error:")
        assert render_video_comfyui_minimax_a2v(
            prompt="Cinematic shot", name="mm_test", project_root=str(tmp_path), duration=0
        ).startswith("Error:")

    @pytest.mark.parametrize("empty_refs", [None, [], "", "   "])
    def test_t2v_prunes_placeholder_loader_and_wires_two_pass(self, tmp_path, fake_execute, empty_refs):
        res = render_video_comfyui_minimax_a2v(
            prompt="Golden hour drone glide",
            name="plaza_t2v",
            project_root=str(tmp_path),
            references=empty_refs,
            width=1280,
            height=704,
            duration=5,
            frame_rate=24,
            seed=42,
            view="wide",
            two_pass=True,
        )
        assert "Render completed" in res
        assert fake_execute["asset_type"] == "video"
        assert fake_execute["tool"] == "render_video_comfyui_minimax_a2v"
        assert fake_execute["seed"] == 42

        wf = fake_execute["workflow"]
        assert "40" not in wf
        assert "60" not in wf
        assert "29" not in wf
        assert not any(k.startswith(("ref_images.", "ref_videos.", "ref_video_audios.")) for k in wf["10"]["inputs"])
        assert wf["10"]["inputs"]["ref_image_size"] == "match"
        assert wf["71"]["inputs"]["value"] == "Golden hour drone glide"
        assert wf["68"]["inputs"]["value"] == 1280
        assert wf["69"]["inputs"]["value"] == 704
        assert wf["70"]["inputs"]["value"] == 124
        assert wf["66"]["inputs"]["expression"] == "min(a, max(32, round(a / 64) * 32))"
        assert wf["67"]["inputs"]["expression"] == "min(a, max(32, round(a / 64) * 32))"
        assert wf["27"]["inputs"]["mode.width"] == ["68", 0]
        assert wf["27"]["inputs"]["mode.height"] == ["69", 0]
        assert wf["25"]["class_type"] == "BasicScheduler"
        assert wf["25"]["inputs"]["scheduler"] == "beta"
        assert wf["25"]["inputs"]["steps"] == 4
        assert wf["25"]["inputs"]["denoise"] == 0.4
        assert wf["61"]["inputs"]["value"] is True
        assert wf["62"]["inputs"]["on_false"] == ["28", 0]
        assert wf["62"]["inputs"]["on_true"] == ["30", 0]
        assert wf["32"]["inputs"]["samples"] == ["31", 0]
        assert wf["33"]["inputs"]["samples"] == ["31", 1]
        assert _find_dangling_links(wf) == []

        meta = fake_execute["metadata"]
        assert meta["workflow"]["file"] == "a2v_minimax_h3.json"
        assert meta["params"]["frame_count"] == 124
        assert meta["params"]["two_pass"] is True

    def test_parallel_r2v_wires_multiple_refs_and_two_pass_false_keeps_3d_upscaler(
        self, tmp_path, fake_execute, fake_upload, monkeypatch
    ):
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        for name in ("subj.png", "loc.png", "prop.png"):
            (wip / name).write_bytes(b"png")

        res = render_video_comfyui_minimax_a2v(
            prompt="<Picture 1> holds <Picture 3> in <Picture 2>",
            name="hero_r2v",
            project_root=str(tmp_path),
            references=["wip/subj.png", "wip/loc.png", "wip/prop.png"],
            width=1280,
            height=704,
            duration=8,
            seed=7,
            two_pass=False,
        )
        assert "Render completed" in res
        wf = fake_execute["workflow"]
        assert wf["40"]["inputs"]["image"] == "uploaded_subj.png"
        assert wf["41"]["inputs"]["image"] == "uploaded_loc.png"
        assert wf["42"]["inputs"]["image"] == "uploaded_prop.png"
        assert wf["10"]["inputs"]["ref_images.ref_image_0"] == ["40", 0]
        assert wf["10"]["inputs"]["ref_images.ref_image_1"] == ["41", 0]
        assert wf["10"]["inputs"]["ref_images.ref_image_2"] == ["42", 0]
        assert wf["70"]["inputs"]["value"] == 192
        # Standalone lazy switch: two_pass=False sets switch 61=False while keeping 3D upscaler 27 -> 28 intact
        assert wf["61"]["inputs"]["value"] is False
        assert wf["62"]["inputs"]["on_false"] == ["28", 0]
        assert wf["62"]["inputs"]["on_true"] == ["30", 0]
        assert "27" in wf and "28" in wf and "30" in wf
        assert _find_dangling_links(wf) == []

    def test_mixed_video_and_image_refs_route_to_ref_videos_and_ref_images(
        self, tmp_path, fake_execute, monkeypatch
    ):
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        monkeypatch.setattr(comfyui_client, "upload_image", lambda p: f"up_{p.name}")
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        for name in ("body_tt.mp4", "face.png", "kimono.png"):
            (wip / name).write_bytes(b"stub")

        res = render_video_comfyui_minimax_a2v(
            prompt="<Video 1> motion, <Picture 1> face, <Picture 2> wardrobe",
            name="avatar_mix",
            project_root=str(tmp_path),
            references=["wip/body_tt.mp4", "wip/face.png", "wip/kimono.png"],
            width=704,
            height=1280,
            duration=8,
            seed=19,
            two_pass=True,
        )
        assert "Render completed" in res
        wf = fake_execute["workflow"]
        assert wf["50"]["class_type"] == "LoadVideo"
        assert wf["50"]["inputs"]["file"] == "up_body_tt.mp4"
        assert wf["50c"]["class_type"] == "GetVideoComponents"
        assert wf["50c"]["inputs"]["video"] == ["50", 0]
        assert wf["10"]["inputs"]["ref_videos.ref_video_0"] == ["50c", 0]
        assert not any(k.startswith("ref_video_audios.") for k in wf["10"]["inputs"])
        assert wf["40"]["class_type"] == "LoadImage"
        assert wf["40"]["inputs"]["image"] == "up_face.png"
        assert wf["41"]["class_type"] == "LoadImage"
        assert wf["41"]["inputs"]["image"] == "up_kimono.png"
        assert wf["10"]["inputs"]["ref_images.ref_image_0"] == ["40", 0]
        assert wf["10"]["inputs"]["ref_images.ref_image_1"] == ["41", 0]
        assert _find_dangling_links(wf) == []

    def test_rejects_more_than_9_images_or_3_videos(self, tmp_path):
        refs_img = [f"wip/r{i}.png" for i in range(10)]
        res_img = render_video_comfyui_minimax_a2v(
            prompt="Too many images", name="err9", project_root=str(tmp_path), references=refs_img
        )
        assert res_img.startswith("Error:") and "9" in res_img

        refs_vid = [f"wip/v{i}.mp4" for i in range(4)]
        res_vid = render_video_comfyui_minimax_a2v(
            prompt="Too many videos", name="err4", project_root=str(tmp_path), references=refs_vid
        )
        assert res_vid.startswith("Error:") and "3" in res_vid

    def test_image_only_video_tools_reject_mp4_references_before_upload(self, tmp_path, monkeypatch):
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        (wip / "clip.mp4").write_bytes(b"mp4")
        (wip / "still.png").write_bytes(b"png")

        def _forbid_upload(_path):
            raise AssertionError("upload_image must not be called for rejected video references")

        monkeypatch.setattr(comfyui_client, "upload_image", _forbid_upload)

        for fn, refs in (
            (render_video_comfyui_ltx25_a2v, "wip/clip.mp4"),
            (render_video_comfyui_ltx25_keyframes, ["wip/clip.mp4", "wip/still.png"]),
            (render_video_comfyui_minimax_keyframes, ["wip/clip.mp4", "wip/still.png"]),
        ):
            out = fn(
                prompt="Test shot",
                name="vid_reject",
                project_root=str(tmp_path),
                references=refs,
            )
            assert out.startswith("Error:")
            assert "image references only" in out


class TestRenderVideoComfyuiMinimaxKeyframes:
    """Local ComfyUI MiniMax H3 series route (keyframes_minimax_h3.json): First+Last, multi-guide, loop."""

    def test_pure_first_last_uses_native_anchors_without_add_guide(
        self, tmp_path, fake_execute, fake_upload, monkeypatch
    ):
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        (wip / "a.png").write_bytes(b"a")
        (wip / "b.png").write_bytes(b"b")

        res = render_video_comfyui_minimax_keyframes(
            prompt="Single continuous uninterrupted glide",
            name="drone_fl",
            references=["wip/a.png", "wip/b.png"],
            project_root=str(tmp_path),
            width=1280,
            height=704,
            duration=5,
            seed=99,
            two_pass=True,
        )
        assert "Render completed" in res
        wf = fake_execute["workflow"]
        assert wf["10"]["inputs"]["first_frame"] == ["40", 0]
        assert wf["10"]["inputs"]["last_frame"] == ["41", 0]
        assert wf["60"]["inputs"]["first_frame"] == ["40", 0]
        assert wf["60"]["inputs"]["last_frame"] == ["41", 0]
        assert not any(n.get("class_type") == "MiniMaxH3AddGuide" for n in wf.values())
        assert wf["23"]["inputs"]["conditioning"] == ["10", 0]
        assert wf["29"]["inputs"]["conditioning"] == ["60", 0]
        assert _find_dangling_links(wf) == []
        assert fake_execute["metadata"]["params"]["frame_positions"] == [0, 123]

    def test_loop_4station_chains_add_guides_and_two_pass_false_prunes_pass2_guides(
        self, tmp_path, fake_execute, fake_upload, monkeypatch
    ):
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        refs = []
        for idx in range(4):
            p = wip / f"k{idx}.png"
            p.write_bytes(b"x")
            refs.append(f"wip/k{idx}.png")

        res = render_video_comfyui_minimax_keyframes(
            prompt="Smooth clockwise 360 turn",
            name="char_tt",
            references=refs,
            project_root=str(tmp_path),
            frame_positions=[0, 48, 96, 144],
            loop=True,
            width=768,
            height=1280,
            duration=8,
            seed=12,
            two_pass=False,
        )
        assert "Render completed" in res
        wf = fake_execute["workflow"]
        assert wf["10"]["inputs"]["first_frame"] == ["40", 0]
        assert "last_frame" not in wf["10"]["inputs"]
        guides = {nid: n for nid, n in wf.items() if n.get("class_type") == "MiniMaxH3AddGuide"}
        assert sorted(guides.keys()) == ["mmg1a", "mmg2a", "mmg3a", "mmg4a"]
        assert [guides[k]["inputs"]["frame_idx"] for k in ("mmg1a", "mmg2a", "mmg3a", "mmg4a")] == [48, 96, 144, 191]
        # Closing frame reuses loader "40" (no duplicate LoadImage)
        assert guides["mmg4a"]["inputs"]["image"] == ["40", 0]
        assert wf["23"]["inputs"]["conditioning"] == ["mmg4a", 0]
        # two_pass=False pruned all mmg*b and Pass 2 nodes cleanly
        assert not any(nid.endswith("b") and nid.startswith("mmg") for nid in wf)
        for nid in _MINIMAX_PASS2_NODES:
            assert nid not in wf
        assert wf["32"]["inputs"]["samples"] == ["27", 0]
        assert wf["33"]["inputs"]["samples"] == ["26", 1]
        assert _find_dangling_links(wf) == []

    def test_validates_station_count_and_frame_positions(self, tmp_path):
        assert render_video_comfyui_minimax_keyframes(
            prompt="One ref", name="bad1", references=["wip/a.png"], project_root=str(tmp_path)
        ).startswith("Error:")
        assert render_video_comfyui_minimax_keyframes(
            prompt="Out of order",
            name="bad2",
            references=["wip/a.png", "wip/b.png"],
            frame_positions=[80, 40],
            project_root=str(tmp_path),
        ).startswith("Error:")
        assert render_video_comfyui_minimax_keyframes(
            prompt="Out of range",
            name="bad3",
            references=["wip/a.png", "wip/b.png"],
            frame_positions=[0, 130],  # 5s @ 24fps -> 124f (max idx 123)
            duration=5,
            project_root=str(tmp_path),
        ).startswith("Error:")

    def test_writes_real_seed_sidecar_via_execute_comfy_workflow(self, tmp_path, fake_upload, monkeypatch):
        _mock_real_video_client(monkeypatch)
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        (wip / "f0.png").write_bytes(b"0")
        (wip / "f1.png").write_bytes(b"1")

        out = render_video_comfyui_minimax_keyframes(
            prompt="Smooth glide",
            name="mm_seed",
            references=["wip/f0.png", "wip/f1.png"],
            project_root=str(tmp_path),
            seed=555,
            two_pass=False,
        )
        assert "Render completed" in out
        seed_data = read_seed_sidecar(wip / "vid_mm_seed.mp4")
        assert seed_data["tool"] == "render_video_comfyui_minimax_keyframes"
        assert seed_data["seed"] == 555
        assert seed_data["workflow"]["file"] == "keyframes_minimax_h3.json"
        assert seed_data["params"]["frame_count"] == 124
        assert seed_data["params"]["two_pass"] is False

    @pytest.mark.parametrize(
        "view,expected",
        [
            ("", (1280, 704)),
            ("body_turntable", (768, 1280)),
            ("body_turntable_draft", (768, 1280)),
            ("prop_turntable", (1024, 1024)),
            ("portrait", (768, 1280)),
        ],
    )
    def test_video_tools_resolve_zero_size_from_asset_registry(
        self, tmp_path, fake_execute, fake_upload, view, expected
    ):
        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        (wip / "a.png").write_bytes(b"a")
        (wip / "b.png").write_bytes(b"b")

        res_ltx = render_video_comfyui_ltx25_keyframes(
            prompt="Smooth turn",
            name="reg_test",
            references=["wip/a.png", "wip/b.png"],
            view=view,
            project_root=str(tmp_path),
            seed=1,
        )
        assert "Render completed" in res_ltx
        assert (
            fake_execute["workflow"]["398:372"]["inputs"]["value"],
            fake_execute["workflow"]["398:360"]["inputs"]["value"],
        ) == expected

        res_mm = render_video_comfyui_minimax_keyframes(
            prompt="Smooth glide",
            name="reg_test",
            references=["wip/a.png", "wip/b.png"],
            view=view,
            project_root=str(tmp_path),
            seed=2,
        )
        assert "Render completed" in res_mm
        assert (
            fake_execute["workflow"]["60"]["inputs"]["width"],
            fake_execute["workflow"]["60"]["inputs"]["height"],
        ) == expected

    def test_validate_workflow_links_detects_missing_nodes(self):
        valid_wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }
        assert validate_workflow_links(valid_wf) == []
        broken_wf = {
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }
        assert validate_workflow_links(broken_wf) == ["2.images -> missing 1"]
