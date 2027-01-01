"""Unit tests for config-driven post-render ComfyUI memory unloading."""
from __future__ import annotations

from pathlib import Path
import json
import urllib.error
import urllib.request

from PIL import Image
import pytest

from yolkmcp.core import load_config
from yolkmcp_studio.core import comfyui_client, comfyui_engine


class _FakeHTTPResponse:
    def __init__(self, body: bytes = b"", status: int | None = 200):
        self._body = body
        self.status = status
        self.read_called = False

    def read(self) -> bytes:
        self.read_called = True
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class TestResolveUnloadPolicy:
    @pytest.mark.parametrize(
        "raw,expected",
        [("never", "never"), ("  ViDeO\n", "video"), ("HeAvY", "heavy"), ("ALWAYS", "always")],
    )
    def test_valid_and_normalized_policies(self, raw, expected):
        assert expected in comfyui_client.VALID_UNLOAD_POLICIES
        assert comfyui_client.resolve_unload_policy({"comfyui": {"unload_after_render": raw}}) == expected

    @pytest.mark.parametrize(
        "bad_cfg",
        [{}, {"comfyui": {}}, {"comfyui": {"unload_after_render": "invalid"}}, {"comfyui": {"unload_after_render": True}}, {"comfyui": None}, "bad"],
    )
    def test_missing_or_malformed_falls_back_to_never(self, bad_cfg):
        assert comfyui_client.resolve_unload_policy(bad_cfg) == "never"

    def test_none_cfg_reads_loaded_module_config(self, monkeypatch):
        assert comfyui_client.resolve_unload_policy() == "video"
        monkeypatch.setattr(
            comfyui_client, "get_config", lambda: {"comfyui": {"unload_after_render": "always"}}
        )
        assert comfyui_client.resolve_unload_policy() == "always"


class TestFreeMemory:
    def test_posts_exact_json_and_handles_empty_200_body(self, real_comfyui_free_memory, monkeypatch):
        captured: dict = {}
        resp = _FakeHTTPResponse(body=b"", status=200)

        def fake_urlopen(req, timeout=None):
            captured["req"], captured["timeout"] = req, timeout
            return resp

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert comfyui_client.free_memory() is True
        assert resp.read_called is True
        req = captured["req"]
        assert req.full_url == f"{comfyui_client.get_base_url()}/free"
        assert req.get_method() == "POST"
        assert {k.lower(): v for k, v in req.header_items()}["content-type"] == "application/json"
        assert json.loads(req.data.decode("utf-8")) == {"unload_models": True, "free_memory": True}
        assert captured["timeout"] == 15

        assert comfyui_client.free_memory(unload_models=False, free_cache=True, timeout=7) is True
        assert captured["timeout"] == 7
        assert json.loads(captured["req"].data.decode("utf-8")) == {"unload_models": False, "free_memory": True}

    @pytest.mark.parametrize(
        "outcome",
        [
            _FakeHTTPResponse(b"", status=500),
            urllib.error.URLError("refused"),
            TimeoutError("timeout"),
            OSError("unreachable"),
        ],
    )
    def test_returns_false_on_non_2xx_or_network_errors(self, real_comfyui_free_memory, monkeypatch, outcome):
        def fake_urlopen(_req, timeout=None):
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert comfyui_client.free_memory() is False


def _mock_workflow_pipeline(monkeypatch, policy: str, image_size: tuple[int, int] | None = None):
    calls: list[int] = []
    base_cfg = load_config.get_config()
    monkeypatch.setattr(
        load_config,
        "_config_cache",
        {**base_cfg, "comfyui": {**base_cfg["comfyui"], "unload_after_render": policy}},
    )
    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
    monkeypatch.setattr(comfyui_client, "queue_status", lambda: {"running": [], "pending": []})
    monkeypatch.setattr(comfyui_client, "submit_workflow", lambda _wf: "pid-unload")
    monkeypatch.setattr(
        comfyui_client,
        "poll_result",
        lambda _pid, asset_type="image": {"filename": "out.mp4" if asset_type == "video" else "out.png", "subfolder": "", "type": "output"},
    )

    def _download(_info, dest):
        if image_size is not None:
            p = Path(dest)
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", image_size, (64, 64, 64)).save(p, format="PNG")

    monkeypatch.setattr(comfyui_client, "download_image", _download)
    monkeypatch.setattr(comfyui_client, "free_memory", lambda *_a, **_k: (calls.append(1) or True))
    return calls


class TestExecuteComfyWorkflowUnloadPolicy:
    WF = {"1": {"class_type": "Dummy"}}

    @pytest.mark.parametrize(
        "policy,asset_type,image_size,expected",
        [
            ("never", "image", None, 0),
            ("never", "video", None, 0),
            ("video", "image", None, 0),
            ("video", "video", None, 1),
            ("heavy", "image", (1024, 1024), 0),
            ("heavy", "image", (2048, 2048), 1),
            ("heavy", "video", None, 1),
            ("always", "image", None, 1),
            ("always", "video", None, 1),
        ],
    )
    def test_unload_policy_matrix(self, monkeypatch, tmp_path, policy, asset_type, image_size, expected):
        calls = _mock_workflow_pipeline(monkeypatch, policy, image_size=image_size)
        dest = str(tmp_path / "wip" / f"out.{'mp4' if asset_type == 'video' else 'png'}")
        out = comfyui_engine.execute_comfy_workflow(self.WF, dest, seed=42, asset_type=asset_type)
        assert out.startswith("Render completed.")
        assert len(calls) == expected

    @pytest.mark.parametrize("fail_at", ["poll_runtime", "download_url"])
    def test_post_submit_failures_still_unload_in_finally(self, monkeypatch, tmp_path, fail_at):
        calls = _mock_workflow_pipeline(monkeypatch, "video")
        if fail_at == "poll_runtime":
            monkeypatch.setattr(comfyui_client, "poll_result", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("OOM")))
        else:
            monkeypatch.setattr(comfyui_client, "download_image", lambda *_a, **_k: (_ for _ in ()).throw(urllib.error.URLError("reset")))
        out = comfyui_engine.execute_comfy_workflow(self.WF, str(tmp_path / "wip" / "fail.mp4"), seed=42, asset_type="video")
        assert out.startswith("Error:")
        assert len(calls) == 1

    @pytest.mark.parametrize("policy", ["video", "always"])
    def test_poll_timeout_skips_free_memory_while_job_is_running(self, monkeypatch, tmp_path, policy):
        calls = _mock_workflow_pipeline(monkeypatch, policy)
        monkeypatch.setattr(comfyui_client, "poll_result", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("timeout")))
        out = comfyui_engine.execute_comfy_workflow(self.WF, str(tmp_path / "wip" / "timeout.mp4"), seed=42, asset_type="video")
        assert out.startswith("Error:")
        assert calls == []

    @pytest.mark.parametrize("width,height,expected", [(2048, 2048, 1), (1024, 1024, 0)])
    def test_heavy_policy_uses_metadata_params_fallback_on_runtime_error(self, monkeypatch, tmp_path, width, height, expected):
        calls = _mock_workflow_pipeline(monkeypatch, "heavy")
        monkeypatch.setattr(comfyui_client, "poll_result", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("OOM")))
        out = comfyui_engine.execute_comfy_workflow(
            self.WF,
            str(tmp_path / "wip" / "heavy_err.png"),
            seed=42,
            asset_type="image",
            metadata={"params": {"width": width, "height": height}},
        )
        assert out.startswith("Error:")
        assert len(calls) == expected

    @pytest.mark.parametrize("stage", ["health", "queue_busy", "submit_error"])
    def test_pre_submit_failures_never_call_free_memory(self, monkeypatch, tmp_path, stage):
        calls = _mock_workflow_pipeline(monkeypatch, "always")
        if stage == "health":
            monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)
        elif stage == "queue_busy":
            monkeypatch.setattr(comfyui_client, "queue_status", lambda: {"running": ["job"], "pending": []})
        else:
            monkeypatch.setattr(comfyui_client, "submit_workflow", lambda _wf: (_ for _ in ()).throw(urllib.error.URLError("down")))
        out = comfyui_engine.execute_comfy_workflow(self.WF, str(tmp_path / "wip" / "pre.mp4"), seed=42, asset_type="video")
        assert out.startswith("Error:")
        assert calls == []

    def test_best_effort_free_failure_and_conftest_offline_isolation(self, monkeypatch, tmp_path):
        calls = _mock_workflow_pipeline(monkeypatch, "video")
        monkeypatch.setattr(comfyui_client, "free_memory", lambda *_a, **_k: (calls.append(1) and False))
        dest = str(tmp_path / "wip" / "ok.mp4")
        assert comfyui_engine.execute_comfy_workflow(self.WF, dest, seed=42, asset_type="video") == f"Render completed. Saved to: {dest} (Seed: 42)"
        assert len(calls) == 1


class TestPeerVramHandoff:
    WF = {"1": {"class_type": "Dummy"}}

    def test_resolve_heavy_min_pixels_and_peer_handoff(self):
        assert comfyui_client.resolve_heavy_min_pixels({}) == comfyui_client.HEAVY_RENDER_MIN_PIXELS
        assert comfyui_client.resolve_heavy_min_pixels({"comfyui": {"heavy_min_pixels": 2_000_000}}) == 2_000_000
        assert comfyui_client.resolve_heavy_min_pixels({"comfyui": {"heavy_min_pixels": -5}}) == comfyui_client.HEAVY_RENDER_MIN_PIXELS
        assert comfyui_client.resolve_heavy_min_pixels({"comfyui": {"heavy_min_pixels": True}}) == comfyui_client.HEAVY_RENDER_MIN_PIXELS

        assert comfyui_client.resolve_peer_handoff({}) is None
        assert comfyui_client.resolve_peer_handoff(
            {"comfyui": {"pre_render_unload_policy": "never", "pre_render_unload_url": "http://127.0.0.1:8080"}}
        ) is None
        assert comfyui_client.resolve_peer_handoff(
            {"comfyui": {"pre_render_unload_policy": "heavy", "pre_render_unload_url": "ftp://bad"}}
        ) is None
        handoff = comfyui_client.resolve_peer_handoff(
            {
                "comfyui": {
                    "pre_render_unload_policy": "HEAVY",
                    "pre_render_unload_url": "http://127.0.0.1:8080/",
                    "pre_render_unload_model": "auto",
                    "pre_render_slot_cache": "yolkmcp_slot0.bin",
                }
            }
        )
        assert handoff == {
            "policy": "heavy",
            "base_url": "http://127.0.0.1:8080",
            "model": "auto",
            "slot_cache": "yolkmcp_slot0.bin",
        }

    def test_peer_release_and_restore_http_sequence(self, real_comfyui_peer_handoff, monkeypatch):
        peer_release, peer_restore = real_comfyui_peer_handoff
        calls: list[tuple[str, str, dict | None]] = []
        model_polls = {"n": 0}

        class _Resp:
            def __init__(self, body: bytes = b"{}", status: int = 200):
                self._body = body
                self.status = status
            def read(self):
                return self._body
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=15):
            url = req.full_url
            method = req.get_method()
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((method, url, body))
            if url.endswith("/models"):
                model_polls["n"] += 1
                state = "unloaded" if model_polls["n"] >= 2 else "loaded"
                return _Resp(json.dumps({"data": [{"id": "auto", "status": {"value": state}}]}).encode("utf-8"))
            return _Resp(b'{"success": true}')

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        handoff = {
            "policy": "heavy",
            "base_url": "http://127.0.0.1:8080",
            "model": "auto",
            "slot_cache": "yolkmcp_slot0.bin",
        }
        state = peer_release(handoff, unload_wait_s=5.0, poll_interval_s=0.0)
        assert state == {"unloaded": True, "slot_saved": True}
        assert calls[0] == ("POST", "http://127.0.0.1:8080/slots/0?action=save", {"filename": "yolkmcp_slot0.bin", "model": "auto"})
        assert calls[1] == ("POST", "http://127.0.0.1:8080/models/unload", {"model": "auto"})
        assert model_polls["n"] == 2

        assert peer_restore(handoff) is True
        assert calls[-1] == ("POST", "http://127.0.0.1:8080/slots/0?action=restore", {"filename": "yolkmcp_slot0.bin", "model": "auto"})

    def test_peer_release_is_fail_open_when_offline(self, real_comfyui_peer_handoff, monkeypatch):
        peer_release, peer_restore = real_comfyui_peer_handoff
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda *_a, **_k: (_ for _ in ()).throw(urllib.error.URLError("connection refused")),
        )
        handoff = {
            "policy": "heavy",
            "base_url": "http://127.0.0.1:8080",
            "model": "auto",
            "slot_cache": "yolkmcp_slot0.bin",
        }
        assert peer_release(handoff) == {"unloaded": False, "slot_saved": False}
        assert peer_restore(handoff) is False

    def test_execute_comfy_workflow_handoff_dag_order_and_guards(self, monkeypatch, tmp_path):
        events: list[str] = []
        base_cfg = load_config.get_config()
        monkeypatch.setattr(
            load_config,
            "_config_cache",
            {
                **base_cfg,
                "comfyui": {
                    **base_cfg["comfyui"],
                    "unload_after_render": "video",
                    "heavy_min_pixels": 2_000_000,
                    "pre_render_unload_policy": "heavy",
                    "pre_render_unload_url": "http://127.0.0.1:8080",
                    "pre_render_unload_model": "auto",
                    "pre_render_slot_cache": "yolkmcp_slot0.bin",
                },
            },
        )
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        monkeypatch.setattr(comfyui_client, "queue_status", lambda: {"running": [], "pending": []})
        monkeypatch.setattr(
            comfyui_client,
            "peer_release_vram",
            lambda _h: (events.append("peer_release") or {"unloaded": True, "slot_saved": True}),
        )
        monkeypatch.setattr(comfyui_client, "submit_workflow", lambda _wf: (events.append("submit") or "pid-1"))
        monkeypatch.setattr(
            comfyui_client,
            "poll_result",
            lambda _pid, asset_type="image": (events.append("poll") or {"filename": "out.png", "subfolder": "", "type": "output"}),
        )

        def _dl(_info, dest):
            events.append("download")
            p = Path(dest)
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (1920, 1080), (64, 64, 64)).save(p, format="PNG")

        monkeypatch.setattr(comfyui_client, "download_image", _dl)
        monkeypatch.setattr(comfyui_client, "free_memory", lambda *_a, **_k: (events.append("free_memory") or True))
        monkeypatch.setattr(comfyui_client, "peer_restore_vram", lambda _h: (events.append("peer_restore") or True))

        # 1. Full HD (1920x1080 = 2.07 MP >= 2.0 MP) triggers full symmetric handoff
        dest = str(tmp_path / "wip" / "fhd.png")
        out = comfyui_engine.execute_comfy_workflow(
            self.WF, dest, seed=42, asset_type="image", metadata={"params": {"width": 1920, "height": 1080}}
        )
        assert out.startswith("Render completed.")
        assert events == ["peer_release", "submit", "poll", "download", "free_memory", "peer_restore"]

        # 2. Small 1 MP image under heavy skips handoff & post-render free
        events.clear()
        small_dest = str(tmp_path / "wip" / "small.png")
        monkeypatch.setattr(
            comfyui_client,
            "download_image",
            lambda _i, d: (events.append("download"), Path(d).parent.mkdir(parents=True, exist_ok=True), Image.new("RGB", (1024, 1024), (64, 64, 64)).save(d, format="PNG")),
        )
        out2 = comfyui_engine.execute_comfy_workflow(
            self.WF, small_dest, seed=43, asset_type="image", metadata={"params": {"width": 1024, "height": 1024}}
        )
        assert out2.startswith("Render completed.")
        assert events == ["submit", "poll", "download"]

        # 3. TimeoutError skips both free_memory and peer_restore while ComfyUI is still running
        events.clear()
        monkeypatch.setattr(comfyui_client, "poll_result", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("timeout")))
        out3 = comfyui_engine.execute_comfy_workflow(
            self.WF, str(tmp_path / "wip" / "to.png"), seed=44, asset_type="image", metadata={"params": {"width": 1920, "height": 1080}}
        )
        assert out3.startswith("Error:")
        assert events == ["peer_release", "submit"]


class TestComfyuiRenderLimits:
    WF = {"1": {"class_type": "Dummy"}}

    def test_resolve_render_limits_defaults_overrides_and_fallbacks(self):
        defaults = comfyui_client.DEFAULT_RENDER_LIMITS
        assert comfyui_client.resolve_render_limits({}) == defaults
        assert comfyui_client.resolve_render_limits(
            {
                "comfyui": {
                    "limits": {
                        "max_image_pixels": 4_500_000,
                        "max_ref_pixels": 0,  # 0 disables limit
                        "max_video_pixels": -10,  # invalid -> default
                        "max_video_seconds": True,  # bool -> default
                    }
                }
            }
        ) == {
            "max_image_pixels": 4_500_000,
            "max_ref_pixels": 0,
            "max_video_pixels": defaults["max_video_pixels"],
            "max_video_seconds": defaults["max_video_seconds"],
        }

    def test_execute_comfy_workflow_blocks_over_limit_before_sidecar_or_handoff(self, monkeypatch, tmp_path):
        base_cfg = load_config.get_config()
        monkeypatch.setattr(
            load_config,
            "_config_cache",
            {
                **base_cfg,
                "comfyui": {
                    **base_cfg["comfyui"],
                    "limits": {
                        "max_image_pixels": 4_500_000,
                        "max_ref_pixels": 4_500_000,
                        "max_video_pixels": 2_100_000,
                        "max_video_seconds": 12,
                    },
                },
            },
        )

        def _forbid(*_a, **_k):
            raise AssertionError("Limit check must short-circuit before health, handoff, or submit")

        monkeypatch.setattr(comfyui_client, "is_healthy", _forbid)
        monkeypatch.setattr(comfyui_client, "peer_release_vram", _forbid)
        monkeypatch.setattr(comfyui_client, "submit_workflow", _forbid)

        img_dest = tmp_path / "wip" / "huge.png"
        out_img = comfyui_engine.execute_comfy_workflow(
            self.WF, str(img_dest), seed=1, asset_type="image", metadata={"params": {"width": 3680, "height": 4704}}
        )
        assert out_img.startswith("Error:") and "max_image_pixels" in out_img
        assert not img_dest.with_suffix(".seed").exists()

        vid_dest = tmp_path / "wip" / "huge.mp4"
        out_vpx = comfyui_engine.execute_comfy_workflow(
            self.WF, str(vid_dest), seed=2, asset_type="video", metadata={"params": {"width": 2560, "height": 1440, "duration": 5}}
        )
        assert out_vpx.startswith("Error:") and "max_video_pixels" in out_vpx
        assert not vid_dest.with_suffix(".seed").exists()

        out_vdur = comfyui_engine.execute_comfy_workflow(
            self.WF, str(vid_dest), seed=3, asset_type="video", metadata={"params": {"width": 1280, "height": 704, "duration": 20}}
        )
        assert out_vdur.startswith("Error:") and "max_video_seconds" in out_vdur

    def test_upload_references_enforces_media_type_and_max_ref_pixels(self, monkeypatch, tmp_path):
        import cv2
        import numpy as np

        base_cfg = load_config.get_config()
        monkeypatch.setattr(
            load_config,
            "_config_cache",
            {
                **base_cfg,
                "comfyui": {
                    **base_cfg["comfyui"],
                    "limits": {**base_cfg["comfyui"].get("limits", {}), "max_ref_pixels": 50_000},
                },
            },
        )
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        monkeypatch.setattr(comfyui_client, "upload_image", lambda p: f"up_{p.name}")

        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)

        small_png = wip / "small.png"
        Image.new("RGB", (100, 100), (10, 20, 30)).save(small_png)
        big_png = wip / "big.png"
        Image.new("RGB", (400, 400), (10, 20, 30)).save(big_png)
        stub_png = wip / "stub.png"
        stub_png.write_bytes(b"png")

        big_mp4 = wip / "big.mp4"
        writer = cv2.VideoWriter(str(big_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (400, 200))
        writer.write(np.zeros((200, 400, 3), dtype=np.uint8))
        writer.release()

        small_mp4 = wip / "small.mp4"
        writer2 = cv2.VideoWriter(str(small_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
        writer2.write(np.zeros((120, 160, 3), dtype=np.uint8))
        writer2.release()

        audio_wav = wip / "tone.wav"
        audio_wav.write_bytes(b"wav")

        # Under-limit and unreadable stub bytes pass (fail-open on stubs)
        up, err = comfyui_engine.upload_references(["wip/small.png", "wip/stub.png"], tmp_path)
        assert err is None and up == ["up_small.png", "up_stub.png"]

        # Over-limit PNG rejected
        up, err = comfyui_engine.upload_references(["wip/big.png"], tmp_path)
        assert up is None and "max_ref_pixels" in err and "image_transform" in err

        # Video blocked when allow_video=False, allowed under limit when True, blocked over limit when True
        up, err = comfyui_engine.upload_references(["wip/small.mp4"], tmp_path, allow_video=False)
        assert up is None and "image references only" in err
        up, err = comfyui_engine.upload_references(["wip/small.mp4"], tmp_path, allow_video=True)
        assert err is None and up == ["up_small.mp4"]
        up, err = comfyui_engine.upload_references(["wip/big.mp4"], tmp_path, allow_video=True)
        assert up is None and "max_ref_pixels" in err and "video_conform" in err

        # Audio rejected cleanly
        up, err = comfyui_engine.upload_references(["wip/tone.wav"], tmp_path, allow_video=True)
        assert up is None and "audio file" in err

    def test_image_and_inpaint_tools_enforce_limits_before_upload(self, monkeypatch, tmp_path):
        from yolkmcp_studio.packs.comfyui.comfyui_image_render import render_image_comfyui_flux3
        from yolkmcp_studio.packs.comfyui.comfyui_inpaint import render_image_comfyui_inpaint

        base_cfg = load_config.get_config()
        monkeypatch.setattr(
            load_config,
            "_config_cache",
            {
                **base_cfg,
                "comfyui": {
                    **base_cfg["comfyui"],
                    "limits": {
                        "max_image_pixels": 50_000,
                        "max_ref_pixels": 50_000,
                        "max_video_pixels": 50_000,
                        "max_video_seconds": 12,
                    },
                },
            },
        )
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)

        def _forbid_upload(*_a, **_k):
            raise AssertionError("must not upload when comfyui.limits is exceeded")

        monkeypatch.setattr(comfyui_client, "upload_image", _forbid_upload)
        monkeypatch.setattr(comfyui_client, "upload_image_bytes", _forbid_upload)

        wip = tmp_path / "wip"
        wip.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (400, 400), (10, 20, 30)).save(wip / "huge.png")
        Image.new("RGB", (100, 100), (10, 20, 30)).save(wip / "small.png")

        # 1. Production resolver=resolve_reference must NOT bypass max_ref_pixels
        out_ref = render_image_comfyui_flux3(
            prompt="test", name="t1", project_root=str(tmp_path),
            references="wip/huge.png", width=100, height=100,
        )
        assert out_ref.startswith("Error:") and "max_ref_pixels" in out_ref

        # 2. Output size limit blocks before uploading even a valid reference
        out_sz = render_image_comfyui_flux3(
            prompt="test", name="t2", project_root=str(tmp_path),
            references="wip/small.png", width=400, height=400,
        )
        assert out_sz.startswith("Error:") and "max_image_pixels" in out_sz

        # 3. Inpaint blocks oversized source before calling upload_image_bytes
        out_inp = render_image_comfyui_inpaint(
            source_path="wip/huge.png", prompt="fix", name="t3",
            project_root=str(tmp_path), mask_box="0,0,100,100",
        )
        assert out_inp.startswith("Error:") and "max_image_pixels" in out_inp
