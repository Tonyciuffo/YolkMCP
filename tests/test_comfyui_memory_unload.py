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
        assert req.full_url == f"{comfyui_client.BASE_URL}/free"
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
