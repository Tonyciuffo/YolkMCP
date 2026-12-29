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
