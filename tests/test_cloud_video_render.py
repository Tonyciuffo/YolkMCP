"""Contract tests for multi-provider cloud video tools (MiniMax H3, Seedance 2.5, cloud_status).

Uses shared provider stub fixtures and parametrized matrices to cover API key isolation,
MiniMax & Seedance payloads (R2V, edit, extend, draft, finalize), sidecar guards,
HTTP/polling hardening, and reference validation with zero skipped tests.
"""
from __future__ import annotations

from datetime import datetime
import inspect
import io
import json
from pathlib import Path
import urllib.request

import cv2
import numpy as np
import pytest
from PIL import Image

from yolkmcp_studio.core import atlascloud_client, cloud_client, higgsfield_client
from yolkmcp_studio.core.cloud_engine import (
    check_reference_size,
    classify_media_kind,
    duplicate_submit_guard,
    validate_cloud_reference,
)
from yolkmcp.core.io_manager import read_seed_sidecar, split_paths
from yolkmcp_studio.packs.cloud.cloud_status import cloud_status
from yolkmcp_studio.packs.cloud.cloud_video_render import render_video_cloud_minimax, render_video_cloud_seedance_r2v

KEY_VAR = atlascloud_client.KEY_VAR


def _write_synthetic_mp4(dest: Path, width: int, height: int, frames: int = 4, fps: float = 24.0, ramp: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for idx in range(frames):
        val = 40 * (idx + 1) if ramp else 96
        writer.write(np.full((height, width, 3), val, dtype=np.uint8))
    writer.release()
    return dest


@pytest.fixture
def mock_atlascloud(monkeypatch):
    """Stub atlascloud_client submit/wait/download, capturing all submitted payloads & downloads."""
    state = {
        "payloads": [],
        "downloads": [],
        "submit_roots": [],
        "wait_roots": [],
        "wait_result": {"status": "completed", "outputs": ["https://ac.invalid/out.mp4"], "price": 0.15},
        "mp4_spec": None,  # optional (w, h, frames, fps, ramp)
    }

    def fake_submit(payload, project_root):
        state["payloads"].append(dict(payload))
        state["submit_roots"].append(project_root)
        return f"ac-pred-{len(state['payloads'])}"

    def fake_wait(prediction_id, project_root):
        state["last_prediction_id"] = prediction_id
        state["wait_roots"].append(project_root)
        return dict(state["wait_result"])

    def fake_download(url, dest):
        dest = Path(dest)
        state["downloads"].append((url, dest))
        if state["mp4_spec"] and str(dest).endswith(".mp4"):
            w, h, frames, fps, ramp = state["mp4_spec"]
            return _write_synthetic_mp4(dest, w, h, frames=frames, fps=fps, ramp=ramp)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-ac-data")
        return dest

    monkeypatch.setattr(atlascloud_client, "submit", fake_submit)
    monkeypatch.setattr(atlascloud_client, "wait", fake_wait)
    monkeypatch.setattr(atlascloud_client, "download", fake_download)
    return state


@pytest.fixture
def mock_higgsfield(monkeypatch):
    """Stub higgsfield_client upload/submit/wait/download, capturing uploads & payloads."""
    state = {
        "uploads": [],
        "payloads": [],
        "downloads": [],
        "wait_result": {"status": "completed", "outputs": ["https://hf.invalid/out.mp4"]},
        "mp4_spec": None,
    }

    def fake_upload_file(path, _pr):
        state["uploads"].append(path.name)
        return f"https://cdn.hf.invalid/{path.name}"

    def fake_submit(payload, _pr):
        state["payloads"].append(dict(payload))
        return f"hf-req-{len(state['payloads'])}"

    def fake_wait(rid, _pr):
        state["last_request_id"] = rid
        return dict(state["wait_result"])

    def fake_download(url, dest):
        dest = Path(dest)
        state["downloads"].append((url, dest))
        if state["mp4_spec"] and str(dest).endswith(".mp4"):
            w, h, frames, fps, ramp = state["mp4_spec"]
            return _write_synthetic_mp4(dest, w, h, frames=frames, fps=fps, ramp=ramp)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-hf-mp4")
        return dest

    monkeypatch.setattr(higgsfield_client, "upload_file", fake_upload_file)
    monkeypatch.setattr(higgsfield_client, "submit", fake_submit)
    monkeypatch.setattr(higgsfield_client, "wait", fake_wait)
    monkeypatch.setattr(higgsfield_client, "download", fake_download)
    return state


@pytest.fixture
def media_assets(tmp_path):
    """Create standard local test image, video, and audio files under tmp_path/wip."""
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (40, 120, 200)).save(wip / "r1.png")
    Image.new("RGBA", (512, 512), (200, 60, 40, 180)).save(wip / "r2.png")
    (wip / "clip1.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (wip / "clip2.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (wip / "score.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    return tmp_path


class TestApiKeyResolution:
    def test_atlascloud_key_strictly_project_scoped(self, monkeypatch, tmp_path):
        with pytest.raises(atlascloud_client.AtlasCloudError, match="project_root is required"):
            atlascloud_client.api_key("")

        monkeypatch.setenv(KEY_VAR, "env-fallback-must-be-ignored")
        proj_a, proj_b = tmp_path / "proj_a", tmp_path / "proj_b"
        proj_a.mkdir()
        proj_b.mkdir()
        env_b = (proj_b / ".env").resolve()

        with pytest.raises(atlascloud_client.AtlasCloudError) as exc_missing:
            atlascloud_client.api_key(proj_b)
        assert KEY_VAR in str(exc_missing.value) and str(env_b) in str(exc_missing.value)

        env_b.write_text(f"{KEY_VAR}=   \n", encoding="utf-8")
        with pytest.raises(atlascloud_client.AtlasCloudError, match=KEY_VAR):
            atlascloud_client.api_key(proj_b)

        (proj_a / ".env").write_text(f'# comment\nexport {KEY_VAR} = "  secret-a  "\n', encoding="utf-8")
        assert atlascloud_client.api_key(proj_a) == "secret-a"

    def test_higgsfield_key_project_scoped_and_validates_colon(self, monkeypatch, tmp_path):
        monkeypatch.setenv(higgsfield_client.KEY_VAR, "env-id:env-sec-ignored")
        with pytest.raises(higgsfield_client.HiggsfieldError, match=higgsfield_client.KEY_VAR):
            higgsfield_client.api_key(tmp_path)

        for bad in ("missing-colon", ":", "onlyid:", ":onlysec"):
            (tmp_path / ".env").write_text(f"{higgsfield_client.KEY_VAR}={bad}\n", encoding="utf-8")
            with pytest.raises(higgsfield_client.HiggsfieldError, match="<KEY_ID>:<KEY_SECRET>"):
                higgsfield_client.api_key(tmp_path)

        (tmp_path / ".env").write_text(f'{higgsfield_client.KEY_VAR}="id-1:sec-2"\n', encoding="utf-8")
        assert higgsfield_client.api_key(tmp_path) == "id-1:sec-2"


class TestMinimaxContract:
    def test_signature_and_t2v_i2v_fflf_and_telemetry(self, media_assets, mock_atlascloud):
        params = inspect.signature(render_video_cloud_minimax).parameters
        assert "references" in params
        for omitted in ("model", "prompt_expansion", "first_frame", "last_frame"):
            assert omitted not in params

        # T2V with synthetic MP4 telemetry
        mock_atlascloud["mp4_spec"] = (320, 180, 4, 24.0, False)
        mock_atlascloud["wait_result"]["price"] = 0.08
        res = render_video_cloud_minimax(
            prompt="camera pan", name="hero_t2v", project_root=str(media_assets), view="pan"
        )
        dest = media_assets / "wip" / "vid_hero_t2v_pan.mp4"
        assert res.splitlines()[0] == f"Video saved to: {dest} (320x180, 4f @ 24fps)"
        p0 = mock_atlascloud["payloads"][0]
        assert p0["model"] == atlascloud_client.DEFAULT_MODEL
        assert p0["prompt_expansion"] is False and "image" not in p0
        seed = read_seed_sidecar(dest)
        assert seed["width"] == 320 and seed["height"] == 180 and seed["frames"] == 4 and seed["fps"] == 24.0
        assert seed["bulk"]["prompt"] == "camera pan" and seed["model"] == atlascloud_client.DEFAULT_MODEL
        assert seed["params"] == {"provider": "atlascloud", "resolution": "768P", "duration": 5, "view": "pan"}

        # 1 ref -> I2V, 2 refs -> FF+LF
        mock_atlascloud["mp4_spec"] = None
        render_video_cloud_minimax(prompt="i2v", name="mm_i2v", references=["wip/r1.png"], project_root=str(media_assets))
        assert mock_atlascloud["payloads"][1]["image"].startswith("data:image/png;base64,")
        assert "end_image" not in mock_atlascloud["payloads"][1]

        render_video_cloud_minimax(
            prompt="fflf", name="mm_fflf", references=["wip/r1.png", "wip/r2.png"], project_root=str(media_assets)
        )
        assert mock_atlascloud["payloads"][2]["image"] != mock_atlascloud["payloads"][2]["end_image"]

    def test_multimodal_limits_and_data_uri_commas(self, tmp_path, mock_atlascloud):
        assert "max is 9" in render_video_cloud_minimax(
            prompt="x", name="e1", references=[f"https://e.invalid/{i}.png" for i in range(10)], project_root=str(tmp_path)
        )
        assert "max is 3" in render_video_cloud_minimax(
            prompt="x", name="e2", references=[f"https://e.invalid/{i}.mp4" for i in range(4)], project_root=str(tmp_path)
        )
        assert "audio-only" in render_video_cloud_minimax(
            prompt="x", name="e3", references=["https://e.invalid/bgm.wav"], project_root=str(tmp_path)
        )

        uri1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
        uri2 = "data:image/png;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
        res = render_video_cloud_minimax(
            prompt="pair uri", name="uri_pair", references=f"{uri1}, {uri2}", project_root=str(tmp_path)
        )
        assert "Video saved to" in res
        assert mock_atlascloud["payloads"][0]["image"] == uri1
        assert mock_atlascloud["payloads"][0]["end_image"] == uri2
        assert "references" not in read_seed_sidecar(tmp_path / "wip" / "vid_uri_pair.mp4")

    def test_atlascloud_and_higgsfield_minimax_r2v_and_routes(self, media_assets, mock_atlascloud, mock_higgsfield):
        # AtlasCloud R2V (image + video -> refers)
        render_video_cloud_minimax(
            prompt="match motion", name="ac_r2v", references=["wip/r1.png", "wip/clip1.mp4"], project_root=str(media_assets)
        )
        ap = mock_atlascloud["payloads"][0]
        assert ap["model"] == atlascloud_client.MODEL_MINIMAX_R2V and "image" not in ap
        assert [r["type"] for r in ap["refers"]] == ["image", "video"]

        # Higgsfield: 768P FF+LF, 2K T2V, 768P video R2V, 2K mixed R2V, 3-image R2V, local errors
        render_video_cloud_minimax(
            prompt="morph", name="hf_fflf", references=["wip/r1.png", "wip/r2.png"],
            resolution="768P", duration=4, provider="higgsfield", project_root=str(media_assets),
        )
        assert mock_higgsfield["payloads"][0]["model"] == higgsfield_client.MODEL_MINIMAX_HS_I2V
        assert mock_higgsfield["payloads"][0]["image_url"] == "https://cdn.hf.invalid/r1.png"
        assert mock_higgsfield["payloads"][0]["end_image_url"] == "https://cdn.hf.invalid/r2.png"

        render_video_cloud_minimax(
            prompt="wide", name="hf_2k", resolution="2K", duration=5, provider="higgsfield", project_root=str(media_assets)
        )
        assert mock_higgsfield["payloads"][1]["model"] == higgsfield_client.MODEL_MINIMAX_2K_T2V

        render_video_cloud_minimax(
            prompt="vid", name="hf_v", references=["wip/clip1.mp4"],
            resolution="768P", duration=4, provider="higgsfield", project_root=str(media_assets),
        )
        assert mock_higgsfield["payloads"][2]["model"] == higgsfield_client.MODEL_MINIMAX_HS_R2V
        assert mock_higgsfield["payloads"][2]["video_urls"] == ["https://cdn.hf.invalid/clip1.mp4"]

        render_video_cloud_minimax(
            prompt="mix", name="hf_mix", references=["wip/r1.png", "wip/clip1.mp4", "wip/score.wav"],
            resolution="2K", duration=5, provider="higgsfield", project_root=str(media_assets),
        )
        assert mock_higgsfield["payloads"][3]["model"] == higgsfield_client.MODEL_MINIMAX_2K_R2V
        assert mock_higgsfield["payloads"][3]["audio_urls"] == ["https://cdn.hf.invalid/score.wav"]

        urls = ["https://cdn.x/1.png", "https://cdn.x/2.png", "https://cdn.x/3.png"]
        render_video_cloud_minimax(
            prompt="3i", name="hf_3i", references=urls, resolution="768P", provider="higgsfield", project_root=str(media_assets)
        )
        assert mock_higgsfield["payloads"][4]["model"] == higgsfield_client.MODEL_MINIMAX_HS_R2V

        assert "5-15" in render_video_cloud_minimax(
            prompt="s", name="bad_d", resolution="2K", duration=4, provider="higgsfield", project_root=str(media_assets)
        )
        assert "higgsfield" in render_video_cloud_minimax(
            prompt="e", name="bad_r", resolution="1080p-esr", duration=5, provider="higgsfield", project_root=str(media_assets)
        )


class TestSeedanceContract:
    def test_signature_dual_download_and_telemetry(self, media_assets, mock_atlascloud):
        params = inspect.signature(render_video_cloud_seedance_r2v).parameters
        for kept in ("task", "draft", "draft_id"):
            assert kept in params
        for omitted in ("model", "output_format", "omni_reference_task_type"):
            assert omitted not in params

        mock_atlascloud["wait_result"] = {
            "status": "completed",
            "outputs": ["https://ac.invalid/lastframe.png", "https://ac.invalid/out.mp4"],
            "price": 0.12,
        }
        mock_atlascloud["mp4_spec"] = (256, 144, 6, 24.0, False)
        res = render_video_cloud_seedance_r2v(
            prompt="orbit @Image1 and @Image2", name="hero_rot",
            references="wip/r1.png, wip/r2.png", project_root=str(media_assets),
            duration=8, ratio="16:9", return_last_frame=True, view="spin",
        )
        dest = media_assets / "wip" / "vid_hero_rot_spin.mp4"
        assert res.splitlines()[0] == f"Video saved to: {dest} (256x144, 6f @ 24fps)"
        assert "Last frame saved to" in res
        ap = mock_atlascloud["payloads"][0]
        assert ap["model"] == atlascloud_client.MODEL_SEEDANCE_R2I
        assert ap["omni_reference_task_type"] == "reference" and ap["ratio"] == "16:9"
        assert len(ap["reference_images"]) == 2
        assert {u for u, _ in mock_atlascloud["downloads"]} == {
            "https://ac.invalid/out.mp4", "https://ac.invalid/lastframe.png"
        }
        seed = read_seed_sidecar(dest)
        assert seed["references"] == ["wip/r1.png", "wip/r2.png"]
        assert seed["params"] == {
            "provider": "atlascloud", "task": "reference", "resolution": "720p", "duration": 8,
            "ratio": "16:9", "generate_audio": True, "return_last_frame": True, "view": "spin",
        }

    def test_higgsfield_local_lastframe_unreported_cost_and_guard_skips_upload(self, media_assets, mock_higgsfield):
        mock_higgsfield["mp4_spec"] = (160, 120, 4, 24.0, True)
        res = render_video_cloud_seedance_r2v(
            prompt="orbit @Image1", name="hf_sd", references=["wip/r1.png"],
            resolution="720p", duration=6, ratio="16:9", return_last_frame=True,
            provider="higgsfield", project_root=str(media_assets),
        )
        assert "Video saved to" in res and "(extracted from mp4)" in res
        lf = media_assets / "wip" / "img_hf_sd_lastframe.png"
        assert 140.0 <= float(np.asarray(Image.open(lf)).mean()) <= 180.0
        hp = mock_higgsfield["payloads"][0]
        assert hp["model"] == higgsfield_client.MODEL_SEEDANCE_R2V and hp["aspect_ratio"] == "16:9"
        assert "video_urls" not in hp and "audio_urls" not in hp
        seed = read_seed_sidecar(media_assets / "wip" / "vid_hf_sd.mp4")
        assert seed["engine"] == "higgsfield" and "cost" not in seed

        # Blocked overwrite & resumed job must NOT upload to S3
        mock_higgsfield["uploads"].clear()
        assert "force=True" in render_video_cloud_seedance_r2v(
            prompt="orbit @Image1", name="hf_sd", references=["wip/r1.png"],
            provider="higgsfield", project_root=str(media_assets),
        )
        assert mock_higgsfield["uploads"] == []

        assert "Video saved to" in render_video_cloud_seedance_r2v(
            prompt="", name="hf_sd", references=["wip/r1.png"],
            provider="higgsfield", prediction_id="hf-req-1", project_root=str(media_assets),
        )
        assert mock_higgsfield["uploads"] == []

    def test_task_routing_reference_edit_and_extend_both_providers(self, media_assets, mock_higgsfield, mock_atlascloud):
        # 1. Explicit task='reference' with img+vid+aud -> reference-to-video
        render_video_cloud_seedance_r2v(
            prompt="@Image1 performs @Video1 to @Audio1", name="hf_ref_mm",
            references=["wip/r1.png", "wip/clip1.mp4", "wip/score.wav"],
            task="reference", ratio="16:9", return_last_frame=False,
            provider="higgsfield", project_root=str(media_assets),
        )
        p_ref = mock_higgsfield["payloads"][0]
        assert p_ref["model"] == higgsfield_client.MODEL_SEEDANCE_R2V
        assert p_ref["video_urls"] == ["https://cdn.hf.invalid/clip1.mp4"]
        assert p_ref["audio_urls"] == ["https://cdn.hf.invalid/score.wav"]
        assert p_ref["aspect_ratio"] == "16:9"

        # 2. Auto/explicit extend (Ufi shape: video + 2 images, 720p, duration=4, audio off, ratio stripped)
        res_ext = render_video_cloud_seedance_r2v(
            prompt="continue @Video1 with @Image1 @Image2", name="hf_ext",
            references=["wip/clip1.mp4", "wip/r1.png", "wip/r2.png"],
            resolution="720p", duration=4, ratio="16:9", task="extend",
            generate_audio=False, return_last_frame=False,
            provider="higgsfield", project_root=str(media_assets),
        )
        assert "task=extend" in res_ext
        p_ext = mock_higgsfield["payloads"][1]
        assert p_ext["model"] == higgsfield_client.MODEL_SEEDANCE_VIDEO_EXTEND
        assert p_ext["video_url"] == "https://cdn.hf.invalid/clip1.mp4"
        assert p_ext["image_urls"] == ["https://cdn.hf.invalid/r1.png", "https://cdn.hf.invalid/r2.png"]
        assert p_ext["duration"] == 4 and p_ext["generate_audio"] is False
        assert "video_urls" not in p_ext and "aspect_ratio" not in p_ext
        s_ext = read_seed_sidecar(media_assets / "wip" / "vid_hf_ext.mp4")
        assert s_ext["model"] == higgsfield_client.MODEL_SEEDANCE_VIDEO_EXTEND
        assert s_ext["params"]["task"] == "extend" and s_ext["params"]["ratio"] == "source"

        # 3. Auto with 2 videos -> video-extend (video_url + extra video_urls)
        render_video_cloud_seedance_r2v(
            prompt="extend @Video1 with @Video2", name="hf_ext2",
            references=["wip/clip1.mp4", "wip/clip2.mp4"], duration=6,
            return_last_frame=False, provider="higgsfield", project_root=str(media_assets),
        )
        assert mock_higgsfield["payloads"][2]["model"] == higgsfield_client.MODEL_SEEDANCE_VIDEO_EXTEND
        assert mock_higgsfield["payloads"][2]["video_url"] == "https://cdn.hf.invalid/clip1.mp4"
        assert mock_higgsfield["payloads"][2]["video_urls"] == ["https://cdn.hf.invalid/clip2.mp4"]

        # 4. Edit (duration=0 auto AND explicit task='edit' with default duration=8)
        render_video_cloud_seedance_r2v(
            prompt="relight @Video1", name="hf_edit_d0", references=["wip/clip1.mp4", "wip/clip2.mp4"],
            resolution="480p", duration=0, ratio="16:9", return_last_frame=False,
            provider="higgsfield", project_root=str(media_assets),
        )
        p_ed = mock_higgsfield["payloads"][3]
        assert p_ed["model"] == higgsfield_client.MODEL_SEEDANCE_VIDEO_EDIT
        assert p_ed["video_url"] == "https://cdn.hf.invalid/clip1.mp4"
        assert p_ed["video_urls"] == ["https://cdn.hf.invalid/clip2.mp4"]
        assert "duration" not in p_ed and "aspect_ratio" not in p_ed

        render_video_cloud_seedance_r2v(
            prompt="relight @Video1", name="hf_edit_exp", references=["wip/clip1.mp4"],
            task="edit", return_last_frame=False, provider="higgsfield", project_root=str(media_assets),
        )
        assert "duration" not in mock_higgsfield["payloads"][4]
        assert read_seed_sidecar(media_assets / "wip" / "vid_hf_edit_exp.mp4")["params"]["duration"] == 0

        # 5. AtlasCloud edit (duration=-1, ratio='adaptive') and extend (duration=4, ratio='adaptive')
        render_video_cloud_seedance_r2v(
            prompt="edit @Video1", name="ac_edit", references=["wip/clip1.mp4"],
            duration=0, ratio="16:9", return_last_frame=False, provider="atlascloud", project_root=str(media_assets),
        )
        assert mock_atlascloud["payloads"][0]["omni_reference_task_type"] == "edit"
        assert mock_atlascloud["payloads"][0]["duration"] == -1
        assert mock_atlascloud["payloads"][0]["ratio"] == "adaptive"

        render_video_cloud_seedance_r2v(
            prompt="extend @Video1", name="ac_ext", references=["wip/clip1.mp4", "wip/r1.png"],
            duration=4, ratio="16:9", return_last_frame=False, provider="atlascloud", project_root=str(media_assets),
        )
        assert mock_atlascloud["payloads"][1]["omni_reference_task_type"] == "extend"
        assert mock_atlascloud["payloads"][1]["duration"] == 4
        assert mock_atlascloud["payloads"][1]["ratio"] == "adaptive"

    @pytest.mark.parametrize(
        "kwargs,expected_substr",
        [
            ({"references": ["wip/r1.png"], "duration": 0, "provider": "higgsfield"}, "requires at least one video"),
            ({"references": ["wip/r1.png"], "task": "edit", "provider": "higgsfield"}, "requires at least one video"),
            ({"references": ["wip/r1.png"], "task": "extend", "duration": 4, "provider": "higgsfield"}, "requires at least one video"),
            ({"references": ["wip/clip1.mp4"], "task": "extend", "duration": 0, "provider": "higgsfield"}, "duration=0"),
            ({"references": ["wip/r1.png"], "task": "reference", "duration": 0, "provider": "atlascloud"}, "duration=0"),
            ({"references": ["wip/r1.png"], "task": "upscale", "provider": "higgsfield"}, "unknown task"),
            ({"references": ["wip/r1.png"], "provider": "unknown_cloud"}, "unknown provider"),
        ],
    )
    def test_seedance_sync_validation_fails_before_upload_or_submit(self, media_assets, monkeypatch, kwargs, expected_substr):
        monkeypatch.setattr(higgsfield_client, "upload_file", lambda _p, _pr: pytest.fail("must fail before upload"))
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: pytest.fail("must fail before submit"))
        res = render_video_cloud_seedance_r2v(prompt="test", name="bad", project_root=str(media_assets), **kwargs)
        assert res.startswith("Error:") and expected_substr in res


class TestSeedanceDraftAndFinalize:
    @pytest.mark.parametrize(
        "provider,refs,task,duration,expected_model",
        [
            ("higgsfield", ["wip/r1.png"], "auto", 6, higgsfield_client.MODEL_SEEDANCE_R2V),
            ("higgsfield", ["wip/clip1.mp4"], "edit", 0, higgsfield_client.MODEL_SEEDANCE_VIDEO_EDIT),
            ("higgsfield", ["wip/clip1.mp4", "wip/r1.png"], "extend", 4, higgsfield_client.MODEL_SEEDANCE_VIDEO_EXTEND),
            ("atlascloud", ["wip/clip1.mp4", "wip/r1.png"], "extend", 4, atlascloud_client.MODEL_SEEDANCE_R2I),
        ],
    )
    def test_draft_create_forces_480p_and_emits_draft_id(
        self, media_assets, mock_higgsfield, mock_atlascloud, provider, refs, task, duration, expected_model
    ):
        res = render_video_cloud_seedance_r2v(
            prompt="preview motion", name=f"draft_{provider}_{task}", references=refs,
            resolution="1080p", duration=duration, task=task, draft=True,
            return_last_frame=False, provider=provider, project_root=str(media_assets),
        )
        assert "Video saved to" in res and "Draft ID (finalize within 7 days):" in res and "draft=True" in res
        payload = (mock_higgsfield if provider == "higgsfield" else mock_atlascloud)["payloads"][-1]
        assert payload["model"] == expected_model
        assert payload["draft"] is True and payload["resolution"] == "480p"
        seed = read_seed_sidecar(media_assets / "wip" / f"vid_draft_{provider}_{task}.mp4")
        assert seed["params"]["draft"] is True and seed["params"]["resolution"] == "480p"

    def test_finalize_draft_both_providers_zero_uploads_and_lineage(self, media_assets, mock_higgsfield, mock_atlascloud):
        # Higgsfield finalize-draft at 1080p (and empty resolution defaults to 1080p)
        res_hf = render_video_cloud_seedance_r2v(
            prompt="", name="hf_master", references="", resolution="1080p",
            draft_id="hf-draft-uuid-1", return_last_frame=False,
            provider="higgsfield", project_root=str(media_assets),
        )
        assert "Video saved to" in res_hf and "task=finalize" in res_hf
        assert mock_higgsfield["uploads"] == []
        assert mock_higgsfield["payloads"][0] == {
            "model": higgsfield_client.MODEL_SEEDANCE_FINALIZE_DRAFT,
            "draft_id": "hf-draft-uuid-1",
            "resolution": "1080p",
        }
        seed_hf = read_seed_sidecar(media_assets / "wip" / "vid_hf_master.mp4")
        assert seed_hf["model"] == higgsfield_client.MODEL_SEEDANCE_FINALIZE_DRAFT
        assert seed_hf["params"]["task"] == "finalize" and seed_hf["params"]["draft_id"] == "hf-draft-uuid-1"

        res_hf_def = render_video_cloud_seedance_r2v(
            prompt="", name="hf_master_def", references="", resolution="",
            draft_id="hf-draft-uuid-2", return_last_frame=False,
            provider="higgsfield", project_root=str(media_assets),
        )
        assert "Video saved to" in res_hf_def and mock_higgsfield["payloads"][1]["resolution"] == "1080p"

        # AtlasCloud draft-complete at 1080p and 4k
        for res_tier in ("1080p", "4k"):
            res_ac = render_video_cloud_seedance_r2v(
                prompt="", name=f"ac_master_{res_tier}", references="", resolution=res_tier,
                draft_id="ac-draft-99", return_last_frame=True,
                provider="atlascloud", project_root=str(media_assets),
            )
            assert "Video saved to" in res_ac
            ap = mock_atlascloud["payloads"][-1]
            assert ap == {
                "model": atlascloud_client.MODEL_SEEDANCE_DRAFT_COMPLETE,
                "draft_id": "ac-draft-99",
                "resolution": res_tier,
                "output_format": "mp4",
                "return_last_frame": True,
            }
            seed_ac = read_seed_sidecar(media_assets / "wip" / f"vid_ac_master_{res_tier}.mp4")
            assert seed_ac["model"] == atlascloud_client.MODEL_SEEDANCE_DRAFT_COMPLETE
            assert seed_ac["params"]["draft_id"] == "ac-draft-99" and seed_ac["params"]["resolution"] == res_tier

    @pytest.mark.parametrize(
        "kwargs,expected_substr",
        [
            ({"draft": True, "draft_id": "d1", "resolution": "1080p", "provider": "higgsfield"}, "not both"),
            ({"draft_id": "d1", "resolution": "720p", "provider": "higgsfield"}, "draft finalization on higgsfield"),
            ({"draft_id": "d1", "resolution": "4k", "provider": "higgsfield"}, "1080p"),
            ({"draft_id": "d1", "resolution": "720p", "provider": "atlascloud"}, "1080p, 4k"),
            ({"draft_id": "d1", "resolution": "480p", "provider": "atlascloud"}, "1080p, 4k"),
        ],
    )
    def test_draft_and_finalize_sync_guards(self, media_assets, monkeypatch, kwargs, expected_substr):
        monkeypatch.setattr(higgsfield_client, "submit", lambda _p, _pr: pytest.fail("must not submit"))
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: pytest.fail("must not submit"))
        res = render_video_cloud_seedance_r2v(
            prompt="", name="bad_draft", references="", project_root=str(media_assets), **kwargs
        )
        assert res.startswith("Error:") and expected_substr in res


class TestPredictionResumeAndGuard:
    def test_resume_and_sidecar_lifecycle(self, media_assets, mock_atlascloud, monkeypatch):
        sidecar = media_assets / "wip" / "vid_guarded.prediction"
        mp4 = media_assets / "wip" / "vid_guarded.mp4"
        sidecar.write_text("pred-inflight-88", encoding="utf-8")

        # Existing .prediction blocks duplicate submit
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: pytest.fail("must not double-bill"))
        blocked = render_video_cloud_seedance_r2v(
            prompt="p", name="guarded", references="wip/r1.png", project_root=str(media_assets)
        )
        assert blocked.startswith("Error:") and "pred-inflight-88" in blocked and "force=True" in blocked
        assert duplicate_submit_guard(mp4, sidecar, "", force=False) != ""
        assert duplicate_submit_guard(mp4, sidecar, "", force=True) == ""

        # Resuming via prediction_id collects without submitting and removes sidecar
        res_resume = render_video_cloud_seedance_r2v(
            prompt="p", name="guarded", references="wip/r1.png",
            prediction_id="pred-inflight-88", return_last_frame=False, project_root=str(media_assets),
        )
        assert "pred-inflight-88" in res_resume and mp4.is_file() and not sidecar.exists()

        # Existing .mp4 blocks without force=True
        err_exist = render_video_cloud_seedance_r2v(
            prompt="p", name="guarded", references="wip/r1.png", project_root=str(media_assets)
        )
        assert err_exist.startswith("Error:") and "force=True" in err_exist

    def test_pre_id_transient_and_terminal_failures_and_cost_leak_guard(
        self, media_assets, mock_atlascloud, mock_higgsfield, monkeypatch
    ):
        # 1. Pre-id failure (missing key) leaves zero sidecar
        monkeypatch.delenv(KEY_VAR, raising=False)
        monkeypatch.undo()  # keep clean for real api_key failure on minimax
        err_key = render_video_cloud_minimax(prompt="pan", name="no_key", project_root=str(media_assets), view="pan")
        assert err_key.startswith("Error:") and "prediction_id:" not in err_key
        assert not (media_assets / "wip" / "vid_no_key_pan.prediction").exists()

        # 2. Transient wait failure keeps .prediction with retry hint
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: "pred-wait-77")
        monkeypatch.setattr(
            atlascloud_client, "wait",
            lambda _pid, _pr: (_ for _ in ()).throw(atlascloud_client.AtlasCloudError("timeout")),
        )
        err_wait = render_video_cloud_seedance_r2v(
            prompt="p", name="wait_err", references="wip/r1.png", project_root=str(media_assets)
        )
        sc_wait = media_assets / "wip" / "vid_wait_err.prediction"
        assert err_wait.startswith("Error:") and sc_wait.read_text(encoding="utf-8") == "pred-wait-77"
        assert "retry with prediction_id=..." in err_wait

        # 3. Terminal failure clears .prediction -> retry succeeds WITHOUT force=True
        calls = {"n": 0}
        monkeypatch.setattr(higgsfield_client, "upload_file", lambda _p, _pr: "https://hf.invalid/r1.png")
        monkeypatch.setattr(higgsfield_client, "submit", lambda _p, _pr: f"hf-t-{calls['n']}")

        def fake_hf_wait(_rid, _pr):
            calls["n"] += 1
            if calls["n"] == 1:
                raise higgsfield_client.HiggsfieldError("unsupported", terminal=True)
            return {"status": "completed", "outputs": ["https://hf.invalid/ok.mp4"]}

        monkeypatch.setattr(higgsfield_client, "wait", fake_hf_wait)
        monkeypatch.setattr(higgsfield_client, "download", lambda _u, d: Path(d).write_bytes(b"ok") and Path(d))

        err_term = render_video_cloud_seedance_r2v(
            prompt="orbit @Image1", name="term_retry", references="wip/r1.png",
            return_last_frame=False, provider="higgsfield", project_root=str(media_assets),
        )
        assert err_term.startswith("Error:") and "terminal failure" in err_term
        assert not (media_assets / "wip" / "vid_term_retry.prediction").exists()
        assert "Video saved to" in render_video_cloud_seedance_r2v(
            prompt="orbit @Image1", name="term_retry", references="wip/r1.png",
            return_last_frame=False, provider="higgsfield", project_root=str(media_assets),
        )

        # 4. force=True overwrite (AtlasCloud cost=0.15 -> Higgsfield no cost) does not leak stale cost
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: "ac-cost-1")
        monkeypatch.setattr(
            atlascloud_client, "wait",
            lambda _pid, _pr: {"status": "completed", "outputs": ["https://ac.invalid/v.mp4"], "price": 0.15},
        )
        monkeypatch.setattr(atlascloud_client, "download", lambda _u, d: Path(d).write_bytes(b"ac") and Path(d))
        render_video_cloud_seedance_r2v(
            prompt="p", name="cost_ow", references="wip/r1.png", return_last_frame=False, project_root=str(media_assets)
        )
        assert read_seed_sidecar(media_assets / "wip" / "vid_cost_ow.mp4")["cost"] == 0.15
        render_video_cloud_seedance_r2v(
            prompt="p", name="cost_ow", references="wip/r1.png", return_last_frame=False,
            provider="higgsfield", force=True, project_root=str(media_assets),
        )
        new_seed = read_seed_sidecar(media_assets / "wip" / "vid_cost_ow.mp4")
        assert new_seed["engine"] == "higgsfield" and "cost" not in new_seed

        # 5. Terminal failure on unrelated prediction_id must NOT unlink another job's .prediction
        sc_other = media_assets / "wip" / "vid_other_sc.prediction"
        sc_other.write_text("pred-A", encoding="utf-8")
        monkeypatch.setattr(
            higgsfield_client, "wait",
            lambda _r, _pr: (_ for _ in ()).throw(higgsfield_client.HiggsfieldError("dead", terminal=True)),
        )
        assert render_video_cloud_seedance_r2v(
            prompt="", name="other_sc", references="wip/r1.png",
            prediction_id="pred-B", provider="higgsfield", project_root=str(media_assets),
        ).startswith("Error:")
        assert sc_other.read_text(encoding="utf-8") == "pred-A"


class TestReferenceValidationAndClassification:
    def test_size_window_and_unified_resolver(self, tmp_path, monkeypatch):
        assert cloud_client.SEEDANCE_REF_MIN_PX == 300
        assert cloud_client.SEEDANCE_REF_MAX_PX == 6000

        for name, dims, ok in [("ok_min.png", (300, 300), True), ("ok_max.png", (6000, 300), True),
                               ("small.png", (299, 512), False), ("big.png", (6001, 300), False)]:
            p = tmp_path / name
            Image.new("RGB", dims, (10, 10, 10)).save(p)
            assert (check_reference_size(p) == "") is ok

        bad_file = tmp_path / "corrupt.png"
        bad_file.write_bytes(b"corrupt")
        assert "could not be read" in check_reference_size(bad_file)

        # validate_cloud_reference, split_paths(data_uri) & classify_media_kind
        path_res, remote_res = validate_cloud_reference("ok_min.png", tmp_path, "img")
        assert path_res == (tmp_path / "ok_min.png").resolve() and remote_res == ""
        assert validate_cloud_reference("https://e.invalid/r.jpg", tmp_path, "u") == (None, "https://e.invalid/r.jpg")
        with pytest.raises(FileNotFoundError):
            validate_cloud_reference("missing.png", tmp_path, "m")
        with pytest.raises(ValueError, match="blob:"):
            validate_cloud_reference("blob:http://example/1", tmp_path, "b")
        assert split_paths("data:image/png;base64,AAAA, wip/b.png") == ["data:image/png;base64,AAAA", "wip/b.png"]

        txt = tmp_path / "notes.txt"
        txt.write_text("hi", encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported media file extension"):
            classify_media_kind("notes.txt", txt)
        with pytest.raises(ValueError, match="unsupported data URI media type"):
            classify_media_kind("data:text/plain;base64,aGk=")
        assert classify_media_kind("https://cdn.x/clip.mp4?token=1#t=2") == "video"

        # Out-of-range image rejected before submit/upload on both providers
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: pytest.fail("must not submit"))
        monkeypatch.setattr(higgsfield_client, "upload_file", lambda _p, _pr: pytest.fail("must not upload"))
        for prov in ("atlascloud", "higgsfield"):
            err = render_video_cloud_seedance_r2v(
                prompt="orbit", name="sz", references="small.png", provider=prov, project_root=str(tmp_path)
            )
            assert err.startswith("Error:") and "300-6000px" in err


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestCloudClientsHttpAndStatus:
    def test_higgsfield_http_upload_submit_status_and_outputs(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("HIGGSFIELD_API_KEY=id-a:sec-b\n", encoding="utf-8")
        seen = []

        def fake_urlopen(req, timeout=60):
            seen.append((req.get_method(), req.full_url, dict(req.header_items()), req.data))
            if req.full_url.endswith("/files/generate-upload-url"):
                return _FakeHTTPResponse(json.dumps({
                    "upload_url": "https://s3.invalid/put?sig=secret",
                    "public_url": "https://cdn.invalid/file.flac",
                    "upload_headers": {"Content-Type": "audio/flac", "x-amz-tagging": "retention=temporary"},
                }).encode())
            if req.full_url.startswith("https://s3.invalid/"):
                return _FakeHTTPResponse(b"", status=200)
            if req.full_url.endswith("/bytedance/seedance-2.5/reference-to-video"):
                return _FakeHTTPResponse(json.dumps({"request_id": "hf-123"}).encode())
            return _FakeHTTPResponse(json.dumps({"time_series": []}).encode())

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        flac = tmp_path / "score.flac"
        flac.write_bytes(b"fLaC\x00\x00")
        pub = higgsfield_client.upload_file(flac, tmp_path)
        assert pub == "https://cdn.invalid/file.flac"
        assert json.loads(seen[0][3]) == {"content_type": "audio/flac"}
        assert {k.lower(): v for k, v in seen[1][2].items()}["x-amz-tagging"] == "retention=temporary"

        caller_payload = {"model": "/bytedance/seedance-2.5/reference-to-video", "prompt": "hi"}
        assert higgsfield_client.submit(caller_payload, tmp_path) == "hf-123"
        assert "model" in caller_payload
        hdrs = {k.lower(): v for k, v in seen[2][2].items()}
        assert hdrs["authorization"] == "Key id-a:sec-b" and "idempotency-key" in hdrs
        assert json.loads(seen[2][3]) == {"prompt": "hi"}

        st = higgsfield_client.status(tmp_path, days=7)
        d0 = datetime.strptime(st["window"]["start"], "%Y-%m-%dT%H:%M:%SZ")
        d1 = datetime.strptime(st["window"]["end"], "%Y-%m-%dT%H:%M:%SZ")
        assert (d1 - d0).days == 7

        with pytest.raises(higgsfield_client.HiggsfieldError):
            higgsfield_client.upload_data_uri("data:image/png,plain", tmp_path)
        with pytest.raises(higgsfield_client.HiggsfieldError):
            higgsfield_client.upload_data_uri("data:image/png;base64,", tmp_path)
        assert higgsfield_client.upload_data_uri("  DATA:audio/flac;base64,ZkxhQw== ", tmp_path) == pub

        assert higgsfield_client._extract_outputs({
            "video": "  ",
            "images": [{"url": "https://cdn.x/1.png"}, {"url": ""}],
            "outputs": ["https://cdn.x/1.png", "https://cdn.x/2.mp4"],
        }) == ["https://cdn.x/1.png", "https://cdn.x/2.mp4"]

    def test_wait_grace_terminal_and_cloud_status_tool(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("HIGGSFIELD_API_KEY=id:sec\nATLASCLOUD_API_KEY=ac-key\n", encoding="utf-8")
        monkeypatch.setattr(higgsfield_client.time, "sleep", lambda _s: None)
        monkeypatch.setattr(atlascloud_client.time, "sleep", lambda _s: None)

        hf_seq = iter([
            higgsfield_client.HiggsfieldError("404", code=404),
            {"status": "NSFW", "error": "blocked", "outputs": []},
        ])

        def fake_hf_poll(_r, _pr):
            nxt = next(hf_seq)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        monkeypatch.setattr(higgsfield_client, "poll", fake_hf_poll)
        with pytest.raises(higgsfield_client.HiggsfieldError) as exc_hf:
            higgsfield_client.wait("r1", tmp_path)
        assert exc_hf.value.terminal is True

        orig_ac_poll = atlascloud_client.poll
        monkeypatch.setattr(atlascloud_client, "poll", lambda _p, _pr: {"status": "CANCELED"})
        with pytest.raises(atlascloud_client.AtlasCloudError) as exc_ac:
            atlascloud_client.wait("p1", tmp_path)
        assert exc_ac.value.terminal is True

        monkeypatch.setattr(atlascloud_client, "poll", lambda _p, _pr: {"status": "completed", "outputs": []})
        with pytest.raises(atlascloud_client.AtlasCloudError) as exc_empty:
            atlascloud_client.wait("p2", tmp_path)
        assert exc_empty.value.terminal is False

        # AtlasCloud status + null data envelope + Higgsfield usage aggregation + arg guards
        def fake_urlopen(req, timeout=60):
            if req.full_url.endswith("/public/v1/balance"):
                assert dict(req.header_items()).get("Authorization") == "Bearer ac-key"
                return _FakeHTTPResponse(json.dumps({"balance": 12.5}).encode())
            return _FakeHTTPResponse(json.dumps({"code": 200, "data": None}).encode())

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert json.loads(cloud_status(project_root=str(tmp_path), provider="atlascloud")) == {
            "status": "ok", "provider": "atlascloud", "balance": {"balance": 12.5}
        }
        assert orig_ac_poll("p-null", tmp_path) == {}

        monkeypatch.setattr(
            higgsfield_client, "usage",
            lambda _pr, start, end, timeframe="day": {
                "time_series": [{"results": [{"model": "bytedance/seedance-2.5/video-extend", "quantity": "2", "cost": "0.9416", "currency": "USD"}]}]
            },
        )
        res_hf = json.loads(cloud_status(project_root=str(tmp_path), provider="higgsfield", days=7))
        assert res_hf["status"] == "ok" and res_hf["total_cost_usd"] == 0.9416

        monkeypatch.setattr(
            atlascloud_client, "status",
            lambda _pr, days=7: (_ for _ in ()).throw(atlascloud_client.AtlasCloudError("ATLASCLOUD_API_KEY missing")),
        )
        down = json.loads(cloud_status(project_root=str(tmp_path), provider="atlascloud"))
        assert down["status"] == "down" and "ATLASCLOUD_API_KEY" in down["error"]

        assert cloud_status(project_root="", provider="higgsfield").startswith("Error:")

    def test_cloud_video_warns_on_truncated_download(self, tmp_path, monkeypatch):
        from yolkmcp_studio.core import cloud_engine

        (tmp_path / ".env").write_text("ATLASCLOUD_API_KEY=ac-key\n", encoding="utf-8")
        monkeypatch.setattr(atlascloud_client, "submit", lambda _p, _pr: "pred-tiny")
        monkeypatch.setattr(atlascloud_client, "wait", lambda _id, _pr: {"outputs": ["https://cdn.x/tiny.mp4"]})
        monkeypatch.setattr(atlascloud_client, "download", lambda _url, dest: Path(dest).write_bytes(b"bad"))
        out = cloud_engine.execute_cloud_video_job(
            payload={"prompt": "test"},
            name="tiny",
            view="",
            project_root=tmp_path,
            prediction_id="",
            force=True,
            settings_summary="test",
            provider="atlascloud",
        )
        assert "[WARN: empty/truncated video stream]" in out
        assert cloud_status(project_root=str(tmp_path), provider="nope").startswith("Error:")
        assert cloud_status(project_root=str(tmp_path), provider="higgsfield", days=0).startswith("Error:")
        assert cloud_status(project_root=str(tmp_path), provider="higgsfield", days=91).startswith("Error:")
