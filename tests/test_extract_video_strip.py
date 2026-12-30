"""Tests for video_extract_frames (pure PNG extraction) and analyze_video (read-only cadence + loop closure)."""
from pathlib import Path
import json
import math
import cv2
import numpy as np
import pytest

from yolkmcp_studio.core import video_utils
from yolkmcp_studio.core.video_utils import analyze_sequence_cadence
from yolkmcp_studio.packs.video.analyze_video import analyze_video
from yolkmcp_studio.packs.video.video_extract_frames import video_extract_frames


def _create_synthetic_video(path: Path, width=320, height=240, fps=24, frames=48):
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(frames):
        # Create a textured frame (spatial variance ensures valid NCC) with a moving bar
        frame = np.full((height, width, 3), (i * 5) % 255, dtype=np.uint8)
        x0 = (i * 4) % max(1, width - 20)
        cv2.rectangle(frame, (x0, 10), (x0 + 20, height - 10), (240, 180, 60), -1)
        out.write(frame)
    out.release()


def _create_seamless_loop_video(path: Path, width=320, height=240, fps=10, cycle_frames=24):
    """Write an N+1 loop video where frame N equals frame 0 and consecutive frames orbit smoothly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    radius = max(10, min(width, height) // 5)
    marker = max(8, min(width, height) // 11)
    for i in range(cycle_frames + 1):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        angle = 2.0 * math.pi * (i % cycle_frames) / cycle_frames
        cx = int(width / 2 + radius * math.cos(angle))
        cy = int(height / 2 + radius * math.sin(angle))
        cv2.circle(frame, (cx, cy), marker, (230, 180, 70), -1)
        out.write(frame)
    out.release()


def _assert_cadence_schema(cadence: dict):
    expected_keys = {
        "total_frames",
        "fps",
        "duration",
        "width",
        "height",
        "trend_window",
        "transition_count",
        "mean_step_px",
        "motion_spike_peak",
        "peak_ratio_frame",
        "gap_count",
        "gap_events",
        "gap_frames",
        "gap_spacings",
        "phase_mod_fps_peak",
        "duplicate_count",
        "duplicate_frames",
        "loop_closure",
    }
    assert set(cadence.keys()) == expected_keys
    assert "loop" not in cadence
    assert isinstance(cadence["motion_spike_peak"], (int, float))
    assert isinstance(cadence["gap_events"], int)
    assert cadence["gap_events"] >= 0
    assert set(cadence["phase_mod_fps_peak"].keys()) == {"phase", "cycle", "ratio"}
    assert set(cadence["loop_closure"].keys()) == {
        "seam_ncc",
        "closure_mad",
        "closure_step_px",
    }


def test_video_extract_frames_equidistant_pure_extraction(tmp_path, monkeypatch):
    """video_extract_frames extracts exact PNGs without running cadence analysis or writing strips."""
    project_root = tmp_path
    video_path = project_root / "wip" / "test_clip.mp4"
    _create_synthetic_video(video_path, width=320, height=240, fps=24, frames=48)

    def _forbid_cadence(*_args, **_kwargs):
        raise AssertionError("video_extract_frames must not run cadence analysis")

    monkeypatch.setattr(video_utils, "analyze_sequence_cadence", _forbid_cadence)

    res_str = video_extract_frames(
        source_path="wip/test_clip.mp4",
        project_root=str(project_root),
        count=4,
    )
    res = json.loads(res_str)
    assert set(res.keys()) == {"status", "source_path", "metadata", "extracted_frames"}
    assert res["status"] == "success"
    assert res["source_path"] == "wip/test_clip.mp4"
    assert set(res["metadata"].keys()) == {"width", "height", "fps", "frame_count", "duration_s"}
    assert res["metadata"]["width"] == 320
    assert res["metadata"]["height"] == 240
    assert res["metadata"]["fps"] == 24.0
    assert res["metadata"]["frame_count"] == 48
    assert res["metadata"]["duration_s"] == 2.0
    assert "cadence" not in res
    assert "cadence" not in res["metadata"]
    assert "strip_path" not in res
    assert "loop" not in res["metadata"]
    assert len(res["extracted_frames"]) == 4

    # Check only the 4 extracted frame PNGs exist on disk (no strip file)
    extracted_paths = {project_root / f["path"] for f in res["extracted_frames"]}
    for fp in extracted_paths:
        assert fp.is_file()
    assert set((project_root / "tmp").iterdir()) == extracted_paths


def test_video_extract_frames_step_and_zero_count(tmp_path):
    project_root = tmp_path
    video_path = project_root / "wip" / "test_clip_step.mp4"
    _create_synthetic_video(video_path, width=160, height=120, fps=10, frames=30)

    res = json.loads(video_extract_frames(
        source_path="wip/test_clip_step.mp4",
        project_root=str(project_root),
        step=10,
    ))
    assert res["status"] == "success"
    # step=10 on 30 frames: 0, 10, 20, 29
    assert [f["index"] for f in res["extracted_frames"]] == [0, 10, 20, 29]

    meta_only = json.loads(video_extract_frames(
        source_path="wip/test_clip_step.mp4",
        project_root=str(project_root),
        count=0,
        output_dir="tmp/meta_only",
    ))
    assert meta_only["status"] == "success"
    assert meta_only["extracted_frames"] == []
    assert meta_only["metadata"]["frame_count"] == 30


def test_video_extract_frames_not_found_and_path_confinement(tmp_path):
    res_missing = video_extract_frames(
        source_path="wip/missing.mp4",
        project_root=str(tmp_path),
    )
    assert res_missing.startswith("Error:")
    assert "not found" in res_missing

    res_escape = video_extract_frames(
        source_path="../outside.mp4",
        project_root=str(tmp_path),
    )
    assert res_escape.startswith("Error:")
    assert "Path resolves outside project_root" in res_escape


def test_video_extract_frames_exact_single_frame_and_validation(tmp_path):
    project_root = tmp_path
    video_path = project_root / "wip" / "clip_121f.mp4"
    _create_synthetic_video(video_path, width=320, height=240, fps=24, frames=121)

    expected_frame_keys = {"index", "timestamp_s", "ncc_prev", "path"}
    for idx in (0, 10, 70, 120):
        single = json.loads(video_extract_frames(
            source_path="wip/clip_121f.mp4",
            project_root=str(project_root),
            frame=idx,
        ))
        assert single["status"] == "success"
        assert len(single["extracted_frames"]) == 1
        entry = single["extracted_frames"][0]
        assert set(entry.keys()) == expected_frame_keys
        assert entry["index"] == idx
        assert entry["ncc_prev"] is None
        assert entry["path"].endswith(f"clip_121f_f{idx:04d}.png")
        assert (project_root / entry["path"]).is_file()

    # Validation errors
    short = tmp_path / "wip" / "short_12f.mp4"
    _create_synthetic_video(short, width=160, height=120, fps=24, frames=12)

    err_neg = video_extract_frames("wip/short_12f.mp4", str(tmp_path), frame=-2)
    assert err_neg.startswith("Error:") and "frame must be >= 0" in err_neg

    err_step = video_extract_frames("wip/short_12f.mp4", str(tmp_path), step=-1)
    assert err_step.startswith("Error:") and "step must be >= 0" in err_step

    err_count = video_extract_frames("wip/short_12f.mp4", str(tmp_path), count=-1)
    assert err_count.startswith("Error:") and "count must be >= 0" in err_count

    for bad_idx in (12, 99):
        err_oob = video_extract_frames("wip/short_12f.mp4", str(tmp_path), frame=bad_idx)
        assert err_oob.startswith("Error:")
        assert f"frame {bad_idx} out of range" in err_oob
        assert "valid 0..11" in err_oob


def test_video_extract_frames_multi_index_list_and_csv(tmp_path):
    """frame accepts list[int] or CSV str, preserving order, deduplicating, and validating atomically."""
    video_path = tmp_path / "wip" / "clip_121f.mp4"
    _create_synthetic_video(video_path, width=320, height=240, fps=24, frames=121)

    res_list = json.loads(video_extract_frames(
        source_path="wip/clip_121f.mp4",
        project_root=str(tmp_path),
        frame=[0, 10, 70, 120],
        output_dir="tmp/multi_list",
    ))
    assert res_list["status"] == "success"
    frames = res_list["extracted_frames"]
    assert [f["index"] for f in frames] == [0, 10, 70, 120]
    assert frames[0]["ncc_prev"] is None
    assert all(isinstance(f["ncc_prev"], (int, float)) for f in frames[1:])
    assert all((tmp_path / f["path"]).is_file() for f in frames)

    res_csv = json.loads(video_extract_frames(
        source_path="wip/clip_121f.mp4",
        project_root=str(tmp_path),
        frame="120, 0, 10, 0",
        output_dir="tmp/multi_csv",
    ))
    assert [f["index"] for f in res_csv["extracted_frames"]] == [120, 0, 10]

    # Empty string / list disable explicit mode and fall back to count
    res_empty_str = json.loads(video_extract_frames(
        source_path="wip/clip_121f.mp4",
        project_root=str(tmp_path),
        frame="",
        count=3,
        output_dir="tmp/multi_empty_str",
    ))
    assert len(res_empty_str["extracted_frames"]) == 3

    res_empty_list = json.loads(video_extract_frames(
        source_path="wip/clip_121f.mp4",
        project_root=str(tmp_path),
        frame=[],
        count=2,
        output_dir="tmp/multi_empty_list",
    ))
    assert len(res_empty_list["extracted_frames"]) == 2

    # Atomic validation errors (no partial PNGs written)
    short = tmp_path / "wip" / "short_12f.mp4"
    _create_synthetic_video(short, width=160, height=120, fps=24, frames=12)
    err_dir = tmp_path / "tmp" / "multi_err"
    for bad in ([0, -1], [0, 12], "0,abc", True):
        out = video_extract_frames("wip/short_12f.mp4", str(tmp_path), frame=bad, output_dir="tmp/multi_err")
        assert out.startswith("Error:")
    assert not err_dir.exists()


def test_analyze_video_read_only_metadata_cadence_and_unconditional_loop_closure(tmp_path):
    """analyze_video returns metadata + cadence + unconditional loop_closure without writing files."""
    # 1. Seamless N+1 loop video
    loop_vid = tmp_path / "wip" / "loop_25f.mp4"
    _create_seamless_loop_video(loop_vid, width=320, height=240, fps=10, cycle_frames=24)

    res = json.loads(analyze_video(source_path="wip/loop_25f.mp4", project_root=str(tmp_path)))
    assert set(res.keys()) == {"status", "source_path", "metadata", "cadence"}
    assert res["status"] == "success"
    assert res["source_path"] == "wip/loop_25f.mp4"
    assert set(res["metadata"].keys()) == {
        "width",
        "height",
        "fps",
        "frame_count",
        "duration_s",
        "file_size_bytes",
        "aspect_ratio",
    }
    assert res["metadata"]["width"] == 320
    assert res["metadata"]["height"] == 240
    assert res["metadata"]["fps"] == 10.0
    assert res["metadata"]["frame_count"] == 25
    assert res["metadata"]["duration_s"] == 2.5
    assert res["metadata"]["file_size_bytes"] > 0
    assert res["metadata"]["aspect_ratio"] == round(320 / 240, 3)

    cadence = res["cadence"]
    _assert_cadence_schema(cadence)
    assert cadence["duplicate_count"] == 0
    assert cadence["loop_closure"]["seam_ncc"] >= 0.99
    assert cadence["loop_closure"]["closure_mad"] == 0.0
    assert cadence["loop_closure"]["closure_step_px"] == 0.0

    # Strictly read-only: no tmp/ directory or extra wip/ files created
    assert not (tmp_path / "tmp").exists()
    assert [p.name for p in (tmp_path / "wip").iterdir()] == ["loop_25f.mp4"]

    # 2. Non-loop video STILL includes unconditional loop_closure
    linear_vid = tmp_path / "wip" / "linear_24f.mp4"
    _create_synthetic_video(linear_vid, width=320, height=240, fps=24, frames=24)
    res_lin = json.loads(analyze_video("wip/linear_24f.mp4", str(tmp_path)))
    assert res_lin["status"] == "success"
    _assert_cadence_schema(res_lin["cadence"])
    assert res_lin["cadence"]["loop_closure"]["closure_mad"] > 0.0

    # 3. Missing file and path traversal errors
    err_missing = analyze_video("wip/ghost.mp4", str(tmp_path))
    assert err_missing.startswith("Error:") and "not found" in err_missing

    err_escape = analyze_video("../outside.mp4", str(tmp_path))
    assert err_escape.startswith("Error:") and "outside project_root" in err_escape


def test_analyze_sequence_cadence_dynamic_trend_window(tmp_path):
    """trend_window and phase_mod_fps_peak cycle scale dynamically with FPS unless overridden."""
    clip_10 = tmp_path / "clip_10fps.mp4"
    _create_synthetic_video(clip_10, width=160, height=120, fps=10, frames=20)
    cad_10 = analyze_sequence_cadence(clip_10)
    assert cad_10["fps"] == 10.0
    assert cad_10["trend_window"] == 10
    _assert_cadence_schema(cad_10)
    assert cad_10["phase_mod_fps_peak"]["cycle"] == 10

    clip_30 = tmp_path / "clip_30fps.mp4"
    _create_synthetic_video(clip_30, width=160, height=120, fps=30, frames=40)
    cad_30 = analyze_sequence_cadence(clip_30)
    assert cad_30["fps"] == 30.0
    assert cad_30["trend_window"] == 30
    _assert_cadence_schema(cad_30)
    assert cad_30["phase_mod_fps_peak"]["cycle"] == 30

    cad_explicit = analyze_sequence_cadence(clip_30, trend_window=7)
    assert cad_explicit["trend_window"] == 7
    assert cad_explicit["phase_mod_fps_peak"]["cycle"] == 30


def test_analyze_sequence_cadence_gap_events(tmp_path):
    """gap_events counts contiguous gap runs while smooth linear motion records zero gap events."""
    smooth = tmp_path / "smooth.mp4"
    jumpy = tmp_path / "jumpy.mp4"

    def _write_pan(path: Path, xs: list[int]) -> None:
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 120))
        for x in xs:
            frame = np.full((120, 320, 3), 25, dtype=np.uint8)
            cv2.rectangle(frame, (x, 20), (x + 24, 100), (240, 200, 60), -1)
            out.write(frame)
        out.release()

    _write_pan(smooth, [20 + i * 5 for i in range(25)])
    cad_smooth = analyze_sequence_cadence(smooth)
    _assert_cadence_schema(cad_smooth)
    assert cad_smooth["gap_events"] == 0

    # Two distinct abrupt jumps separated by smooth steps
    xs_jumpy = [20 + i * 4 for i in range(10)] + [85 + i * 4 for i in range(8)] + [160 + i * 4 for i in range(8)]
    _write_pan(jumpy, xs_jumpy)
    cad_jumpy = analyze_sequence_cadence(jumpy)
    _assert_cadence_schema(cad_jumpy)
    assert cad_jumpy["gap_count"] >= 2
    assert cad_jumpy["gap_events"] == 2
