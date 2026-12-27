from __future__ import annotations

import inspect
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from yolkmcp.core.io_manager import read_seed_sidecar, write_seed_sidecar_json
from yolkmcp_studio.core.video_utils import conform_video_stream, render_video_strip_ffmpeg
from yolkmcp_studio.packs.video.video_conform import video_conform

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _create_orbit_video(
    path: Path,
    fps: float,
    frames: int,
    width: int = 320,
    height: int = 240,
    cycle_frames: int | None = None,
) -> None:
    """Write a synthetic video with smooth orbital motion and no dropped/duplicate frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    period = cycle_frames if cycle_frames is not None else max(1, frames - 1)
    radius = max(10, min(width, height) // 5)
    marker = max(8, min(width, height) // 11)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for i in range(frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        angle = 2.0 * math.pi * (i % period) / period
        cx = int(width / 2 + radius * math.cos(angle))
        cy = int(height / 2 + radius * math.sin(angle))
        cv2.circle(frame, (cx, cy), marker, (230, 180, 70), -1)
        out.write(frame)
    out.release()


def _probe_video_stream(path: Path) -> dict | None:
    """Return ffprobe stream dict for video stream 0 if ffprobe is installed."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-select_streams", "v:0", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    return streams[0] if streams else None


def _assert_stream_info_keys(report: dict) -> None:
    expected_keys = {"width", "height", "frames", "fps"}
    assert "pre_cadence" not in report
    assert "post_cadence" not in report
    for key in ("source_info", "output_info"):
        assert set(report[key].keys()) == expected_keys
        assert report[key]["width"] > 0
        assert report[key]["height"] > 0
        assert report[key]["frames"] > 0
        assert report[key]["fps"] > 0


def test_video_conform_signature_v3_hygiene():
    params = inspect.signature(video_conform).parameters
    assert list(params) == [
        "source_path",
        "destination_path",
        "project_root",
        "mode",
        "target_fps",
        "color_matrix",
        "trim_last",
        "reverse",
        "flip",
        "strip_count",
    ]
    assert "export_prores" not in params


@pytest.mark.parametrize(("fps", "frames"), [(24.0, 24), (10.0, 20)])
def test_video_conform_remux_preserves_native_fps(tmp_path: Path, fps: float, frames: int):
    src_rel = f"wip/native_{int(fps)}fps.mp4"
    dest_rel = f"wip/native_{int(fps)}_remux.mp4"
    _create_orbit_video(tmp_path / src_rel, fps=fps, frames=frames)

    report = json.loads(video_conform(
        source_path=src_rel,
        destination_path=dest_rel,
        project_root=str(tmp_path),
        mode="remux",
        target_fps=0,
    ))
    assert (tmp_path / report["output_path"]).is_file()
    assert report["status"] == "success"
    assert report["source_path"] == src_rel
    assert report["output_path"] == dest_rel
    assert report["source_fps"] == fps
    assert report["target_fps"] == 0
    assert report["effective_fps"] == fps
    assert report["mode_used"] == "remux"
    assert report["reversed"] is False
    assert report["trim_last"] is False
    assert report["flipped"] == ""
    assert report["color_matrix"] == "preserved"
    assert report["output_info"]["fps"] == fps
    assert report["output_info"]["frames"] == frames
    _assert_stream_info_keys(report)


def test_video_conform_temporal_vs_color_separation(tmp_path: Path):
    src_rel = "wip/color_src.mp4"
    _create_orbit_video(tmp_path / src_rel, fps=24.0, frames=24)

    cases = [
        ("wip/pilot_remux_pres.mp4", dict(mode="remux", target_fps=0, trim_last=False)),
        ("wip/pilot_trim_pres.mp4", dict(mode="encode", target_fps=0, trim_last=True)),
        ("wip/pilot_fps_pres.mp4", dict(mode="encode", target_fps=12, trim_last=False)),
    ]
    for dest_rel, kwargs in cases:
        report = json.loads(video_conform(
            source_path=src_rel,
            destination_path=dest_rel,
            project_root=str(tmp_path),
            color_matrix="",
            **kwargs,
        ))
        assert report["color_matrix"] == "preserved"
        stream = _probe_video_stream(tmp_path / report["output_path"])
        if stream is not None:
            assert stream.get("color_space") != "bt709"
            assert stream.get("color_transfer") != "bt709"
            assert stream.get("color_primaries") != "bt709"

    bt709_report = json.loads(video_conform(
        source_path=src_rel,
        destination_path="wip/pilot_remux_bt709.mp4",
        project_root=str(tmp_path),
        target_fps=0,
        mode="remux",
        color_matrix="bt709",
    ))
    assert bt709_report["color_matrix"] == "BT.709"
    assert bt709_report["mode_used"] == "remux"
    stream_709 = _probe_video_stream(tmp_path / bt709_report["output_path"])
    if stream_709 is not None:
        assert stream_709.get("color_space") == "bt709"
        assert stream_709.get("color_transfer") == "bt709"
        assert stream_709.get("color_primaries") == "bt709"


@pytest.mark.parametrize(("fps", "frames"), [(10.0, 25), (24.0, 121)])
def test_video_conform_encode_trim_last_drops_closing_frame(tmp_path: Path, fps: float, frames: int):
    src_rel = f"wip/loop_{int(fps)}fps_{frames}f.mp4"
    dest_rel = f"wip/loop_{int(fps)}_trimmed.mp4"
    _create_orbit_video(tmp_path / src_rel, fps=fps, frames=frames, cycle_frames=frames - 1)

    report = json.loads(video_conform(
        source_path=src_rel,
        destination_path=dest_rel,
        project_root=str(tmp_path),
        mode="encode",
        target_fps=0,
        trim_last=True,
    ))
    assert report["status"] == "success"
    assert (tmp_path / report["output_path"]).is_file()
    assert report["mode_used"] == "encode"
    assert report["trim_last"] is True
    assert report["color_matrix"] == "preserved"
    assert report["effective_fps"] == fps
    assert report["source_info"]["frames"] == frames
    assert report["output_info"]["frames"] == frames - 1
    assert report["output_info"]["fps"] == report["source_info"]["fps"]
    _assert_stream_info_keys(report)


def test_video_conform_validation_errors(tmp_path: Path):
    src_rel = "wip/valid_src.mp4"
    _create_orbit_video(tmp_path / src_rel, fps=24.0, frames=24)

    err_remux_trim = video_conform(
        source_path=src_rel,
        destination_path="wip/err1.mp4",
        project_root=str(tmp_path),
        mode="remux",
        trim_last=True,
    )
    assert err_remux_trim.startswith("Error:")
    assert "remux" in err_remux_trim

    err_remux_fps = video_conform(
        source_path=src_rel,
        destination_path="wip/err2.mp4",
        project_root=str(tmp_path),
        mode="remux",
        target_fps=30,
    )
    assert err_remux_fps.startswith("Error:")
    assert "remux" in err_remux_fps

    err_remux_reverse = video_conform(
        source_path=src_rel,
        destination_path="wip/err3.mp4",
        project_root=str(tmp_path),
        mode="remux",
        reverse=True,
    )
    assert err_remux_reverse.startswith("Error:")
    assert "remux" in err_remux_reverse
    assert "reverse" in err_remux_reverse

    err_remux_flip = video_conform(
        source_path=src_rel,
        destination_path="wip/err4.mp4",
        project_root=str(tmp_path),
        mode="remux",
        flip="h",
    )
    assert err_remux_flip.startswith("Error:")
    assert "remux" in err_remux_flip

    err_color = video_conform(
        source_path=src_rel,
        destination_path="wip/err5.mp4",
        project_root=str(tmp_path),
        color_matrix="rec2020",
    )
    assert err_color.startswith("Error:")
    assert "Unsupported color_matrix" in err_color

    for bad_mode in ("bogus", "auto", "trim", "retime", "repair_drops"):
        err_mode = video_conform(
            source_path=src_rel,
            destination_path="wip/err_mode.mp4",
            project_root=str(tmp_path),
            mode=bad_mode,
        )
        assert err_mode.startswith("Error:")
        assert "Unsupported mode" in err_mode

    err_interp_trim = video_conform(
        source_path=src_rel,
        destination_path="wip/err_interp_trim.mp4",
        project_root=str(tmp_path),
        mode="interpolate",
        trim_last=True,
    )
    assert err_interp_trim.startswith("Error:")
    assert "trim_last is not supported with mode='interpolate'" in err_interp_trim

    err_missing = video_conform(
        source_path="wip/does_not_exist.mp4",
        destination_path="wip/err_missing.mp4",
        project_root=str(tmp_path),
    )
    assert err_missing.startswith("Error:")
    assert "not found" in err_missing


def test_video_conform_single_frame_trim_boundaries(tmp_path: Path):
    """Single-frame inputs reject trim_last=True explicitly while allowing encode without trim."""
    src_rel = "wip/one_frame.mp4"
    _create_orbit_video(tmp_path / src_rel, fps=24.0, frames=1)

    err_trim = video_conform(
        source_path=src_rel,
        destination_path="wip/oneframe_trim.mp4",
        project_root=str(tmp_path),
        mode="encode",
        trim_last=True,
    )
    assert err_trim.startswith("Error:")
    assert "1 or fewer frames" in err_trim

    rev_out = video_conform(
        source_path=src_rel,
        destination_path="wip/oneframe_rev.mp4",
        project_root=str(tmp_path),
        mode="encode",
        reverse=True,
        trim_last=False,
    )
    assert not rev_out.startswith("Error:"), rev_out
    data = json.loads(rev_out)
    assert data["status"] == "success"
    assert data["mode_used"] == "encode"
    assert data["trim_last"] is False
    assert data["output_info"]["frames"] == 1


def _create_marker_sequence(
    path: Path,
    fps: float,
    positions: list[int],
    width: int = 320,
    height: int = 120,
) -> None:
    """Write a synthetic video with a bright marker square at explicit horizontal center positions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    cy = height // 2
    half = 12
    for cx in positions:
        frame = np.full((height, width, 3), 15, dtype=np.uint8)
        frame[cy - half : cy + half, cx - half : cx + half] = (255, 255, 255)
        out.write(frame)
    out.release()


def _decode_marker_xs(path: Path) -> list[float]:
    """Decode each frame from disk and return the horizontal centroid of the bright marker."""
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Failed to open {path}"
    xs: list[float] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, col_idx = np.nonzero(gray > 180)
            assert len(col_idx) > 0, "Marker missing in decoded frame"
            xs.append(float(np.mean(col_idx)))
    finally:
        cap.release()
    return xs


def test_video_conform_encode_reverse_and_trim_order(tmp_path: Path):
    """mode='encode' supports standalone reverse=True and applies reverse before trim_last=True."""
    positions = [30, 70, 110, 150, 190, 230, 270]
    src_rel = "wip/reverse_src.mp4"
    _create_marker_sequence(tmp_path / src_rel, fps=24.0, positions=positions)

    rev_report = json.loads(video_conform(
        source_path=src_rel,
        destination_path="wip/rev_only.mp4",
        project_root=str(tmp_path),
        mode="encode",
        reverse=True,
    ))
    assert rev_report["status"] == "success"
    assert rev_report["mode_used"] == "encode"
    assert rev_report["reversed"] is True
    assert rev_report["trim_last"] is False
    assert rev_report["output_info"]["frames"] == len(positions)
    decoded_xs = _decode_marker_xs(tmp_path / rev_report["output_path"])
    for actual_x, expected_x in zip(decoded_xs, reversed(positions)):
        assert abs(actual_x - expected_x) <= 2.0

    # Closed loop with asymmetric interior steps: reverse first keeps anchor 30 at frame 0 and trims tail
    loop_positions = [30, 60, 100, 145, 195, 240, 280, 30]
    _create_marker_sequence(tmp_path / "wip" / "loop_asym.mp4", fps=24.0, positions=loop_positions)

    loop_report = json.loads(video_conform(
        source_path="wip/loop_asym.mp4",
        destination_path="wip/rev_loop_trimmed.mp4",
        project_root=str(tmp_path),
        mode="encode",
        reverse=True,
        trim_last=True,
    ))
    assert loop_report["status"] == "success"
    assert loop_report["reversed"] is True
    assert loop_report["trim_last"] is True
    assert loop_report["output_info"]["frames"] == len(loop_positions) - 1
    loop_xs = _decode_marker_xs(tmp_path / loop_report["output_path"])
    expected_loop_xs = [30, 280, 240, 195, 145, 100, 60]
    assert len(loop_xs) == len(expected_loop_xs)
    for actual_x, expected_x in zip(loop_xs, expected_loop_xs):
        assert abs(actual_x - expected_x) <= 2.0


def test_video_conform_reverse_reverses_audio_stream_and_clamps_trim(tmp_path: Path):
    """reverse=True reverses embedded audio via -af areverse and clamps duration with -shortest."""
    import shutil
    import subprocess

    ffmpeg_exe = shutil.which("ffmpeg")
    assert ffmpeg_exe, "ffmpeg required for audio reverse test"

    src_path = tmp_path / "wip" / "av_tone.mp4"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    # 1.0s video (24f) + 1.0s audio: loud 440Hz tone in first 0.5s, silence in second 0.5s
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=1.0:r=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=0.5",
            "-filter_complex", "[1:a][2:a]concat=n=2:v=0:a=1[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src_path),
        ],
        check=True,
    )

    rep = json.loads(video_conform(
        source_path="wip/av_tone.mp4",
        destination_path="wip/av_tone_rev.mp4",
        project_root=str(tmp_path),
        mode="encode",
        reverse=True,
        trim_last=True,
    ))
    assert rep["status"] == "success"
    assert rep["reversed"] is True
    assert rep["trim_last"] is True
    assert rep["output_info"]["frames"] == 23

    # Decode reversed audio to raw s16le PCM and confirm energy shifted from first half to second half
    pcm = subprocess.check_output(
        [
            ffmpeg_exe, "-v", "error",
            "-i", str(tmp_path / rep["output_path"]),
            "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
        ]
    )
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    assert len(samples) > 4000
    mid = len(samples) // 2
    first_rms = float(np.sqrt(np.mean(samples[: mid - 400] ** 2)))
    second_rms = float(np.sqrt(np.mean(samples[mid + 400 :] ** 2)))
    assert second_rms > first_rms * 5.0, f"audio not reversed: first={first_rms:.1f}, second={second_rms:.1f}"


def test_video_conform_interpolate_mode(tmp_path: Path):
    """mode='interpolate' runs minterpolate at native or target_fps and rejects trim_last=True."""
    src_rel = "wip/minterp_src.mp4"
    _create_orbit_video(tmp_path / src_rel, fps=12.0, frames=25, cycle_frames=24)

    interp_report = json.loads(video_conform(
        source_path=src_rel,
        destination_path="wip/minterp_24.mp4",
        project_root=str(tmp_path),
        target_fps=24,
        mode="interpolate",
    ))
    assert interp_report["status"] == "success"
    assert interp_report["mode_used"] == "interpolate"
    assert interp_report["trim_last"] is False
    assert interp_report["output_info"]["fps"] == 24.0
    assert interp_report["output_info"]["frames"] >= 46
    _assert_stream_info_keys(interp_report)


def test_video_conform_writes_seed_sidecar_with_conformed_telemetry(tmp_path: Path):
    """video_conform writes a .seed sidecar next to video outputs with tool, mode, stream dims, and flags."""
    src_rel = "wip/seeded_src.mp4"
    src_path = tmp_path / src_rel
    _create_orbit_video(src_path, fps=24.0, frames=25, width=320, height=240, cycle_frames=24)
    write_seed_sidecar_json(src_path, seed=424242, engine="comfyui", tool="render_video_comfyui_ltx25_keyframes")

    report = json.loads(video_conform(
        source_path=src_rel,
        destination_path="wip/seeded_trimmed.mp4",
        project_root=str(tmp_path),
        mode="encode",
        color_matrix="bt709",
        trim_last=True,
        reverse=True,
        flip="h",
    ))
    dest = tmp_path / report["output_path"]
    assert dest.is_file()
    sc_path = dest.with_suffix(".seed")
    assert sc_path.is_file()

    meta = read_seed_sidecar(dest)
    assert meta["seed"] == 424242
    assert meta["engine"] == "comfyui"
    assert meta["tool"] == "video_conform"
    assert meta["mode"] == "encode"
    assert meta["frames"] == 24
    assert meta["fps"] == 24.0
    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["color_matrix"] == "BT.709"
    assert meta["reversed"] is True
    assert meta["trim_last"] is True
    assert meta["flipped"] == "h"

    # Source without .seed falls back to engine='ffmpeg' while still writing conformed telemetry
    unseeded_rel = "wip/unseeded_src.mp4"
    _create_orbit_video(tmp_path / unseeded_rel, fps=12.0, frames=12, width=160, height=120)
    remux_report = json.loads(video_conform(
        source_path=unseeded_rel,
        destination_path="wip/unseeded_remux.mp4",
        project_root=str(tmp_path),
        mode="remux",
    ))
    remux_dest = tmp_path / remux_report["output_path"]
    remux_meta = read_seed_sidecar(remux_dest)
    assert remux_meta["engine"] == "ffmpeg"
    assert remux_meta["tool"] == "video_conform"
    assert remux_meta["mode"] == "remux"
    assert remux_meta["frames"] == 12
    assert remux_meta["fps"] == 12.0
    assert remux_meta["width"] == 160
    assert remux_meta["height"] == 120
    assert remux_meta["color_matrix"] == "preserved"
    assert remux_meta["reversed"] is False
    assert remux_meta["trim_last"] is False
    assert remux_meta["flipped"] == ""


def test_video_conform_strip_mode_writes_png_without_seed_and_rejects_video_flags(tmp_path: Path):
    """mode='strip' renders a real ffmpeg tiled PNG contact sheet, writes NO .seed, and rejects video flags."""
    src_rel = "wip/strip_src.mp4"
    src_path = tmp_path / src_rel
    _create_orbit_video(src_path, fps=24.0, frames=24, width=320, height=240)
    write_seed_sidecar_json(src_path, seed=999, engine="comfyui", tool="render_video_comfyui_ltx25_keyframes")

    strip_rel = "tmp/strip_contact.png"
    report = json.loads(video_conform(
        source_path=src_rel,
        destination_path=strip_rel,
        project_root=str(tmp_path),
        mode="strip",
        strip_count=4,
    ))
    assert report["status"] == "success"
    assert report["mode_used"] == "strip"
    assert report["source_path"] == src_rel
    assert report["output_path"] == strip_rel
    assert report["tile_count"] == 4
    assert report["frame_indices"] == [0, 8, 15, 23]
    assert report["width"] == 320 * 4
    assert report["height"] == 240

    strip_file = tmp_path / strip_rel
    assert strip_file.is_file()
    assert not strip_file.with_suffix(".seed").exists()
    with Image.open(strip_file) as im:
        assert im.size == (320 * 4, 240)

    # Rejects incompatible video transform flags on mode='strip'
    for bad_kwargs in (
        {"flip": "h"},
        {"trim_last": True},
        {"reverse": True},
        {"target_fps": 12},
        {"color_matrix": "bt709"},
    ):
        err = video_conform(
            source_path=src_rel,
            destination_path="tmp/bad_strip.png",
            project_root=str(tmp_path),
            mode="strip",
            **bad_kwargs,
        )
        assert err.startswith("Error:")
        assert "mode='strip'" in err


def test_render_video_strip_ffmpeg_produces_tiled_png_and_validates_args(tmp_path: Path):
    """render_video_strip_ffmpeg renders a horizontal tiled PNG contact sheet via ffmpeg."""
    src = tmp_path / "wip" / "orbit_24f.mp4"
    _create_orbit_video(src, fps=24.0, frames=24, width=320, height=240)

    dest = tmp_path / "tmp" / "orbit_strip.png"
    res = render_video_strip_ffmpeg(src, dest, count=4, max_height=120)

    assert dest.is_file()
    assert res["status"] == "success"
    assert res["output_path"] == str(dest)
    assert res["tile_count"] == 4
    assert res["frame_indices"] == [0, 8, 15, 23]
    assert res["height"] == 120
    assert res["width"] == 640
    with Image.open(dest) as strip_im:
        assert strip_im.size == (640, 120)

    single_dest = tmp_path / "tmp" / "orbit_single.png"
    res_single = render_video_strip_ffmpeg(src, single_dest, count=1, max_height=480)
    assert single_dest.is_file()
    assert res_single["tile_count"] == 1
    assert res_single["frame_indices"] == [0]
    assert (res_single["width"], res_single["height"]) == (320, 240)

    with pytest.raises(ValueError, match="count must be >= 1"):
        render_video_strip_ffmpeg(src, dest, count=0)
    with pytest.raises(ValueError, match="max_height must be >= 1"):
        render_video_strip_ffmpeg(src, dest, max_height=0)
    with pytest.raises(FileNotFoundError):
        render_video_strip_ffmpeg(tmp_path / "wip" / "missing.mp4", dest)


def _create_asymmetric_marker_video(
    path: Path,
    fps: float = 24.0,
    frames: int = 12,
    width: int = 320,
    height: int = 240,
    marker_xy: tuple[int, int] = (60, 50),
) -> None:
    """Write a synthetic video with a bright marker at an asymmetric (x, y) corner position."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    mx, my = marker_xy
    half = 14
    for i in range(frames):
        frame = np.full((height, width, 3), 15, dtype=np.uint8)
        cx = mx + i * 2
        frame[my - half : my + half, cx - half : cx + half] = (255, 255, 255)
        out.write(frame)
    out.release()


def _decode_first_frame_marker_xy(path: Path) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Failed to open {path}"
    try:
        ret, frame = cap.read()
        assert ret and frame is not None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        row_idx, col_idx = np.nonzero(gray > 180)
        assert len(col_idx) > 0 and len(row_idx) > 0
        return float(np.mean(col_idx)), float(np.mean(row_idx))
    finally:
        cap.release()


@pytest.mark.parametrize(
    ("flip", "expected_x", "expected_y"),
    [
        ("h", 260.0, 50.0),
        ("v", 60.0, 190.0),
        ("hv", 260.0, 190.0),
    ],
)
def test_video_conform_flip_in_encode_mode(
    tmp_path: Path, flip: str, expected_x: float, expected_y: float
):
    src_rel = f"wip/flip_src_{flip}.mp4"
    dest_rel = f"wip/flip_out_{flip}.mp4"
    _create_asymmetric_marker_video(
        tmp_path / src_rel, fps=24.0, frames=12, width=320, height=240, marker_xy=(60, 50)
    )

    report = json.loads(video_conform(
        source_path=src_rel,
        destination_path=dest_rel,
        project_root=str(tmp_path),
        mode="encode",
        flip=flip,
    ))
    assert report["status"] == "success"
    assert report["flipped"] == flip
    dest = tmp_path / dest_rel
    assert dest.is_file()
    _assert_stream_info_keys(report)

    actual_x, actual_y = _decode_first_frame_marker_xy(dest)
    assert abs(actual_x - expected_x) <= 3.0
    assert abs(actual_y - expected_y) <= 3.0


def test_conform_video_stream_flip_validation_errors(tmp_path: Path):
    src = tmp_path / "wip" / "flip_err_src.mp4"
    dest = tmp_path / "wip" / "flip_err_out.mp4"
    _create_orbit_video(src, fps=24.0, frames=12)

    with pytest.raises(ValueError, match=r"remux.*flip"):
        conform_video_stream(src, dest, mode="remux", flip="h")

    with pytest.raises(ValueError, match="Unsupported flip"):
        conform_video_stream(src, dest, mode="encode", flip="x")


def test_analyze_video_persists_qa_video_into_existing_wip_seed(tmp_path: Path):
    import json
    from yolkmcp.core.io_manager import read_seed_sidecar, write_seed_sidecar_json
    from yolkmcp_studio.packs.video.analyze_video import analyze_video

    src = tmp_path / "wip" / "vid_qa_clip.mp4"
    _create_orbit_video(src, fps=24.0, frames=12)
    write_seed_sidecar_json(src, 321, engine="comfyui")

    out = json.loads(analyze_video("wip/vid_qa_clip.mp4", project_root=str(tmp_path)))
    assert out["status"] == "success"
    qa_video = read_seed_sidecar(src)["qa"]["video"]
    assert qa_video["gap_count"] == out["cadence"]["gap_count"]
    assert qa_video["duplicate_count"] == out["cadence"]["duplicate_count"]
    assert "motion_spike_peak" in qa_video
