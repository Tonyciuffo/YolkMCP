"""Video cadence diagnostics, temporal conform, and optional BT.709 color-matrix pipeline.

Single owner of sequence-wide cadence measurement, dropped-frame detection,
optional BT.709 color matrix flags, loop tail trimming, and selective gap synthesis via ffmpeg.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolkmcp_studio.core.image_transform_ops import calculate_ncc
from yolkmcp.core.io_manager import normalize_posix

BT709_SCALE_FILTER = "scale=in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709"
BT709_TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
VALID_CONFORM_MODES = ("remux", "encode", "interpolate", "strip")
VALID_VIDEO_FLIPS = ("", "h", "v", "hv")


def probe_video_info(video_path: str | Path) -> dict[str, int | float]:
    """Return factual video stream info: {width, height, frames, fps}, zeroed if unreadable."""
    empty: dict[str, int | float] = {"width": 0, "height": 0, "frames": 0, "fps": 0.0}
    p = Path(video_path)
    if not p.is_file():
        return empty
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        return empty
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = round(raw_fps, 3) if math.isfinite(raw_fps) and raw_fps > 0 else 0.0
        return {
            "width": w if w > 0 else 0,
            "height": h if h > 0 else 0,
            "frames": frames if frames > 0 else 0,
            "fps": fps,
        }
    except Exception:
        return empty
    finally:
        cap.release()


def probe_video_dimensions(video_path: str | Path) -> tuple[int, int]:
    """Return factual (width, height) pixels for a video file, or (0, 0) if unreadable."""
    info = probe_video_info(video_path)
    w, h = int(info["width"]), int(info["height"])
    return (w, h) if w > 0 and h > 0 else (0, 0)


def analyze_sequence_cadence(
    video_path: str | Path,
    probe_width: int = 320,
    probe_height: int = 180,
    trend_window: int = 0,
) -> dict[str, Any]:
    """Analyze inter-frame displacement, gaps, loop closure, and cadence patterns across a full video."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return {"error": f"Cannot open video: {path_str}"}

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        steps: list[float] = []
        mads: list[float] = []
        first_gray: np.ndarray | None = None
        prev_gray: np.ndarray | None = None
        decoded_count = 0
        win = cv2.createHanningWindow((probe_width, probe_height), cv2.CV_32F)

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            decoded_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (probe_width, probe_height)).astype(np.float32)
            if first_gray is None:
                first_gray = resized
            if prev_gray is not None:
                (dx, dy), _ = cv2.phaseCorrelate(prev_gray * win, resized * win)
                steps.append(float(math.hypot(dx, dy)))
                mads.append(float(np.mean(np.abs(resized - prev_gray))))
            prev_gray = resized
    finally:
        cap.release()

    last_gray = prev_gray
    if total_frames <= 0:
        total_frames = decoded_count
    duration = round(total_frames / fps, 3) if fps > 0 else 0.0

    if not steps:
        return {
            "total_frames": total_frames,
            "fps": round(fps, 3),
            "duration": duration,
            "trend_window": 0,
        }

    resolved_window = max(3, int(round(fps))) if trend_window <= 0 else int(trend_window)
    k = min(resolved_window, len(steps))
    pad = k // 2
    padded = np.pad(steps, pad, mode="edge")
    trend = np.convolve(padded, np.ones(k) / k, mode="valid")[:len(steps)]
    ratios = np.array(steps) / np.maximum(trend, 0.15)

    gap_frames = [int(i) for i, (s, r) in enumerate(zip(steps, ratios)) if r > 1.6 and s > 0.4]
    gap_events = (
        1 + sum(1 for a, b in zip(gap_frames, gap_frames[1:]) if b != a + 1)
        if gap_frames
        else 0
    )
    duplicate_frames = [int(i) for i, m in enumerate(mads) if m < 0.15]
    gap_spacings = [int(b - a) for a, b in zip(gap_frames, gap_frames[1:])]

    fps_cycle = max(2, int(round(fps)))
    peak_phase = 0
    peak_val = 0.0
    if len(ratios) >= fps_cycle:
        mod_fps = [float(np.mean(ratios[p::fps_cycle])) for p in range(fps_cycle)]
        peak_phase = int(np.argmax(mod_fps))
        peak_val = round(float(mod_fps[peak_phase]), 2)

    peak_ratio_frame = int(np.argmax(ratios)) if len(ratios) > 0 else 0

    result: dict[str, Any] = {
        "total_frames": total_frames,
        "fps": round(fps, 3),
        "duration": duration,
        "width": width,
        "height": height,
        "trend_window": k,
        "transition_count": len(steps),
        "mean_step_px": round(float(np.mean(steps)), 3),
        "motion_spike_peak": round(float(np.max(ratios)), 2),
        "peak_ratio_frame": peak_ratio_frame,
        "gap_count": len(gap_frames),
        "gap_events": gap_events,
        "gap_frames": gap_frames,
        "gap_spacings": gap_spacings,
        "phase_mod_fps_peak": {"phase": peak_phase, "cycle": fps_cycle, "ratio": peak_val},
        "duplicate_count": len(duplicate_frames),
        "duplicate_frames": duplicate_frames[:20],
    }
    if decoded_count > 1 and first_gray is not None and last_gray is not None:
        (cdx, cdy), _ = cv2.phaseCorrelate(last_gray * win, first_gray * win)
        result["loop_closure"] = {
            "seam_ncc": calculate_ncc(last_gray, first_gray),
            "closure_mad": round(float(np.mean(np.abs(last_gray - first_gray))), 3),
            "closure_step_px": round(float(math.hypot(cdx, cdy)), 3),
        }
    return result


def find_ffmpeg() -> str:
    """Resolve ffmpeg executable from PATH."""
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg to conform videos.")
    return path


def _normalize_flip(flip: str) -> str:
    """Validate and normalize video flip axis ('', 'h', 'v', or 'hv')."""
    normalized = (flip or "").strip().lower()
    if normalized not in VALID_VIDEO_FLIPS:
        raise ValueError(
            f"Unsupported flip '{flip}'. Expected '', 'h', 'v', or 'hv'."
        )
    return normalized


def _resolve_color_matrix(color_matrix: str) -> tuple[bool, str]:
    """Validate and normalize color_matrix into (apply_bt709, report_label)."""
    normalized = (color_matrix or "").strip().lower()
    if normalized in ("", "preserve", "none"):
        return False, "preserved"
    if normalized in ("bt709", "bt.709"):
        return True, "BT.709"
    raise ValueError(
        f"Unsupported color_matrix '{color_matrix}'. Expected '', 'preserve', 'none', or 'bt709'."
    )


def _run_ffmpeg(cmd: list[str], error_prefix: str = "ffmpeg conform failed") -> None:
    """Run an ffmpeg subprocess and raise RuntimeError with stderr on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{error_prefix}: {proc.stderr[:400]}")


def _remux_stream(
    ffmpeg_exe: str,
    source_path: Path,
    destination_path: Path,
    apply_bt709: bool,
) -> None:
    """Stream-copy remux, optionally pinning BT.709 tags with re-encode fallback."""
    cmd = [ffmpeg_exe, "-y", "-i", str(source_path), "-c:v", "copy"]
    if apply_bt709:
        cmd.extend([
            "-bsf:v",
            "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
            *BT709_TAGS,
        ])
    cmd.extend(["-movflags", "+faststart", "-c:a", "copy", str(destination_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return

    fallback_filters = [BT709_SCALE_FILTER, "format=yuv420p"] if apply_bt709 else ["format=yuv420p"]
    fallback_cmd = [
        ffmpeg_exe, "-y",
        "-i", str(source_path),
        "-vf", ",".join(fallback_filters),
        "-c:v", "libx264", "-crf", "18", "-preset", "slow",
        *(BT709_TAGS if apply_bt709 else []),
        "-movflags", "+faststart",
        "-c:a", "copy",
        str(destination_path),
    ]
    _run_ffmpeg(fallback_cmd, "ffmpeg conform remux fallback failed")


def render_video_strip_ffmpeg(
    source_path: Path,
    destination_path: Path,
    count: int = 8,
    max_height: int = 480,
) -> dict[str, Any]:
    """Render an equidistant horizontal contact-strip PNG from a video via a single ffmpeg pass."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if max_height < 1:
        raise ValueError(f"max_height must be >= 1, got {max_height}")

    src = Path(source_path)
    dest = Path(destination_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    info = probe_video_info(src)
    total_frames = int(info.get("frames") or 0)
    if total_frames <= 0:
        raise ValueError(f"Invalid or unreadable video stream (0 frames): {src}")

    ffmpeg_exe = find_ffmpeg()
    eff_count = min(int(count), total_frames)
    if eff_count == 1:
        indices = [0]
    else:
        indices = sorted(
            set(round(i * (total_frames - 1) / (eff_count - 1)) for i in range(eff_count))
        )

    select_expr = "+".join(f"eq(n,{idx})" for idx in indices)
    vf = f"select='{select_expr}',scale=-2:'min({int(max_height)},ih)',tile={len(indices)}x1"

    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(src),
        "-vf", vf,
        "-vsync", "0",
        "-frames:v", "1",
        str(dest),
    ]
    _run_ffmpeg(cmd, "ffmpeg strip render failed")

    from PIL import Image

    with Image.open(dest) as strip_im:
        out_w, out_h = strip_im.size

    return {
        "status": "success",
        "output_path": str(dest),
        "frame_indices": indices,
        "tile_count": len(indices),
        "width": int(out_w),
        "height": int(out_h),
    }


def conform_video_stream(
    source_path: Path,
    destination_path: Path,
    mode: str = "remux",
    target_fps: int = 0,
    color_matrix: str = "",
    trim_last: bool = False,
    reverse: bool = False,
    flip: str = "",
    strip_count: int = 8,
) -> dict[str, Any]:
    """Conform video stream (remux, encode, interpolate) or render an equidistant contact strip."""
    resolved_mode = (mode or "").strip().lower()
    if resolved_mode not in VALID_CONFORM_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}'. Expected one of: {', '.join(VALID_CONFORM_MODES)}."
        )
    if target_fps < 0:
        raise ValueError(f"target_fps must be >= 0, got {target_fps}")
    flip_norm = _normalize_flip(flip)
    apply_bt709, color_matrix_label = _resolve_color_matrix(color_matrix)

    if resolved_mode == "strip":
        if trim_last or reverse or flip_norm or target_fps > 0 or apply_bt709:
            raise ValueError(
                "mode='strip' cannot be combined with trim_last, reverse, flip, target_fps, or color_matrix='bt709'."
            )
        strip_res = render_video_strip_ffmpeg(source_path, destination_path, count=strip_count)
        return {**strip_res, "mode_used": "strip"}

    ffmpeg_exe = find_ffmpeg()
    pre_info = probe_video_info(source_path)
    total_frames = int(pre_info.get("frames") or 0)
    if total_frames <= 0:
        raise RuntimeError(f"Cannot open or read video stream: {source_path}")

    source_fps = float(pre_info.get("fps") or 24.0)
    effective_fps = source_fps if target_fps <= 0 else float(target_fps)
    fps_changed = target_fps > 0 and abs(source_fps - effective_fps) > 0.05

    if resolved_mode == "remux":
        if trim_last or reverse or flip_norm or fps_changed:
            raise ValueError(
                "mode='remux' cannot be used with trim_last=True, reverse=True, flip, or a target_fps change; "
                "use mode='encode' or mode='interpolate'."
            )
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        _remux_stream(ffmpeg_exe, source_path, destination_path, apply_bt709)
    elif resolved_mode in ("encode", "interpolate"):
        if resolved_mode == "encode" and trim_last and total_frames <= 1:
            raise ValueError("Cannot trim_last on video with 1 or fewer frames.")
        if resolved_mode == "interpolate" and trim_last:
            raise ValueError(
                "trim_last is not supported with mode='interpolate'; "
                "run mode='encode' with trim_last=True after interpolation"
            )
        filters: list[str] = []
        if reverse:
            filters.append("reverse")
        if resolved_mode == "encode" and trim_last:
            filters.append(f"trim=end_frame={total_frames - 1},setpts=PTS-STARTPTS")
        if "h" in flip_norm:
            filters.append("hflip")
        if "v" in flip_norm:
            filters.append("vflip")
        if resolved_mode == "encode":
            if target_fps > 0:
                filters.append(f"fps={target_fps}")
        else:
            fps_arg = target_fps if target_fps > 0 else round(source_fps, 3)
            filters.append(
                f"minterpolate=fps={fps_arg}:mi_mode=mci:mc_mode=obmc:me_mode=bidir:"
                f"me=umh:mb_size=16:search_param=32"
            )
        if apply_bt709:
            filters.append(BT709_SCALE_FILTER)
        filters.append("format=yuv420p")

        audio_args = ["-af", "areverse", "-c:a", "aac"] if reverse else ["-c:a", "copy"]
        if trim_last or reverse:
            audio_args.append("-shortest")

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        cmd_mp4 = [
            ffmpeg_exe, "-y",
            "-i", str(source_path),
            "-vf", ",".join(filters),
            "-c:v", "libx264", "-crf", "18", "-preset", "slow",
            *(BT709_TAGS if apply_bt709 else []),
            "-movflags", "+faststart",
            *audio_args,
            str(destination_path),
        ]
        _run_ffmpeg(cmd_mp4, "ffmpeg conform failed")

    post_info = probe_video_info(destination_path)
    return {
        "status": "success",
        "output_path": str(destination_path),
        "mode_used": resolved_mode,
        "source_info": pre_info,
        "output_info": post_info,
        "source_fps": source_fps,
        "target_fps": target_fps,
        "effective_fps": round(effective_fps, 3),
        "color_matrix": color_matrix_label,
        "trim_last": bool(trim_last and resolved_mode == "encode"),
        "reversed": bool(reverse),
        "flipped": flip_norm,
    }


def _parse_frame_indices(frame: int | list[int] | tuple[int, ...] | str) -> list[int] | None:
    """Parse exact 0-based frame index, list/tuple of ints, or CSV string (-1/empty = None)."""
    if isinstance(frame, bool):
        raise ValueError(f"frame must be >= 0 (or -1 to disable), got {frame}")
    if isinstance(frame, int):
        if frame == -1:
            return None
        if frame < -1:
            raise ValueError(f"frame must be >= 0 (or -1 to disable), got {frame}")
        return [frame]
    if isinstance(frame, str):
        raw = frame.strip()
        if not raw or raw == "-1":
            return None
        parsed: list[int] = []
        for tok in raw.split(","):
            item = tok.strip()
            if not item:
                continue
            try:
                val = int(item)
            except ValueError as e:
                raise ValueError(
                    f"Invalid frame index {item!r}: expected non-negative integer"
                ) from e
            if val < 0:
                raise ValueError(f"frame must be >= 0 (or -1 to disable), got {val}")
            parsed.append(val)
        return list(dict.fromkeys(parsed)) or None
    if isinstance(frame, (list, tuple)):
        if not frame:
            return None
        parsed = []
        for item in frame:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(
                    f"Invalid frame index {item!r}: expected non-negative integer"
                )
            if item < 0:
                raise ValueError(f"frame must be >= 0 (or -1 to disable), got {item}")
            parsed.append(item)
        return list(dict.fromkeys(parsed))
    raise ValueError(
        f"Invalid frame argument {frame!r}: expected int, list[int], or CSV string"
    )


def extract_video_frames(
    source: Path,
    dest_dir: Path,
    project_root: Path,
    *,
    frame: int | list[int] | str = -1,
    step: int = 0,
    count: int = 4,
) -> dict[str, Any]:
    """Extract exact (single/multi), strided, or equidistant full-resolution PNG frames from a video."""
    explicit_frames = _parse_frame_indices(frame)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {source.name}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 24.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"Invalid or unreadable video stream in: {source.name}")

        duration_s = frame_count / fps if fps > 0 else 0.0

        if explicit_frames is not None:
            for idx in explicit_frames:
                if idx >= frame_count:
                    raise ValueError(
                        f"frame {idx} out of range for {source.name} (valid 0..{frame_count - 1})"
                    )
            indices = explicit_frames
        elif step > 0:
            indices = list(range(0, frame_count, step))
            if indices and indices[-1] != frame_count - 1 and (frame_count - 1) - indices[-1] >= step // 2:
                indices.append(frame_count - 1)
        elif count == 0:
            indices = []
        else:
            sample_count = max(1, count)
            if sample_count == 1:
                indices = [0]
            else:
                step_float = (frame_count - 1) / (sample_count - 1)
                indices = sorted(set(round(i * step_float) for i in range(sample_count)))

        dest_dir.mkdir(parents=True, exist_ok=True)
        stem = source.stem
        extracted_frames = []
        prev_frame = None

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame_img = cap.read()
            if not ret or frame_img is None:
                continue
            out_file = dest_dir / f"{stem}_f{idx:04d}.png"
            cv2.imwrite(str(out_file), frame_img)
            timestamp = round(idx / fps, 2) if fps > 0 else 0.0
            rel_path = normalize_posix(out_file.relative_to(project_root))
            ncc_prev = calculate_ncc(frame_img, prev_frame) if prev_frame is not None else None
            extracted_frames.append({
                "index": idx,
                "timestamp_s": timestamp,
                "ncc_prev": ncc_prev,
                "path": rel_path,
            })
            prev_frame = frame_img
    finally:
        cap.release()

    if not extracted_frames and (explicit_frames is not None or step > 0 or count > 0):
        raise ValueError(f"Failed to extract any frames from: {source.name}")

    return {
        "status": "success",
        "source_path": normalize_posix(source.relative_to(project_root)),
        "metadata": {
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration_s": round(duration_s, 2),
        },
        "extracted_frames": extracted_frames,
    }
