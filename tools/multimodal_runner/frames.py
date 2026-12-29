"""Deterministic, strictly aligned video frame extraction using ffmpeg/ffprobe."""

from __future__ import annotations

import json
import math
import pathlib
import shutil
import subprocess
from typing import Any


def _require_bin(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required binary {name!r} not found on PATH")
    return found


def probe_video_meta(video_path: pathlib.Path) -> dict[str, Any]:
    """Return video duration_sec, width, height, and fps via ffprobe."""
    ffprobe = _require_bin("ffprobe")
    proc = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate:format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    info = json.loads(proc.stdout)
    fmt = info.get("format") or {}
    streams = info.get("streams") or [{}]
    st = streams[0] if streams else {}
    duration = float(fmt.get("duration") or 0.0)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Could not determine positive duration for {video_path}")
    width = int(st.get("width") or 0)
    height = int(st.get("height") or 0)
    fps = None
    for fk in ("avg_frame_rate", "r_frame_rate"):
        raw = str(st.get(fk) or "")
        if "/" in raw:
            num, den = raw.split("/", 1)
            try:
                n, d = float(num), float(den)
                if d > 0 and n > 0:
                    fps = round(n / d, 4)
                    break
            except ValueError:
                pass
    return {
        "duration_sec": round(duration, 4),
        "width": width,
        "height": height,
        "fps": fps,
    }


def compute_uniform_timestamps(duration_sec: float, num_frames: int) -> list[float]:
    """Compute deterministic uniform midpoint timestamps inside [0, duration_sec)."""
    if not math.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    cap = max(0.0, duration_sec - 0.05)
    step = duration_sec / num_frames
    return [round(min(cap, (i + 0.5) * step), 3) for i in range(num_frames)]


def _jpeg_dimensions(path: pathlib.Path) -> tuple[int, int] | None:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        pass
    # Pure-stdlib JPEG SOF header fallback
    try:
        data = path.read_bytes()
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            length = int.from_bytes(data[i + 2 : i + 4], "big")
            if marker in (0xC0, 0xC1, 0xC2):
                h = int.from_bytes(data[i + 5 : i + 7], "big")
                w = int.from_bytes(data[i + 7 : i + 9], "big")
                return w, h
            i += 2 + length
    except OSError:
        pass
    return None


def _jpeg_qscale(jpeg_quality: int) -> int:
    """Map standard 1..100 JPEG quality to ffmpeg mjpeg -q:v scale (2..31, lower=better)."""
    q = max(1, min(100, int(jpeg_quality)))
    return max(2, min(31, round(31 - (q / 100.0) * 29)))


def extract_aligned_frames(
    video_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    video_id: str | None = None,
    num_frames: int = 16,
    max_width: int = 768,
    jpeg_quality: int = 85,
    timestamps_sec: list[float] | None = None,
) -> dict[str, Any]:
    """Extract aligned JPEG frames once and return exact input_alignment metadata + frame paths."""
    ffmpeg = _require_bin("ffmpeg")
    video_path = pathlib.Path(video_path)
    meta = probe_video_meta(video_path)
    duration = meta["duration_sec"]
    ts_list = (
        [round(float(t), 3) for t in timestamps_sec]
        if timestamps_sec is not None
        else compute_uniform_timestamps(duration, num_frames)
    )
    vid = video_id or video_path.stem
    frame_dir = pathlib.Path(out_dir) / vid
    frame_dir.mkdir(parents=True, exist_ok=True)

    qscale = _jpeg_qscale(jpeg_quality)
    vf = f"scale='min({int(max_width)},iw)':-2"
    frame_paths: list[str] = []
    actual_res: str | None = None

    for idx, ts in enumerate(ts_list):
        fname = f"frame_{idx:03d}_t{ts:.3f}.jpg"
        fpath = frame_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-v", "error",
                    "-ss", f"{ts:.3f}",
                    "-i", str(video_path),
                    "-frames:v", "1",
                    "-vf", vf,
                    "-q:v", str(qscale),
                    str(fpath),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            if not fpath.is_file() or fpath.stat().st_size == 0:
                # Fallback near end-of-stream if keyframe seek landed past EOF
                fallback_ts = max(0.0, duration - 0.2)
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-v", "error",
                        "-ss", f"{fallback_ts:.3f}",
                        "-i", str(video_path),
                        "-frames:v", "1",
                        "-vf", vf,
                        "-q:v", str(qscale),
                        str(fpath),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
        if actual_res is None and fpath.is_file():
            dims = _jpeg_dimensions(fpath)
            if dims:
                actual_res = f"{dims[0]}x{dims[1]}"
        frame_paths.append(str(fpath))

    if actual_res is None:
        w = min(int(max_width), meta["width"] or int(max_width))
        h = meta["height"] or int(round(w * 9 / 16))
        actual_res = f"{w}x{h}"

    sampled_fps = round(len(ts_list) / duration, 4) if duration > 0 else None
    return {
        "video_id": vid,
        "video_path": str(video_path),
        "video_duration_sec": duration,
        "native_resolution": f"{meta['width']}x{meta['height']}",
        "native_fps": meta["fps"],
        "num_frames": len(ts_list),
        "frame_timestamps_sec": ts_list,
        "sampled_frame_range_sec": [min(ts_list), max(ts_list)] if ts_list else [0.0, 0.0],
        "sampled_fps": sampled_fps,
        "resolution": actual_res,
        "jpeg_quality": int(jpeg_quality),
        "frame_paths": frame_paths,
    }
