"""Deterministic, strictly aligned video frame extraction using ffmpeg/ffprobe."""

from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any


def _require_bin(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required binary {name!r} not found on PATH")
    return found


def _parse_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def _validate_video_id(vid: str) -> str:
    if not isinstance(vid, str):
        raise ValueError(f"video_id must be a string (got {vid!r})")
    clean = vid.strip()
    if (
        not clean
        or clean in (".", "..")
        or "/" in clean
        or "\\" in clean
        or "\x00" in clean
        or ".." in pathlib.PurePosixPath(clean).parts
    ):
        raise ValueError(f"Unsafe video_id {vid!r}: path separators and traversal segments are disallowed")
    return clean


def probe_video_meta(video_path: pathlib.Path) -> dict[str, Any]:
    """Return video duration_sec, width, height, and fps via ffprobe."""
    ffprobe = _require_bin("ffprobe")
    proc = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,duration:format=duration",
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
    duration = _parse_pos_float(fmt.get("duration")) or _parse_pos_float(st.get("duration"))
    if duration is None:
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
    if isinstance(duration_sec, bool) or not math.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    if isinstance(num_frames, bool) or int(num_frames) < 1:
        raise ValueError("num_frames must be >= 1")
    cap = max(0.0, duration_sec - 0.05)
    step = duration_sec / int(num_frames)
    return [round(min(cap, (i + 0.5) * step), 3) for i in range(int(num_frames))]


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
        if len(data) < 4 or data[:2] != b"\xff\xd8":
            return None
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                break
            while i < len(data) and data[i] == 0xFF:
                i += 1
            if i >= len(data):
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > len(data):
                break
            length = int.from_bytes(data[i : i + 2], "big")
            if length < 2 or i + length > len(data):
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and i + 7 <= len(data):
                h = int.from_bytes(data[i + 3 : i + 5], "big")
                w = int.from_bytes(data[i + 5 : i + 7], "big")
                return w, h
            i += length
    except OSError:
        pass
    return None


def _jpeg_qscale(jpeg_quality: int) -> int:
    """Map standard 1..100 JPEG quality to ffmpeg mjpeg -q:v scale (2..31, lower=better)."""
    q = max(1, min(100, int(jpeg_quality)))
    return max(2, min(31, round(31 - (q / 100.0) * 29)))


def _run_ffmpeg_frame(
    ffmpeg: str,
    video_path: pathlib.Path,
    ts: float,
    vf: str,
    qscale: int,
    out_path: pathlib.Path,
) -> None:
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
            str(out_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )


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
    if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int) or not (1 <= jpeg_quality <= 100):
        raise ValueError(f"jpeg_quality must be an integer in 1..100 (got {jpeg_quality!r})")
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 16:
        raise ValueError(f"max_width must be an integer >= 16 (got {max_width!r})")

    ffmpeg = _require_bin("ffmpeg")
    video_path = pathlib.Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    meta = probe_video_meta(video_path)
    duration = meta["duration_sec"]

    if timestamps_sec is not None:
        if not timestamps_sec:
            raise ValueError("timestamps_sec must be non-empty when provided")
        ts_list: list[float] = []
        for raw_t in timestamps_sec:
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or not math.isfinite(float(raw_t)):
                raise ValueError(f"Invalid timestamp in timestamps_sec: {raw_t!r}")
            t_val = round(float(raw_t), 3)
            if t_val < 0.0 or t_val > duration + 0.5:
                raise ValueError(f"Timestamp {t_val}s out of bounds for video duration {duration}s")
            ts_list.append(t_val)
    else:
        ts_list = compute_uniform_timestamps(duration, num_frames)

    vid = _validate_video_id(video_id if video_id is not None else video_path.stem)
    out_root = pathlib.Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    frame_dir = (out_root / vid).resolve()
    if frame_dir == out_root or not frame_dir.is_relative_to(out_root):
        raise ValueError(f"video_id {vid!r} resolves outside out_dir {out_dir}")
    frame_dir.mkdir(parents=True, exist_ok=True)

    vstat = video_path.stat()
    signature = {
        "video_path": str(video_path.resolve()),
        "video_size": vstat.st_size,
        "video_mtime_ns": vstat.st_mtime_ns,
        "max_width": int(max_width),
        "jpeg_quality": int(jpeg_quality),
        "frame_timestamps_sec": ts_list,
    }
    meta_path = frame_dir / ".alignment_meta.json"
    cache_valid = False
    if meta_path.is_file():
        try:
            existing_sig = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing_sig == signature:
                cache_valid = True
        except (OSError, ValueError):
            cache_valid = False

    if not cache_valid:
        for old_jpg in frame_dir.glob("frame_*.jpg"):
            try:
                old_jpg.unlink()
            except OSError:
                pass

    qscale = _jpeg_qscale(jpeg_quality)
    vf = f"scale='min({int(max_width)},iw)':-2"
    frame_paths: list[str] = []
    actual_res: str | None = None

    for idx, ts in enumerate(ts_list):
        fname = f"frame_{idx:03d}_t{ts:.3f}.jpg"
        fpath = frame_dir / fname
        need_extract = (not cache_valid) or (not fpath.is_file()) or (fpath.stat().st_size == 0)
        if need_extract:
            _run_ffmpeg_frame(ffmpeg, video_path, ts, vf, qscale, fpath)
            if not fpath.is_file() or fpath.stat().st_size == 0:
                fallback_ts = max(0.0, duration - 0.2)
                _run_ffmpeg_frame(ffmpeg, video_path, fallback_ts, vf, qscale, fpath)
            if not fpath.is_file() or fpath.stat().st_size == 0:
                _run_ffmpeg_frame(ffmpeg, video_path, 0.0, vf, qscale, fpath)
            if not fpath.is_file() or fpath.stat().st_size == 0:
                raise RuntimeError(
                    f"Failed to extract non-empty JPEG frame {idx} at t={ts:.3f}s from {video_path}"
                )
        dims = _jpeg_dimensions(fpath)
        if dims is None:
            raise RuntimeError(f"Extracted frame is not a valid readable JPEG: {fpath}")
        this_res = f"{dims[0]}x{dims[1]}"
        if actual_res is None:
            actual_res = this_res
        elif this_res != actual_res:
            raise RuntimeError(
                f"Inconsistent frame resolution inside aligned extraction for {vid}: "
                f"frame 0 is {actual_res}, frame {idx} is {this_res}"
            )
        frame_paths.append(str(fpath))

    if not cache_valid:
        body = json.dumps(signature, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".alignment_meta.", suffix=".tmp", dir=str(frame_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.replace(tmp_name, meta_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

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
