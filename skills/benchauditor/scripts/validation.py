"""Shared input checks for BenchAuditor. No network access."""

from __future__ import annotations

import csv
import io
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

PASS_FLAG_KEYS = ("passed", "pass", "success", "is_passed", "resolved", "all_pass", "strict_pass")
SCORE_KEYS = ("reward", "score", "final_score", "metric", "final_reward")
TASK_ID_KEYS = ("task_id", "task_name", "taskid", "task", "instance_id", "problem_id", "question_id")
NESTED_RECEIPT_SECTIONS = ("verifier", "summary", "result", "task", "evaluation", "value", "verifier_result")
STATUS_KEYS = ("outcome", "status", "state", "result_status")
_FAIL_STRINGS = frozenset(("false", "0", "fail", "failed", "no"))
_PASS_STRINGS = frozenset(("true", "1", "pass", "passed", "yes"))
_FAIL_STATUS_TOKENS = frozenset((
    "FAILED", "FAIL", "ERROR", "ERRORED", "HARNESS_FAILURE", "INFRA_FAILURE",
    "TIMEOUT", "TIMED_OUT", "CRASHED", "ABORTED", "CANCELLED", "CANCELED",
    "UNGRADED", "SKIPPED",
))
_PASS_STATUS_TOKENS = frozenset(("SUCCEEDED", "PASSED", "PASS", "SUCCESS"))
_GRADED_OUTCOME_TOKENS = frozenset(("SUCCEEDED", "PASSED", "PASS", "SUCCESS", "FAILED", "FAIL"))
_REF_LINES_RE = re.compile(r"^(.+)[:#]L?(\d+)(?:-L?(\d+))?$")

IMAGE_EXTENSIONS = frozenset((".jpg", ".jpeg", ".png", ".webp"))
AV_EXTENSIONS = frozenset((".mp4", ".mkv", ".webm", ".mov", ".avi", ".wav", ".mp3", ".flac", ".m4a"))
CONTROL_ARM_NAMES = frozenset((
    "blind_text", "subtitle_only", "text_only", "no_video", "audio_only", "blind", "control",
))
CONTROL_DIR_NAMES = frozenset(("control_traces", "controls", "control"))
_IMAGE_REF_RE = re.compile(
    r"^(.+\.(?:jpe?g|png|webp))(?:@bbox=([^@\s]+))?$",
    re.I,
)
_AV_REF_RE = re.compile(
    r"^(.+\.(?:mp4|mkv|webm|mov|avi|wav|mp3|flac|m4a))(?:@t=([^@\s]+))?$",
    re.I,
)
_TS_PLAIN_RE = re.compile(r"^\d+(?:\.\d+)?$")
_TS_MMSS_RE = re.compile(r"^(\d+):(\d{1,2}(?:\.\d+)?)$")
_TS_HHMMSS_RE = re.compile(r"^(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
_URL_FULL_RE = re.compile(r"^https?://[^/\s?#]+(?:[/?#]\S*)?$", re.I)
_EVIDENCE_CITE_RE = re.compile(
    r"(?:"
    r"https?://[^/\s?#]+(?:[/?#]\S*)?"
    r"|[A-Za-z0-9_.\-/]*[./][A-Za-z0-9_.\-/]+[:#]L?\d+"
    r"|(?:^|(?<=[\s(\[`'\"|,]))[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-/]*[A-Za-z0-9_\-]\.(?:jpe?g|png|webp)(?:@bbox=\d+(?:\.\d+)?,\d+(?:\.\d+)?,\d+(?:\.\d+)?,\d+(?:\.\d+)?)?"
    r"|(?:^|(?<=[\s(\[`'\"|,]))[A-Za-z0-9_.\-/]*[A-Za-z0-9_\-]\.(?:mp4|mkv|webm|mov|avi|wav|mp3|flac|m4a)@t=\d+(?::\d{1,2}){0,2}(?:\.\d+)?(?:-\d+(?::\d{1,2}){0,2}(?:\.\d+)?)?"
    r")",
    re.I,
)
_MEDIA_DURATION_CACHE: dict[tuple[str, int, int], tuple[str, float | None]] = {}


def _strip_ref_suffix(raw: str) -> str:
    s = raw.strip().replace("\\", "/")
    s = re.sub(r"@(?:t|bbox)=[^@\s]+$", "", s, flags=re.I)
    s = re.sub(r"[:#]L?\d+(?:-L?\d+)?$", "", s)
    return s


def is_control_path(path_or_ref: str | pathlib.Path | None) -> bool:
    """Return True if a path or reference resides inside a control-traces directory or uses a control filename."""
    if not path_or_ref:
        return False
    raw = _strip_ref_suffix(str(path_or_ref))
    if not raw:
        return False
    parts = [p.lower() for p in pathlib.PurePosixPath(raw).parts]
    if any(p in CONTROL_DIR_NAMES for p in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    stem = pathlib.PurePosixPath(name).stem
    return name.startswith("control_") or ".control." in name or stem == "control"


def extract_trace_arm(obj: dict[str, Any] | None) -> str | None:
    """Extract an optional ablation/evaluation arm name from a trial record."""
    if not isinstance(obj, dict):
        return None
    for key in ("arm", "condition", "ablation_arm", "modality_arm"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    meta = obj.get("meta")
    if isinstance(meta, dict):
        for key in ("arm", "condition", "ablation_arm", "modality_arm"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def classify_trace_role(
    obj: dict[str, Any] | None = None,
    path_or_ref: str | pathlib.Path | None = None,
) -> tuple[str, str | None]:
    """Classify a trace/receipt as 'official' or 'control', returning (role, optional_conflict)."""
    path_is_control = is_control_path(path_or_ref)
    raw_role = None
    if isinstance(obj, dict):
        for key in ("role", "trace_role"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                raw_role = val.strip().lower()
                break
        if raw_role is None and isinstance(obj.get("meta"), dict):
            for key in ("role", "trace_role"):
                val = obj["meta"].get(key)
                if isinstance(val, str) and val.strip():
                    raw_role = val.strip().lower()
                    break

    conflict: str | None = None
    if raw_role is not None and raw_role not in ("official", "control"):
        conflict = f"Unrecognized trace role {raw_role!r} (expected 'official' or 'control')"
        raw_role = None

    if path_is_control:
        if raw_role == "official":
            conflict = f"Trace under control path {path_or_ref!r} declares role='official'"
        return "control", conflict

    if raw_role in ("official", "control"):
        return raw_role, conflict

    arm = extract_trace_arm(obj)
    if arm and arm.lower() in CONTROL_ARM_NAMES:
        return "control", conflict
    return "official", conflict


def is_valid_evidence_item(item: str) -> bool:
    """Return True if a single evidence string is a valid URL, file:line, image slice, or AV@t citation."""
    if not isinstance(item, str):
        return False
    s = item.strip()
    if not s or "\n" in s or "\r" in s:
        return False
    if _URL_FULL_RE.fullmatch(s):
        return True
    try:
        media = parse_media_ref(s)
    except ValueError:
        return False
    if media is not None:
        return media["kind"] == "image" or media["start_sec"] is not None
    base, start, end = parse_ref_lines(s)
    if start is not None and end is not None and base.strip():
        stem = pathlib.PurePosixPath(base.replace("\\", "/")).name
        if stem and any(ch.isalnum() for ch in stem) and ("." in stem or "/" in base.replace("\\", "/")):
            return 1 <= start <= end
    return False


def has_evidence_citation(text: str) -> bool:
    """Return True if text contains a file:line, URL, image slice, or AV timestamp citation."""
    if not isinstance(text, str) or not text.strip():
        return False
    for tok in re.findall(r"`([^`\r\n]+)`", text):
        if is_valid_evidence_item(tok):
            return True
    if is_valid_evidence_item(text):
        return True
    return bool(_EVIDENCE_CITE_RE.search(text))


def _parse_timestamp_sec(token: str) -> float:
    tok = token.strip()
    if not tok:
        raise ValueError("Empty timestamp")
    if ":" in tok:
        m2 = _TS_MMSS_RE.fullmatch(tok)
        if m2:
            mins = int(m2.group(1))
            secs = float(m2.group(2))
            if not math.isfinite(secs) or secs >= 60.0:
                raise ValueError(f"Timestamp seconds out of range (<60 expected): {token!r}")
            return mins * 60.0 + secs
        m3 = _TS_HHMMSS_RE.fullmatch(tok)
        if m3:
            hrs = int(m3.group(1))
            mins = int(m3.group(2))
            secs = float(m3.group(3))
            if mins >= 60 or not math.isfinite(secs) or secs >= 60.0:
                raise ValueError(f"Timestamp MM:SS out of range (<60 expected): {token!r}")
            return hrs * 3600.0 + mins * 60.0 + secs
        raise ValueError(f"Invalid timestamp format: {token!r}")
    if not _TS_PLAIN_RE.fullmatch(tok):
        raise ValueError(f"Invalid timestamp seconds: {token!r}")
    val = float(tok)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Timestamp must be finite and non-negative: {token!r}")
    return val


def _has_valid_media_basename(path_str: str) -> bool:
    norm = path_str.strip().replace("\\", "/")
    if not norm or "://" in norm or norm.endswith("/"):
        return False
    p = pathlib.PurePosixPath(norm)
    stem = p.stem
    return bool(stem and any(ch.isalnum() for ch in stem) and stem not in (".", ".."))


def parse_media_ref(ref: str) -> dict[str, Any] | None:
    """Parse an image slice (with optional @bbox=x1,y1,x2,y2) or AV timestamp (@t=sec or @t=start-end) ref."""
    if not isinstance(ref, str):
        return None
    s = ref.strip()
    if not s:
        return None

    m_img = _IMAGE_REF_RE.fullmatch(s)
    if m_img:
        base, bbox_raw = m_img.group(1), m_img.group(2)
        if not _has_valid_media_basename(base):
            raise ValueError(f"Invalid image media filename: {ref!r}")
        bbox: tuple[float, float, float, float] | None = None
        if bbox_raw is not None:
            parts = bbox_raw.split(",")
            if len(parts) != 4:
                raise ValueError(f"Invalid @bbox format {bbox_raw!r}; expected x1,y1,x2,y2")
            try:
                coords = tuple(float(p) for p in parts)
            except ValueError as exc:
                raise ValueError(f"Non-numeric @bbox coordinates: {bbox_raw!r}") from exc
            if any(not math.isfinite(c) or c < 0 for c in coords):
                raise ValueError(f"@bbox coordinates must be finite and non-negative: {bbox_raw!r}")
            if not (coords[0] < coords[2] and coords[1] < coords[3]):
                raise ValueError(f"@bbox must satisfy x1 < x2 and y1 < y2: {bbox_raw!r}")
            bbox = (coords[0], coords[1], coords[2], coords[3])
        return {"kind": "image", "path": base, "bbox": bbox}

    m_av = _AV_REF_RE.fullmatch(s)
    if m_av:
        base, time_raw = m_av.group(1), m_av.group(2)
        if not _has_valid_media_basename(base):
            raise ValueError(f"Invalid audio/video media filename: {ref!r}")
        if time_raw is None:
            return {"kind": "av", "path": base, "start_sec": None, "end_sec": None}
        if "-" in time_raw:
            t_parts = time_raw.split("-", 1)
            start_s = _parse_timestamp_sec(t_parts[0])
            end_s = _parse_timestamp_sec(t_parts[1])
            if end_s < start_s:
                raise ValueError(f"Invalid @t range {time_raw!r}: end < start")
        else:
            start_s = _parse_timestamp_sec(time_raw)
            end_s = start_s
        return {"kind": "av", "path": base, "start_sec": start_s, "end_sec": end_s}

    # Explicitly reject malformed @bbox or @t suffixes on unsupported extensions
    if "@bbox=" in s or "@t=" in s:
        raise ValueError(f"Unsupported or malformed media citation: {ref!r}")
    return None


def _probe_image_dimensions(path: pathlib.Path) -> tuple[int, int] | None:
    """Return image (width, height) via PIL or pure-stdlib header parsing for PNG/JPEG/WEBP."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        pass
    try:
        head = path.read_bytes()
    except OSError:
        return None
    # PNG: 8-byte signature + IHDR chunk
    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w = int.from_bytes(head[16:20], "big")
        h = int.from_bytes(head[20:24], "big")
        return (w, h) if w > 0 and h > 0 else None
    # JPEG: scan SOF markers
    if len(head) >= 4 and head[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(head):
            if head[i] != 0xFF:
                break
            while i < len(head) and head[i] == 0xFF:
                i += 1
            if i >= len(head):
                break
            marker = head[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > len(head):
                break
            length = int.from_bytes(head[i : i + 2], "big")
            if length < 2 or i + length > len(head):
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and i + 7 <= len(head):
                h = int.from_bytes(head[i + 3 : i + 5], "big")
                w = int.from_bytes(head[i + 5 : i + 7], "big")
                return (w, h) if w > 0 and h > 0 else None
            i += length
    # WEBP: RIFF....WEBP
    if len(head) >= 30 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        chunk = head[12:16]
        if chunk == b"VP8X":
            w = 1 + int.from_bytes(head[24:27], "little")
            h = 1 + int.from_bytes(head[27:30], "little")
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8 " and len(head) >= 30:
            w = int.from_bytes(head[26:28], "little") & 0x3FFF
            h = int.from_bytes(head[28:30], "little") & 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8L" and len(head) >= 25:
            bits = int.from_bytes(head[21:25], "little")
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h) if w > 0 and h > 0 else None
    return None


def probe_media_duration_checked(path: pathlib.Path) -> tuple[str, float | None]:
    """Return ('unavailable', None), ('ok', duration_sec), or ('invalid', None) via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return "unavailable", None
    try:
        st = path.stat()
    except OSError:
        return "invalid", None
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _MEDIA_DURATION_CACHE:
        return _MEDIA_DURATION_CACHE[key]
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-show_entries", "format=duration:stream=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable", None
    res: tuple[str, float | None] = ("invalid", None)
    if proc.returncode == 0:
        try:
            info = json.loads(proc.stdout or "{}")
        except ValueError:
            info = {}
        cands = []
        fmt = info.get("format") or {}
        if isinstance(fmt, dict) and fmt.get("duration") not in (None, "", "N/A"):
            cands.append(fmt["duration"])
        for st_obj in info.get("streams") or []:
            if isinstance(st_obj, dict) and st_obj.get("duration") not in (None, "", "N/A"):
                cands.append(st_obj["duration"])
        for raw in cands:
            try:
                val = float(raw)
                if math.isfinite(val) and val > 0:
                    res = ("ok", val)
                    break
            except (TypeError, ValueError):
                continue
    _MEDIA_DURATION_CACHE[key] = res
    return res


def probe_media_duration(path: pathlib.Path) -> float | None:
    """Return media duration in seconds via ffprobe when available, or None if unavailable/unreadable."""
    status, dur = probe_media_duration_checked(path)
    return dur if status == "ok" else None


def raise_csv_field_limit() -> None:
    """Allow large submission or trajectory cells in CSV files across POSIX and Windows."""
    limit = min(sys.maxsize, 1 << 30)
    while limit > csv.field_size_limit():
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number {value!r}")
    return number


def strict_json(text):
    return json.loads(text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def parse_stage_json(text: str, *, finish_reason: str | None = None) -> dict:
    """Validate a host's final response. Never infer completion from a JSON fragment."""
    if finish_reason is not None and finish_reason not in ("stop", "end_turn", "completed"):
        raise ValueError(f"Incomplete or unknown stage termination: {finish_reason!r}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty stage output")
    obj = strict_json(text.removeprefix("\ufeff"))
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Expected a nonempty stage object")
    return obj


def trusted_dirs(paths):
    roots = []
    for path in paths:
        root = pathlib.Path(path).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"Expected directory: {path}")
        roots.append(root)
    return tuple(roots)


def local_file(name, roots):
    name = name.replace("\\", "/")
    if pathlib.PureWindowsPath(name).anchor or ".." in pathlib.Path(name).parts or "://" in name:
        raise ValueError("Use a path relative to --evidence-root or an HTTP(S) URL")
    path = (roots[0] / name).resolve(strict=True)
    if not any(path.is_relative_to(root) for root in roots):
        raise ValueError("Outside trusted evidence directories")
    if not path.is_file():
        raise ValueError("Expected a regular file")
    return path


def parse_ref_lines(ref: str) -> tuple[str, int | None, int | None]:
    match = _REF_LINES_RE.fullmatch(ref)
    if not match:
        return ref, None, None
    start = int(match[2])
    end = int(match[3] or match[2])
    return match[1], start, end


def reference_file(ref, roots, *, require_lines):
    if re.fullmatch(r"https?://[^/\s?#]+(?:[/?#]\S*)?", ref, re.I):
        return None
    media = parse_media_ref(ref)
    if media is not None:
        path = local_file(media["path"], roots)
        if path.stat().st_size == 0:
            raise ValueError("Empty media evidence file")
        if media["kind"] == "image":
            dims = _probe_image_dimensions(path)
            if dims is None and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                raise ValueError("Corrupt or unreadable image evidence file")
            bbox = media.get("bbox")
            if bbox is not None and dims is not None:
                w, h = dims
                # Allow normalized [0, 1] bboxes; enforce pixel bounds otherwise
                if max(bbox) > 1.0 and (bbox[2] > w + 1e-6 or bbox[3] > h + 1e-6):
                    raise ValueError(
                        f"@bbox {bbox} exceeds image dimensions {w}x{h}"
                    )
            return path
        if media["start_sec"] is None:
            if require_lines:
                raise ValueError("Audio/video evidence requires @t=<sec> or @t=<start>-<end>")
            return path
        status, dur = probe_media_duration_checked(path)
        if status == "invalid":
            raise ValueError("Corrupt or unreadable audio/video file (ffprobe failed)")
        if status == "ok" and dur is not None and media["end_sec"] > dur + 0.5:
            raise ValueError(f"Timestamp {media['end_sec']}s exceeds media duration {dur:.2f}s")
        return path
    base, start, end = parse_ref_lines(ref)
    if start is None or end is None:
        if require_lines:
            raise ValueError("Expected file:line, file:start-end, media ref, or URL")
        return local_file(ref, roots)
    path = local_file(base, roots)
    if not 1 <= start <= end:
        raise ValueError("Invalid line range")
    with path.open("rb") as stream:
        for number, _ in enumerate(stream, 1):
            if number == end:
                return path
    raise ValueError("Line outside file")


def extract_task_id(val: Any) -> str | None:
    """Extract a canonical task ID string from a flat string or structured dict (e.g. Harbor task_id object)."""
    if isinstance(val, str):
        s = val.strip()
        return s or None
    if isinstance(val, dict):
        for key in ("name", "task_id", "task_name", "key", "id", "instance_id", "problem_id", "question_id"):
            sub = val.get(key)
            if isinstance(sub, str) and sub.strip():
                return sub.strip()
        raw_path = val.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            norm = raw_path.strip().replace("\\", "/").rstrip("/")
            name = pathlib.PurePosixPath(norm).name
            if name and name not in (".", "..", "/"):
                return name
    return None


def parse_pass_bool(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val) if val in (0, 1, 0.0, 1.0) else None
    s = str(val).strip().lower()
    if s in _PASS_STRINGS:
        return True
    if s in _FAIL_STRINGS:
        return False
    return None


def parse_finite_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            num = float(val)
        except OverflowError:
            return None
        return num if math.isfinite(num) else None
    try:
        num = float(str(val).strip())
        return num if math.isfinite(num) else None
    except (ValueError, OverflowError):
        return None


def extract_score(data: Any, depth: int = 0) -> float | None:
    """Extract a finite numeric score from standard top-level or nested receipt sections."""
    if not isinstance(data, dict):
        return parse_finite_float(data)
    if depth < 4:
        for key in (*SCORE_KEYS, "overall", "metrics", "rewards", *NESTED_RECEIPT_SECTIONS):
            if key in data:
                val = extract_score(data[key], depth + 1)
                if val is not None:
                    return val
    return None


def _receipt_sources(obj: dict[str, Any]) -> list[dict[str, Any]]:
    return [obj] + [obj[k] for k in NESTED_RECEIPT_SECTIONS if isinstance(obj.get(k), dict)]


def explicit_pass_flag(obj: dict[str, Any]) -> tuple[str, bool] | None:
    """Return the first explicit grading pass/fail flag from top-level or standard nested receipt sections."""
    sources = _receipt_sources(obj)
    first_pass: tuple[str, bool] | None = None
    for src in sources:
        for key in PASS_FLAG_KEYS:
            if key not in src:
                continue
            flag = parse_pass_bool(src.get(key))
            if flag is False:
                return (key, False)
            if flag is True and first_pass is None:
                first_pass = (key, True)
        raw_out = src.get("outcome")
        if isinstance(raw_out, str):
            tok = raw_out.strip().upper()
            if tok in ("FAILED", "FAIL"):
                return ("outcome", False)
            if tok in _PASS_STATUS_TOKENS and first_pass is None:
                first_pass = ("outcome", True)
    return first_pass


def execution_failure_status(obj: dict[str, Any]) -> tuple[str, str] | None:
    """Return an explicit execution/harness failure status (not a grading score) when present."""
    for src in _receipt_sources(obj):
        if "errored" in src and parse_pass_bool(src.get("errored")) is True:
            return ("errored", "true")
        for skey in STATUS_KEYS:
            raw_status = src.get(skey)
            if not isinstance(raw_status, str):
                continue
            tok = raw_status.strip().upper()
            if tok in _FAIL_STATUS_TOKENS:
                return (skey, raw_status.strip())
    return None


def has_grading_signal(obj: dict[str, Any]) -> bool:
    """Return True only when a receipt records a finite numeric score or explicit grading pass/fail flag."""
    return extract_score(obj) is not None or explicit_pass_flag(obj) is not None


def _check_dict_receipt(
    obj: dict[str, Any],
    task_id: str,
    *,
    require_pass: bool,
    require_graded: bool = False,
    pass_threshold: float | None = None,
    allow_id_key: bool = False,
    reject_control: bool = False,
) -> None:
    if reject_control:
        role, _ = classify_trace_role(obj)
        if role == "control":
            raise ValueError("Control-arm receipt cannot back an Accepted verdict")
    # Identity check: verify explicit task_id (supporting Harbor dict objects) or fallback task keys
    if "task_id" in obj and obj["task_id"] is not None:
        extracted = extract_task_id(obj["task_id"])
        if extracted != task_id:
            raise ValueError("Receipt task_id differs from the ledger")
    else:
        keys = (*TASK_ID_KEYS[1:], "id") if allow_id_key else TASK_ID_KEYS[1:]
        for key in keys:
            if key in obj and obj[key] not in (None, ""):
                extracted = extract_task_id(obj[key])
                if extracted is not None and extracted != task_id:
                    raise ValueError(f"Receipt {key} differs from the ledger")
                break
    score = extract_score(obj)
    flag_info = explicit_pass_flag(obj)
    fail_status = execution_failure_status(obj)
    if require_graded and not has_grading_signal(obj):
        if fail_status is not None:
            raise ValueError(f"Receipt is ungraded ({fail_status[0]}={fail_status[1]})")
        raise ValueError("Receipt contains no grading score or pass flag")
    if not require_pass:
        return
    if flag_info is not None and flag_info[1] is False:
        raise ValueError(f"Receipt records {flag_info[0]}=false")
    if fail_status is not None:
        raise ValueError(f"Receipt records {fail_status[0]}={fail_status[1]}")
    if pass_threshold is not None and score is not None and score < pass_threshold:
        raise ValueError(f"Receipt score {score} is below pass threshold {pass_threshold}")


def _check_jsonl_receipt(
    path: pathlib.Path,
    task_id: str,
    start: int | None,
    end: int | None,
    *,
    require_pass: bool,
    require_graded: bool = False,
    pass_threshold: float | None = None,
    reject_control: bool = False,
) -> str:
    if start is not None and end is not None:
        matched_lines: list[str] = []
        with path.open("rb") as stream:
            for lineno, raw_line in enumerate(stream, 1):
                if lineno < start:
                    continue
                if lineno > end:
                    break
                if len(raw_line) > 1_000_000:
                    return "large"
                text = raw_line.decode("utf-8-sig" if lineno == 1 else "utf-8", errors="replace").strip()
                if text:
                    matched_lines.append(text)
        if not matched_lines:
            raise ValueError("Empty receipt")
        for line_text in matched_lines:
            obj = strict_json(line_text)
            if not isinstance(obj, dict) or not obj:
                raise ValueError("Empty or failed JSONL receipt")
            _check_dict_receipt(
                obj,
                task_id,
                require_pass=require_pass,
                require_graded=require_graded,
                pass_threshold=pass_threshold,
                allow_id_key=True,
                reject_control=reject_control,
            )
        return "local"

    with path.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        return "large"
    if not raw.strip():
        raise ValueError("Empty receipt")
    rows: list[dict[str, Any]] = []
    for raw_line in raw.decode("utf-8-sig", errors="replace").splitlines():
        s = raw_line.strip()
        if not s:
            continue
        obj = strict_json(s)
        if isinstance(obj, dict) and obj:
            rows.append(obj)
    if not rows:
        raise ValueError("Empty or failed JSONL receipt")
    matching = []
    has_task_key = False
    for row in rows:
        rtid = None
        for k in (*TASK_ID_KEYS, "id"):
            if row.get(k) not in (None, ""):
                rtid = extract_task_id(row[k])
                if rtid is not None:
                    has_task_key = True
                    break
        if rtid == task_id or rtid is None:
            matching.append(row)
    if has_task_key and not matching:
        raise ValueError("Receipt task_id differs from the ledger")
    if reject_control and matching:
        official_matching = [r for r in matching if classify_trace_role(r)[0] != "control"]
        if not official_matching:
            raise ValueError("Control-arm receipt cannot back an Accepted verdict")
        matching = official_matching
    graded_rows = [r for r in matching if has_grading_signal(r)]
    if require_graded and not graded_rows:
        raise ValueError("Receipt contains no grading score or pass flag")
    if require_pass and matching:
        eval_rows = graded_rows or matching
        fail_reasons: list[str] = []
        for r in eval_rows:
            f = explicit_pass_flag(r)
            fs = execution_failure_status(r)
            sc = extract_score(r)
            if f is not None and f[1] is False:
                fail_reasons.append(f"Receipt records {f[0]}=false")
            elif fs is not None:
                fail_reasons.append(f"Receipt records {fs[0]}={fs[1]}")
            elif pass_threshold is not None and sc is not None and sc < pass_threshold:
                fail_reasons.append(f"Receipt score {sc} is below pass threshold {pass_threshold}")
            else:
                fail_reasons.append("")
        if fail_reasons and all(fail_reasons):
            raise ValueError(fail_reasons[0])
    return "local"


def _check_csv_receipt(
    path: pathlib.Path,
    task_id: str,
    start: int | None,
    end: int | None,
    *,
    require_pass: bool,
    require_graded: bool = False,
    pass_threshold: float | None = None,
    reject_control: bool = False,
) -> str:
    with path.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        return "large"
    if not raw.strip():
        raise ValueError("Empty receipt")
    raise_csv_field_limit()
    text = raw.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    cols = reader.fieldnames or []
    if not cols:
        raise ValueError("Empty receipt")
    rows_with_lines: list[tuple[int, int, dict[str, str]]] = []
    prev_end = 1
    for raw_row in reader:
        cur_end = reader.line_num
        row_start = prev_end + 1
        prev_end = cur_end
        norm_row = {k.lower().strip(): (v or "").strip() for k, v in raw_row.items() if k is not None}
        rows_with_lines.append((row_start, cur_end, norm_row))
    if not rows_with_lines:
        raise ValueError("Empty receipt")

    def _validate_csv_row(row: dict[str, str]) -> tuple[str | None, tuple[str, bool] | None, float | None, bool]:
        rtid = None
        for k in (*TASK_ID_KEYS, "id"):
            if k in row and row[k]:
                rtid = row[k]
                break
        flag_info = None
        graded = False
        for k in PASS_FLAG_KEYS:
            if k in row and row[k] != "":
                flag = parse_pass_bool(row[k])
                if flag is not None:
                    graded = True
                if flag is False:
                    flag_info = (k, False)
                    break
                if flag is True and flag_info is None:
                    flag_info = (k, True)
        if flag_info is None or flag_info[1] is True:
            if "errored" in row and parse_pass_bool(row["errored"]) is True:
                flag_info = ("errored", False)
            else:
                for skey in STATUS_KEYS:
                    tok = row.get(skey, "").strip().upper()
                    if not tok:
                        continue
                    if skey == "outcome" and tok in _GRADED_OUTCOME_TOKENS:
                        graded = True
                    if tok in _FAIL_STATUS_TOKENS:
                        flag_info = (skey, False)
                        break
                    if tok in _PASS_STATUS_TOKENS and flag_info is None:
                        flag_info = (skey, True)
        score = None
        for k in SCORE_KEYS:
            if k in row and row[k] != "":
                score = parse_finite_float(row[k])
                if score is not None:
                    graded = True
                    break
        return rtid, flag_info, score, graded

    if start is not None and end is not None:
        selected = [r for rs, re_, r in rows_with_lines if rs <= end and re_ >= start]
        if not selected:
            raise ValueError("Receipt line does not reference a CSV data row")
        for row in selected:
            if reject_control and classify_trace_role(row)[0] == "control":
                raise ValueError("Control-arm receipt cannot back an Accepted verdict")
            rtid, flag_info, score, graded = _validate_csv_row(row)
            if rtid is not None and rtid != task_id:
                raise ValueError("Receipt task_id differs from the ledger")
            if require_graded and not graded:
                raise ValueError("Receipt contains no grading score or pass flag")
            if require_pass:
                if flag_info is not None and flag_info[1] is False:
                    raise ValueError(f"Receipt records {flag_info[0]}=false")
                if pass_threshold is not None and score is not None and score < pass_threshold:
                    raise ValueError(f"Receipt score {score} is below pass threshold {pass_threshold}")
        return "local"

    matched_rows: list[tuple[tuple[str, bool] | None, float | None, bool, str]] = []
    has_task_col = False
    for _, _, row in rows_with_lines:
        rtid, flag_info, score, graded = _validate_csv_row(row)
        if rtid is not None:
            has_task_col = True
        if rtid == task_id or rtid is None:
            role, _ = classify_trace_role(row)
            matched_rows.append((flag_info, score, graded, role))
    if has_task_col and not matched_rows:
        raise ValueError("Receipt task_id differs from the ledger")
    if reject_control and matched_rows:
        official_matched = [m for m in matched_rows if m[3] != "control"]
        if not official_matched:
            raise ValueError("Control-arm receipt cannot back an Accepted verdict")
        matched_rows = official_matched
    graded_rows = [m for m in matched_rows if m[2]]
    if require_graded and not graded_rows:
        raise ValueError("Receipt contains no grading score or pass flag")
    if require_pass and matched_rows:
        eval_rows = graded_rows or matched_rows
        fail_reasons: list[str] = []
        for flag_info, score, _, _ in eval_rows:
            if flag_info is not None and flag_info[1] is False:
                fail_reasons.append(f"Receipt records {flag_info[0]}=false")
            elif pass_threshold is not None and score is not None and score < pass_threshold:
                fail_reasons.append(f"Receipt score {score} is below pass threshold {pass_threshold}")
            else:
                fail_reasons.append("")
        if fail_reasons and all(fail_reasons):
            raise ValueError(fail_reasons[0])
    return "local"


def check_receipt(
    ref,
    task_id,
    roots,
    *,
    require_pass=True,
    require_graded=None,
    pass_threshold=None,
    reject_control=False,
):
    """Check local evidence without guessing an unspecified pass threshold or fetching URLs."""
    if require_graded is None:
        require_graded = bool(require_pass)
    if parse_media_ref(ref) is not None:
        raise ValueError("Media file cannot serve as a grading receipt")
    path = reference_file(ref, roots, require_lines=False)
    if path is None:
        return "remote"
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS or suffix in AV_EXTENSIONS:
        raise ValueError("Media file cannot serve as a grading receipt")
    if reject_control:
        if is_control_path(ref):
            raise ValueError("Control-arm receipt cannot back an Accepted verdict")
        for root in roots:
            if path.is_relative_to(root) and is_control_path(path.relative_to(root)):
                raise ValueError("Control-arm receipt cannot back an Accepted verdict")
    _, start, end = parse_ref_lines(ref)
    if suffix == ".jsonl":
        return _check_jsonl_receipt(
            path,
            task_id,
            start,
            end,
            require_pass=require_pass,
            require_graded=require_graded,
            pass_threshold=pass_threshold,
            reject_control=reject_control,
        )
    if suffix == ".csv":
        return _check_csv_receipt(
            path,
            task_id,
            start,
            end,
            require_pass=require_pass,
            require_graded=require_graded,
            pass_threshold=pass_threshold,
            reject_control=reject_control,
        )
    with path.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        return "large"
    if not raw.strip():
        raise ValueError("Empty receipt")
    if suffix == ".json":
        obj = strict_json(raw)
        if obj in (None, {}, [], "") or obj is False:
            raise ValueError("Empty or failed JSON receipt")
        if isinstance(obj, dict):
            _check_dict_receipt(
                obj,
                task_id,
                require_pass=require_pass,
                require_graded=require_graded,
                pass_threshold=pass_threshold,
                allow_id_key=False,
                reject_control=reject_control,
            )
    elif suffix == ".txt":
        num = parse_finite_float(raw.decode("utf-8-sig", errors="replace").strip())
        if require_pass and pass_threshold is not None and num is not None and num < pass_threshold:
            raise ValueError(f"Receipt score {num} is below pass threshold {pass_threshold}")
    return "local"
