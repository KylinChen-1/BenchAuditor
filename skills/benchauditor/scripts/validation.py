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
_EVIDENCE_CITE_RE = re.compile(
    r"(?:"
    r"https?://\S+"
    r"|[A-Za-z0-9_.\-/]*[./][A-Za-z0-9_.\-/]+[:#]L?\d+"
    r"|[A-Za-z0-9_.\-/]+\.(?:jpe?g|png|webp)(?:@bbox=[0-9.,\-]+)?"
    r"|[A-Za-z0-9_.\-/]+\.(?:mp4|mkv|webm|mov|avi|wav|mp3|flac|m4a)@t=[0-9:.]+(?:-[0-9:.]+)?"
    r")",
    re.I,
)
_MEDIA_DURATION_CACHE: dict[tuple[str, int, int], float | None] = {}


def is_control_path(path_or_ref: str | pathlib.Path | None) -> bool:
    """Return True if a path or reference resides inside a control-traces directory or uses a control filename."""
    if not path_or_ref:
        return False
    raw = str(path_or_ref).replace("\\", "/")
    parts = [p.lower() for p in pathlib.PurePosixPath(raw).parts]
    if any(p in CONTROL_DIR_NAMES for p in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    return name.startswith("control_") or ".control." in name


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


def has_evidence_citation(text: str) -> bool:
    """Return True if text contains a file:line, URL, image slice, or AV timestamp citation."""
    if not isinstance(text, str) or not text.strip():
        return False
    return bool(_EVIDENCE_CITE_RE.search(text))


def _parse_timestamp_sec(token: str) -> float:
    tok = token.strip()
    if not tok:
        raise ValueError("Empty timestamp")
    if ":" in tok:
        parts = tok.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid timestamp format: {token!r}")
        try:
            nums = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp number: {token!r}") from exc
        if any(not math.isfinite(n) or n < 0 for n in nums):
            raise ValueError(f"Invalid negative or non-finite timestamp: {token!r}")
        if len(nums) == 2:
            sec = nums[0] * 60.0 + nums[1]
        else:
            sec = nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        return sec
    try:
        val = float(tok)
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp seconds: {token!r}") from exc
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Timestamp must be finite and non-negative: {token!r}")
    return val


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


def probe_media_duration(path: pathlib.Path) -> float | None:
    """Return media duration in seconds via ffprobe when available, or None if unavailable/unreadable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _MEDIA_DURATION_CACHE:
        return _MEDIA_DURATION_CACHE[key]
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    dur: float | None = None
    if proc.returncode == 0:
        raw = (proc.stdout or "").strip()
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0:
                dur = val
        except ValueError:
            dur = None
    _MEDIA_DURATION_CACHE[key] = dur
    return dur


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
            return path
        if media["start_sec"] is None:
            if require_lines:
                raise ValueError("Audio/video evidence requires @t=<sec> or @t=<start>-<end>")
            return path
        dur = probe_media_duration(path)
        if dur is not None and media["end_sec"] > dur + 0.5:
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
    path = reference_file(ref, roots, require_lines=False)
    if path is None:
        return "remote"
    if reject_control and is_control_path(ref):
        raise ValueError("Control-arm receipt cannot back an Accepted verdict")
    _, start, end = parse_ref_lines(ref)
    suffix = path.suffix.lower()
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
