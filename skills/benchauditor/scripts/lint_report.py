#!/usr/bin/env python3
"""Deterministic quality linter for BenchAuditor audit reports and audit.json.

Checks:
  1. Required 6 top-level sections exist.
  2. Explicit `Scope Mode: Trace-Backed | Source-Only | Mixed` declaration exists in Section 1
     (formatting like **Source-Only** or `Source-Only` cannot bypass the gate).
  3. Verdict counts (Accepted / Doubtful / Refused) are internally consistent with Total Tasks
     (when declared) and with Section 5 tables.
  4. Defect distribution table (C1-C5 + optional Unverified row) matches BOTH Section 1 totals
     AND per-category counts extracted from Section 5 detail rows.
  5. Zero duplicate task IDs across or within Section 5 Refused / Doubtful / Accepted tables.
  6. Every Refused and Doubtful row cites a concrete `file:line` or URL, declares fault/blocker
     location ([Input] / [Evaluator] / [Blocker]), and declares persistence ([Persistent] / [Conditional]).
  7. Zero `Accepted` verdicts when overall scope is Source-Only.
  8. Flag common local home-directory paths.
  9. Optional `--audit-json <path>` validates per-task structured records and execution receipts.

Usage:
  python3 lint_report.py <report.md> [--audit-json audit.json]
"""

from __future__ import annotations

import argparse
import math
from validation import (
    check_receipt,
    classify_trace_role,
    has_evidence_citation,
    is_control_path,
    is_valid_evidence_item,
    parse_media_ref,
    parse_ref_lines,
    parse_stage_json,
    reference_file,
    strict_json,
    trusted_dirs,
)
import pathlib
import re
import sys
from collections import Counter
from typing import Any

REQUIRED_SECTIONS = [
    r"^##\s+1\.\s+Executive Summary",
    r"^##\s+2\.\s+Scope\s*(?:&|and)\s*Version",
    r"^##\s+3\.\s+Defect Distribution",
    r"^##\s+4\.\s+Representative Cases",
    r"^##\s+5\.\s+Task-Level Ledger",
    r"^##\s+6\.\s+Audit Boundaries",
]

LOCAL_HOME_PATTERNS = [
    r"/Users/[A-Za-z0-9_.-]+/",
    r"/home/[A-Za-z0-9_.-]+/",
]

VALID_VERDICTS = ("Accepted", "Doubtful", "Refused")
VALID_EVIDENCE_BASES = ("pass-verified", "continuous-scored", "fail-only-verified")
VALID_CATEGORIES = ("None", "C1", "C2", "C3", "C4", "C5", "Unverified")
VALID_SCOPE_MODES = ("trace-backed", "source-only", "mixed")
VALID_FINDING_STATUSES = ("confirmed", "unresolved", "dismissed")
VALID_HARNESS_SEVERITIES = ("low", "medium", "high", "critical")
VALID_OBSERVABILITY_STATUSES = (
    "observable",
    "missed_by_default_sampling",
    "requires_high_fps",
    "low_res_or_low_fps_unverified",
)
VALID_MODALITIES = ("text", "code", "image", "video", "audio", "multimodal")


def _strip_md(s: str) -> str:
    """Remove markdown code/emphasis wrappers without corrupting internal underscores."""
    t = s.strip()
    while len(t) >= 2 and (
        (t.startswith("**") and t.endswith("**"))
        or (t.startswith("__") and t.endswith("__"))
        or (t.startswith("~~") and t.endswith("~~"))
    ):
        t = t[2:-2].strip()
    while len(t) >= 2 and (
        (t.startswith("`") and t.endswith("`"))
        or (t.startswith("*") and t.endswith("*"))
    ):
        t = t[1:-1].strip()
    return t


def _strip_fenced_and_comments(text: str) -> str:
    """Remove HTML comments and fenced code blocks so hidden/example text cannot spoof reports."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    out: list[str] = []
    in_fence = False
    fence_char = ""
    for line in text.splitlines():
        s = line.lstrip()
        if not in_fence and (s.startswith("```") or s.startswith("~~~")):
            in_fence = True
            fence_char = s[:3]
            continue
        if in_fence and s.startswith(fence_char):
            in_fence = False
            fence_char = ""
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _extract_table_rows(section_text: str) -> list[list[str]]:
    rows = []
    for line in section_text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        inner = s[1:-1] if s.endswith("|") and not s.endswith("\\|") else s[1:]
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", inner)]
        if cells and not all(set(c) <= {"-", ":", " "} for c in cells):
            rows.append(cells)
    return rows


def _extract_row_category(row: list[str]) -> str | None:
    """Extract C1-C5 or Unverified from a Section 5 table row (prefer column 1)."""
    candidates = [row[1]] + row if len(row) > 1 else row
    for cell in candidates:
        clean = _strip_md(cell)
        m = re.search(r"\b(C[1-5]|Unverified)\b", clean)
        if m:
            return m.group(1)
    return None


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _normalize_resolution(res: Any) -> tuple[int, int] | None:
    if isinstance(res, str):
        m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", res.strip(), re.I)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            return (w, h) if w > 0 and h > 0 else None
    elif isinstance(res, list) and len(res) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in res):
        return (int(res[0]), int(res[1]))
    return None


def _validate_input_observability(
    obs: Any,
    label: str,
    *,
    alignment: dict[str, Any] | None = None,
    task_verdict: str | None = None,
    task_category: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(obs, dict):
        return [f"{label}: `input_observability` must be a JSON object"]

    ev_ts = obs.get("evidence_timestamp_sec")
    ev_start: float | None = None
    ev_end: float | None = None
    if _is_finite_num(ev_ts) and float(ev_ts) >= 0:
        ev_start = ev_end = float(ev_ts)
    elif isinstance(ev_ts, list) and len(ev_ts) == 2 and all(_is_finite_num(x) and float(x) >= 0 for x in ev_ts):
        ev_start, ev_end = float(ev_ts[0]), float(ev_ts[1])
        if ev_end < ev_start:
            errors.append(f"{label}: `evidence_timestamp_sec` end ({ev_end}) < start ({ev_start})")
    elif ev_ts is not None:
        errors.append(f"{label}: `evidence_timestamp_sec` must be a non-negative number or [start, end]")

    rng = obs.get("sampled_frame_range_sec")
    rng_start: float | None = None
    rng_end: float | None = None
    if not (isinstance(rng, list) and len(rng) == 2 and all(_is_finite_num(x) and float(x) >= 0 for x in rng)):
        errors.append(f"{label}: `sampled_frame_range_sec` must be [start_sec, end_sec] with non-negative finite numbers")
    else:
        rng_start, rng_end = float(rng[0]), float(rng[1])
        if rng_end < rng_start:
            errors.append(f"{label}: `sampled_frame_range_sec` end ({rng_end}) < start ({rng_start})")

    in_sampled = obs.get("evidence_in_sampled_input")
    if not isinstance(in_sampled, bool):
        errors.append(f"{label}: `evidence_in_sampled_input` must be a boolean")

    min_fps = obs.get("min_fps_required")
    if min_fps is not None and (not _is_finite_num(min_fps) or float(min_fps) <= 0):
        errors.append(f"{label}: `min_fps_required` must be a positive finite number")

    sampled_fps = obs.get("sampled_fps")
    if sampled_fps is not None and (not _is_finite_num(sampled_fps) or float(sampled_fps) <= 0):
        errors.append(f"{label}: `sampled_fps` must be a positive finite number")

    obs_status_raw = obs.get("observability_status")
    obs_status = str(obs_status_raw).strip() if obs_status_raw is not None else None
    if obs_status is not None and obs_status not in VALID_OBSERVABILITY_STATUSES:
        errors.append(
            f"{label}: invalid `observability_status` {obs_status_raw!r} "
            f"(expected one of {VALID_OBSERVABILITY_STATUSES})"
        )

    if (
        isinstance(in_sampled, bool)
        and in_sampled is True
        and ev_start is not None
        and ev_end is not None
        and rng_start is not None
        and rng_end is not None
        and (ev_end < rng_start - 1e-6 or ev_start > rng_end + 1e-6)
    ):
        errors.append(
            f"{label}: `evidence_in_sampled_input` is true but evidence_timestamp_sec "
            f"[{ev_start}, {ev_end}] lies outside sampled_frame_range_sec [{rng_start}, {rng_end}]"
        )

    if obs_status == "missed_by_default_sampling" and in_sampled is True:
        errors.append(
            f"{label}: `observability_status` is 'missed_by_default_sampling' but `evidence_in_sampled_input` is true"
        )
    if (
        obs_status == "requires_high_fps"
        and _is_finite_num(min_fps)
        and _is_finite_num(sampled_fps)
        and float(min_fps) <= float(sampled_fps)
    ):
        errors.append(
            f"{label}: `observability_status` is 'requires_high_fps' but min_fps_required ({min_fps}) <= sampled_fps ({sampled_fps})"
        )

    if isinstance(alignment, dict) and rng_start is not None and rng_end is not None:
        ts = alignment.get("frame_timestamps_sec")
        if isinstance(ts, list) and ts and all(_is_finite_num(x) for x in ts):
            ts_min = min(float(x) for x in ts)
            ts_max = max(float(x) for x in ts)
            if abs(rng_start - ts_min) > 0.5 or abs(rng_end - ts_max) > 0.5:
                errors.append(
                    f"{label}: `sampled_frame_range_sec` [{rng_start}, {rng_end}] conflicts with "
                    f"input_alignment.frame_timestamps_sec range [{ts_min}, {ts_max}]"
                )

    if task_verdict is not None:
        if in_sampled is False and task_verdict == "Accepted":
            errors.append(f"{label}: cannot be Accepted when evidence_in_sampled_input is false")
        if obs_status == "missed_by_default_sampling" and task_verdict == "Accepted":
            errors.append(f"{label}: cannot be Accepted when observability_status is missed_by_default_sampling")
        if obs_status == "low_res_or_low_fps_unverified":
            if task_verdict == "Accepted":
                errors.append(f"{label}: cannot be Accepted when observability_status is low_res_or_low_fps_unverified")
            if task_verdict == "Refused" and task_category == "C1":
                errors.append(
                    f"{label}: cannot be Refused/C1 when observability_status is low_res_or_low_fps_unverified"
                )
    return errors


def _validate_input_alignment(align: Any, label: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(align, dict):
        return [f"{label}: `input_alignment` must be a JSON object"]
    dur = align.get("video_duration_sec")
    if not _is_finite_num(dur) or float(dur) <= 0:
        errors.append(f"{label}: `input_alignment.video_duration_sec` must be a positive finite number")
    ts = align.get("frame_timestamps_sec")
    top_ts_sig: tuple[float, ...] | None = None
    if not isinstance(ts, list) or not ts or not all(_is_finite_num(x) and float(x) >= 0 for x in ts):
        errors.append(f"{label}: `input_alignment.frame_timestamps_sec` must be a non-empty list of non-negative numbers")
    else:
        floats = [float(x) for x in ts]
        if any(floats[i] > floats[i + 1] + 1e-9 for i in range(len(floats) - 1)):
            errors.append(f"{label}: `input_alignment.frame_timestamps_sec` must be monotonically non-decreasing")
        if _is_finite_num(dur) and float(dur) > 0 and max(floats) > float(dur) + 0.5:
            errors.append(f"{label}: `input_alignment.frame_timestamps_sec` exceeds video_duration_sec ({dur})")
        top_ts_sig = tuple(round(x, 4) for x in floats)
    top_res = _normalize_resolution(align.get("resolution"))
    if top_res is None:
        errors.append(f"{label}: `input_alignment.resolution` must be 'WxH' or [W, H]")
    q = align.get("jpeg_quality")
    if q is not None and (not isinstance(q, int) or isinstance(q, bool) or not (1 <= q <= 100)):
        errors.append(f"{label}: `input_alignment.jpeg_quality` must be an integer in [1, 100]")

    models_map = align.get("models")
    if models_map is not None:
        if not isinstance(models_map, dict) or not models_map:
            errors.append(f"{label}: `input_alignment.models` must be a non-empty object when provided")
        else:
            ref_sig = None
            ref_model = None
            top_sig = (top_ts_sig, top_res, q) if (top_ts_sig is not None and top_res is not None) else None
            for mname, mcfg in sorted(models_map.items()):
                if not isinstance(mcfg, dict):
                    errors.append(f"{label}: `input_alignment.models[{mname}]` must be an object")
                    continue
                m_ts = mcfg.get("frame_timestamps_sec")
                m_res = _normalize_resolution(mcfg.get("resolution"))
                m_q = mcfg.get("jpeg_quality")
                valid_ts = isinstance(m_ts, list) and bool(m_ts) and all(_is_finite_num(x) and float(x) >= 0 for x in m_ts)
                if not valid_ts:
                    errors.append(
                        f"{label}: `input_alignment.models[{mname}].frame_timestamps_sec` must be a non-empty list of non-negative numbers"
                    )
                if m_res is None:
                    errors.append(f"{label}: `input_alignment.models[{mname}].resolution` must be 'WxH' or [W, H]")
                elif top_res is not None and m_res != top_res:
                    errors.append(
                        f"{label}: `input_alignment.models[{mname}]` resolution mismatch ({m_res[0]}x{m_res[1]} != {top_res[0]}x{top_res[1]})"
                    )
                valid_q = m_q is None or (isinstance(m_q, int) and not isinstance(m_q, bool) and 1 <= m_q <= 100)
                if not valid_q:
                    errors.append(f"{label}: `input_alignment.models[{mname}].jpeg_quality` must be an integer in [1, 100]")
                elif q is not None and m_q is not None and m_q != q:
                    errors.append(
                        f"{label}: `input_alignment.models[{mname}]` jpeg_quality mismatch ({m_q} != {q})"
                    )
                if not (valid_ts and m_res is not None and valid_q):
                    continue
                sig = (tuple(round(float(x), 4) for x in m_ts), m_res, m_q)
                if top_sig is not None and sig != top_sig:
                    errors.append(
                        f"{label}: `input_alignment.models[{mname}]` differs from top-level `input_alignment` "
                        f"(frame_timestamps_sec/resolution/jpeg_quality must match)"
                    )
                if ref_sig is None:
                    ref_sig = sig
                    ref_model = mname
                elif sig != ref_sig:
                    errors.append(
                        f"{label}: input alignment mismatch between `{ref_model}` and `{mname}` "
                        f"(frame_timestamps_sec/resolution/jpeg_quality must match)"
                    )
    return errors


def _validate_systemic_harness_findings(findings: Any) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    ids: set[str] = set()
    if findings is None:
        return ids, errors
    if not isinstance(findings, list):
        return ids, ["audit.json `systemic_harness_findings` must be a list"]
    for idx, item in enumerate(findings):
        label = f"audit.json systemic_harness_findings[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{label} must be an object")
            continue
        fid = str(item.get("id", "")).strip() if isinstance(item.get("id"), str) else ""
        if not fid:
            errors.append(f"{label} missing `id`")
        elif fid in ids:
            errors.append(f"audit.json duplicate systemic harness finding `id`: `{fid}`")
        else:
            ids.add(fid)
        for req in ("title", "summary"):
            val = item.get(req)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{label} ({fid or idx}) missing non-empty `{req}`")
        sev = str(item.get("severity", "")).strip().lower()
        if sev not in VALID_HARNESS_SEVERITIES:
            errors.append(f"{label} ({fid or idx}) invalid severity: {item.get('severity')!r} (expected {VALID_HARNESS_SEVERITIES})")
        ev = item.get("evidence")
        if isinstance(ev, str):
            ev = [ev]
        if not isinstance(ev, list) or not ev or not any(is_valid_evidence_item(str(x)) for x in ev):
            errors.append(f"{label} ({fid or idx}) missing concrete file:line, media ref, or URL in `evidence`")
    return ids, errors


def _validate_group_impact(group_impact: Any, tasks: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if group_impact is None:
        return errors
    if not isinstance(group_impact, dict):
        return ["audit.json `group_impact` must be a JSON object"]
    tg = group_impact.get("total_groups")
    cg = group_impact.get("contaminated_groups")
    drop = group_impact.get("mean_worst_case_drop")
    amp = group_impact.get("amplification_factor")
    if not isinstance(tg, int) or isinstance(tg, bool) or tg < 1:
        errors.append(f"audit.json `group_impact.total_groups` must be an integer >= 1 (got {tg!r})")
    if not isinstance(cg, int) or isinstance(cg, bool) or cg < 0:
        errors.append(f"audit.json `group_impact.contaminated_groups` must be an integer >= 0 (got {cg!r})")
    if isinstance(tg, int) and not isinstance(tg, bool) and isinstance(cg, int) and not isinstance(cg, bool) and cg > tg:
        errors.append(f"audit.json `group_impact.contaminated_groups` ({cg}) exceeds `total_groups` ({tg})")
    if not _is_finite_num(drop) or float(drop) < 0:
        errors.append(f"audit.json `group_impact.mean_worst_case_drop` must be a non-negative finite number (got {drop!r})")
    if not _is_finite_num(amp) or float(amp) < 0:
        errors.append(f"audit.json `group_impact.amplification_factor` must be a non-negative finite number (got {amp!r})")

    task_groups: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        if isinstance(t, dict) and isinstance(t.get("group_id"), str) and t["group_id"].strip():
            task_groups.setdefault(t["group_id"].strip(), []).append(t)
    if task_groups and isinstance(tg, int) and not isinstance(tg, bool):
        if tg != len(task_groups):
            errors.append(
                f"audit.json `group_impact.total_groups` ({tg}) != distinct task `group_id` count ({len(task_groups)})"
            )
        refused_groups = sum(
            1 for gtasks in task_groups.values()
            if any(str(t.get("verdict", "")).strip() == "Refused" for t in gtasks)
        )
        if isinstance(cg, int) and not isinstance(cg, bool) and cg < refused_groups:
            errors.append(
                f"audit.json `group_impact.contaminated_groups` ({cg}) is smaller than groups containing Refused tasks ({refused_groups})"
            )
    return errors


def _receipt_is_media(ref: str) -> bool:
    try:
        return parse_media_ref(ref) is not None
    except ValueError:
        return True


def lint_audit_json(data: Any) -> list[str]:
    """Validate structured per-task audit.json records."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["audit.json root must be a JSON object"]

    scope_mode = str(data.get("scope_mode", "")).strip()
    if scope_mode.lower() not in VALID_SCOPE_MODES:
        errors.append(f"audit.json invalid or missing `scope_mode`: {scope_mode!r} (expected Trace-Backed, Source-Only, or Mixed)")

    modality = data.get("modality")
    if modality is not None and str(modality).strip().lower() not in VALID_MODALITIES:
        errors.append(f"audit.json invalid `modality`: {modality!r} (expected one of {VALID_MODALITIES})")

    harness_ids, harness_errs = _validate_systemic_harness_findings(data.get("systemic_harness_findings"))
    errors.extend(harness_errs)

    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        errors.append("audit.json `tasks` must be a non-empty list")
        return errors

    seen_ids: set[str] = set()
    for i, t in enumerate(tasks):
        if not isinstance(t, dict):
            errors.append(f"audit.json tasks[{i}] must be an object")
            continue
        tid = str(t.get("task_id", "")).strip() if isinstance(t.get("task_id"), str) else ""
        if not tid:
            errors.append(f"audit.json tasks[{i}] missing `task_id`")
        elif any(ch in tid for ch in ("\n", "\r", "`")):
            errors.append(f"audit.json task `{tid}` contains disallowed newline or backtick character")
        elif tid in seen_ids:
            errors.append(f"audit.json duplicate `task_id`: {tid}")
        else:
            seen_ids.add(tid)

        v = str(t.get("verdict", "")).strip()
        if v not in VALID_VERDICTS:
            errors.append(f"audit.json task `{tid}` invalid verdict: {v!r}")
            continue

        cat = str(t.get("category", "")).strip()
        if cat not in VALID_CATEGORIES:
            errors.append(f"audit.json task `{tid}` invalid category: {cat!r}")

        if "group_id" in t and t["group_id"] is not None:
            gid = t["group_id"]
            if not isinstance(gid, str) or not gid.strip() or any(ch in gid for ch in ("\n", "\r", "`")):
                errors.append(f"audit.json task `{tid}` invalid `group_id`: {gid!r}")

        if "intrinsic_verdict" in t and t["intrinsic_verdict"] is not None:
            iv = t["intrinsic_verdict"]
            if isinstance(iv, str):
                if iv.strip() not in VALID_VERDICTS:
                    errors.append(f"audit.json task `{tid}` invalid `intrinsic_verdict`: {iv!r}")
            elif isinstance(iv, dict):
                iv_v = str(iv.get("verdict", "")).strip()
                if iv_v not in VALID_VERDICTS:
                    errors.append(f"audit.json task `{tid}` invalid `intrinsic_verdict.verdict`: {iv_v!r}")
                if "category" in iv and iv["category"] is not None:
                    iv_c = str(iv.get("category", "")).strip()
                    if iv_c not in VALID_CATEGORIES:
                        errors.append(f"audit.json task `{tid}` invalid `intrinsic_verdict.category`: {iv_c!r}")
                    elif iv_v == "Accepted" and iv_c != "None":
                        errors.append(f"audit.json task `{tid}` Accepted `intrinsic_verdict` must have category 'None'")
                    elif iv_v == "Refused" and iv_c not in ("C1", "C2", "C3", "C4", "C5"):
                        errors.append(f"audit.json task `{tid}` Refused `intrinsic_verdict` must have category C1-C5 (got {iv_c!r})")
                    elif iv_v == "Doubtful" and iv_c not in ("C1", "C2", "C3", "C4", "C5", "Unverified"):
                        errors.append(f"audit.json task `{tid}` Doubtful `intrinsic_verdict` must have category C1-C5 or Unverified (got {iv_c!r})")
            else:
                errors.append(f"audit.json task `{tid}` `intrinsic_verdict` must be a verdict string or object")

        if "harness_finding_ids" in t and t["harness_finding_ids"] is not None:
            hfids = t["harness_finding_ids"]
            if not isinstance(hfids, list) or not all(isinstance(x, str) and x.strip() for x in hfids):
                errors.append(f"audit.json task `{tid}` `harness_finding_ids` must be a list of non-empty strings")
            else:
                for hfid in hfids:
                    if hfid.strip() not in harness_ids:
                        errors.append(
                            f"audit.json task `{tid}` references unknown `harness_finding_ids` entry `{hfid}` "
                            f"not in systemic_harness_findings"
                        )

        if "input_observability" in t and t["input_observability"] is not None:
            obs = t["input_observability"]
            errors.extend(
                _validate_input_observability(
                    obs,
                    f"audit.json task `{tid}`",
                    task_verdict=v,
                    task_category=cat,
                )
            )

        if v == "Accepted":
            if scope_mode.lower() == "source-only":
                errors.append(f"audit.json task `{tid}` cannot be Accepted in Source-Only scope")
            if cat != "None":
                errors.append(f"audit.json Accepted task `{tid}` must have category 'None' (got {cat!r})")
            raw_eb = t.get("evidence_basis")
            eb = raw_eb.strip() if isinstance(raw_eb, str) else ""
            if eb not in VALID_EVIDENCE_BASES:
                errors.append(
                    f"audit.json Accepted task `{tid}` requires valid `evidence_basis` "
                    f"(got {raw_eb!r}; expected one of {VALID_EVIDENCE_BASES})"
                )
            raw_rec = t.get("execution_receipt")
            receipt = raw_rec.strip() if isinstance(raw_rec, str) else ""
            low_rec = receipt.lower().strip(" .`*_")
            if not receipt:
                errors.append(f"audit.json Accepted task `{tid}` missing `execution_receipt`")
            elif "\n" in receipt or "\r" in receipt:
                errors.append(f"audit.json Accepted task `{tid}` `execution_receipt` must be single-line")
            elif low_rec in ("none", "n/a", "na", "tbd", "null", "unknown", "source only", "source-only", "looks good", "ok", "pass", "passed"):
                errors.append(f"audit.json Accepted task `{tid}` has placeholder `execution_receipt`: {receipt!r}")
            elif not re.search(r"https?://|[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-/]+|[A-Za-z0-9_.\-]+\.[A-Za-z0-9]{1,6}\b", receipt):
                errors.append(f"audit.json Accepted task `{tid}` `execution_receipt` must reference a concrete file path or URL (got {receipt!r})")
            else:
                rec_parts = [p.strip() for p in re.split(r"(?<=\d) and (?=\S+/)", receipt)]
                for part in rec_parts:
                    if is_control_path(part):
                        errors.append(f"audit.json Accepted task `{tid}` `execution_receipt` cannot reference a control-arm trace: {part!r}")
                    if _receipt_is_media(part):
                        errors.append(f"audit.json Accepted task `{tid}` `execution_receipt` cannot be a media file: {part!r}")
        elif v in ("Refused", "Doubtful"):
            if v == "Refused" and cat not in ("C1", "C2", "C3", "C4", "C5"):
                errors.append(f"audit.json Refused task `{tid}` must have category C1-C5 (got {cat!r})")
            if v == "Doubtful" and cat not in ("C1", "C2", "C3", "C4", "C5", "Unverified"):
                errors.append(f"audit.json Doubtful task `{tid}` must have category C1-C5 or Unverified (got {cat!r})")
            fl = str(t.get("fault_location", "")).strip()
            allowed_fl = ("Input", "Evaluator") if v == "Refused" else ("Input", "Evaluator", "Blocker")
            if fl not in allowed_fl:
                errors.append(f"audit.json {v} task `{tid}` invalid fault_location: {fl!r}")
            pers = str(t.get("persistence", "")).strip()
            if pers not in ("Persistent", "Conditional"):
                errors.append(f"audit.json {v} task `{tid}` invalid persistence: {pers!r}")
            ev = t.get("evidence") or []
            if isinstance(ev, str):
                ev = [ev]
            if not isinstance(ev, list):
                errors.append(f"Invalid evidence list for {tid}")
                continue
            if not any(is_valid_evidence_item(str(x)) for x in ev):
                errors.append(f"audit.json {v} task `{tid}` missing concrete file:line, media ref, or URL in `evidence`")

    errors.extend(_validate_group_impact(data.get("group_impact"), tasks))
    return errors


def lint_markdown(text: str) -> list[str]:
    errors: list[str] = []
    text = _strip_fenced_and_comments(text)

    # 1. Required sections
    for pat in REQUIRED_SECTIONS:
        if not re.search(pat, text, re.M):
            errors.append(f"Missing required section matching: {pat}")

    # 2. Local home paths
    for pat in LOCAL_HOME_PATTERNS:
        if re.search(pat, text):
            errors.append(f"Contains a host-specific path matching: {pat}")

    # 3. Require explicit Scope Mode declaration in Section 1 (handling bold/code emphasis on value)
    m_s1 = re.search(r"^##\s+1\.\s+Executive Summary.*?(?=^##\s+2\.|\Z)", text, re.M | re.S)
    s1_raw = m_s1.group(0) if m_s1 else text[:1500]
    s1_primary = re.split(r"^###\s+", s1_raw, maxsplit=1, flags=re.M)[0]
    m_mode = re.search(r"[*_`~]*Scope Mode[*_`~]*:\s*[*_`~]*(Trace-Backed|Source-Only|Mixed)[*_`~]*\b", s1_primary, re.I)
    declared_mode = m_mode.group(1).lower() if m_mode else None
    if not declared_mode:
        errors.append("Missing explicit `Scope Mode: Trace-Backed | Source-Only | Mixed` declaration in Section 1")

    # 4. Parse verdict counts & optional Total from Section 1 primary table
    verdicts: dict[str, int] = {}
    s1_total: int | None = None
    for row in _extract_table_rows(s1_primary):
        if len(row) < 2:
            continue
        k = _strip_md(row[0])
        v_str = _strip_md(row[1])
        if k in VALID_VERDICTS and v_str.isdigit():
            verdicts[k] = int(v_str)
        elif k.lower() in ("total", "total tasks", "total audited") and v_str.isdigit():
            s1_total = int(v_str)

    for label in VALID_VERDICTS:
        if label not in verdicts:
            errors.append(f"Missing `{label}` count row in Executive Summary table")

    if len(verdicts) == 3:
        verdict_sum = verdicts["Accepted"] + verdicts["Doubtful"] + verdicts["Refused"]
        if s1_total is not None and s1_total != verdict_sum:
            errors.append(f"Section 1 Total ({s1_total}) != Accepted + Doubtful + Refused ({verdict_sum})")

        # Also cross-check against `Total Tasks Audited: N` or `Task Count: N` in Section 2 if declared
        m_s2 = re.search(r"^##\s+2\.\s+Scope.*?(?=^##\s+3\.|\Z)", text, re.M | re.S)
        if m_s2:
            s2_clean = re.sub(r"[*_`~]+", "", m_s2.group(0))
            m_tot2 = re.search(r"(?:Total Tasks(?:\s+Audited)?|Task Count)\s*[:|]\s*(\d+)\b", s2_clean, re.I)
            if m_tot2:
                s2_total = int(m_tot2.group(1))
                if s2_total != verdict_sum:
                    errors.append(f"Section 2 Total Tasks ({s2_total}) != Accepted + Doubtful + Refused ({verdict_sum})")

    # 5. Guard against ungrounded Accepted when Scope Mode is Source-Only
    if verdicts.get("Accepted", 0) > 0 and declared_mode == "source-only":
        errors.append("Ungrounded `Accepted` count > 0 in a Source-Only audit")

    # 6. Parse Section 3 C1-C5 (+ optional Unverified) distribution
    m_s3 = re.search(r"^##\s+3\.\s+Defect Distribution.*?(?=^##\s+4\.|\Z)", text, re.M | re.S)
    s3_text = re.split(r"^###\s+", m_s3.group(0), maxsplit=1, flags=re.M)[0] if m_s3 else ""
    s3_refused_by_cat: dict[str, int] = {}
    s3_doubtful_by_cat: dict[str, int] = {}
    c_r_sum = 0
    c_d_sum = 0
    seen_cats: set[str] = set()
    for row in _extract_table_rows(s3_text):
        if len(row) < 4:
            continue
        k = _strip_md(row[0])
        m_cat = re.match(r"^(C[1-5]|Unverified)\b", k)
        if not m_cat:
            continue
        cat = m_cat.group(1)
        r_s, d_s, t_s = _strip_md(row[1]), _strip_md(row[2]), _strip_md(row[3])
        if not (r_s.isdigit() and d_s.isdigit() and t_s.isdigit()):
            continue
        r_n, d_n, tot_n = int(r_s), int(d_s), int(t_s)
        if r_n + d_n != tot_n:
            errors.append(f"Defect distribution row {cat}: {r_n} + {d_n} != {tot_n}")
        if cat in seen_cats:
            errors.append(f"Duplicate category row `{cat}` in Section 3")
            continue
        seen_cats.add(cat)
        if cat == "Unverified":
            if r_n != 0:
                errors.append(f"`Unverified` row must have 0 Refused (found {r_n})")
            s3_doubtful_by_cat["Unverified"] = d_n
            c_d_sum += d_n
        else:
            s3_refused_by_cat[cat] = r_n
            s3_doubtful_by_cat[cat] = d_n
            c_r_sum += r_n
            c_d_sum += d_n

    c_found = len(seen_cats & {"C1", "C2", "C3", "C4", "C5"})
    if c_found < 5:
        missing_cats = sorted({"C1", "C2", "C3", "C4", "C5"} - seen_cats)
        errors.append(f"Expected all 5 distinct category rows (C1-C5) in Section 3, missing: {missing_cats}")
    elif "Refused" in verdicts and "Doubtful" in verdicts:
        if c_r_sum != verdicts["Refused"]:
            errors.append(f"Section 3 Refused sum ({c_r_sum}) != Section 1 Refused ({verdicts['Refused']})")
        if c_d_sum != verdicts["Doubtful"]:
            errors.append(f"Section 3 Doubtful sum ({c_d_sum}) != Section 1 Doubtful ({verdicts['Doubtful']})")

    # 7. Inspect Section 5 task-level ledger: counts, duplicates, category parity, citations, tags
    m_s5 = re.search(r"^##\s+5\.\s+Task-Level Ledger.*?(?=^##\s+6\.|\Z)", text, re.M | re.S)
    if m_s5:
        s5 = m_s5.group(0)
        seen_task_tier: dict[str, str] = {}
        s5_cats: dict[str, Counter[str]] = {"Refused": Counter(), "Doubtful": Counter()}

        for sub_name in ("Refused", "Doubtful", "Accepted"):
            sub_matches = list(re.finditer(rf"^###\s+{sub_name}\b.*?(?=^###\s+|\Z)", s5, re.M | re.S))
            if len(sub_matches) > 1:
                errors.append(f"Section 5 contains duplicate `### {sub_name}` subsections ({len(sub_matches)} found)")
            m_sub = sub_matches[0] if sub_matches else None
            expected = verdicts.get(sub_name, 0)
            if not m_sub:
                if sub_name in ("Refused", "Doubtful") and expected > 0:
                    errors.append(f"Section 5 missing `### {sub_name}` subsection for {expected} tasks")
                continue

            rows = _extract_table_rows(m_sub.group(0))
            data_rows = rows[1:] if len(rows) > 1 else []
            if sub_name in ("Refused", "Doubtful") and len(data_rows) != expected:
                errors.append(f"Section 5 `{sub_name}` table has {len(data_rows)} rows, expected {expected}")
            if sub_name == "Accepted" and data_rows and len(data_rows) != expected:
                errors.append(f"Section 5 `Accepted` table has {len(data_rows)} rows, expected {expected}")

            for row in data_rows:
                tid = _strip_md(row[0])
                if tid in seen_task_tier:
                    errors.append(f"Duplicate task `{tid}` in Section 5 (already listed under `{seen_task_tier[tid]}` and again under `{sub_name}`)")
                else:
                    seen_task_tier[tid] = sub_name

                if sub_name == "Accepted":
                    continue

                row_str = " | ".join(row)
                has_cite = has_evidence_citation(row_str)
                if not has_cite:
                    errors.append(f"Section 5 `{sub_name}` row missing concrete `file:line`, media ref, or URL citation: {tid[:40]}")

                row_cat = _extract_row_category(row)
                if not row_cat:
                    errors.append(f"Section 5 `{sub_name}` row missing valid category (C1-C5/Unverified): {tid[:40]}")
                elif sub_name == "Refused" and row_cat == "Unverified":
                    errors.append(f"Section 5 `Refused` row cannot use category `Unverified`: {tid[:40]}")
                else:
                    s5_cats[sub_name][row_cat] += 1

                if sub_name == "Refused":
                    if not re.search(r"\[(Input|Evaluator)\]", row_str):
                        errors.append(f"Section 5 `Refused` row missing [Input] or [Evaluator] tag: {tid[:40]}")
                    if not re.search(r"\[(Persistent|Conditional)\]", row_str):
                        errors.append(f"Section 5 `Refused` row missing [Persistent] or [Conditional] tag: {tid[:40]}")
                else:
                    if not re.search(r"\[(Input|Evaluator|Blocker)\]", row_str):
                        errors.append(f"Section 5 `Doubtful` row missing [Input], [Evaluator], or [Blocker] tag: {tid[:40]}")
                    if not re.search(r"\[(Persistent|Conditional)\]", row_str):
                        errors.append(f"Section 5 `Doubtful` row missing [Persistent] or [Conditional] tag: {tid[:40]}")

        # Cross-check Section 5 per-category counts against Section 3 summary
        if c_found == 5:
            for cat in ("C1", "C2", "C3", "C4", "C5"):
                if s5_cats["Refused"][cat] != s3_refused_by_cat.get(cat, 0):
                    errors.append(
                        f"Category mismatch for `{cat}` Refused: Section 3 says {s3_refused_by_cat.get(cat, 0)}, "
                        f"Section 5 detail rows have {s5_cats['Refused'][cat]}"
                    )
                if s5_cats["Doubtful"][cat] != s3_doubtful_by_cat.get(cat, 0):
                    errors.append(
                        f"Category mismatch for `{cat}` Doubtful: Section 3 says {s3_doubtful_by_cat.get(cat, 0)}, "
                        f"Section 5 detail rows have {s5_cats['Doubtful'][cat]}"
                    )
            if s5_cats["Doubtful"]["Unverified"] != s3_doubtful_by_cat.get("Unverified", 0):
                errors.append(
                    f"Category mismatch for `Unverified` Doubtful: Section 3 says {s3_doubtful_by_cat.get('Unverified', 0)}, "
                    f"Section 5 detail rows have {s5_cats['Doubtful']['Unverified']}"
                )

    return errors


def lint_report_against_audit_json(text: str, data: dict[str, Any]) -> list[str]:
    """Cross-check that report.md counts, scope mode, and per-task rows match audit.json."""
    errors: list[str] = []
    text = _strip_fenced_and_comments(text)
    raw_tasks = data.get("tasks") or []
    if not isinstance(raw_tasks, list):
        return errors
    tasks = [t for t in raw_tasks if isinstance(t, dict)]

    expected_v = Counter(str(t.get("verdict", "")).strip() for t in tasks)
    m_s1 = re.search(r"^##\s+1\.\s+Executive Summary.*?(?=^##\s+2\.|\Z)", text, re.M | re.S)
    s1_raw = m_s1.group(0) if m_s1 else text[:1500]
    s1_primary = re.split(r"^###\s+", s1_raw, maxsplit=1, flags=re.M)[0]
    m_mode = re.search(r"[*_`~]*Scope Mode[*_`~]*:\s*[*_`~]*(Trace-Backed|Source-Only|Mixed)[*_`~]*\b", s1_primary, re.I)
    rep_mode = m_mode.group(1).lower() if m_mode else ""
    json_mode = str(data.get("scope_mode", "")).strip().lower()
    if rep_mode and json_mode and rep_mode != json_mode:
        errors.append(f"Scope Mode mismatch: report says `{rep_mode}`, audit.json says `{json_mode}`")

    rep_verdicts: dict[str, int] = {}
    for row in _extract_table_rows(s1_primary):
        if len(row) >= 2:
            k, v_str = _strip_md(row[0]), _strip_md(row[1])
            if k in VALID_VERDICTS and v_str.isdigit():
                rep_verdicts[k] = int(v_str)
    for label in VALID_VERDICTS:
        if label in rep_verdicts and rep_verdicts[label] != expected_v[label]:
            errors.append(
                f"Verdict count mismatch for `{label}`: report says {rep_verdicts[label]}, "
                f"audit.json has {expected_v[label]}"
            )

    # Cross-check Two-Layer Verdict Breakdown (Intrinsic counts & systemic harness finding IDs)
    harness_findings = [h for h in (data.get("systemic_harness_findings") or []) if isinstance(h, dict)]
    expected_harness_ids = {str(h.get("id", "")).strip() for h in harness_findings if str(h.get("id", "")).strip()}

    def _task_intrinsic_verdict(task_obj: dict[str, Any]) -> str | None:
        iv = task_obj.get("intrinsic_verdict")
        if isinstance(iv, str) and iv.strip():
            return iv.strip()
        if isinstance(iv, dict) and isinstance(iv.get("verdict"), str) and iv["verdict"].strip():
            return iv["verdict"].strip()
        return None

    has_intrinsic = any(_task_intrinsic_verdict(t) is not None for t in tasks)
    m_tl = re.search(r"^###\s+Two-Layer Verdict Breakdown.*?(?=^###\s+|\Z)", s1_raw, re.M | re.S)
    if has_intrinsic or expected_harness_ids:
        if not m_tl:
            errors.append("Missing `### Two-Layer Verdict Breakdown` subsection in Section 1 for audit.json harness/intrinsic fields")
        else:
            tl_rows = _extract_table_rows(m_tl.group(0))
            if has_intrinsic:
                exp_intr = Counter(_task_intrinsic_verdict(t) or str(t.get("verdict", "")).strip() for t in tasks)
                intr_row = next((r for r in tl_rows if len(r) >= 4 and _strip_md(r[0]).lower().startswith("intrinsic")), None)
                if not intr_row:
                    errors.append("Missing `Intrinsic Task Quality` row in Two-Layer Verdict Breakdown table")
                else:
                    for idx_c, label in enumerate(VALID_VERDICTS, 1):
                        val_s = _strip_md(intr_row[idx_c])
                        if not val_s.isdigit() or int(val_s) != exp_intr[label]:
                            errors.append(
                                f"Intrinsic verdict mismatch for `{label}`: report says {val_s!r}, audit.json has {exp_intr[label]}"
                            )
            if expected_harness_ids:
                found_hids: set[str] = set()
                in_harness_table = False
                for r in tl_rows:
                    if not r:
                        continue
                    c0 = _strip_md(r[0])
                    if c0.lower() == "harness id":
                        in_harness_table = True
                        continue
                    if c0.lower() == "verdict layer":
                        in_harness_table = False
                        continue
                    if in_harness_table and c0:
                        found_hids.add(c0)
                for hid in sorted(expected_harness_ids - found_hids):
                    errors.append(f"Systemic harness finding `{hid}` in audit.json is missing from report Section 1")
                for hid in sorted(found_hids - expected_harness_ids):
                    errors.append(f"Systemic harness finding `{hid}` in report Section 1 is not in audit.json")

    # Cross-check Group-Level Non-Linear Amplification Impact in Section 3
    gi_expected: dict[str, Any] | None = data.get("group_impact") if isinstance(data.get("group_impact"), dict) else None
    if gi_expected is None:
        task_groups: dict[str, list[dict[str, Any]]] = {}
        for t in tasks:
            gid = t.get("group_id")
            if isinstance(gid, str) and gid.strip():
                task_groups.setdefault(gid.strip(), []).append(t)
        if task_groups:
            tg = len(task_groups)
            cg = sum(1 for gt in task_groups.values() if any(str(t.get("verdict", "")).strip() == "Refused" for t in gt))
            tot_t = sum(len(gt) for gt in task_groups.values())
            ref_t = sum(1 for gt in task_groups.values() for t in gt if str(t.get("verdict", "")).strip() == "Refused")
            tr = (ref_t / tot_t) if tot_t else 0.0
            gr = (cg / tg) if tg else 0.0
            gi_expected = {
                "total_groups": tg,
                "contaminated_groups": cg,
                "mean_worst_case_drop": round(gr, 4),
                "amplification_factor": round(gr / tr, 2) if tr > 0 else 0.0,
            }
    if gi_expected is not None:
        m_s3 = re.search(r"^##\s+3\.\s+Defect Distribution.*?(?=^##\s+4\.|\Z)", text, re.M | re.S)
        s3_full = m_s3.group(0) if m_s3 else ""
        m_gi = re.search(r"^###\s+Group-Level Non-Linear Amplification Impact.*?(?=^###\s+|\Z)", s3_full, re.M | re.S)
        if not m_gi:
            errors.append("Missing `### Group-Level Non-Linear Amplification Impact` subsection in Section 3 for grouped audit.json")
        else:
            gi_metrics: dict[str, str] = {}
            for r in _extract_table_rows(m_gi.group(0)):
                if len(r) >= 2:
                    gi_metrics[_strip_md(r[0]).lower()] = _strip_md(r[1])
            m_tg = re.match(r"^(\d+)\b", gi_metrics.get("total groups", ""))
            if not m_tg or int(m_tg.group(1)) != int(gi_expected["total_groups"]):
                errors.append(
                    f"Group impact Total Groups mismatch: report says {gi_metrics.get('total groups')!r}, "
                    f"expected {gi_expected['total_groups']}"
                )
            m_cg = re.match(r"^(\d+)\b", gi_metrics.get("contaminated groups", ""))
            if not m_cg or int(m_cg.group(1)) != int(gi_expected["contaminated_groups"]):
                errors.append(
                    f"Group impact Contaminated Groups mismatch: report says {gi_metrics.get('contaminated groups')!r}, "
                    f"expected {gi_expected['contaminated_groups']}"
                )
            m_drop = re.match(r"^([0-9]+(?:\.[0-9]+)?)\b", gi_metrics.get("mean worst-case drop", ""))
            if not m_drop or abs(float(m_drop.group(1)) - float(gi_expected["mean_worst_case_drop"])) > 1e-3:
                errors.append(
                    f"Group impact Mean Worst-Case Drop mismatch: report says {gi_metrics.get('mean worst-case drop')!r}, "
                    f"expected {gi_expected['mean_worst_case_drop']}"
                )
            m_amp = re.match(r"^([0-9]+(?:\.[0-9]+)?)x?$", gi_metrics.get("amplification factor", ""), re.I)
            if not m_amp or abs(float(m_amp.group(1)) - float(gi_expected["amplification_factor"])) > 1e-2:
                errors.append(
                    f"Group impact Amplification Factor mismatch: report says {gi_metrics.get('amplification factor')!r}, "
                    f"expected {gi_expected['amplification_factor']}x"
                )

    # Cross-check per-task (task_id, verdict, category) parity for Refused and Doubtful in Section 5
    expected_map = {
        str(t.get("task_id", "")).strip(): (str(t.get("verdict", "")).strip(), str(t.get("category", "")).strip())
        for t in tasks
        if str(t.get("verdict", "")).strip() in ("Refused", "Doubtful")
    }
    m_s5 = re.search(r"^##\s+5\.\s+Task-Level Ledger.*?(?=^##\s+6\.|\Z)", text, re.M | re.S)
    if m_s5:
        s5 = m_s5.group(0)
        found_map: dict[str, tuple[str, str]] = {}
        for sub_name in ("Refused", "Doubtful"):
            m_sub = re.search(rf"^###\s+{sub_name}\b.*?(?=^###\s+|\Z)", s5, re.M | re.S)
            if not m_sub:
                continue
            rows = _extract_table_rows(m_sub.group(0))
            for row in rows[1:]:
                tid = _strip_md(row[0])
                cat = _extract_row_category(row) or ""
                found_map[tid] = (sub_name, cat)
        for tid, exp_vc in sorted(expected_map.items()):
            if tid not in found_map:
                errors.append(f"Task `{tid}` ({exp_vc[0]}/{exp_vc[1]}) in audit.json is missing from report Section 5")
            elif found_map[tid] != exp_vc:
                errors.append(
                    f"Task `{tid}` mismatch: report has {found_map[tid][0]}/{found_map[tid][1]}, "
                    f"audit.json has {exp_vc[0]}/{exp_vc[1]}"
                )
        for tid, got_vc in sorted(found_map.items()):
            if tid not in expected_map:
                errors.append(f"Task `{tid}` ({got_vc[0]}/{got_vc[1]}) in report Section 5 is not in audit.json Refused/Doubtful")

        # Also cross-check ### Accepted task IDs when an Accepted table is present
        m_acc = re.search(r"^###\s+Accepted\b.*?(?=^###\s+|\Z)", s5, re.M | re.S)
        if m_acc or any(isinstance(t, dict) and t.get("verdict") == "Accepted" for t in tasks):
            acc_rows = _extract_table_rows(m_acc.group(0))[1:] if m_acc else []
            if not acc_rows:
                errors.append("Missing Accepted ledger rows for audit.json")
            else:
                expected_acc = {
                    str(t.get("task_id", "")).strip()
                    for t in tasks
                    if isinstance(t, dict) and str(t.get("verdict", "")).strip() == "Accepted"
                }
                found_acc = {_strip_md(r[0]) for r in acc_rows}
                for tid in sorted(found_acc - expected_acc):
                    errors.append(f"Accepted task `{tid}` in report Section 5 is not Accepted in audit.json")
                for tid in sorted(expected_acc - found_acc):
                    errors.append(f"Accepted task `{tid}` in audit.json is missing from report Section 5 Accepted table")
                has_basis_col = any(len(row) >= 4 for row in acc_rows)
                receipt_map = {
                    _strip_md(row[0]): _strip_md(row[2] if has_basis_col else row[1])
                    for row in acc_rows
                    if len(row) > (2 if has_basis_col else 1)
                }
                basis_map = {
                    _strip_md(row[0]): _strip_md(row[1])
                    for row in acc_rows
                    if has_basis_col and len(row) > 1
                }
                for t in tasks:
                    if isinstance(t, dict) and t.get("verdict") == "Accepted":
                        tid = str(t.get("task_id", "")).strip()
                        if receipt_map.get(tid) != str(t.get("execution_receipt", "")).strip():
                            errors.append(f"Accepted task {tid}: receipt differs between report and audit.json")
                        expected_basis = str(t.get("evidence_basis") or "").strip()
                        if has_basis_col and basis_map.get(tid) != expected_basis:
                            errors.append(f"Accepted task {tid}: evidence_basis differs between report and audit.json")
    return errors


def check_citations(refs, location, roots=None):
    if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r.strip() for r in refs):
        return [f"{location}: expected a nonempty evidence array"]
    errors = []
    if roots:
        for ref in refs:
            try:
                reference_file(ref, roots, require_lines=True)
            except (ValueError, OSError, RuntimeError) as exc:
                errors.append(f"{location}: {ref}: {exc}")
    return errors


def check_defect_proof(review, task, scope, roots):
    """Check the evidence link. Only the reviewer can establish causation."""
    label = f"{task['task_id']}/{review['id']}"
    primary = str(review["id"]).strip() == task.get("primary_finding")
    if review.get("basis") == "source":
        proof = review.get("source_proof") if review.get("source_proof") is not None else review.get("reference_error")
        if primary and str(task.get("category")).strip() not in ("C1", "C3", "C4"):
            return [f"{label}: only a deterministic C1, C3 or C4 defect permits refusal without a graded run"]
        if not isinstance(proof, str) or not proof.strip():
            return [f"{label}: source defect needs a source_proof or reference_error explanation"]
        return []
    if review.get("basis") != "observed":
        return []  # The caller reports missing or invalid bases.
    if str(scope).strip().lower() == "source-only":
        return [f"{label}: observed defect is incompatible with Source-Only"]
    receipt = review.get("receipt")
    if not isinstance(receipt, str) or not receipt.strip():
        return [f"{label}: observed defect needs a grading receipt"]
    refs = task.get("evidence")
    if primary and receipt not in (refs if isinstance(refs, list) else [refs]):
        return [f"{label}: include the primary receipt in task evidence"]
    if roots:
        try:
            reference_file(receipt, roots, require_lines=True)
            check_receipt(receipt, task["task_id"], roots, require_pass=False)
        except (ValueError, OSError, RuntimeError) as exc:
            return [f"{label}: invalid grading receipt {receipt}: {exc}"]
    return []


def lint_candidates_against_audit_json(candidates_data: Any, audit_data: dict[str, Any], roots=None) -> list[str]:
    """Reconcile Hunter candidates.json against Judge audit.json finding_reviews."""
    errors: list[str] = []
    if not isinstance(candidates_data, dict):
        return ["candidates.json root must be a JSON object mapping task_id -> list of findings"]
    tasks = audit_data.get("tasks")
    if not isinstance(tasks, list):
        return ["audit.json missing `tasks` list for candidate reconciliation"]

    audit_by_id: dict[str, dict[str, Any]] = {}
    for t in tasks:
        if isinstance(t, dict):
            tid = str(t.get("task_id", "")).strip()
            if tid:
                audit_by_id[tid] = t

    cand_ids = {str(k).strip() for k in candidates_data.keys() if str(k).strip()}
    for tid in sorted(cand_ids - set(audit_by_id.keys())):
        errors.append(f"candidates.json task `{tid}` is missing from audit.json")
    for tid in sorted(set(audit_by_id.keys()) - cand_ids):
        errors.append(f"audit.json task `{tid}` is missing from candidates.json")

    for raw_tid, raw_cands in sorted(candidates_data.items()):
        tid = str(raw_tid).strip()
        if tid not in audit_by_id:
            continue
        if not isinstance(raw_cands, list):
            errors.append(f"candidates.json `{tid}` must map to a list of findings")
            continue
        expected_fids: list[str] = []
        seen_fids: set[str] = set()
        for ci, item in enumerate(raw_cands):
            if not isinstance(item, dict):
                errors.append(f"candidates.json `{tid}`[{ci}] must be an object")
                continue
            label = f"candidates.json {tid}[{ci}]"
            if not isinstance(item.get("claim"), str) or not item["claim"].strip():
                errors.append(f"{label}: missing claim")
            if str(audit_data.get("scope_mode", "")).strip().lower() in ("mixed", "trace-backed"):
                note = item.get("trace_check")
                if not isinstance(note, str) or not note.strip():
                    errors.append(f"{label}: missing Hunter trace_check for this concern")
            errors.extend(check_citations(item.get("evidence"), label, roots))
            fid = item["id"].strip() if isinstance(item.get("id"), str) else ""
            if not fid:
                errors.append(f"candidates.json `{tid}`[{ci}] missing finding `id`")
            elif fid in seen_fids:
                errors.append(f"candidates.json `{tid}` duplicate finding `id`: `{fid}`")
            else:
                seen_fids.add(fid)
                expected_fids.append(fid)

        task = audit_by_id[tid]
        verdict = str(task.get("verdict", "")).strip()
        category = str(task.get("category", "")).strip()
        reviews = task.get("finding_reviews")
        if reviews is None:
            if expected_fids or verdict == "Refused":
                errors.append(f"audit.json task `{tid}` missing `finding_reviews` required for candidate reconciliation")
            reviews = []
        elif not isinstance(reviews, list):
            errors.append(f"audit.json task `{tid}` `finding_reviews` must be a list")
            continue

        reviewed_ids: set[str] = set()
        confirmed_defects: set[str] = set()
        unresolved_defect = False
        missing_coverage = False
        for ri, rev in enumerate(reviews):
            if not isinstance(rev, dict):
                errors.append(f"audit.json `{tid}` finding_reviews[{ri}] must be an object")
                continue
            rid = str(rev.get("id", "")).strip()
            st = str(rev.get("status", "")).strip().lower()
            rs = rev["reason"].strip() if isinstance(rev.get("reason"), str) else ""
            if not rid:
                errors.append(f"audit.json `{tid}` finding_reviews[{ri}] missing `id`")
                continue
            if rid in reviewed_ids:
                errors.append(f"audit.json `{tid}` duplicate finding review `id`: `{rid}`")
                continue
            reviewed_ids.add(rid)
            if rid not in seen_fids and not re.fullmatch(r"J[1-9][0-9]*", rid):
                errors.append(f"audit.json `{tid}` finding_reviews references unknown non-Judge id `{rid}` not in candidates.json[{tid}]")
            if st not in VALID_FINDING_STATUSES:
                errors.append(f"audit.json `{tid}` finding `{rid}` invalid status: {st!r} (expected confirmed/unresolved/dismissed)")
            if st == "confirmed" and rev.get("basis") not in ("observed", "source"):
                errors.append(f"{tid}/{rid}: confirmed findings need basis observed or source")
            kind = rev.get("kind", "defect" if st == "dismissed" else None)
            if kind not in ("defect", "advisory", "coverage"):
                errors.append(f"{tid}/{rid} requires kind defect, advisory or coverage")
            if kind == "coverage":
                if st != "unresolved":
                    errors.append(f"Coverage gap {tid}/{rid} must be unresolved")
                missing_coverage = True
            elif kind == "defect":
                if st == "confirmed":
                    confirmed_defects.add(rid)
                    errors.extend(check_defect_proof(rev, task, audit_data.get("scope_mode"), roots))
                elif st == "unresolved":
                    unresolved_defect = True
            if not rs:
                errors.append(f"audit.json `{tid}` finding `{rid}` missing non-empty `reason`")

        for fid in expected_fids:
            if fid not in reviewed_ids:
                errors.append(f"audit.json `{tid}` omitted Hunter candidate `{fid}` from `finding_reviews`")

        primary = task.get("primary_finding")
        if verdict == "Refused":
            if not isinstance(primary, str) or primary not in confirmed_defects:
                errors.append(f"Refused task {tid} needs primary_finding naming a confirmed material defect")
        elif primary is not None:
            errors.append(f"{tid}: primary_finding is only for Refused tasks")
        if verdict == "Accepted" and (confirmed_defects or unresolved_defect or missing_coverage):
            errors.append(f"Accepted task {tid} cannot have confirmed or unresolved defects or blocking gaps")
        if verdict == "Doubtful":
            if confirmed_defects:
                errors.append(f"Doubtful task {tid} has a confirmed material defect")
            if category == "Unverified":
                if unresolved_defect or not missing_coverage:
                    errors.append(f"{tid}: Unverified requires a coverage gap and no unresolved defect")
            elif not unresolved_defect:
                errors.append(f"Doubtful/{category} task {tid} needs an unresolved material defect")

    return errors


_RUN_FACTS_URL_RE = re.compile(r"https?://[^\s)\"'<>`]+", re.I)
_RUN_FACTS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/\\])([A-Za-z0-9_.\-][A-Za-z0-9_./\\\-]*/[A-Za-z0-9_.\-]+(?::\d+(?:-\d+)?)?)"
)


def _iter_strings(val: Any):
    if isinstance(val, str):
        yield val
    elif isinstance(val, list):
        for x in val:
            yield from _iter_strings(x)


_RUN_FACTS_MEDIA_RE = re.compile(
    r"(?<![A-Za-z0-9_:/\\])("
    r"[A-Za-z0-9_.\-/]+\.(?:jpe?g|png|webp)(?:@bbox=[0-9.,\-]+)?"
    r"|[A-Za-z0-9_.\-/]+\.(?:mp4|mkv|webm|mov|avi|wav|mp3|flac|m4a)(?:@t=[0-9:.]+(?:-[0-9:.]+)?)?"
    r")",
    re.I,
)


def _has_resolvable_ref(item: dict[str, Any], parent: dict[str, Any], roots) -> bool:
    texts: list[str] = []
    for src in (item, parent):
        for key in ("submitted_excerpt", "gate", "expected_or_error", "receipt", "evidence", "result", "run", "path", "trace_path"):
            texts.extend(_iter_strings(src.get(key)))
    for text in texts:
        if _RUN_FACTS_URL_RE.search(text):
            return True
        for m_med in _RUN_FACTS_MEDIA_RE.finditer(text):
            token = m_med.group(1).rstrip(".,;:')\"]")
            if not token:
                continue
            if roots is None:
                return True
            try:
                reference_file(token, roots, require_lines=False)
                return True
            except (OSError, RuntimeError, ValueError):
                continue
        for match in _RUN_FACTS_PATH_RE.finditer(text):
            token = match.group(1).rstrip(".,;:')\"]")
            if not token:
                continue
            if roots is None:
                return True
            bare = re.sub(r":\d+(?:-\d+)?$", "", token)
            for cand in (token, bare):
                try:
                    reference_file(cand, roots, require_lines=False)
                    return True
                except (OSError, RuntimeError, ValueError):
                    continue
    return False


def _extract_run_fact_deductions(entry: Any) -> list[tuple[dict[str, Any], dict[str, Any]]] | None:
    """Accept flat deduction lists, per-run objects, or lists of run objects with deductions/facts."""
    deduction_keys = ("gate", "submitted_excerpt", "expected_or_error")
    if isinstance(entry, dict):
        if any(k in entry for k in deduction_keys):
            return [(entry, {})]
        for list_key in ("deductions", "facts"):
            if list_key in entry:
                sub = entry[list_key]
                if not isinstance(sub, list) or not all(isinstance(x, dict) for x in sub):
                    return None
                return [(x, entry) for x in sub]
        if "input_observability" in entry or "input_alignment" in entry:
            return []
        return None
    if isinstance(entry, list):
        out: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for elem in entry:
            if not isinstance(elem, dict):
                return None
            if any(k in elem for k in deduction_keys):
                out.append((elem, {}))
            else:
                found = False
                for list_key in ("deductions", "facts"):
                    if list_key in elem:
                        sub = elem[list_key]
                        if not isinstance(sub, list) or not all(isinstance(x, dict) for x in sub):
                            return None
                        out.extend((x, elem) for x in sub)
                        found = True
                        break
                if not found:
                    return None
        return out
    return None


def _discover_trace_summaries(
    audit_path: pathlib.Path,
    explicit_summaries: list[pathlib.Path] | None = None,
) -> tuple[list[pathlib.Path], list[str]]:
    """Collect explicit or auto-discovered trace_summary*.json files (including parent dir for split batches)."""
    errors: list[str] = []
    if explicit_summaries:
        found: list[pathlib.Path] = []
        seen: set[pathlib.Path] = set()
        for raw_p in explicit_summaries:
            p = pathlib.Path(raw_p)
            if not p.is_file():
                errors.append(f"Missing trace summary file: {p}")
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
        return found, errors

    search_dirs = [audit_path.parent]
    # Support standard `review_batches.py split` layout: <out>/batches/<0001>/audit.json
    if audit_path.parent.parent.name == "batches":
        search_dirs.append(audit_path.parent.parent.parent)

    found = []
    seen = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("trace_summary*.json")):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
    return found, errors


def _tasks_requiring_run_facts(
    audit_path: pathlib.Path,
    audit: Any,
    scoped_ids: set[str],
    trace_summaries: list[pathlib.Path] | None = None,
) -> tuple[set[str], list[str]]:
    """Identify tasks with failing or sub-maximum official runs across all linked trace_summary*.json files."""
    if not isinstance(audit, dict):
        return set(), []
    if str(audit.get("scope_mode", "")).strip().lower() not in ("trace-backed", "mixed"):
        return set(), []
    summary_paths, errors = _discover_trace_summaries(audit_path, trace_summaries)
    if not summary_paths:
        return set(), errors
    required: set[str] = set()
    for summary_path in summary_paths:
        try:
            summary = strict_json(summary_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot read trace summary {summary_path}: {exc}")
            continue
        if not isinstance(summary, dict):
            errors.append(f"Trace summary {summary_path} must be a JSON object")
            continue
        # Reject control traces leaked into the official artifact_dossier denominator
        for drow in summary.get("artifact_dossier") or []:
            if not isinstance(drow, dict):
                continue
            role, _ = classify_trace_role(drow, drow.get("receipt"))
            if role == "control":
                errors.append(
                    f"Trace summary {summary_path.name} mixes control trace into official denominator: "
                    f"task={drow.get('task_id')!r} receipt={drow.get('receipt')!r}"
                )
        for tid in summary.get("zero_full_credit_tasks") or []:
            if isinstance(tid, str) and tid in scoped_ids:
                required.add(tid)
        for row in summary.get("tasks") or []:
            if not isinstance(row, dict):
                continue
            tid = row.get("task_id")
            if not isinstance(tid, str) or tid not in scoped_ids:
                continue
            trials = row.get("trials") or 0
            passed = row.get("passed_count") or 0
            unknown = row.get("unknown_pass_count") or 0
            fc_passed = row.get("full_credit_passed")
            min_r = row.get("min_reward")
            if trials > 0 and passed < (trials - unknown):
                required.add(tid)
            elif isinstance(fc_passed, int) and trials > 0 and fc_passed < trials:
                required.add(tid)
            elif isinstance(min_r, (int, float)) and min_r == 0.0:
                required.add(tid)
            elif any(r == 0.0 for r in (row.get("rewards_sample") or []) if isinstance(r, (int, float))):
                required.add(tid)
    return required, errors


def lint_run_facts(
    run_facts: Any,
    scoped_ids: set[str],
    required_ids: set[str],
    roots=None,
    *,
    audit: dict[str, Any] | None = None,
) -> list[str]:
    """Validate optional/required run_facts.json using flexible outer containers and strict core fields."""
    errors: list[str] = []
    if not isinstance(run_facts, dict):
        return ["run_facts.json must be a JSON object mapping task_id to deduction facts"]

    meta = run_facts.get("_meta")
    global_alignment = None
    if meta is not None:
        if not isinstance(meta, dict):
            errors.append("run_facts.json `_meta` must be a JSON object")
        elif "input_alignment" in meta and meta["input_alignment"] is not None:
            global_alignment = meta["input_alignment"]
            errors.extend(_validate_input_alignment(global_alignment, "run_facts.json `_meta`"))

    audit_by_id: dict[str, dict[str, Any]] = {}
    is_video_audit = False
    scope_mode = ""
    if isinstance(audit, dict):
        scope_mode = str(audit.get("scope_mode") or "").strip().lower()
        if str(audit.get("modality") or "").strip().lower() == "video":
            is_video_audit = True
        for t in audit.get("tasks") or []:
            if isinstance(t, dict) and isinstance(t.get("task_id"), str):
                audit_by_id[t["task_id"].strip()] = t

    for tid, entry in run_facts.items():
        if tid == "_meta":
            continue
        if scoped_ids and tid not in scoped_ids:
            errors.append(f"run_facts.json contains unknown task_id outside scope: `{tid}`")
            continue
        pairs = _extract_run_fact_deductions(entry)
        if pairs is None:
            errors.append(
                f"run_facts.json `{tid}` must be a deduction list or run object containing `deductions`/`facts`"
            )
            continue
        if not pairs and tid in required_ids:
            errors.append(f"run_facts.json `{tid}` has failing/zero-credit runs and needs at least one deduction entry")

        if isinstance(entry, dict):
            has_obs = "input_observability" in entry and entry["input_observability"] is not None
            has_align = "input_alignment" in entry and entry["input_alignment"] is not None
            eff_align = entry["input_alignment"] if has_align else global_alignment
            if has_align:
                errors.extend(_validate_input_alignment(entry["input_alignment"], f"run_facts.json `{tid}`"))
            elif (has_obs or is_video_audit) and global_alignment is None:
                errors.append(
                    f"run_facts.json `{tid}`: multimodal/video observability requires `input_alignment` metadata "
                    f"(frame_timestamps_sec, resolution, video_duration_sec)"
                )
            if has_obs:
                obs = entry["input_observability"]
                atask = audit_by_id.get(tid) or {}
                av = str(atask.get("verdict") or "").strip() or None
                ac = str(atask.get("category") or "").strip() or None
                errors.extend(
                    _validate_input_observability(
                        obs,
                        f"run_facts.json `{tid}`",
                        alignment=eff_align if isinstance(eff_align, dict) else None,
                        task_verdict=av,
                        task_category=ac,
                    )
                )
        elif is_video_audit and global_alignment is None:
            errors.append(
                f"run_facts.json `{tid}`: video audit requires `input_alignment` metadata on task or `_meta`"
            )

        for idx, (ded, parent) in enumerate(pairs):
            label = f"run_facts.json `{tid}`[{idx}]"
            for field in ("gate", "submitted_excerpt", "expected_or_error"):
                val = ded.get(field)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{label}: missing non-empty `{field}`")
            if not _has_resolvable_ref(ded, parent, roots):
                errors.append(
                    f"{label}: must include at least one resolvable workspace file path, media ref, or HTTP(S) URL (not vague prose)"
                )
    for tid in sorted(required_ids):
        if tid not in run_facts:
            errors.append(f"run_facts.json missing required task with failing/zero-credit runs: `{tid}`")
    if is_video_audit and global_alignment is None and scope_mode != "source-only":
        for tid in sorted(scoped_ids):
            if tid in run_facts:
                continue
            atask = audit_by_id.get(tid) or {}
            # In Mixed mode, Source-Only unrun tasks (Doubtful/Unverified not in required_ids) do not have video run frames
            if scope_mode == "mixed" and tid not in required_ids and atask.get("verdict") != "Accepted":
                continue
            errors.append(
                f"run_facts.json missing `input_alignment` metadata for video task: `{tid}`"
            )
    return errors


def lint_inputs(audit_path, audit, candidates_path=None, ids_path=None, run_facts_path=None, *, hunter_finish=None, roots=None, trace_summaries=None):
    """Reconcile the review stages with the independently enumerated scope."""
    errors = []
    ids_path = ids_path or audit_path.with_name("task_ids.json")
    candidates_path = candidates_path or audit_path.with_name("candidates.json")
    scoped_ids: set[str] = set()
    try:
        ids = strict_json(ids_path.read_text(encoding="utf-8-sig"))
        if not isinstance(ids, list) or not ids or not all(
            isinstance(t, str) and t.strip() and t == t.strip() for t in ids
        ):
            errors.append("task_ids.json must contain a non-empty array of non-blank task IDs")
        elif len(set(ids)) != len(ids):
            errors.append("Duplicate ID in task_ids.json")
        else:
            scoped_ids = set(ids)
            if isinstance(audit, dict) and isinstance(audit.get("tasks"), list):
                actual = {str(t.get("task_id", "")).strip() for t in audit["tasks"] if isinstance(t, dict)}
                for tid in sorted(scoped_ids - actual):
                    errors.append(f"Missing scoped task: {tid}")
                for tid in sorted(actual - scoped_ids):
                    errors.append(f"Unexpected task outside scope: {tid}")
    except (OSError, ValueError) as exc:
        errors.append(f"Cannot read task list {ids_path}: {exc}")
    try:
        candidates = parse_stage_json(candidates_path.read_text(encoding="utf-8-sig"), finish_reason=hunter_finish)
        if isinstance(audit, dict):
            errors.extend(lint_candidates_against_audit_json(candidates, audit, roots))
    except (OSError, ValueError) as exc:
        errors.append(f"Cannot read candidates {candidates_path}: {exc}")

    rf_explicit = run_facts_path is not None
    rf_path = run_facts_path or audit_path.with_name("run_facts.json")
    required_rf, summary_errors = _tasks_requiring_run_facts(audit_path, audit, scoped_ids, trace_summaries=trace_summaries)
    errors.extend(summary_errors)
    is_video_trace_backed = (
        isinstance(audit, dict)
        and str(audit.get("modality") or "").strip().lower() == "video"
        and str(audit.get("scope_mode") or "").strip().lower() == "trace-backed"
    )
    if isinstance(audit, dict) and isinstance(audit.get("tasks"), list):
        for t in audit["tasks"]:
            if isinstance(t, dict) and str(t.get("verdict", "")).strip() == "Accepted":
                if str(t.get("evidence_basis", "")).strip() == "fail-only-verified":
                    ftid = str(t.get("task_id", "")).strip()
                    if ftid in scoped_ids:
                        required_rf.add(ftid)
    if rf_explicit or rf_path.exists():
        try:
            rf_data = strict_json(rf_path.read_text(encoding="utf-8-sig"))
            errors.extend(lint_run_facts(rf_data, scoped_ids, required_rf, roots=roots, audit=audit if isinstance(audit, dict) else None))
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot read run_facts {rf_path}: {exc}")
    elif required_rf:
        missing = ", ".join(sorted(required_rf))
        errors.append(f"Missing run_facts.json beside audit.json for tasks with failing/zero-credit runs: {missing}")
    elif is_video_trace_backed:
        errors.append("Missing run_facts.json beside audit.json for video trace-backed audit (required for input_alignment metadata)")
    return errors


def add_checks(ap):
    ap.add_argument("--evidence-root", type=pathlib.Path, default=pathlib.Path.cwd(),
                    help="Resolve local evidence and receipts from this directory (default: current directory)")
    ap.add_argument("--allow-link-root", action="append", default=[], type=pathlib.Path,
                    help="Additional trusted directory for linked evidence (repeatable)")
    ap.add_argument("--run-facts", type=pathlib.Path,
                    help="Optional Hunter run_facts.json (default: run_facts.json beside audit.json when present)")
    ap.add_argument("--trace-summary", action="append", default=[], type=pathlib.Path,
                    help="Optional trace_summary JSON file(s) used to verify run_facts obligations (repeatable; default auto-discovers trace_summary*.json)")
    ap.add_argument("--finish-reason", help="Judge completion signal from the host")
    ap.add_argument("--hunter-finish-reason", help="Hunter completion signal from the host")


def _norm_rel_path(val: str) -> str:
    return val.strip().replace("\\", "/").lstrip("./")


def _paths_match(cited_file: str, dossier_file: str, roots=None) -> bool:
    c_norm = _norm_rel_path(cited_file)
    d_norm = _norm_rel_path(dossier_file)
    if not c_norm or not d_norm:
        return False
    if c_norm == d_norm or c_norm.endswith("/" + d_norm) or d_norm.endswith("/" + c_norm):
        return True
    if roots:
        try:
            c_real = reference_file(c_norm, roots, require_lines=False)
            d_real = reference_file(d_norm, roots, require_lines=False)
            if c_real is not None and d_real is not None and c_real == d_real:
                return True
        except (OSError, RuntimeError, ValueError):
            pass
    return False


def _load_trace_summary_index(
    audit_path: pathlib.Path,
    trace_summaries: list[pathlib.Path] | None,
) -> dict[str, Any]:
    """Index artifact_dossier entries and pass thresholds from all linked trace_summary*.json files."""
    summary_paths, _ = _discover_trace_summaries(audit_path, trace_summaries)
    by_task: dict[str, list[dict[str, Any]]] = {}
    task_thresholds: dict[str, set[float]] = {}
    global_thresholds: set[float] = set()
    for sp in summary_paths:
        try:
            summary = strict_json(sp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(summary, dict):
            continue
        raw_th = summary.get("pass_threshold")
        th = float(raw_th) if isinstance(raw_th, (int, float)) and not isinstance(raw_th, bool) else None
        if th is not None:
            global_thresholds.add(th)
        for row in summary.get("tasks") or []:
            if isinstance(row, dict) and isinstance(row.get("task_id"), str) and th is not None:
                task_thresholds.setdefault(row["task_id"], set()).add(th)
        for key, default_role in (("artifact_dossier", "official"), ("control_artifact_dossier", "control")):
            for drow in summary.get(key) or []:
                if not isinstance(drow, dict):
                    continue
                tid = drow.get("task_id")
                if not isinstance(tid, str) or not tid.strip():
                    continue
                tid = tid.strip()
                if default_role == "official" and th is not None:
                    task_thresholds.setdefault(tid, set()).add(th)
                raw_rec = drow.get("receipt")
                rec_file, rec_start, rec_end = (parse_ref_lines(raw_rec) if isinstance(raw_rec, str) and raw_rec.strip() else (None, None, None))
                artifacts = [a for a in (drow.get("artifacts") or []) if isinstance(a, str) and a.strip()]
                role = "control" if default_role == "control" else classify_trace_role(drow, raw_rec)[0]
                entry = {
                    "receipt_file": rec_file,
                    "receipt_line": rec_start,
                    "receipt_line_end": rec_end,
                    "artifacts": artifacts,
                    "reward": drow.get("reward"),
                    "explicit_passed": drow.get("explicit_passed"),
                    "passed": drow.get("passed"),
                    "threshold": th,
                    "role": role,
                }
                by_task.setdefault(tid, []).append(entry)
    return {
        "by_task": by_task,
        "task_thresholds": task_thresholds,
        "global_thresholds": global_thresholds,
    }


def _match_dossier_entries(
    tid: str,
    ref: str,
    summary_index: dict[str, Any],
    roots=None,
) -> list[dict[str, Any]]:
    entries = summary_index.get("by_task", {}).get(tid) or []
    if not entries:
        return []
    ref_file, ref_start, ref_end = parse_ref_lines(ref)
    matched: list[dict[str, Any]] = []
    for entry in entries:
        d_file = entry["receipt_file"]
        d_line = entry["receipt_line"]
        if d_file is not None:
            if not _paths_match(ref_file, d_file, roots=roots):
                continue
            if d_line is not None and ref_start is not None and ref_end is not None:
                if not (ref_start <= d_line <= ref_end):
                    continue
            matched.append(entry)
        else:
            # Unscored harbor_tree trials keep candidate receipt paths inside artifacts
            if any(_paths_match(ref_file, art, roots=roots) for art in entry["artifacts"]):
                matched.append(entry)
    return matched


def load_checked(args):
    """Apply the same stage, inventory and receipt checks before rendering and linting."""
    path = args.audit_json
    try:
        audit = parse_stage_json(path.read_text(encoding="utf-8-sig"), finish_reason=args.finish_reason)
        roots = trusted_dirs((args.evidence_root, *args.allow_link_root))
    except (ValueError, OSError, RuntimeError) as exc:
        return None, [f"Cannot load audit or evidence roots: {exc}"]
    errors = lint_audit_json(audit)
    trace_summaries = getattr(args, "trace_summary", None) or None
    errors.extend(lint_inputs(path, audit, args.candidates, args.task_ids,
                              getattr(args, "run_facts", None),
                              hunter_finish=args.hunter_finish_reason, roots=roots,
                              trace_summaries=trace_summaries))
    if errors:
        return None, errors
    for hf in audit.get("systemic_harness_findings") or []:
        if isinstance(hf, dict):
            ev = hf.get("evidence")
            if isinstance(ev, str):
                ev = [ev]
            errors.extend(check_citations(ev, f"systemic_harness_findings/{hf.get('id', '?')}", roots))
    summary_index = _load_trace_summary_index(path, trace_summaries)
    for task in audit["tasks"]:
        if task["verdict"].strip() != "Accepted":
            errors.extend(check_citations(task.get("evidence"), task["task_id"], roots))
            continue
        tid = task["task_id"].strip()
        basis = str(task.get("evidence_basis") or "").strip()
        # Support multiple evidence references joined by " and ".
        ref = task["execution_receipt"].strip()
        refs = re.split(r"(?<=\d) and (?=\S+/)", ref)
        task_ths = summary_index["task_thresholds"].get(tid) or summary_index["global_thresholds"]
        default_th = next(iter(task_ths)) if len(task_ths) == 1 else None
        graded_count = 0
        for item in refs:
            matched = _match_dossier_entries(tid, item, summary_index, roots=roots)
            item_th = default_th
            if matched:
                if all(m.get("role") == "control" for m in matched):
                    errors.append(f"Accepted task {tid}: {item}: Control-arm receipt cannot back an Accepted verdict")
                    continue
                official_matched = [m for m in matched if m.get("role") != "control"]
                m_ths = {m["threshold"] for m in official_matched if m["threshold"] is not None}
                if len(m_ths) == 1:
                    item_th = next(iter(m_ths))
                if all(m["reward"] is None and m["explicit_passed"] is None for m in official_matched):
                    errors.append(f"Accepted task {tid}: {item}: Receipt is ungraded in trace_summary")
                    continue
                if basis == "pass-verified":
                    graded_m = [m for m in official_matched if m["reward"] is not None or m["explicit_passed"] is not None]
                    if graded_m and all(
                        m["passed"] is False
                        or (m["passed"] is None and m["threshold"] is not None and m["reward"] is not None and m["reward"] < m["threshold"])
                        for m in graded_m
                    ):
                        errors.append(
                            f"Accepted task {tid}: {item}: Receipt did not pass in trace_summary and cannot back pass-verified"
                        )
                        continue
            try:
                status = check_receipt(
                    item,
                    tid,
                    roots,
                    require_pass=(basis == "pass-verified"),
                    require_graded=(len(refs) == 1),
                    pass_threshold=item_th,
                    reject_control=True,
                )
                if len(refs) > 1:
                    # For paired citations, check if at least one item provides a graded receipt
                    try:
                        check_receipt(
                            item,
                            tid,
                            roots,
                            require_pass=(basis == "pass-verified"),
                            require_graded=True,
                            pass_threshold=item_th,
                            reject_control=True,
                        )
                        graded_count += 1
                    except ValueError:
                        pass
                else:
                    graded_count += 1
                if status == "remote":
                    print(f"Note: {tid} remote receipt was not fetched.", file=sys.stderr)
                elif status == "large":
                    print(f"Note: {tid} receipt exceeds 1 MB. Checked file presence only.", file=sys.stderr)
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append(f"Accepted task {tid}: {item}: {exc}")
        if len(refs) > 1 and graded_count == 0 and not any(e.startswith(f"Accepted task {tid}:") for e in errors):
            errors.append(f"Accepted task {tid}: paired receipts contain no grading score or pass flag")
    return audit, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic quality linter for BenchAuditor audit reports and audit.json.")
    ap.add_argument("report", type=pathlib.Path, help="Path to Markdown audit report")
    ap.add_argument("--audit-json", type=pathlib.Path, help="Optional structured audit.json to validate alongside the report")
    ap.add_argument("--candidates", type=pathlib.Path, help="Optional Hunter candidates.json to reconcile against audit.json finding_reviews")
    ap.add_argument("--task-ids", type=pathlib.Path, help="Task list (default: task_ids.json beside audit.json)")
    add_checks(ap)
    args = ap.parse_args(argv)

    if not args.report.exists():
        print(f"ERROR: file not found: {args.report}", file=sys.stderr)
        return 2

    md_text = args.report.read_text(encoding="utf-8")
    errs = lint_markdown(md_text)
    if args.audit_json:
        adata, problems = load_checked(args)
        errs.extend(problems)
        if adata is not None:
            errs.extend(lint_report_against_audit_json(md_text, adata))
    elif args.candidates or args.task_ids or args.run_facts or args.finish_reason or args.hunter_finish_reason or args.allow_link_root:
        errs.append("Structured checks require --audit-json")
    else:
        print("Markdown only. Coverage, candidates and receipts were not checked.", file=sys.stderr)

    if errs:
        print(f"FAIL ({len(errs)} issues) in {args.report}:")
        for e in errs:
            print(f"  - {e}")
        return 1
    print(f"OK: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
