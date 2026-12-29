"""Workspace generator producing BenchAuditor-compliant official/control traces and run_facts.json."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

ARM_ROLES: dict[str, str] = {
    "blind_text": "control",
    "subtitle_only": "control",
    "frames_only": "official",
    "frames_with_sub": "official",
}


def slugify_model(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model.strip()).strip("_") or "model"


def trace_file_for(workspace: pathlib.Path, model: str, arm: str) -> pathlib.Path:
    role = ARM_ROLES.get(arm, "official")
    subdir = "control_traces" if role == "control" else "official_traces"
    return workspace / subdir / f"{slugify_model(model)}__{arm}.jsonl"


def load_completed_task_ids(jsonl_path: pathlib.Path, *, retry_truncated: bool = False) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    kept_lines: list[str] = []
    pruned = False
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            if not isinstance(row, dict) or not isinstance(row.get("task_id"), str):
                continue
            if row.get("error"):
                pruned = True
                continue
            is_trunc = row.get("finish_reason") == "length" and not str(row.get("raw_content") or "").strip()
            if retry_truncated and is_trunc:
                pruned = True
                continue
            done.add(row["task_id"])
            kept_lines.append(s)
    if retry_truncated and pruned:
        jsonl_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return done


def append_trace_record(jsonl_path: pathlib.Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_run_facts_skeleton(
    workspace: pathlib.Path,
    tasks: list[dict[str, Any]],
    frames_manifest: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Generate run_facts.json skeleton with exact input_alignment and failing official deductions."""
    # Index official failing records with exact file:line citations
    failing_by_task: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    models_by_task: dict[str, dict[str, dict[str, Any]]] = {}
    official_dir = workspace / "official_traces"
    if official_dir.is_dir():
        for jf in sorted(official_dir.glob("*.jsonl")):
            rel = jf.relative_to(workspace).as_posix()
            with jf.open("r", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except ValueError:
                        continue
                    if not isinstance(row, dict) or not isinstance(row.get("task_id"), str):
                        continue
                    tid = row["task_id"]
                    mname = str(row.get("model") or "unknown")
                    align = row.get("input_alignment")
                    if isinstance(align, dict):
                        models_by_task.setdefault(tid, {})[mname] = {
                            "frame_timestamps_sec": align.get("frame_timestamps_sec"),
                            "resolution": align.get("resolution"),
                            "jpeg_quality": align.get("jpeg_quality"),
                        }
                    if row.get("passed") is False:
                        failing_by_task.setdefault(tid, []).append((f"{rel}:{lineno}", row))

    run_facts: dict[str, Any] = {
        "_meta": {
            "generator": "tools/multimodal_runner",
            "sandbox_policy": "stateless_zero_tools_zero_search_zero_fs",
        }
    }

    for task in tasks:
        tid = str(task["task_id"]).strip()
        vid = str(task.get("video_id") or "")
        fmeta = frames_manifest.get(vid) or {}
        ts = fmeta.get("frame_timestamps_sec") or []
        dur = fmeta.get("video_duration_sec")
        res = fmeta.get("resolution")
        jq = fmeta.get("jpeg_quality")
        rng = fmeta.get("sampled_frame_range_sec") or ([min(ts), max(ts)] if ts else [0.0, 0.0])

        alignment: dict[str, Any] = {
            "video_duration_sec": dur,
            "frame_timestamps_sec": ts,
            "resolution": res,
            "jpeg_quality": jq,
        }
        if tid in models_by_task:
            alignment["models"] = models_by_task[tid]

        deductions: list[dict[str, Any]] = []
        for ref, row in failing_by_task.get(tid, [])[:4]:
            extracted = row.get("extracted_answer")
            excerpt = f"{row.get('model')} ({row.get('arm')}) extracted={extracted!r} raw={str(row.get('raw_content') or '')[:140]!r} ({ref})"
            deductions.append({
                "gate": f"strict_mcq_match ({ref})",
                "submitted_excerpt": excerpt,
                "expected_or_error": f"expected={row.get('ground_truth')!r}, extraction_rule={row.get('extraction_rule')!r}",
                "receipt": ref,
            })

        entry: dict[str, Any] = {
            "input_alignment": alignment,
            "input_observability": {
                "evidence_timestamp_sec": None,
                "sampled_frame_range_sec": rng,
                "evidence_in_sampled_input": True,
                "sampled_fps": fmeta.get("sampled_fps"),
                "min_fps_required": None,
                "observability_status": "observable",
            },
            "deductions": deductions,
        }
        run_facts[tid] = entry

    return run_facts


def generate_audit_workspace(
    workspace: pathlib.Path,
    tasks: list[dict[str, Any]],
    frames_manifest: dict[str, dict[str, Any]],
) -> dict[str, pathlib.Path]:
    """Write frozen task_ids.json, tasks_manifest.json, frames_manifest.json, and run_facts.json skeleton."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "official_traces").mkdir(parents=True, exist_ok=True)
    (workspace / "control_traces").mkdir(parents=True, exist_ok=True)

    task_ids = [str(t["task_id"]).strip() for t in tasks]
    task_ids_path = workspace / "task_ids.json"
    task_ids_path.write_text(json.dumps(task_ids, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tasks_manifest_path = workspace / "tasks_manifest.json"
    tasks_manifest_path.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    frames_manifest_path = workspace / "frames_manifest.json"
    frames_manifest_path.write_text(json.dumps(frames_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    run_facts = build_run_facts_skeleton(workspace, tasks, frames_manifest)
    run_facts_path = workspace / "run_facts.json"
    run_facts_path.write_text(json.dumps(run_facts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "task_ids": task_ids_path,
        "tasks_manifest": tasks_manifest_path,
        "frames_manifest": frames_manifest_path,
        "run_facts": run_facts_path,
    }
