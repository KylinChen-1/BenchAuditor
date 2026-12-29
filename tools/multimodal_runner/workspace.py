"""Workspace generator producing BenchAuditor-compliant official/control traces and run_facts.json."""

from __future__ import annotations

import json
import os
import pathlib
import re
import tempfile
from typing import Any

ARM_ROLES: dict[str, str] = {
    "blind_text": "control",
    "subtitle_only": "control",
    "frames_only": "official",
    "frames_with_sub": "official",
}


def _write_text_atomic(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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
    kept_by_tid: dict[str, str] = {}
    pruned = False
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                pruned = True
                continue
            if not isinstance(row, dict) or not isinstance(row.get("task_id"), str) or not row["task_id"].strip():
                pruned = True
                continue
            if row.get("error"):
                pruned = True
                continue
            is_trunc = row.get("finish_reason") == "length" and not str(row.get("raw_content") or "").strip()
            if retry_truncated and is_trunc:
                pruned = True
                continue
            tid = row["task_id"].strip()
            if tid in kept_by_tid:
                pruned = True
            kept_by_tid[tid] = s
            done.add(tid)
    if pruned:
        kept_lines = list(kept_by_tid.values())
        _write_text_atomic(jsonl_path, "\n".join(kept_lines) + ("\n" if kept_lines else ""))
    return done


def append_trace_record(jsonl_path: pathlib.Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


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
                    if not isinstance(row, dict) or not isinstance(row.get("task_id"), str) or row.get("error"):
                        continue
                    tid = row["task_id"].strip()
                    mname = str(row.get("model") or "unknown")
                    arm_name = str(row.get("arm") or "official")
                    align = row.get("input_alignment")
                    if isinstance(align, dict):
                        align_entry = {
                            "frame_timestamps_sec": align.get("frame_timestamps_sec"),
                            "resolution": align.get("resolution"),
                            "jpeg_quality": align.get("jpeg_quality"),
                        }
                        task_models = models_by_task.setdefault(tid, {})
                        if mname not in task_models:
                            task_models[mname] = align_entry
                        elif task_models[mname] != align_entry:
                            # Preserve cross-arm alignment divergence so lint_report surfaces it
                            task_models[f"{mname}__{arm_name}"] = align_entry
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


def _merge_preserved_run_facts(
    existing: dict[str, Any],
    fresh: dict[str, Any],
) -> dict[str, Any]:
    """Preserve Judge-curated input_observability and extra task fields when regenerating run_facts.json."""
    merged = dict(fresh)
    for tid, fresh_entry in fresh.items():
        if tid == "_meta" or not isinstance(fresh_entry, dict):
            continue
        old_entry = existing.get(tid)
        if not isinstance(old_entry, dict):
            continue
        entry = dict(fresh_entry)
        # Preserve any extra custom keys from previous run_facts entry
        for k, v in old_entry.items():
            if k not in ("input_alignment", "input_observability", "deductions"):
                entry[k] = v
        old_obs = old_entry.get("input_observability")
        if isinstance(old_obs, dict):
            merged_obs = dict(fresh_entry.get("input_observability") or {})
            for k, v in old_obs.items():
                if k in ("sampled_frame_range_sec", "sampled_fps"):
                    if merged_obs.get(k) in (None, [0.0, 0.0]):
                        merged_obs[k] = v
                else:
                    merged_obs[k] = v
            entry["input_observability"] = merged_obs
        merged[tid] = entry
    return merged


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
    _write_text_atomic(task_ids_path, json.dumps(task_ids, indent=2, ensure_ascii=False) + "\n")

    tasks_manifest_path = workspace / "tasks_manifest.json"
    _write_text_atomic(tasks_manifest_path, json.dumps(tasks, indent=2, ensure_ascii=False) + "\n")

    frames_manifest_path = workspace / "frames_manifest.json"
    _write_text_atomic(frames_manifest_path, json.dumps(frames_manifest, indent=2, ensure_ascii=False) + "\n")

    run_facts = build_run_facts_skeleton(workspace, tasks, frames_manifest)
    run_facts_path = workspace / "run_facts.json"
    if run_facts_path.is_file():
        try:
            existing_rf = json.loads(run_facts_path.read_text(encoding="utf-8"))
            if isinstance(existing_rf, dict):
                run_facts = _merge_preserved_run_facts(existing_rf, run_facts)
        except (OSError, ValueError):
            pass
    _write_text_atomic(run_facts_path, json.dumps(run_facts, indent=2, ensure_ascii=False) + "\n")

    return {
        "task_ids": task_ids_path,
        "tasks_manifest": tasks_manifest_path,
        "frames_manifest": frames_manifest_path,
        "run_facts": run_facts_path,
    }
