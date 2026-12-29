#!/usr/bin/env python3
"""Zero-dependency forensic trace scanner for AI/agent benchmarks.

Supports:
  1. Run directories with score receipts, patches and diagnostic logs
  2. JSONL run logs (one JSON object per trial)
  3. Summary CSV matrices (long-form rows or wide task x model tables)

Usage:
  python3 scan_traces.py <path_to_traces_or_csv> [--tasks-dir DIR] [--task-col COL] [--pass-threshold PASS] [--full-score MAX] [--out summary.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict, deque
from validation import (
    NESTED_RECEIPT_SECTIONS,
    PASS_FLAG_KEYS,
    classify_trace_role,
    explicit_pass_flag,
    extract_task_id,
    extract_trace_arm,
    raise_csv_field_limit,
    trusted_dirs,
)
from typing import Any

TASK_COL_ALIASES = ("task_name", "task_id", "taskid", "task", "instance_id", "problem_id", "question_id", "id")
REWARD_COL_ALIASES = ("reward", "score", "final_score", "metric")
PASS_BOOL_ALIASES = ("passed", "pass", "success", "is_passed", "resolved")
MODEL_COL_ALIASES = ("model", "agent", "model_name")
META_COLS_IGNORE = {
    "platform", "category", "domain", "split", "difficulty", "subset", "type",
    "year", "date", "timestamp", "step", "steps", "turns", "tokens", "duration",
    "elapsed", "latency", "cost", "price", "index", "idx", "row", "version",
    "seed", "run", "trial", "attempt", "count", "total", "n", "notes", "status_code",
    "pass_rate", "avg_score", "mean_score", "mean_reward", "accuracy", "avg", "mean",
    "overall", "summary", "total_passed", "exit_code", "task_id", "id", "run_id",
}


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            f = float(val)
        except OverflowError:
            return None
        return f if math.isfinite(f) else None
    s = str(val).strip().lower()
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except (ValueError, OverflowError):
        return None


def _to_bool(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val) if val in (0, 1, 0.0, 1.0) else None
    s = str(val).strip().lower()
    if s in ("true", "pass", "passed", "yes", "1"):
        return True
    if s in ("false", "fail", "failed", "no", "0"):
        return False
    return None


def _new_entry() -> dict[str, Any]:
    return {
        "trials": 0,
        "passed": 0,
        "decided": 0,
        "full_credit": 0,
        "rewards": [],
        "models": defaultdict(lambda: [0, 0]),
        "failing_tests": defaultdict(lambda: {"fail": 0, "pass": 0, "sample_error": ""}),
    }


def _record_trial(
    entry: dict[str, Any],
    model: str,
    reward: float | None,
    passed_flag: bool | None,
    threshold: float | None,
    conflicts: list[str],
    context: str,
    full_score: float | None,
) -> bool:
    """Only a supplied scale may turn numeric observations into decisions."""
    if reward is None and passed_flag is None:
        return False
    passed = passed_flag
    if reward is not None:
        entry["rewards"].append(reward)
        if threshold is not None:
            if passed is None:
                passed = reward >= threshold
            elif passed != (reward >= threshold):
                conflicts.append(f"{context}: passed={passed} conflicts with reward={reward} at threshold={threshold}")
        if full_score is not None:
            if reward > full_score:
                conflicts.append(f"{context}: reward={reward} exceeds full score {full_score}")
            elif reward == full_score:
                entry["full_credit"] += 1
    entry["trials"] += 1
    counts = entry["models"][model]
    if passed is not None:
        entry["decided"] += 1
        entry["passed"] += int(passed)
        counts[0] += int(passed)
        counts[1] += 1
    return True


def _score(data: Any, depth: int = 0) -> float | None:
    """Avoid inferring totals from an arbitrary average of metadata or subtests."""
    if not isinstance(data, dict):
        return _to_float(data)
    if depth < 4:
        for key in (*REWARD_COL_ALIASES, "final_reward", "overall", "metrics", "rewards", "verifier", "result", "evaluation", "value", "summary"):
            if key in data:
                value = _score(data[key], depth + 1)
                if value is not None:
                    return value
    return None


def _dossier(tid, model, receipt, reward, flag, threshold, data):
    decision = flag
    if decision is None and threshold is not None and reward is not None:
        decision = reward >= threshold
    row = {"task_id": tid, "model": model, "receipt": receipt, "reward": reward,
           "explicit_passed": flag, "passed": decision}
    row["check_for"] = ["trace", "submission"]
    if "beats_reference" in data:
        row["beats_reference"] = _to_bool(data["beats_reference"])
    notes = [str(data.get(k) or "") for k in ("reason", "error", "failure_code", "failure_note")]
    excluded = []
    for key in ("assertion_results", "criteria_results"):
        items = data.get(key)
        if not isinstance(items, list):
            continue
        for index, item in enumerate(items, 1):
            if not isinstance(item, dict):
                continue
            if _to_bool(item.get("excluded")) is True:
                excluded.append(f"{key}[{index}]")
                continue
            if _to_bool(item.get("passed", item.get("pass"))) is False or item.get("score") == 0:
                msg = next((item[k] for k in ("message", "reason", "error", "justification", "rationale") if item.get(k)), "")
                notes.append(f"{key}[{index}] {msg}".strip())
    if excluded:
        row["excluded"] = excluded
    if flag is not True and data.get("summary") and isinstance(data["summary"], str):
        notes.append(data["summary"])
    if any(notes):
        row["failure_note"] = " | ".join(filter(None, notes))[:500]
    return row


GENERIC_RECEIPT_NAMES = (
    "run_meta.json",
    "provenance.json",
    "verifier-result.json",
    "harbor-trial-result.json",
    "native-results.json",
    "verifier.json",
    "eval_result.json",
    "scores.json",
    "results.json",
    "result.json",
    "summary.json",
)
TRACE_FILES = (
    "trace.json",
    "trace.jsonl",
    "trajectory.json",
    "trajectory.jsonl",
    "traj.jsonl",
    "conversation.json",
    "transcript.md",
)
SUBMISSION_FILES = ("final_response.txt", "output.txt", "submission.json", "answer.txt", "blind_answer.txt")
ARTIFACT_NAMES = {*TRACE_FILES, *SUBMISSION_FILES, "end-state.json", "test-stdout.txt"}
TRIAL_META_NAMES = ("index-row.json", "config.json", "metadata.json")
_EMPTY_MODEL_VALUES = frozenset(("", "none", "null", "unknown", "n/a", "na"))


def _clean_model_value(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if s.lower() not in _EMPTY_MODEL_VALUES else None


def _extract_model_name(data: Any) -> str | None:
    """Extract a canonical model identifier from top-level or standard nested trial metadata."""
    if not isinstance(data, dict):
        return None
    for key in ("model", "model_name", "agent_model"):
        val = _clean_model_value(data.get(key))
        if val:
            return val
    # Standard Harbor / runner nested metadata locations
    agent_info = data.get("agent_info")
    if isinstance(agent_info, dict):
        mi = agent_info.get("model_info")
        if isinstance(mi, dict):
            for key in ("name", "model_name", "model"):
                val = _clean_model_value(mi.get(key))
                if val:
                    return val
        for key in ("model_name", "model"):
            val = _clean_model_value(agent_info.get(key))
            if val:
                return val
    model_info = data.get("model_info")
    if isinstance(model_info, dict):
        for key in ("name", "model_name", "model"):
            val = _clean_model_value(model_info.get(key))
            if val:
                return val
    cfg = data.get("config")
    if isinstance(cfg, dict):
        cfg_agent = cfg.get("agent")
        if isinstance(cfg_agent, dict):
            for key in ("model_name", "model"):
                val = _clean_model_value(cfg_agent.get(key))
                if val:
                    return val
        for key in ("model_name", "model"):
            val = _clean_model_value(cfg.get(key))
            if val:
                return val
    for section_key in ("meta", "agent", "verifier", "summary", "result"):
        sec = data.get(section_key)
        if isinstance(sec, dict):
            for key in ("model", "model_name", "agent_model"):
                val = _clean_model_value(sec.get(key))
                if val:
                    return val
    return _clean_model_value(data.get("run_key"))


def _read_trial_meta_dict(path: pathlib.Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _check_for(row, root):
    """Name missing file signals. Only the reviewer can verify actual contents."""
    trace = submission = False
    for ref in row["artifacts"]:
        path = root / ref
        try:
            if not path.stat().st_size:
                continue
        except OSError:
            continue
        trace |= path.name in TRACE_FILES
        submission |= path.name in SUBMISSION_FILES or path.suffix in (".diff", ".patch")
    return [key for key, present in (("trace", trace), ("submission", submission),
                                     ("receipt", row["receipt"])) if not present]


def _read_receipt(path):
    if path.suffix == ".txt":
        return {}, _to_float(path.read_text(encoding="utf-8-sig").strip()), None
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    data = raw if isinstance(raw, dict) else {}
    sources = [data] + [data[k] for k in NESTED_RECEIPT_SECTIONS if isinstance(data.get(k), dict)]
    score = _score(raw)
    flag = None
    for source in sources:
        if score is None:
            score = _score(source)
        for key in PASS_FLAG_KEYS:
            if flag is None:
                flag = _to_bool(source.get(key))
    if flag is None:
        flag_info = explicit_pass_flag(data)
        if flag_info is not None:
            flag = flag_info[1]
    return data, score, flag


def _extract_receipt_task_id(data: dict[str, Any]) -> str | None:
    """Extract canonical task ID from flat or structured receipt fields (never guessing prefixes)."""
    if not isinstance(data, dict):
        return None
    for key in ("task_id", "task_name", "taskid", "instance_id", "problem_id", "question_id", "task"):
        if key in data and data[key] not in (None, ""):
            tid = extract_task_id(data[key])
            if tid:
                return tid
    return None


def _resolve_trial_task_id(
    trial_dir: pathlib.Path,
    root: pathlib.Path,
    data: dict[str, Any],
    expected_ids: set[str] | None,
) -> str:
    """Resolve task ID using structured receipt identity, exact ancestor scope match, then rsplit('__', 1)."""
    from_data = _extract_receipt_task_id(data)
    if from_data:
        if not expected_ids or from_data in expected_ids:
            return from_data
    rel = trial_dir.relative_to(root)
    if expected_ids:
        for part in reversed(rel.parts):
            if part in expected_ids:
                return part
            stem = part.rsplit("__", 1)[0]
            if stem in expected_ids:
                return stem
    if from_data:
        return from_data
    return (trial_dir.name or trial_dir.resolve().name).rsplit("__", 1)[0]


def _linked_child_receipts(receipt_path: pathlib.Path, data: dict[str, Any], root: pathlib.Path, allowed) -> set[pathlib.Path]:
    """Find any resolved receipt files explicitly referenced via *_ref / *_path / *_file pointers."""
    refs: set[pathlib.Path] = set()
    if not isinstance(data, dict):
        return refs
    sources = [data] + [data[k] for k in ("meta", "verifier", "summary", "result") if isinstance(data.get(k), dict)]
    for src in sources:
        for k, v in src.items():
            if not isinstance(v, str) or not v.strip():
                continue
            kl = k.lower()
            if not (kl.endswith(("_ref", "_path", "_file")) or kl in ("receipt", "result_json")):
                continue
            raw_ref = v.strip().replace("\\", "/")
            if "://" in raw_ref:
                continue
            for base in (receipt_path.parent, root):
                cand = (base / raw_ref) if not pathlib.PurePosixPath(raw_ref).is_absolute() else pathlib.Path(raw_ref)
                try:
                    real = cand.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if real.is_file() and any(real.is_relative_to(a) for a in allowed):
                    refs.add(real)
                    break
    return refs


def _is_bundled_benchauditor_examples(path: pathlib.Path) -> bool:
    """Return True only for BenchAuditor's own bundled examples/ dir beside its SKILL.md."""
    if path.name != "examples":
        return False
    skill_md = path.parent / "SKILL.md"
    if not skill_md.is_file():
        return False
    try:
        head = skill_md.read_bytes()[:512].decode("utf-8-sig", errors="ignore")
    except OSError:
        return False
    return "name: benchauditor" in head.lower()


def _run_files(root, names, allowed, warnings):
    # Prefer real directories over aliases. Resolve each directory only once.
    pending = deque([root])
    seen, files = set(), set()
    skipped = 0
    while pending:
        folder = pending.pop()
        try:
            real = folder.resolve(strict=True)
            if real in seen:
                continue
            if not any(real.is_relative_to(p) for p in allowed):
                skipped += 1
                continue
            seen.add(real)
            entries = sorted(folder.iterdir(), reverse=True)
        except (OSError, RuntimeError):
            skipped += 1
            continue
        for path in entries:
            try:
                link = path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
                if link:
                    target = path.resolve(strict=True)
                    if not any(target.is_relative_to(p) for p in allowed):
                        skipped += 1
                        continue
                if path.is_dir():
                    if _is_bundled_benchauditor_examples(path):
                        continue
                    (pending.appendleft if link else pending.append)(path)
                elif (path.name in names or path.suffix in (".patch", ".diff")) and path.is_file():
                    files.add(path)
            except (OSError, RuntimeError):
                skipped += 1
    if skipped:
        warnings.append(f"Skipped {skipped} inaccessible paths or untrusted symlinks. "
                        "Use --allow-link-root only for a trusted archive.")
    return files


def scan_harbor_tree(root: pathlib.Path, threshold: float | None = None, full_score: float | None = None, *, link_roots=(), expected_ids: set[str] | None = None) -> dict[str, Any]:
    tasks = defaultdict(_new_entry)
    control_tasks = defaultdict(_new_entry)
    parse_errors, conflicts, artifact_dossier, control_artifact_dossier = [], [], [], []
    arm_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(_new_arm_stat)
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(lambda: defaultdict(_new_arm_stat))
    names = ("reward.json", "grade.json", "reward.txt", "result.txt", "ctrf.json", *GENERIC_RECEIPT_NAMES)
    warnings = []
    allowed = trusted_dirs((root, *link_roots))
    files = _run_files(root, {*names, *ARTIFACT_NAMES, *TRIAL_META_NAMES}, allowed, warnings)
    artifacts_by_dir = defaultdict(list)
    meta_files_by_dir: dict[pathlib.Path, list[pathlib.Path]] = defaultdict(list)
    for f in sorted(files):
        folder = f.parent
        if folder != root and (folder.name == "verifier" or
                               (folder.name == "agent" and f.name not in names)):
            folder = folder.parent
        if f.name in TRIAL_META_NAMES and f.name not in names:
            meta_files_by_dir[folder].append(f)
            continue
        artifacts = artifacts_by_dir[folder]
        if f.name not in names:
            artifacts.append(str(f.relative_to(root)))

    # Pass 1: inspect each trial directory and select primary receipt
    candidates_list = []
    by_real_receipt: dict[pathlib.Path, dict[str, Any]] = {}
    for trial_dir, artifacts in sorted(artifacts_by_dir.items()):
        rel = trial_dir.relative_to(root)
        tests = []
        chosen = None
        observed = []
        unscored_data = {}
        sibling_dicts: list[dict[str, Any]] = []
        for name in names:
            path = trial_dir / "verifier" / name
            if path not in files:
                path = trial_dir / name
            if path not in files:
                continue
            observed.append(str(path.relative_to(root)))
            try:
                data, score, flag = _read_receipt(path)
                if data:
                    sibling_dicts.append(data)
                if name == "ctrf.json":
                    raw = data.get("results", {})
                    items = raw.get("tests", []) if isinstance(raw, dict) else None
                    if not isinstance(items, list) or not all(isinstance(t, dict) for t in items):
                        raise ValueError("invalid CTRF tests")
                    tests = items
                    # Test status alone cannot establish a final grading decision.
                    continue
                if score is None and flag is None:
                    if data.get("error") or data.get("reason") or not unscored_data:
                        unscored_data = data
                    if name in names[:4]:
                        parse_errors.append(f"{path}: missing score and pass flag")
                    continue
            except (OSError, ValueError) as exc:
                parse_errors.append(f"{path}: {exc}")
                continue
            if chosen is None:
                chosen = (path, data, score, flag)
            else:
                prev, _, prev_score, prev_flag = chosen
                if ((score is not None and prev_score is not None and score != prev_score)
                        or (flag is not None and prev_flag is not None and flag != prev_flag)):
                    conflicts.append(f"{prev.relative_to(root)} overrides conflicting {path.relative_to(root)}")
        rec = {
            "trial_dir": trial_dir,
            "rel": rel,
            "artifacts": artifacts,
            "observed": observed,
            "tests": tests,
            "chosen": chosen,
            "unscored_data": unscored_data,
            "sibling_dicts": sibling_dicts,
            "meta_files": meta_files_by_dir.get(trial_dir, []),
        }
        candidates_list.append(rec)
        if chosen is not None:
            by_real_receipt.setdefault(chosen[0].resolve(), rec)

    # Generic explicit-pointer link detection: if a wrapper receipt explicitly points via a *_ref/*_path/*_file
    # field to another indexed child receipt in the same archive, attach the child's evidence to the wrapper
    # instead of double-counting the same execution (retries never point to each other and stay distinct).
    linked_children: dict[pathlib.Path, dict[str, Any]] = {}
    parent_linked_extras: dict[pathlib.Path, list[dict[str, Any]]] = defaultdict(list)
    for rec in candidates_list:
        if rec["chosen"] is None:
            continue
        p_path, p_data, _, _ = rec["chosen"]
        p_real = p_path.resolve()
        for child_real in _linked_child_receipts(p_path, p_data, root, allowed):
            if child_real != p_real and child_real in by_real_receipt and child_real not in linked_children:
                linked_children[child_real] = rec
                parent_linked_extras[p_real].append(by_real_receipt[child_real])

    def _resolve_trial_model(rec_obj: dict[str, Any], primary_data: dict[str, Any], child_recs_list: list[dict[str, Any]], tid: str) -> str:
        # 1. Primary receipt, 2. Sibling receipts in same trial dir, 3. Linked child receipts, 4. Trial meta JSONs
        sources: list[dict[str, Any]] = [primary_data, *rec_obj.get("sibling_dicts", ())]
        for crec in child_recs_list:
            if crec["chosen"] is not None:
                sources.append(crec["chosen"][1])
            sources.extend(crec.get("sibling_dicts", ()))
        for src in sources:
            m = _extract_model_name(src)
            if m:
                return m
        meta_paths = list(rec_obj.get("meta_files", ()))
        for crec in child_recs_list:
            meta_paths.extend(crec.get("meta_files", ()))
        for mp in meta_paths:
            m = _extract_model_name(_read_trial_meta_dict(mp))
            if m:
                return m
        rel_obj = rec_obj["rel"]
        if len(rel_obj.parts) >= 2:
            top = rel_obj.parts[0]
            if top != tid and top.rsplit("__", 1)[0] != tid:
                return top
            return "unknown"
        return "default"

    unscored_trials = defaultdict(int)
    indexed_receipts = set()
    for rec in candidates_list:
        trial_dir = rec["trial_dir"]
        rel = rec["rel"]
        artifacts = list(rec["artifacts"])
        observed = list(rec["observed"])
        tests = list(rec["tests"])
        chosen = rec["chosen"]
        unscored_data = rec["unscored_data"]

        if chosen is None:
            task_id = _resolve_trial_task_id(trial_dir, root, unscored_data, expected_ids)
            model_tag = _resolve_trial_model(rec, unscored_data, [], task_id)
            unscored_trials[task_id] += 1
            row = _dossier(task_id, model_tag, None, None, None, threshold, unscored_data)
            row.update(run_dir=str(rel), artifacts=artifacts + observed)
            artifact_dossier.append(row)
            continue
        path, data, score, flag = chosen
        real_receipt = path.resolve()
        if real_receipt in linked_children:
            continue
        if real_receipt in indexed_receipts:
            warnings.append(f"Skipped duplicate receipt alias: {path.relative_to(root)}")
            continue
        indexed_receipts.add(real_receipt)

        # Merge linked child artifacts and prefer structured/scope-matching task_id when available
        child_recs = parent_linked_extras.get(real_receipt) or []
        task_id = _resolve_trial_task_id(trial_dir, root, data, expected_ids)
        for crec in child_recs:
            c_path, c_data, _, _ = crec["chosen"]
            c_rel_receipt = str(c_path.relative_to(root))
            for item in [c_rel_receipt, *crec["artifacts"], *crec["observed"]]:
                if item not in artifacts and item not in observed:
                    artifacts.append(item)
            if not tests and crec["tests"]:
                tests = crec["tests"]
            if expected_ids and task_id not in expected_ids:
                c_tid = _resolve_trial_task_id(crec["trial_dir"], root, c_data, expected_ids)
                if c_tid in expected_ids:
                    task_id = c_tid

        model_tag = _resolve_trial_model(rec, data, child_recs, task_id)
        receipt = str(path.relative_to(root))
        role_probe_path = f"{root.name}/{receipt.replace(chr(92), '/')}"
        role, role_conflict = classify_trace_role(data, role_probe_path)
        if role_conflict:
            conflicts.append(role_conflict)
        arm = extract_trace_arm(data) or ("control" if role == "control" else "official")
        row = _dossier(task_id, model_tag, receipt, score, flag, threshold, data)
        row.update(run_dir=str(rel), artifacts=artifacts + [f for f in observed if f != receipt])
        if role == "control":
            row["role"] = "control"
            row["arm"] = arm
            _record_trial(control_tasks[task_id], model_tag, score, flag, threshold, conflicts, receipt, full_score)
            control_artifact_dossier.append(row)
            _record_arm_stat(arm_stats, task_arm_stats, task_id, arm, "control", score, row["passed"], full_score=full_score)
        else:
            if extract_trace_arm(data):
                row["role"] = "official"
                row["arm"] = arm
            _record_trial(tasks[task_id], model_tag, score, flag, threshold, conflicts, receipt, full_score)
            artifact_dossier.append(row)
            _record_arm_stat(arm_stats, task_arm_stats, task_id, arm, "official", score, row["passed"], full_score=full_score)

            for t in tests:
                name = str(t.get("name", "unknown"))
                ft = tasks[task_id]["failing_tests"][name]
                if t.get("status") == "passed":
                    ft["pass"] += 1
                else:
                    ft["fail"] += 1
                    if not ft["sample_error"]:
                        msg = t.get("message") or t.get("trace") or ""
                        ft["sample_error"] = str(msg).strip().replace("\n", " ")[:240]

    if unscored_trials:
        warnings.append(
            f"Found {sum(unscored_trials.values())} unscored trial(s) without a recognized final score or pass flag: "
            + ", ".join(f"{k}({v})" for k, v in sorted(unscored_trials.items())[:10])
        )
    if not tasks and not control_tasks:
        warnings.append(
            f"No scored receipts found under {root}. "
            "This does NOT mean zero benchmark tasks; pass a .csv or .jsonl file directly if present."
        )
    res = _finalize("harbor_tree", tasks, threshold, warnings, full_score, parse_errors=parse_errors, conflicts=conflicts)
    res["unscored_trials_by_task"] = dict(sorted(unscored_trials.items()))
    for row in artifact_dossier:
        row["check_for"] = _check_for(row, root)
    res["artifact_dossier"] = artifact_dossier
    if control_tasks or any(role == "control" or arm != "official" for arm, role in arm_stats):
        for row in control_artifact_dossier:
            row["check_for"] = _check_for(row, root)
        _attach_control_and_ablation(res, control_tasks, control_artifact_dossier, arm_stats, task_arm_stats, threshold, full_score)
    return res


def _new_arm_stat() -> dict[str, Any]:
    return {"trials": 0, "passed": 0, "decided": 0, "rewards": []}


def _record_arm_stat(
    arm_stats: dict[tuple[str, str], dict[str, Any]],
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]],
    task_id: str,
    arm: str,
    role: str,
    reward: float | None,
    passed: bool | None,
    full_score: float | None = None,
) -> None:
    if passed is None and reward is not None and full_score is not None:
        passed = reward >= full_score - 1e-9
    key = (arm, role)
    for bucket in (arm_stats[key], task_arm_stats[task_id][key]):
        bucket["trials"] += 1
        if reward is not None:
            bucket["rewards"].append(reward)
        if passed is not None:
            bucket["decided"] += 1
            bucket["passed"] += int(passed)


def _summarize_arm_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    decided = bucket["decided"]
    rewards = bucket["rewards"]
    return {
        "trials": bucket["trials"],
        "passed": bucket["passed"],
        "decided": decided,
        "pass_rate": round(bucket["passed"] / decided, 4) if decided else None,
        "mean_reward": round(math.fsum(r / len(rewards) for r in rewards), 4) if rewards else None,
    }


def _build_modality_ablation(
    arm_stats: dict[tuple[str, str], dict[str, Any]],
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]],
) -> dict[str, Any]:
    by_arm: dict[str, dict[str, Any]] = {}
    off_passed = off_decided = 0
    ctrl_passed = ctrl_decided = 0
    best_ctrl_rate: float | None = None
    for (arm, role), bucket in sorted(arm_stats.items()):
        stat = _summarize_arm_bucket(bucket)
        stat["role"] = role
        key = arm if arm not in by_arm else f"{arm} ({role})"
        by_arm[key] = stat
        if role == "official":
            off_passed += bucket["passed"]
            off_decided += bucket["decided"]
        else:
            ctrl_passed += bucket["passed"]
            ctrl_decided += bucket["decided"]
            if stat["pass_rate"] is not None:
                best_ctrl_rate = stat["pass_rate"] if best_ctrl_rate is None else max(best_ctrl_rate, stat["pass_rate"])

    official_pass_rate = round(off_passed / off_decided, 4) if off_decided else None
    control_pass_rate = round(ctrl_passed / ctrl_decided, 4) if ctrl_decided else None
    visual_gain = (
        round(official_pass_rate - best_ctrl_rate, 4)
        if official_pass_rate is not None and best_ctrl_rate is not None
        else None
    )

    by_task: dict[str, dict[str, Any]] = {}
    shortcut_suspect_tasks: list[str] = []
    for tid, buckets in sorted(task_arm_stats.items()):
        t_off_p = t_off_d = 0
        off_arms: dict[str, float | None] = {}
        ctrl_arms: dict[str, float | None] = {}
        max_ctrl: float | None = None
        for (arm, role), b in sorted(buckets.items()):
            pr = round(b["passed"] / b["decided"], 4) if b["decided"] else None
            if role == "official":
                t_off_p += b["passed"]
                t_off_d += b["decided"]
                off_arms[arm] = pr
            else:
                ctrl_arms[arm] = pr
                if pr is not None:
                    max_ctrl = pr if max_ctrl is None else max(max_ctrl, pr)
        t_off_rate = round(t_off_p / t_off_d, 4) if t_off_d else None
        t_gain = round(t_off_rate - max_ctrl, 4) if t_off_rate is not None and max_ctrl is not None else None
        suspect = bool(max_ctrl is not None and max_ctrl > 0.0 and (t_off_rate is None or max_ctrl >= t_off_rate))
        if suspect:
            shortcut_suspect_tasks.append(tid)
        by_task[tid] = {
            "official_pass_rate": t_off_rate,
            "official_by_arm": off_arms,
            "control_by_arm": ctrl_arms,
            "visual_gain": t_gain,
            "shortcut_suspect": suspect,
        }

    return {
        "official_pass_rate": official_pass_rate,
        "control_pass_rate": control_pass_rate,
        "best_control_arm_pass_rate": best_ctrl_rate,
        "visual_gain_over_best_control": visual_gain,
        "by_arm": by_arm,
        "shortcut_suspect_tasks": shortcut_suspect_tasks,
        "by_task": by_task,
    }


def _attach_control_and_ablation(
    res: dict[str, Any],
    control_tasks: dict[str, dict[str, Any]],
    control_dossier: list[dict[str, Any]],
    arm_stats: dict[tuple[str, str], dict[str, Any]],
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]],
    threshold: float | None,
    full_score: float | None,
) -> None:
    ctrl_summary = _finalize("control", control_tasks, threshold, [], full_score)
    res["control_task_count"] = ctrl_summary["task_count"]
    res["control_total_trials"] = ctrl_summary["total_trials"]
    res["control_tasks"] = ctrl_summary["tasks"]
    res["control_artifact_dossier"] = control_dossier
    res["modality_ablation"] = _build_modality_ablation(arm_stats, task_arm_stats)


def _scan_jsonl_into(
    path: pathlib.Path,
    display_ref: str,
    tasks: dict[str, dict[str, Any]],
    control_tasks: dict[str, dict[str, Any]],
    dossier: list[dict[str, Any]],
    control_dossier: list[dict[str, Any]],
    arm_stats: dict[tuple[str, str], dict[str, Any]],
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]],
    parse_errors: list[str],
    conflicts: list[str],
    threshold: float | None,
    full_score: float | None,
    *,
    role_probe_path: str | None = None,
) -> tuple[int, int, list[str]]:
    first_keys: list[str] = []
    non_empty_lines = 0
    dropped = 0
    probe_ref = role_probe_path or display_ref
    with path.open(encoding="utf-8-sig", errors="ignore") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            non_empty_lines += 1
            try:
                row = json.loads(line)
            except Exception as exc:
                dropped += 1
                parse_errors.append(f"{display_ref}:{lineno}: invalid JSON ({exc})")
                continue
            if not isinstance(row, dict):
                dropped += 1
                continue
            if not first_keys:
                first_keys = sorted(row.keys())[:15]
            task_id = _extract_receipt_task_id(row) or (str(row["id"]).strip() if row.get("id") not in (None, "") else "")
            if not task_id:
                dropped += 1
                parse_errors.append(f"{display_ref}:{lineno}: missing task_id key")
                continue
            model = _extract_model_name(row) or next(
                (str(row[k]).strip() for k in MODEL_COL_ALIASES if row.get(k) not in (None, "")),
                "unknown",
            )
            reward_val = next((_to_float(row[k]) for k in REWARD_COL_ALIASES if k in row and row[k] not in (None, "")), None)
            if reward_val is None:
                reward_val = _score(row)
            pass_val = next((_to_bool(row[k]) for k in PASS_FLAG_KEYS if k in row and row[k] not in (None, "")), None)
            if pass_val is None:
                flag_info = explicit_pass_flag(row)
                if flag_info is not None:
                    pass_val = flag_info[1]
            role, role_conflict = classify_trace_role(row, probe_ref)
            if role_conflict:
                conflicts.append(f"{display_ref}:{lineno}: {role_conflict}")
            explicit_arm = extract_trace_arm(row)
            arm = explicit_arm or ("control" if role == "control" else "official")
            target_tasks = control_tasks if role == "control" else tasks
            ok = _record_trial(target_tasks[task_id], model, reward_val, pass_val, threshold, conflicts, f"{display_ref}:{lineno} ({task_id})", full_score)
            if ok:
                drow = _dossier(task_id, model, f"{display_ref}:{lineno}", reward_val, pass_val, threshold, row)
                if role == "control" or explicit_arm or "role" in row or "trace_role" in row:
                    drow["role"] = role
                    drow["arm"] = arm
                if role == "control":
                    control_dossier.append(drow)
                else:
                    dossier.append(drow)
                _record_arm_stat(arm_stats, task_arm_stats, task_id, arm, role, reward_val, drow["passed"], full_score=full_score)
            else:
                dropped += 1
                parse_errors.append(f"{display_ref}:{lineno}: missing reward/passed/success field")
    return non_empty_lines, dropped, first_keys


def scan_jsonl(path: pathlib.Path, threshold: float | None = None, full_score: float | None = None) -> dict[str, Any]:
    tasks: dict[str, dict[str, Any]] = defaultdict(_new_entry)
    control_tasks: dict[str, dict[str, Any]] = defaultdict(_new_entry)
    dossier: list[dict[str, Any]] = []
    control_dossier: list[dict[str, Any]] = []
    arm_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(_new_arm_stat)
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(lambda: defaultdict(_new_arm_stat))
    parse_errors: list[str] = []
    conflicts: list[str] = []

    probe_ref = f"{path.parent.name}/{path.name}" if path.parent.name else path.name
    non_empty_lines, dropped, first_keys = _scan_jsonl_into(
        path, path.name, tasks, control_tasks, dossier, control_dossier,
        arm_stats, task_arm_stats, parse_errors, conflicts, threshold, full_score,
        role_probe_path=probe_ref,
    )

    warnings: list[str] = []
    if non_empty_lines > 0 and not any(t["trials"] for t in tasks.values()) and not any(t["trials"] for t in control_tasks.values()):
        warnings.append(
            f"Parsed {non_empty_lines} JSONL lines in {path.name} but matched 0 trials. "
            f"Expected task key in {TASK_COL_ALIASES} and score/pass key in {REWARD_COL_ALIASES + PASS_BOOL_ALIASES}; "
            f"first record keys: {first_keys}."
        )
    res = _finalize("jsonl", tasks, threshold, warnings, full_score, parse_errors=parse_errors, conflicts=conflicts, dropped=dropped)
    res["artifact_dossier"] = dossier
    if control_tasks or any(role == "control" or arm != "official" for arm, role in arm_stats):
        _attach_control_and_ablation(res, control_tasks, control_dossier, arm_stats, task_arm_stats, threshold, full_score)
    return res


NON_TRACE_MEDIA_DIRS = frozenset((
    "subtitles", "subtitle", "videos", "video", "frames", "hd_judge_frames", "images", "audio", "media",
))
TRACE_SUBDIR_NAMES = frozenset(("official_traces", "control_traces", "controls", "control", "traces"))


def _looks_like_trace_jsonl(path: pathlib.Path, sample_lines: int = 8) -> bool:
    """Return True if a JSONL file appears to contain scored trial records (or is empty/broken in a trace dir)."""
    checked = 0
    try:
        with path.open(encoding="utf-8-sig", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                checked += 1
                try:
                    row = json.loads(s)
                except ValueError:
                    # Keep malformed files inside trace scanning so genuine parse errors are surfaced
                    return True
                if isinstance(row, dict):
                    has_tid = bool(
                        _extract_receipt_task_id(row)
                        or (str(row["id"]).strip() if row.get("id") not in (None, "") else "")
                    )
                    has_sig = (
                        any(k in row and row[k] not in (None, "") for k in (*REWARD_COL_ALIASES, *PASS_FLAG_KEYS))
                        or _score(row) is not None
                        or explicit_pass_flag(row) is not None
                    )
                    if has_tid and has_sig:
                        return True
                if checked >= sample_lines:
                    break
    except OSError:
        return False
    return checked == 0


def _discover_jsonl_files(root: pathlib.Path, allowed, warnings: list[str]) -> list[pathlib.Path]:
    pending = deque([root])
    seen_dirs: set[pathlib.Path] = set()
    real_files: dict[pathlib.Path, pathlib.Path] = {}
    skipped = 0
    dup_links = 0
    while pending:
        folder = pending.pop()
        try:
            real = folder.resolve(strict=True)
            if real in seen_dirs:
                continue
            if not any(real.is_relative_to(p) for p in allowed):
                skipped += 1
                continue
            seen_dirs.add(real)
            entries = sorted(folder.iterdir(), reverse=True)
        except (OSError, RuntimeError):
            skipped += 1
            continue
        for path in entries:
            try:
                link = path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
                if link:
                    target = path.resolve(strict=True)
                    if not any(target.is_relative_to(p) for p in allowed):
                        skipped += 1
                        continue
                if path.is_dir():
                    if _is_bundled_benchauditor_examples(path):
                        continue
                    if path.name.lower() in NON_TRACE_MEDIA_DIRS:
                        continue
                    (pending.appendleft if link else pending.append)(path)
                elif path.is_file() and path.suffix.lower() == ".jsonl":
                    rfile = path.resolve(strict=True)
                    if rfile in real_files:
                        # Prefer real non-symlink path over symlink alias
                        if real_files[rfile].is_symlink() and not link:
                            real_files[rfile] = path
                        dup_links += 1
                    else:
                        real_files[rfile] = path
            except (OSError, RuntimeError):
                skipped += 1
    if skipped:
        warnings.append(
            f"Skipped {skipped} inaccessible paths or untrusted symlinks. "
            "Use --allow-link-root only for a trusted archive."
        )
    if dup_links:
        warnings.append(f"Deduplicated {dup_links} symlinked duplicate .jsonl trace alias(es).")
    return sorted(real_files.values())


def scan_jsonl_dir(
    root: pathlib.Path,
    threshold: float | None = None,
    full_score: float | None = None,
    *,
    link_roots=(),
) -> dict[str, Any]:
    """Scan a directory tree of multimodal/evaluation .jsonl trace logs with first-class official/control isolation."""
    tasks: dict[str, dict[str, Any]] = defaultdict(_new_entry)
    control_tasks: dict[str, dict[str, Any]] = defaultdict(_new_entry)
    dossier: list[dict[str, Any]] = []
    control_dossier: list[dict[str, Any]] = []
    arm_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(_new_arm_stat)
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(lambda: defaultdict(_new_arm_stat))
    warnings: list[str] = []
    parse_errors: list[str] = []
    conflicts: list[str] = []
    total_dropped = 0
    total_lines = 0
    scanned_files: list[str] = []
    skipped_non_trace: list[str] = []

    allowed = trusted_dirs((root, *link_roots))
    jsonl_files = _discover_jsonl_files(root, allowed, warnings)
    for jf in jsonl_files:
        rel_ref = jf.relative_to(root).as_posix()
        rel_parts = [p.lower() for p in jf.relative_to(root).parts[:-1]]
        in_trace_dir = any(p in TRACE_SUBDIR_NAMES for p in rel_parts) or root.name.lower() in TRACE_SUBDIR_NAMES
        if not in_trace_dir and not _looks_like_trace_jsonl(jf):
            skipped_non_trace.append(rel_ref)
            continue
        scanned_files.append(rel_ref)
        probe_ref = f"{root.name}/{rel_ref}"
        n_lines, dropped, _ = _scan_jsonl_into(
            jf, rel_ref, tasks, control_tasks, dossier, control_dossier,
            arm_stats, task_arm_stats, parse_errors, conflicts, threshold, full_score,
            role_probe_path=probe_ref,
        )
        total_lines += n_lines
        total_dropped += dropped

    if skipped_non_trace:
        warnings.append(
            f"Skipped {len(skipped_non_trace)} non-trace .jsonl file(s) without task/score keys: "
            + ", ".join(skipped_non_trace[:5])
        )
    if not jsonl_files:
        warnings.append(f"No .jsonl files found under {root}.")
    elif total_lines > 0 and not tasks and not control_tasks:
        warnings.append(f"Parsed {total_lines} JSONL lines across {len(scanned_files)} file(s) under {root} but matched 0 trials.")

    res = _finalize("jsonl_dir", tasks, threshold, warnings, full_score, parse_errors=parse_errors, conflicts=conflicts, dropped=total_dropped)
    res["scanned_jsonl_files"] = scanned_files
    res["artifact_dossier"] = dossier
    _attach_control_and_ablation(res, control_tasks, control_dossier, arm_stats, task_arm_stats, threshold, full_score)
    return res


def scan_csv(
    path: pathlib.Path,
    threshold: float | None = None,
    explicit_task_col: str | None = None,
    allow_unbounded: bool = False,
    full_score: float | None = None,
) -> dict[str, Any]:
    tasks: dict[str, dict[str, Any]] = defaultdict(_new_entry)
    control_tasks: dict[str, dict[str, Any]] = defaultdict(_new_entry)
    warnings: list[str] = []
    parse_errors: list[str] = []
    conflicts: list[str] = []
    ignored_cols: list[str] = []
    dossier: list[dict[str, Any]] = []
    control_dossier: list[dict[str, Any]] = []
    arm_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(_new_arm_stat)
    task_arm_stats: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(lambda: defaultdict(_new_arm_stat))
    dropped = 0

    raise_csv_field_limit()
    with path.open(encoding="utf-8-sig", errors="ignore", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        records = [(reader.line_num, row) for row in reader]
        all_rows = [row for _, row in records]

    lower_map = {c.lower().strip(): c for c in cols}
    if explicit_task_col:
        if explicit_task_col not in cols:
            raise ValueError(f"--task-col `{explicit_task_col}` not found in CSV headers: {cols}")
        task_col = explicit_task_col
    else:
        task_col = next((lower_map[k] for k in TASK_COL_ALIASES if k in lower_map), None)
        if task_col is None and cols:
            task_col = cols[0]
            warnings.append(
                f"No standard task-ID header found in {cols}; falling back to first column `{task_col}`. "
                "Pass `--task-col <column>` to override."
            )

    reward_col = next((lower_map[k] for k in REWARD_COL_ALIASES if k in lower_map), None)
    pass_col = next((lower_map[k] for k in PASS_BOOL_ALIASES if k in lower_map), None)
    model_col = next((lower_map[k] for k in MODEL_COL_ALIASES if k in lower_map), None)
    is_long_form = bool(reward_col or pass_col)

    model_cols: list[str] = []
    if not is_long_form:
        warnings.append("CSV appears to be a wide summary pass matrix (triage only; NOT inspectable trajectory evidence).")
        for c in cols:
            if c == task_col or c.lower().strip() in META_COLS_IGNORE:
                if c != task_col:
                    ignored_cols.append(c)
                continue
            vals = [_to_float(r.get(c)) for r in all_rows]
            nums = [v for v in vals if v is not None]
            if not nums:
                ignored_cols.append(c)
                continue
            if not allow_unbounded and any(v < 0.0 or v > 1.0 for v in nums):
                ignored_cols.append(c)
                warnings.append(
                    f"Ignored wide-CSV column `{c}` because values fall outside [0, 1] (sample={nums[0]}); "
                    "pass `--allow-unbounded` if this is an unbounded score column."
                )
                continue
            model_cols.append(c)

    probe_ref = f"{path.parent.name}/{path.name}" if path.parent.name else path.name
    for idx, row in records:
        if not task_col:
            continue
        raw_tid = row.get(task_col)
        task_id = raw_tid.strip() if isinstance(raw_tid, str) else ""
        if not task_id:
            dropped += 1
            parse_errors.append(f"{path.name}:{idx}: missing task_id value")
            continue
        if is_long_form:
            norm_row = {k.lower().strip(): v for k, v in row.items() if k is not None}
            model = str(row.get(model_col, "unknown")).strip() if model_col else "unknown"
            r_val = _to_float(row.get(reward_col)) if reward_col else None
            p_val = _to_bool(row.get(pass_col)) if pass_col else None
            role, role_conflict = classify_trace_role(norm_row, probe_ref)
            if role_conflict:
                conflicts.append(f"{path.name}:{idx}: {role_conflict}")
            explicit_arm = extract_trace_arm(norm_row)
            arm = explicit_arm or ("control" if role == "control" else "official")
            target_tasks = control_tasks if role == "control" else tasks
            ok = _record_trial(target_tasks[task_id], model, r_val, p_val, threshold, conflicts, f"{path.name}:{idx} ({task_id})", full_score)
            if ok:
                drow = _dossier(task_id, model, f"{path.name}:{idx}", r_val, p_val, threshold, norm_row)
                if role == "control" or explicit_arm or "role" in norm_row or "trace_role" in norm_row:
                    drow["role"] = role
                    drow["arm"] = arm
                if role == "control":
                    control_dossier.append(drow)
                else:
                    dossier.append(drow)
                _record_arm_stat(arm_stats, task_arm_stats, task_id, arm, role, r_val, drow["passed"], full_score=full_score)
            if not ok:
                dropped += 1
                parse_errors.append(f"{path.name}:{idx}: missing reward/passed value for `{task_id}`")
        else:
            row_recorded = False
            for c in model_cols:
                raw_cell = row.get(c)
                if raw_cell is None or str(raw_cell).strip() == "":
                    continue
                r_val = _to_float(raw_cell)
                if r_val is None:
                    dropped += 1
                    parse_errors.append(f"{path.name}:{idx}: non-numeric wide-CSV value {raw_cell!r} in `{task_id}/{c}`")
                    continue
                _record_trial(tasks[task_id], c, r_val, None, threshold, conflicts, f"{path.name}:{idx} ({task_id}/{c})", full_score)
                row_recorded = True
            if not row_recorded:
                dropped += 1
                parse_errors.append(f"{path.name}:{idx}: no valid model score for `{task_id}`")

    res = _finalize("csv", tasks, threshold, warnings, full_score, parse_errors=parse_errors, conflicts=conflicts, dropped=dropped)
    res["artifact_dossier"] = dossier
    if ignored_cols:
        res["ignored_csv_columns"] = ignored_cols
    if control_tasks or any(role == "control" or arm != "official" for arm, role in arm_stats):
        _attach_control_and_ablation(res, control_tasks, control_dossier, arm_stats, task_arm_stats, threshold, full_score)
    return res


def _finalize(
    fmt: str,
    raw_tasks: dict[str, dict[str, Any]],
    threshold: float | None,
    warnings: list[str],
    full_score: float | None,
    parse_errors: list[str] | None = None,
    conflicts: list[str] | None = None,
    dropped: int = 0,
) -> dict[str, Any]:
    task_rows = []
    zero_full_credit = []
    full_credit = []
    partial_only = []
    total_trials = 0
    for tid, info in sorted(raw_tasks.items()):
        trials = info["trials"]
        passed = info["passed"]
        fc = info["full_credit"]
        rewards = info["rewards"]
        if not trials:
            continue
        total_trials += trials
        decided = info["decided"]
        pass_rate = round(passed / decided, 4) if decided else None
        known_max = full_score is not None and len(rewards) == trials and max(rewards) <= full_score
        fc_rate = round(fc / trials, 4) if known_max else None
        mean_r = round(math.fsum(r / len(rewards) for r in rewards), 4) if rewards else None
        min_r = min(rewards, default=None)
        max_r = max(rewards, default=None)
        if known_max and fc == 0:
            zero_full_credit.append(tid)
            if max_r > 0:
                partial_only.append(tid)
        elif known_max and fc == trials:
            full_credit.append(tid)
        top_fails = sorted(
            [
                {"test": k, "fail": v["fail"], "pass": v["pass"], "sample_error": v["sample_error"]}
                for k, v in info["failing_tests"].items()
                if v["fail"] > 0
            ],
            key=lambda x: -x["fail"],
        )[:5]
        task_rows.append(
            {
                "task_id": tid,
                "trials": trials,
                "passed_count": passed,
                "unknown_pass_count": trials - decided,
                "pass_rate": pass_rate,
                "full_credit_passed": fc if known_max else None,
                "full_credit_rate": fc_rate,
                "mean_reward": mean_r,
                "min_reward": min_r,
                "max_reward": max_r,
                "rewards_sample": rewards[:10],
                "by_model": {m: (f"{v[0]}/{v[1]}" if v[1] else None) for m, v in sorted(info["models"].items())},
                "top_failing_assertions": top_fails,
            }
        )
    complete_scale = bool(task_rows) and all(t["full_credit_rate"] is not None for t in task_rows)
    return {
        "format": fmt,
        "pass_threshold": threshold,
        "full_score": full_score,
        "warnings": warnings,
        "parse_error_count": len(parse_errors or []),
        "parse_errors": (parse_errors or [])[:25],
        "dropped_record_count": dropped,
        "conflict_count": len(conflicts or []),
        "conflicts": (conflicts or [])[:25],
        "task_count": len(task_rows),
        "total_trials": total_trials,
        "zero_full_credit_count": len(zero_full_credit) if complete_scale else None,
        "zero_full_credit_tasks": zero_full_credit,
        "partial_credit_only_tasks": partial_only,
        "full_credit_count": len(full_credit) if complete_scale else None,
        "full_credit_tasks": full_credit,
        "missing_trace_tasks": None,
        "tasks": task_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forensic trace scanner for benchmark audits.")
    parser.add_argument("target", help="Path to an evaluation run directory, JSONL file, or results CSV")
    parser.add_argument("--allow-link-root", action="append", default=[], type=pathlib.Path,
                        help="Additional trusted archive directory for symlinks (repeatable)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--task-ids", type=pathlib.Path, help="JSON array of all intended task IDs")
    scope.add_argument("--tasks-dir", help="Optional task directory to detect tasks missing from public traces")
    parser.add_argument("--task-col", help="Explicit task ID column name for CSV input")
    parser.add_argument("--pass-threshold", type=float, help="Official minimum passing score, if defined")
    parser.add_argument("--full-score", type=float, help="Official maximum score, if defined")
    parser.add_argument("--allow-unbounded", action="store_true", help="Allow wide-CSV score columns with values outside [0, 1]")
    parser.add_argument("--out", help="Optional path to write full JSON summary")
    parser.add_argument("--top", type=int, default=15, help="Number of anomalous tasks to print")
    args = parser.parse_args(argv)

    if any(x is not None and not math.isfinite(x) for x in (args.pass_threshold, args.full_score)):
        parser.error("Score bounds must be finite")
    if args.pass_threshold is not None and args.full_score is not None and args.pass_threshold > args.full_score:
        parser.error("Passing threshold exceeds maximum score")
    p = pathlib.Path(args.target)
    if not p.exists():
        print(f"ERROR: path not found: {p}", file=sys.stderr)
        return 2

    if args.tasks_dir and not pathlib.Path(args.tasks_dir).is_dir():
        parser.error(f"Task directory not found: {args.tasks_dir}")
    expected_ids: set[str] | None = None
    ids: list[str] = []
    disk_tasks: list[str] = []
    if args.task_ids:
        try:
            ids = json.loads(args.task_ids.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if (not isinstance(ids, list) or not ids or not all(isinstance(t, str) and t.strip() and t == t.strip() for t in ids)
                or len(set(ids)) != len(ids)):
            parser.error("Expected a non-empty array of unique task IDs")
        expected_ids = set(ids)
    elif args.tasks_dir:
        td = pathlib.Path(args.tasks_dir)
        if td.is_dir():
            disk_tasks = sorted(
                d.name
                for d in td.iterdir()
                if d.is_dir()
                and not d.name.startswith(".")
                and any((d / m).exists() for m in ("task.md", "instruction.md", "prompt.txt", "task.yaml", "task.toml", "task.json", "task.star", "public-prompt.json"))
            )
            if disk_tasks:
                expected_ids = set(disk_tasks)

    if p.is_dir():
        try:
            allowed_preview = trusted_dirs((p, *args.allow_link_root))
            jsonl_files = _discover_jsonl_files(p, allowed_preview, [])
            has_multimodal_trace_dirs = any(
                any(part.lower() in ("official_traces", "control_traces") for part in jf.relative_to(p).parts[:-1])
                for jf in jsonl_files
            )
            if has_multimodal_trace_dirs:
                result = scan_jsonl_dir(p, threshold=args.pass_threshold, full_score=args.full_score,
                                        link_roots=args.allow_link_root)
            else:
                harbor_res = scan_harbor_tree(p, threshold=args.pass_threshold, full_score=args.full_score,
                                              link_roots=args.allow_link_root, expected_ids=expected_ids)
                scored_harbor = harbor_res["total_trials"] + harbor_res.get("control_total_trials", 0)
                trace_jsonls = [jf for jf in jsonl_files if _looks_like_trace_jsonl(jf)]
                if scored_harbor == 0 and trace_jsonls:
                    result = scan_jsonl_dir(p, threshold=args.pass_threshold, full_score=args.full_score,
                                            link_roots=args.allow_link_root)
                else:
                    result = harbor_res
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    elif p.suffix.lower() == ".jsonl":
        result = scan_jsonl(p, threshold=args.pass_threshold, full_score=args.full_score)
    elif p.suffix.lower() == ".csv":
        result = scan_csv(p, threshold=args.pass_threshold, full_score=args.full_score, explicit_task_col=args.task_col, allow_unbounded=args.allow_unbounded)
    else:
        print(f"ERROR: unsupported input type: {p}", file=sys.stderr)
        return 2

    if args.task_ids:
        seen = {t["task_id"] for t in result["tasks"]}
        result["missing_trace_tasks"] = sorted(set(ids) - seen)
        result["unexpected_trace_tasks"] = sorted(seen - set(ids))
        if result["unexpected_trace_tasks"]:
            result["warnings"].append("Some indexed task IDs are outside the supplied scope. Check run naming and versions.")
    if args.tasks_dir:
        td = pathlib.Path(args.tasks_dir)
        if td.is_dir():
            seen = {t["task_id"] for t in result["tasks"]}
            if disk_tasks:
                result["missing_trace_tasks"] = [t for t in disk_tasks if t not in seen]
            else:
                result["warnings"].append(
                    f"--tasks-dir `{td}` contains no direct task folders (check task manifests or use --task-ids); "
                    "skipped missing-trace enumeration."
                )

    if args.task_ids or args.tasks_dir:
        expected = ids if args.task_ids else disk_tasks
        if expected and seen and seen.isdisjoint(expected):
            result["warnings"].append("No matching task IDs. Check the selected directory and run naming.")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for w in result["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    gaps = sum(bool(row["check_for"]) for row in result["artifact_dossier"])
    if gaps:
        print(f"Inspect {gaps} indexed run(s) for missing or embedded evidence. See artifact_dossier[].check_for.")
    if result["missing_trace_tasks"] is None:
        print("Task coverage unchecked. Supply --task-ids for a comparison.")
    else:
        print(f"Tasks without indexed scores or flags: {len(result['missing_trace_tasks'])}")
    print(
        f"Scanned format={result['format']} threshold={result['pass_threshold']} tasks={result['task_count']} "
        f"trials={result['total_trials']} zero_full_credit={result['zero_full_credit_count']} "
        f"full_credit={result['full_credit_count']} "
        f"parse_errors={result['parse_error_count']} conflicts={result['conflict_count']}"
    )
    if result.get("control_total_trials"):
        ab = result.get("modality_ablation") or {}
        print(
            f"Control arms (excluded from official denominator): tasks={result.get('control_task_count', 0)} "
            f"trials={result['control_total_trials']} "
            f"official_pass={ab.get('official_pass_rate')} best_control={ab.get('best_control_arm_pass_rate')} "
            f"visual_gain={ab.get('visual_gain_over_best_control')} "
            f"shortcut_suspects={len(ab.get('shortcut_suspect_tasks') or [])}"
        )
    if result["full_credit_count"] is None:
        print("Full-credit totals unknown. Check the official maximum and score availability.")
    if result["zero_full_credit_tasks"]:
        print(f"Tasks where no indexed run earned full credit (top {args.top}): {', '.join(result['zero_full_credit_tasks'][:args.top])}")
    if result["partial_credit_only_tasks"]:
        print(f"Partial-credit-only tasks: {', '.join(result['partial_credit_only_tasks'][:args.top])}")
    if result["full_credit_tasks"]:
        print(f"Tasks where every indexed run earned full credit (top {args.top}): {', '.join(result['full_credit_tasks'][:args.top])}")
    if result["missing_trace_tasks"]:
        print(f"Tasks without indexed results ({len(result['missing_trace_tasks'])}): {', '.join(result['missing_trace_tasks'][:args.top])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
