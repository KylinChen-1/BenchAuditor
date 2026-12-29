"""Split a frozen scope. Merge validated reviews without changing any verdict."""
import argparse
import copy
import json
from pathlib import Path

from lint_report import add_checks, load_checked
from validation import strict_json

_SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


def _as_str_list(val):
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    if isinstance(val, list):
        return [str(x).strip() for x in val if isinstance(x, str) and x.strip()]
    return []


def _merge_harness_finding(existing, incoming, part):
    hid = incoming["id"].strip()
    for field in ("title", "summary"):
        old_v = str(existing.get(field) or "").strip()
        new_v = str(incoming.get(field) or "").strip()
        if old_v and new_v and old_v != new_v:
            raise ValueError(f"{part}: conflicting systemic_harness_findings.{field} for {hid!r}")
        if not old_v and new_v:
            existing[field] = new_v
    old_sev = str(existing.get("severity") or "").strip().lower()
    new_sev = str(incoming.get("severity") or "").strip().lower()
    if new_sev and _SEVERITY_RANK.get(new_sev, 0) > _SEVERITY_RANK.get(old_sev, 0):
        existing["severity"] = new_sev
    for list_field in ("affected_scope", "evidence"):
        merged_items = _as_str_list(existing.get(list_field))
        for item in _as_str_list(incoming.get(list_field)):
            if item not in merged_items:
                merged_items.append(item)
        if merged_items:
            existing[list_field] = merged_items


def _merge_group_impact(batch_impacts, merged_tasks):
    if not batch_impacts:
        return None
    groups = {}
    for t in merged_tasks:
        gid = t.get("group_id")
        if isinstance(gid, str) and gid.strip():
            groups.setdefault(gid.strip(), []).append(t)
    rules = {
        str(gi.get("scoring_rule")).strip()
        for gi in batch_impacts
        if isinstance(gi.get("scoring_rule"), str) and gi.get("scoring_rule").strip()
    }
    if groups:
        total_groups = len(groups)
        contaminated = sum(
            1 for gtasks in groups.values()
            if any(str(t.get("verdict", "")).strip() == "Refused" for t in gtasks)
        )
        total_tasks = sum(len(gtasks) for gtasks in groups.values())
        refused_tasks = sum(
            1 for gtasks in groups.values() for t in gtasks
            if str(t.get("verdict", "")).strip() == "Refused"
        )
        task_rate = (refused_tasks / total_tasks) if total_tasks else 0.0
        group_rate = (contaminated / total_groups) if total_groups else 0.0
        amp = round(group_rate / task_rate, 2) if task_rate > 0 else 0.0
        out = {
            "total_groups": total_groups,
            "contaminated_groups": contaminated,
            "contaminated_group_rate": round(group_rate, 4),
            "refused_task_rate": round(task_rate, 4),
            "mean_worst_case_drop": round(group_rate, 4),
            "amplification_factor": amp,
        }
        if len(rules) == 1:
            out["scoring_rule"] = next(iter(rules))
        else:
            out["scoring_rule"] = "Merged across batches from task group_id (any Refused task contaminates its group)"
        return out
    if len(batch_impacts) == 1:
        return copy.deepcopy(batch_impacts[0])
    total_groups = sum(int(gi["total_groups"]) for gi in batch_impacts)
    contaminated = sum(int(gi["contaminated_groups"]) for gi in batch_impacts)
    weighted_drop = sum(float(gi["mean_worst_case_drop"]) * int(gi["total_groups"]) for gi in batch_impacts)
    mean_drop = round(weighted_drop / total_groups, 4) if total_groups else 0.0
    total_tasks = len(merged_tasks)
    refused_tasks = sum(1 for t in merged_tasks if str(t.get("verdict", "")).strip() == "Refused")
    task_rate = (refused_tasks / total_tasks) if total_tasks else 0.0
    group_rate = (contaminated / total_groups) if total_groups else 0.0
    amp = round(group_rate / task_rate, 2) if task_rate > 0 else 0.0
    out = {
        "total_groups": total_groups,
        "contaminated_groups": contaminated,
        "contaminated_group_rate": round(group_rate, 4),
        "refused_task_rate": round(task_rate, 4),
        "mean_worst_case_drop": mean_drop,
        "amplification_factor": amp,
    }
    if len(rules) == 1:
        out["scoring_rule"] = next(iter(rules))
    return out


def read(path):
    return strict_json(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def scope(path):
    ids = read(path / "task_ids.json")
    if (not isinstance(ids, list) or not ids
            or not all(isinstance(i, str) and i and i == i.strip() for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"{path}: expected unique nonempty task IDs")
    return ids


def split(root, size):
    ids = scope(root)
    directory = root / "batches"
    directory.mkdir()
    for i in range(0, len(ids), size):
        part = directory / f"{i // size + 1:04d}"
        part.mkdir()
        save(part / "task_ids.json", ids[i:i + size])


def merge(root, args):
    ids = scope(root)
    parts = sorted(p for p in (root / "batches").iterdir() if p.is_dir())
    chunks = [scope(p) for p in parts]
    if any(len(chunk) > 5 for chunk in chunks) or sum(chunks, []) != ids:
        raise ValueError("Batch scopes must cover the frozen list exactly once, in order")
    tasks, notes, candidates, run_facts = {}, {}, {}, {}
    batch_rf_records = []
    modes, sources, methods, boundaries = set(), [], [], []
    harness_by_id = {}
    batch_group_impacts = []
    modalities = set()
    identity = None
    for part, chunk in zip(parts, chunks):
        args.audit_json = part / "audit.json"
        args.task_ids = args.candidates = args.run_facts = None
        audit, errors = load_checked(args)
        if errors:
            raise ValueError(f"{part}: " + "\n".join(errors))
        notes_path = part / "score_notes.json"
        if notes_path.exists():
            first = read(notes_path)
            if not isinstance(first, dict) or set(first) != set(chunk) or not all(
                    isinstance(x, str) and x.strip() for x in first.values()):
                raise ValueError(f"{part}: invalid score_notes.json for assigned tasks")
            notes.update(first)
        rf_path = part / "run_facts.json"
        if rf_path.exists():
            part_rf = read(rf_path)
            part_keys = set(part_rf) - {"_meta"} if isinstance(part_rf, dict) else set()
            if not isinstance(part_rf, dict) or not part_keys <= set(chunk):
                raise ValueError(f"{part}: invalid run_facts.json for assigned tasks")
            part_meta = part_rf.get("_meta") if isinstance(part_rf.get("_meta"), dict) else None
            part_tasks_rf = {k: copy.deepcopy(v) for k, v in part_rf.items() if k != "_meta"}
            batch_rf_records.append((chunk, part_tasks_rf, copy.deepcopy(part_meta)))
            run_facts.update(part_tasks_rf)
        else:
            batch_rf_records.append((chunk, {}, None))
        candidates.update(read(part / "candidates.json"))
        key = (audit.get("benchmark"), audit.get("version"))
        if not all(isinstance(x, str) and x.strip() for x in key) or (identity and key != identity):
            raise ValueError(f"{part}: missing or inconsistent benchmark or version")
        identity = key
        modes.add(audit["scope_mode"])
        if audit.get("modality"):
            modalities.add(str(audit["modality"]).strip().lower())
        for hf in audit.get("systemic_harness_findings") or []:
            if isinstance(hf, dict) and isinstance(hf.get("id"), str) and hf["id"].strip():
                hid = hf["id"].strip()
                if hid not in harness_by_id:
                    entry = copy.deepcopy(hf)
                    entry["id"] = hid
                    if "affected_scope" in entry:
                        entry["affected_scope"] = _as_str_list(entry["affected_scope"])
                    if "evidence" in entry:
                        entry["evidence"] = _as_str_list(entry["evidence"])
                    harness_by_id[hid] = entry
                else:
                    _merge_harness_finding(harness_by_id[hid], hf, part)
        if isinstance(audit.get("group_impact"), dict):
            batch_group_impacts.append(audit["group_impact"])
        for name, output in [("trace_sources", sources), ("boundaries", boundaries)]:
            values = audit.get(name, [])
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
                raise ValueError(f"{part}: invalid {name}")
            for value in values:
                if name == "boundaries":
                    value = f"{part.name}: {value}"
                if value not in output:
                    output.append(value)
        method = audit.get("counter_review_method")
        if not isinstance(method, str) or not method.strip():
            raise ValueError(f"{part}: record actual counter_review_method")
        if method not in methods:
            methods.append(method)
        tasks.update({t["task_id"]: t for t in audit["tasks"]})

    # Reconcile run_facts `_meta` across batches without clobbering distinct `input_alignment`
    metas_present = [m for _, _, m in batch_rf_records if isinstance(m, dict)]
    if metas_present:
        alignments = [
            m.get("input_alignment")
            for _, _, m in batch_rf_records
            if isinstance(m, dict) and isinstance(m.get("input_alignment"), dict)
        ]
        all_same_alignment = (
            len(alignments) == len(batch_rf_records)
            and all(a == alignments[0] for a in alignments)
        )
        merged_meta = {}
        for m in metas_present:
            for k, v in m.items():
                if k == "input_alignment" and not all_same_alignment:
                    continue
                if k not in merged_meta:
                    merged_meta[k] = copy.deepcopy(v)
        if alignments and not all_same_alignment:
            # Push each batch's `_meta.input_alignment` down to its tasks that lack task-level alignment
            for chunk, part_tasks_rf, part_meta in batch_rf_records:
                if not isinstance(part_meta, dict) or not isinstance(part_meta.get("input_alignment"), dict):
                    continue
                batch_align = part_meta["input_alignment"]
                for tid in chunk:
                    existing_rf = run_facts.get(tid)
                    if isinstance(existing_rf, dict):
                        if not isinstance(existing_rf.get("input_alignment"), dict):
                            existing_rf["input_alignment"] = copy.deepcopy(batch_align)
                    elif existing_rf is None:
                        run_facts[tid] = {"input_alignment": copy.deepcopy(batch_align)}
        if merged_meta:
            run_facts = {"_meta": merged_meta, **run_facts}

    merged_tasks = [tasks[i] for i in ids]
    merged = dict(benchmark=identity[0], version=identity[1],
                  scope_mode=next(iter(modes)) if len(modes) == 1 else "Mixed",
                  trace_sources=sources, boundaries=boundaries,
                  counter_review_method=" / ".join(methods), tasks=merged_tasks)
    if len(modalities) == 1:
        merged["modality"] = next(iter(modalities))
    elif len(modalities) > 1:
        merged["modality"] = "multimodal"
    if harness_by_id:
        merged["systemic_harness_findings"] = list(harness_by_id.values())
    merged_gi = _merge_group_impact(batch_group_impacts, merged_tasks)
    if merged_gi is not None:
        merged["group_impact"] = merged_gi
    save(root / "candidates.json", candidates)
    if notes:
        save(root / "score_notes.json", notes)
    if run_facts:
        save(root / "run_facts.json", run_facts)
    save(root / "audit.json", merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("split", "merge"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--size", type=int, default=5, choices=range(1, 6))
    add_checks(parser)
    args = parser.parse_args()
    try:
        if args.action == "split":
            split(args.root, args.size)
        else:
            merge(args.root, args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
