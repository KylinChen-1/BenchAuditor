"""Split a frozen scope. Merge validated reviews without changing any verdict."""
import argparse
import json
from pathlib import Path

from lint_report import add_checks, load_checked
from validation import strict_json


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
    modes, sources, methods, boundaries = set(), [], [], []
    harness_by_id = {}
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
            run_facts.update(part_rf)
        candidates.update(read(part / "candidates.json"))
        key = (audit.get("benchmark"), audit.get("version"))
        if not all(isinstance(x, str) and x.strip() for x in key) or (identity and key != identity):
            raise ValueError(f"{part}: missing or inconsistent benchmark or version")
        identity = key
        modes.add(audit["scope_mode"])
        if audit.get("modality"):
            modalities.add(str(audit["modality"]).strip())
        for hf in audit.get("systemic_harness_findings") or []:
            if isinstance(hf, dict) and isinstance(hf.get("id"), str):
                harness_by_id.setdefault(hf["id"].strip(), hf)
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
    merged = dict(benchmark=identity[0], version=identity[1],
                  scope_mode=next(iter(modes)) if len(modes) == 1 else "Mixed",
                  trace_sources=sources, boundaries=boundaries,
                  counter_review_method=" / ".join(methods), tasks=[tasks[i] for i in ids])
    if len(modalities) == 1:
        merged["modality"] = next(iter(modalities))
    elif len(modalities) > 1:
        merged["modality"] = "multimodal"
    if harness_by_id:
        merged["systemic_harness_findings"] = list(harness_by_id.values())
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
