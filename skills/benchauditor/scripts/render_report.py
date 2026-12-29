#!/usr/bin/env python3
"""Deterministic Markdown report generator from structured `audit.json`.

Reads the task list, candidate findings and review records. Checks local
evidence and compares the rendered report with the review before writing.

Usage:
  python3 render_report.py audit.json --out audit_report.md
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections import Counter
from typing import Any

import lint_report

CATEGORY_LABELS = {
    "C1": "C1 (Incorrect Reference Answer or Grading Logic)",
    "C2": "C2 (Unstated Requirement)",
    "C3": "C3 (Critical Omission)",
    "C4": "C4 (Answer Leak or Scoring Bypass)",
    "C5": "C5 (Other Validity Defect)",
}


def _cell_safe(val: Any) -> str:
    """Sanitize values embedded inside Markdown table cells (prevent pipe/newline injection)."""
    return str(val or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "'").strip()


def _extract_intrinsic(task: dict[str, Any]) -> tuple[str | None, str | None]:
    iv = task.get("intrinsic_verdict")
    if isinstance(iv, str) and iv.strip():
        return iv.strip(), None
    if isinstance(iv, dict):
        v = str(iv.get("verdict") or "").strip() or None
        c = str(iv.get("category") or "").strip() or None
        return v, c
    return None, None


def _compute_group_impact(data: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any] | None:
    gi = data.get("group_impact")
    if isinstance(gi, dict):
        return gi
    groups: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        gid = t.get("group_id")
        if isinstance(gid, str) and gid.strip():
            groups.setdefault(gid.strip(), []).append(t)
    if not groups:
        return None
    total_groups = len(groups)
    contaminated = sum(1 for gtasks in groups.values() if any(t["verdict"] == "Refused" for t in gtasks))
    total_tasks = sum(len(gtasks) for gtasks in groups.values())
    refused_tasks = sum(1 for gtasks in groups.values() for t in gtasks if t["verdict"] == "Refused")
    task_rate = (refused_tasks / total_tasks) if total_tasks else 0.0
    group_rate = (contaminated / total_groups) if total_groups else 0.0
    amp = round(group_rate / task_rate, 2) if task_rate > 0 else 0.0
    return {
        "total_groups": total_groups,
        "contaminated_groups": contaminated,
        "contaminated_group_rate": round(group_rate, 4),
        "refused_task_rate": round(task_rate, 4),
        "mean_worst_case_drop": round(group_rate, 4),
        "amplification_factor": amp,
        "scoring_rule": "Auto-derived from task group_id (any Refused task contaminates its group)",
    }


def _task_annotations(t: dict[str, Any]) -> str:
    notes: list[str] = []
    gid = t.get("group_id")
    if isinstance(gid, str) and gid.strip():
        notes.append(f"Group: {_cell_safe(gid)}")
    iv_v, iv_c = _extract_intrinsic(t)
    if iv_v:
        label = f"{iv_v}/{iv_c}" if iv_c and iv_c != "None" else iv_v
        notes.append(f"Intrinsic: {_cell_safe(label)}")
    return (" [" + "; ".join(notes) + "]") if notes else ""


def render_markdown(data: dict[str, Any]) -> str:
    benchmark = data.get("benchmark", "Unnamed Benchmark")
    version = data.get("version", "unspecified")
    scope_mode = str(data.get("scope_mode", "Mixed")).strip()
    raw_ts = data.get("trace_sources")
    trace_sources = [raw_ts] if isinstance(raw_ts, str) else (raw_ts or ["None supplied"])
    raw_bd = data.get("boundaries")
    boundaries = [raw_bd] if isinstance(raw_bd, str) else (raw_bd or ["No additional execution blockers recorded."])
    counter_review = str(data.get("counter_review_method") or "").strip() or "Not recorded"
    tasks: list[dict[str, Any]] = [
        {
            **t,
            "task_id": str(t.get("task_id", "")).strip(),
            "verdict": str(t.get("verdict", "")).strip(),
            "category": str(t.get("category", "")).strip(),
            "fault_location": str(t.get("fault_location", "")).strip(),
            "persistence": str(t.get("persistence", "")).strip(),
        }
        for t in (data.get("tasks") or [])
    ]

    total = len(tasks)
    by_verdict = Counter(t["verdict"] for t in tasks)
    acc_n = by_verdict["Accepted"]
    dbt_n = by_verdict["Doubtful"]
    ref_n = by_verdict["Refused"]

    def pct(n: int) -> str:
        return f"{(100.0 * n / total):.1f}%" if total else "0.0%"

    ref_by_cat = Counter(t["category"] for t in tasks if t["verdict"] == "Refused")
    dbt_by_cat = Counter(t["category"] for t in tasks if t["verdict"] == "Doubtful")

    lines: list[str] = [
        f"# {benchmark} — Audit Report",
        "",
        "## 1. Executive Summary",
        "",
        "Each verdict describes a benchmark task. Accepted means grader execution was verified (pass-verified, continuous-scored, or fail-only-verified under strict guards) and no material issue remains. "
        "Doubtful means an unresolved defect concern remains, or required evidence is missing (Doubtful / Unverified means missing evidence, not a confirmed defect). Refused means the review established a material defect.",
        "",
        f"Scope Mode: {scope_mode}. " + {
            "mixed": "Some tasks have matching runs. Others were reviewed from source files alone.",
            "source-only": "The review used only the task files and grading rules.",
            "trace-backed": "The review used existing runs alongside task files and grading rules.",
        }.get(scope_mode.lower(), ""),
        "",
        "| Verdict | Count | Share |",
        "| --- | ---: | ---: |",
        f"| Accepted | {acc_n} | {pct(acc_n)} |",
        f"| Doubtful | {dbt_n} | {pct(dbt_n)} |",
        f"| Refused | {ref_n} | {pct(ref_n)} |",
        f"| Total | {total} | 100.0% |",
    ]

    harness_findings = [h for h in (data.get("systemic_harness_findings") or []) if isinstance(h, dict)]
    has_intrinsic = any(_extract_intrinsic(t)[0] is not None for t in tasks)
    if harness_findings or has_intrinsic:
        lines.extend(["", "### Two-Layer Verdict Breakdown (Harness vs. Intrinsic Task Quality)", ""])
        if has_intrinsic:
            intr_counts = Counter(_extract_intrinsic(t)[0] or t["verdict"] for t in tasks)
            lines.extend([
                "| Verdict Layer | Accepted | Doubtful | Refused |",
                "| --- | ---: | ---: | ---: |",
                f"| Observed (Combined) | {acc_n} | {dbt_n} | {ref_n} |",
                f"| Intrinsic Task Quality | {intr_counts['Accepted']} | {intr_counts['Doubtful']} | {intr_counts['Refused']} |",
                "",
            ])
        if harness_findings:
            lines.extend([
                "| Harness ID | Severity | Scope | Summary & Evidence |",
                "| --- | --- | --- | --- |",
            ])
            for hf in harness_findings:
                hid = _cell_safe(hf.get("id", ""))
                sev = _cell_safe(hf.get("severity", ""))
                raw_scope = hf.get("affected_scope", "unspecified")
                scope_str = ", ".join(str(x) for x in raw_scope) if isinstance(raw_scope, list) else str(raw_scope)
                ev = hf.get("evidence") or []
                ev_list = ev if isinstance(ev, list) else [ev]
                cites = ", ".join(f"`{_cell_safe(x)}`" for x in ev_list if str(x).strip())
                title = _cell_safe(hf.get("title", ""))
                summ = _cell_safe(hf.get("summary", ""))
                lines.append(f"| `{hid}` | {sev} | {_cell_safe(scope_str)} | **{title}**: {summ} ({cites}) |")

    lines.extend([
        "",
        "## 2. Scope & Version",
        "",
        f"- Benchmark: {benchmark}",
        f"- Version / Revision: `{version}`",
        f"- Total Tasks Audited: {total}",
        f"- Trace Sources: {', '.join(str(x) for x in trace_sources)}",
        "",
        "## 3. Defect Distribution",
        "",
        "| Category | Refused | Doubtful | Total |",
        "| --- | ---: | ---: | ---: |",
    ])

    for c in ("C1", "C2", "C3", "C4", "C5"):
        rn = ref_by_cat[c]
        dn = dbt_by_cat[c]
        lines.append(f"| {CATEGORY_LABELS[c]} | {rn} | {dn} | {rn + dn} |")

    unv_d = dbt_by_cat["Unverified"]
    if unv_d > 0:
        lines.append(f"| Unverified (Missing or Incompatible Evidence) | 0 | {unv_d} | {unv_d} |")

    group_impact = _compute_group_impact(data, tasks)
    if group_impact is not None:
        tg = group_impact.get("total_groups", 0)
        cg = group_impact.get("contaminated_groups", 0)
        cg_pct = f"{(100.0 * cg / tg):.1f}%" if tg else "0.0%"
        drop = group_impact.get("mean_worst_case_drop", 0.0)
        amp = group_impact.get("amplification_factor", 0.0)
        rule = str(group_impact.get("scoring_rule") or "").strip()
        lines.extend([
            "",
            "### Group-Level Non-Linear Amplification Impact",
            "",
        ])
        if rule:
            lines.append(f"- Scoring Rule: {_cell_safe(rule)}")
        lines.extend([
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Total Groups | {tg} |",
            f"| Contaminated Groups | {cg} ({cg_pct}) |",
            f"| Mean Worst-Case Drop | {drop} |",
            f"| Amplification Factor | {amp}x |",
        ])

    lines.extend(["", "## 4. Representative Cases", ""])
    rep_tasks = [t for t in tasks if t["verdict"] == "Refused"][:3]
    if not rep_tasks:
        rep_tasks = [t for t in tasks if t["verdict"] == "Doubtful"][:3]
    if rep_tasks:
        for t in rep_tasks:
            ev = t.get("evidence") or []
            ev_list = ev if isinstance(ev, list) else [ev]
            cites = ", ".join(f"`{_cell_safe(x)}`" for x in ev_list[:3] if str(x).strip())
            lines.append(f"- **`{_cell_safe(t['task_id'])}` ({t['verdict']} / {t['category']})**: {_cell_safe(t.get('summary', ''))} ({cites})")
    else:
        lines.append("- No `Refused` or `Doubtful` defects observed in this audit.")

    lines.extend(["", "## 5. Task-Level Ledger", ""])

    lines.extend([
        "Tags identify where the issue arises (Input, Evaluator or a missing-evidence Blocker) "
        "and whether it is inherent to this revision (Persistent) or depends on the circumstances (Conditional).",
        "",
    ])
    ref_tasks = [t for t in tasks if t["verdict"] == "Refused"]
    if ref_tasks:
        lines.extend([
            "### Refused",
            "",
            "| Task ID | Category | Tags | Evidence & Summary |",
            "| --- | --- | --- | --- |",
        ])
        for t in ref_tasks:
            ev = t.get("evidence") or []
            cites = ", ".join(f"`{_cell_safe(x)}`" for x in (ev if isinstance(ev, list) else [ev]))
            tags = f"[{t['fault_location']}] [{t['persistence']}]"
            summary = _cell_safe(t.get("summary", "")) + _task_annotations(t)
            lines.append(f"| `{_cell_safe(t['task_id'])}` | {t['category']} | {tags} | {summary} ({cites}) |")
        lines.append("")

    dbt_tasks = [t for t in tasks if t["verdict"] == "Doubtful"]
    if dbt_tasks:
        lines.extend([
            "### Doubtful",
            "",
            "| Task ID | Category | Tags | Evidence & Summary |",
            "| --- | --- | --- | --- |",
        ])
        for t in dbt_tasks:
            ev = t.get("evidence") or []
            cites = ", ".join(f"`{_cell_safe(x)}`" for x in (ev if isinstance(ev, list) else [ev]))
            tags = f"[{t['fault_location']}] [{t['persistence']}]"
            summary = _cell_safe(t.get("summary", "")) + _task_annotations(t)
            lines.append(f"| `{_cell_safe(t['task_id'])}` | {t['category']} | {tags} | {summary} ({cites}) |")
        lines.append("")

    acc_tasks = [t for t in tasks if t["verdict"] == "Accepted"]
    if acc_tasks:
        lines.extend([
            "### Accepted",
            "",
            "| Task ID | Evidence Basis | Execution Receipt | Summary |",
            "| --- | --- | --- | --- |",
        ])
        for t in acc_tasks:
            basis = _cell_safe(t.get("evidence_basis", ""))
            receipt = _cell_safe(t.get("execution_receipt", ""))
            summary = _cell_safe(t.get("summary", "")) + _task_annotations(t)
            lines.append(f"| `{_cell_safe(t['task_id'])}` | `{basis}` | `{receipt}` | {summary} |")
        lines.append("")

    lines.extend(["## 6. Audit Boundaries", "", f"- **Counter-Review**: {counter_review}"])
    for b in boundaries:
        lines.append(f"- {b}")
    lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render and validate a Markdown audit report from structured audit.json.")
    ap.add_argument("audit_json", type=pathlib.Path, help="Path to structured audit.json")
    ap.add_argument("--candidates", type=pathlib.Path, help="Hunter findings (default: candidates.json beside audit.json)")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output path for generated Markdown report")
    ap.add_argument("--task-ids", type=pathlib.Path, help="Task list (default: task_ids.json beside audit.json)")
    lint_report.add_checks(ap)
    args = ap.parse_args(argv)

    data, json_errs = lint_report.load_checked(args)
    if json_errs:
        print(f"FAIL ({len(json_errs)} audit.json errors):", file=sys.stderr)
        for e in json_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    md = render_markdown(data)
    md_errs = lint_report.lint_markdown(md) + lint_report.lint_report_against_audit_json(md, data)
    if md_errs:
        print(f"FAIL ({len(md_errs)} rendered report errors):", file=sys.stderr)
        for e in md_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"OK: rendered and linted {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
