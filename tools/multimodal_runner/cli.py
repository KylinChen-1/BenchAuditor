#!/usr/bin/env python3
"""Hard-sandbox, strictly aligned, resumable multimodal ablation runner CLI.

Generates a BenchAuditor-compliant audit_workspace/ with:
  - official_traces/ (frames_only, frames_with_sub; role="official")
  - control_traces/  (blind_text, subtitle_only;  role="control")
  - frames/          (shared aligned JPEG frames extracted once per video)
  - task_ids.json, frames_manifest.json, run_facts.json, budget_ledger.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
from typing import Any

from .budget import BudgetExceededError, BudgetGuard, DEFAULT_MAX_BUDGET_USD, assert_model_allowed
from .client import StatelessMultimodalClient, build_sandbox_messages
from .frames import extract_aligned_frames
from .parser import grade_mcq_strict
from .workspace import (
    ARM_ROLES,
    append_trace_record,
    generate_audit_workspace,
    load_completed_task_ids,
    trace_file_for,
)

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_ARMS = ("blind_text", "subtitle_only", "frames_only", "frames_with_sub")


def resolve_api_config(
    base_url: str | None,
    api_key_env: str | None,
) -> tuple[str, str]:
    if api_key_env:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise RuntimeError(f"Environment variable {api_key_env!r} is not set")
        return (base_url or DEFAULT_OPENROUTER_URL), key
    for env_name, default_url in (
        ("OPENROUTER_API_KEY", DEFAULT_OPENROUTER_URL),
        ("MOONSHOT_API_KEY", "https://api.moonshot.ai/v1"),
        ("DEEPSEEK_API_KEY", "https://api.deepseek.com/v1"),
    ):
        val = os.environ.get(env_name, "").strip()
        if val:
            return (base_url or default_url), val
    raise RuntimeError("No API key found in OPENROUTER_API_KEY, MOONSHOT_API_KEY, or DEEPSEEK_API_KEY")


def prepare_frames_manifest(
    tasks: list[dict[str, Any]],
    frames_dir: pathlib.Path,
    *,
    num_frames: int,
    max_width: int,
    jpeg_quality: int,
) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for task in tasks:
        vid = str(task.get("video_id") or "").strip()
        vpath = task.get("video_path")
        if not vid or not vpath or vid in manifest:
            continue
        manifest[vid] = extract_aligned_frames(
            pathlib.Path(vpath),
            frames_dir,
            video_id=vid,
            num_frames=num_frames,
            max_width=max_width,
            jpeg_quality=jpeg_quality,
        )
    return manifest


async def run_ablation(
    *,
    tasks: list[dict[str, Any]],
    out_dir: pathlib.Path,
    models: list[str],
    arms: list[str],
    base_url: str,
    api_key: str,
    num_frames: int = 16,
    max_width: int = 768,
    jpeg_quality: int = 85,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    concurrency: int = 4,
    max_tokens: int = 2048,
    timeout_sec: float = 120.0,
    allow_expensive: bool = False,
    retry_truncated: bool = False,
) -> dict[str, Any]:
    for m in models:
        assert_model_allowed(m, base_url, allow_expensive=allow_expensive)

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_manifest = prepare_frames_manifest(
        tasks,
        out_dir / "frames",
        num_frames=num_frames,
        max_width=max_width,
        jpeg_quality=jpeg_quality,
    )
    budget = BudgetGuard(max_budget_usd=max_budget_usd, ledger_path=out_dir / "budget_ledger.json")
    client = StatelessMultimodalClient(
        base_url=base_url,
        api_key=api_key,
        budget=budget,
        timeout_sec=timeout_sec,
        allow_expensive=allow_expensive,
    )
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    file_locks: dict[pathlib.Path, asyncio.Lock] = {}

    skipped = 0
    completed = 0
    errors: list[str] = []
    budget_stopped = False

    jobs: list[tuple[dict[str, Any], str, str, pathlib.Path]] = []
    for model in models:
        for arm in arms:
            if arm not in ARM_ROLES:
                raise ValueError(f"Unsupported arm {arm!r}; expected one of {tuple(ARM_ROLES)}")
            tpath = trace_file_for(out_dir, model, arm)
            file_locks.setdefault(tpath, asyncio.Lock())
            done_ids = load_completed_task_ids(tpath, retry_truncated=retry_truncated)
            for task in tasks:
                tid = str(task["task_id"]).strip()
                if tid in done_ids:
                    skipped += 1
                    continue
                jobs.append((task, model, arm, tpath))

    stop_event = asyncio.Event()

    async def _worker(task: dict[str, Any], model: str, arm: str, tpath: pathlib.Path) -> None:
        nonlocal completed, budget_stopped
        if stop_event.is_set():
            return
        tid = str(task["task_id"]).strip()
        vid = str(task.get("video_id") or "").strip()
        fmeta = frames_manifest.get(vid) or {}
        role = ARM_ROLES[arm]
        use_frames = arm in ("frames_only", "frames_with_sub")
        messages = build_sandbox_messages(
            question=str(task["question"]),
            options=list(task.get("options") or []),
            arm=arm,
            subtitle_text=task.get("subtitle_text"),
            frame_paths=fmeta.get("frame_paths") if use_frames else None,
            frame_timestamps_sec=fmeta.get("frame_timestamps_sec") if use_frames else None,
        )
        try:
            res = await client.infer(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                semaphore=sem,
            )
        except BudgetExceededError as exc:
            budget_stopped = True
            stop_event.set()
            errors.append(str(exc))
            return
        except Exception as exc:
            errors.append(f"{tid}/{model}/{arm}: {exc}")
            return

        valid_choices = tuple(task.get("valid_choices") or ("A", "B", "C", "D", "E", "F", "G", "H"))
        grade = grade_mcq_strict(
            res["raw_content"],
            str(task.get("answer") or task.get("ground_truth") or ""),
            valid_choices=valid_choices,
        )
        record: dict[str, Any] = {
            "task_id": tid,
            "group_id": task.get("group_id"),
            "video_id": vid,
            "model": model,
            "arm": arm,
            "role": role,
            "passed": grade["passed"],
            "reward": grade["reward"],
            "extracted_answer": grade["extracted_answer"],
            "extraction_rule": grade["extraction_rule"],
            "ground_truth": grade["ground_truth"],
            "raw_content": res["raw_content"],
            "raw_reasoning": res["raw_reasoning"],
            "finish_reason": res["finish_reason"],
            "usage": res["usage"],
            "cost_usd": res["cost_usd"],
            "latency_sec": res["latency_sec"],
            "sandbox": "stateless_zero_tools",
            "input_alignment": {
                "video_duration_sec": fmeta.get("video_duration_sec"),
                "frame_timestamps_sec": fmeta.get("frame_timestamps_sec") if use_frames else [],
                "resolution": fmeta.get("resolution") if use_frames else None,
                "jpeg_quality": fmeta.get("jpeg_quality") if use_frames else None,
                "num_frames": len(fmeta.get("frame_timestamps_sec") or []) if use_frames else 0,
            },
        }
        async with file_locks[tpath]:
            append_trace_record(tpath, record)
        completed += 1

    await asyncio.gather(*(_worker(*job) for job in jobs))
    paths = generate_audit_workspace(out_dir, tasks, frames_manifest)
    return {
        "workspace": str(out_dir),
        "completed": completed,
        "skipped_resumed": skipped,
        "errors": errors,
        "budget_stopped": budget_stopped,
        "budget": budget.snapshot(),
        "files": {k: str(v) for k, v in paths.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hard-sandbox aligned multimodal ablation runner for BenchAuditor.")
    ap.add_argument("--manifest", type=pathlib.Path, required=True, help="JSON array of tasks")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output audit_workspace directory")
    ap.add_argument("--models", nargs="+", required=True, help="Model IDs to evaluate")
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), help="Ablation arms to run")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL (default inferred from key env)")
    ap.add_argument("--api-key-env", help="Explicit API key environment variable name")
    ap.add_argument("--num-frames", type=int, default=16, help="Uniform frames per video")
    ap.add_argument("--max-width", type=int, default=768, help="Max frame width in pixels")
    ap.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality 1..100")
    ap.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD, help="Hard USD budget cap")
    ap.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens")
    ap.add_argument("--timeout-sec", type=float, default=120.0, help="HTTP timeout per call")
    ap.add_argument("--retry-truncated", action="store_true", help="Re-run length-truncated empty-content rows on resume")
    ap.add_argument("--allow-expensive", action="store_true", help="Override OpenRouter Gemini/Claude/GPT block")
    args = ap.parse_args(argv)

    tasks = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(tasks, list) or not tasks:
        print("ERROR: --manifest must be a non-empty JSON array of task objects", file=sys.stderr)
        return 2

    base_url, api_key = resolve_api_config(args.base_url, args.api_key_env)
    summary = asyncio.run(
        run_ablation(
            tasks=tasks,
            out_dir=args.out_dir,
            models=args.models,
            arms=args.arms,
            base_url=base_url,
            api_key=api_key,
            num_frames=args.num_frames,
            max_width=args.max_width,
            jpeg_quality=args.jpeg_quality,
            max_budget_usd=args.max_budget_usd,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            timeout_sec=args.timeout_sec,
            allow_expensive=args.allow_expensive,
            retry_truncated=args.retry_truncated,
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
