"""Comprehensive regression, negative, and end-to-end tests for BenchAuditor multimodal support."""

from __future__ import annotations

import asyncio
import json
import pathlib
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "benchauditor" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lint_report
import render_report
import review_batches
import scan_traces
import validation
from tools.multimodal_runner.budget import (
    BudgetExceededError,
    BudgetGuard,
    ForbiddenModelError,
    assert_model_allowed,
    estimate_cost_usd,
)
from tools.multimodal_runner.client import (
    StatelessMultimodalClient,
    build_sandbox_messages,
    build_sandbox_payload,
)
from tools.multimodal_runner.cli import run_ablation
from tools.multimodal_runner.frames import (
    compute_uniform_timestamps,
    extract_aligned_frames,
    probe_video_meta,
)
from tools.multimodal_runner.parser import extract_raw_channels, extract_strict_mcq_answer, grade_mcq_strict
from tools.multimodal_runner.workspace import (
    build_run_facts_skeleton,
    generate_audit_workspace,
    load_completed_task_ids,
)


def _make_real_mp4(path: pathlib.Path, duration_sec: float = 3.0) -> pathlib.Path:
    """Create a real tiny MP4 video using ffmpeg for deterministic ffprobe/frame tests."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v", "error",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration_sec}:size=320x180:rate=10",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _make_real_jpg(path: pathlib.Path, width: int = 64, height: int = 48) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        im = Image.new("RGB", (width, height), color=(120, 80, 200))
        im.save(path, format="JPEG", quality=85)
        return path
    except ImportError:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v", "error",
                "-f", "lavfi",
                "-i", f"color=c=blue:s={width}x{height}:d=0.1",
                "-frames:v", "1",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
        return path
    sof0 = (
        b"\xff\xc0\x00\x0b\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x01\x01\x11\x00"
    )
    path.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + sof0 + b"\xff\xd9")
    return path


# ---------------------------------------------------------------------------
# 1. Media evidence references (validation.py)
# ---------------------------------------------------------------------------

def test_media_evidence_valid_images_bbox_and_av_timestamps(tmp_path: pathlib.Path) -> None:
    img = _make_real_jpg(tmp_path / "frames" / "f01.jpg")
    vid = _make_real_mp4(tmp_path / "videos" / "clip.mp4", duration_sec=3.0)
    roots = validation.trusted_dirs([tmp_path])

    assert validation.reference_file("frames/f01.jpg", roots, require_lines=True) == img.resolve()
    assert validation.reference_file("frames/f01.jpg@bbox=10,12,50,40", roots, require_lines=True) == img.resolve()
    assert validation.reference_file("videos/clip.mp4@t=1.5", roots, require_lines=True) == vid.resolve()
    assert validation.reference_file("videos/clip.mp4@t=0.5-2.5", roots, require_lines=True) == vid.resolve()
    assert validation.has_evidence_citation("See frames/f01.jpg@bbox=1,2,3,4")
    assert validation.has_evidence_citation("Event at videos/clip.mp4@t=0.5-2.5")


def test_media_evidence_negative_cases_rejected(tmp_path: pathlib.Path) -> None:
    _make_real_jpg(tmp_path / "frames" / "f01.jpg")
    (tmp_path / "frames" / "empty.png").write_bytes(b"")
    _make_real_mp4(tmp_path / "videos" / "clip.mp4", duration_sec=2.0)
    roots = validation.trusted_dirs([tmp_path])

    # Missing image file
    with pytest.raises((FileNotFoundError, OSError)):
        validation.reference_file("frames/missing.jpg", roots, require_lines=True)

    # Empty image file
    with pytest.raises(ValueError, match="Empty media"):
        validation.reference_file("frames/empty.png", roots, require_lines=True)

    # Malformed bbox (x1 >= x2)
    with pytest.raises(ValueError, match="x1 < x2"):
        validation.reference_file("frames/f01.jpg@bbox=50,10,20,40", roots, require_lines=True)

    # Bare mp4 without @t= when require_lines=True
    with pytest.raises(ValueError, match="@t="):
        validation.reference_file("videos/clip.mp4", roots, require_lines=True)

    # Timestamp range end < start
    with pytest.raises(ValueError, match="end < start"):
        validation.reference_file("videos/clip.mp4@t=1.8-0.5", roots, require_lines=True)

    # Timestamp exceeding actual media duration (ffprobe detects 2.0s)
    with pytest.raises(ValueError, match="exceeds media duration"):
        validation.reference_file("videos/clip.mp4@t=9.5", roots, require_lines=True)

    # Path traversal blocked
    with pytest.raises(ValueError, match="relative"):
        validation.reference_file("../escape.jpg", roots, require_lines=True)


# ---------------------------------------------------------------------------
# 2. Native .jsonl directory scanning & control-arm isolation
# ---------------------------------------------------------------------------

def test_scan_jsonl_dir_isolates_controls_and_computes_ablation(tmp_path: pathlib.Path) -> None:
    off = tmp_path / "official_traces"
    ctrl = tmp_path / "control_traces"
    off.mkdir()
    ctrl.mkdir()

    # Official: t1 passes (1/1), t2 passes (1/1), t3 fails (0/1)
    (off / "kimi__frames_only.jsonl").write_text(
        "\n".join([
            json.dumps({"task_id": "t1", "model": "kimi", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}),
            json.dumps({"task_id": "t2", "model": "kimi", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}),
            json.dumps({"task_id": "t3", "model": "kimi", "arm": "frames_only", "role": "official", "passed": False, "reward": 0.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    # Control: t1 fails blind (normal visual task), t2 PASSES blind (shortcut suspect!), t3 fails blind
    (ctrl / "kimi__blind_text.jsonl").write_text(
        "\n".join([
            json.dumps({"task_id": "t1", "model": "kimi", "arm": "blind_text", "role": "control", "passed": False, "reward": 0.0}),
            json.dumps({"task_id": "t2", "model": "kimi", "arm": "blind_text", "role": "control", "passed": True, "reward": 1.0}),
            json.dumps({"task_id": "t3", "model": "kimi", "arm": "blind_text", "role": "control", "passed": False, "reward": 0.0}),
        ]) + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "trace_summary.json"
    tids = tmp_path / "task_ids.json"
    tids.write_text(json.dumps(["t1", "t2", "t3"]), encoding="utf-8")

    rc = scan_traces.main([str(tmp_path), "--task-ids", str(tids), "--full-score", "1", "--out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))

    assert res["format"] == "jsonl_dir"
    assert res["total_trials"] == 3  # ONLY official trials
    assert res["control_total_trials"] == 3
    assert res["zero_full_credit_tasks"] == ["t3"]
    # t1 failed blind_text control, yet official pass_rate for t1 MUST remain 1.0!
    by_tid = {t["task_id"]: t for t in res["tasks"]}
    assert by_tid["t1"]["pass_rate"] == 1.0
    assert by_tid["t1"]["trials"] == 1

    ab = res["modality_ablation"]
    assert ab["by_arm"]["frames_only"]["role"] == "official"
    assert ab["by_arm"]["blind_text"]["role"] == "control"
    assert ab["shortcut_suspect_tasks"] == ["t2"]
    assert ab["visual_gain_over_best_control"] == pytest.approx(1 / 3, abs=2e-4)


def test_control_trace_leaked_into_official_denominator_or_accepted_rejected(tmp_path: pathlib.Path) -> None:
    (tmp_path / "official_traces").mkdir()
    (tmp_path / "control_traces").mkdir()
    (tmp_path / "official_traces" / "m__frames_only.jsonl").write_text(
        json.dumps({"task_id": "t1", "model": "m", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "control_traces" / "m__blind_text.jsonl").write_text(
        json.dumps({"task_id": "t1", "model": "m", "arm": "blind_text", "role": "control", "passed": True, "reward": 1.0}) + "\n",
        encoding="utf-8",
    )

    # Case A: Accepted task pointing to control_traces/ receipt MUST fail
    bad_audit = {
        "benchmark": "Demo Video",
        "version": "v1",
        "scope_mode": "Trace-Backed",
        "trace_sources": ["control_traces/m__blind_text.jsonl"],
        "counter_review_method": "Independent Judge",
        "boundaries": ["test"],
        "tasks": [
            {
                "task_id": "t1",
                "verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "control_traces/m__blind_text.jsonl:1",
                "finding_reviews": [],
                "summary": "Incorrectly backed by control arm.",
            }
        ],
    }
    errs = lint_report.lint_audit_json(bad_audit)
    assert any("control-arm" in e.lower() for e in errs), errs

    # Case B: trace_summary.json manually poisoned with control record inside official artifact_dossier MUST fail
    (tmp_path / "task_ids.json").write_text(json.dumps(["t1"]), encoding="utf-8")
    (tmp_path / "candidates.json").write_text(json.dumps({"t1": []}), encoding="utf-8")
    (tmp_path / "trace_summary.json").write_text(
        json.dumps({
            "format": "jsonl_dir",
            "tasks": [{"task_id": "t1", "trials": 1, "passed_count": 1, "unknown_pass_count": 0}],
            "artifact_dossier": [
                {"task_id": "t1", "receipt": "control_traces/m__blind_text.jsonl:1", "role": "control", "passed": True, "reward": 1.0}
            ],
        }),
        encoding="utf-8",
    )
    good_audit = dict(bad_audit)
    good_audit["tasks"] = [
        {
            "task_id": "t1",
            "verdict": "Accepted",
            "category": "None",
            "evidence_basis": "pass-verified",
            "execution_receipt": "official_traces/m__frames_only.jsonl:1",
            "finding_reviews": [],
            "summary": "Clean pass.",
        }
    ]
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(good_audit), encoding="utf-8")
    input_errs = lint_report.lint_inputs(audit_path, good_audit, roots=validation.trusted_dirs([tmp_path]))
    assert any("mixes control trace into official denominator" in e for e in input_errs), input_errs


def test_control_failure_does_not_trigger_run_facts_requirement(tmp_path: pathlib.Path) -> None:
    (tmp_path / "official_traces").mkdir()
    (tmp_path / "control_traces").mkdir()
    (tmp_path / "official_traces" / "m__frames_only.jsonl").write_text(
        json.dumps({"task_id": "t1", "model": "m", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "control_traces" / "m__blind_text.jsonl").write_text(
        json.dumps({"task_id": "t1", "model": "m", "arm": "blind_text", "role": "control", "passed": False, "reward": 0.0}) + "\n",
        encoding="utf-8",
    )
    summary = scan_traces.scan_jsonl_dir(tmp_path, full_score=1.0)
    (tmp_path / "trace_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "task_ids.json").write_text(json.dumps(["t1"]), encoding="utf-8")
    (tmp_path / "candidates.json").write_text(json.dumps({"t1": []}), encoding="utf-8")
    audit = {
        "benchmark": "Demo",
        "version": "v1",
        "scope_mode": "Trace-Backed",
        "trace_sources": ["official_traces/m__frames_only.jsonl"],
        "counter_review_method": "Independent Judge",
        "boundaries": ["test"],
        "tasks": [
            {
                "task_id": "t1",
                "verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "official_traces/m__frames_only.jsonl:1",
                "finding_reviews": [],
                "summary": "Official arm passed; blind control failed as expected.",
            }
        ],
    }
    audit_p = tmp_path / "audit.json"
    audit_p.write_text(json.dumps(audit), encoding="utf-8")
    # Even without run_facts.json, control failure must NOT trigger run_facts obligation
    assert lint_report.lint_inputs(audit_p, audit, roots=validation.trusted_dirs([tmp_path])) == []


# ---------------------------------------------------------------------------
# 3. Spatiotemporal observability & input alignment negative checks
# ---------------------------------------------------------------------------

def test_observability_and_missing_input_alignment_rejected(tmp_path: pathlib.Path) -> None:
    audit = {
        "benchmark": "VideoBench",
        "version": "v1",
        "modality": "video",
        "scope_mode": "Trace-Backed",
        "tasks": [
            {
                "task_id": "v1_q1",
                "verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "official_traces/m.jsonl:1",
                "summary": "ok",
            }
        ],
    }

    # Missing input_alignment on video audit MUST error
    rf_missing_align = {
        "v1_q1": {
            "input_observability": {
                "evidence_timestamp_sec": 12.0,
                "sampled_frame_range_sec": [0.5, 19.5],
                "evidence_in_sampled_input": True,
            },
            "deductions": [],
        }
    }
    errs = lint_report.lint_run_facts(rf_missing_align, {"v1_q1"}, set(), audit=audit)
    assert any("input_alignment" in e for e in errs), errs

    # Contradictory observability: timestamp outside sampled range yet evidence_in_sampled_input=True
    rf_bad_obs = {
        "v1_q1": {
            "input_alignment": {
                "video_duration_sec": 30.0,
                "frame_timestamps_sec": [1.0, 5.0, 10.0],
                "resolution": "768x432",
                "jpeg_quality": 85,
            },
            "input_observability": {
                "evidence_timestamp_sec": 29.5,
                "sampled_frame_range_sec": [1.0, 10.0],
                "evidence_in_sampled_input": True,
            },
            "deductions": [],
        }
    }
    errs2 = lint_report.lint_run_facts(rf_bad_obs, {"v1_q1"}, set(), audit=audit)
    assert any("outside sampled_frame_range_sec" in e for e in errs2), errs2

    # Model alignment mismatch between two models MUST error
    rf_mismatch = {
        "v1_q1": {
            "input_alignment": {
                "video_duration_sec": 30.0,
                "frame_timestamps_sec": [1.0, 5.0, 10.0],
                "resolution": "768x432",
                "jpeg_quality": 85,
                "models": {
                    "kimi": {"frame_timestamps_sec": [1.0, 5.0, 10.0], "resolution": "768x432", "jpeg_quality": 85},
                    "deepseek": {"frame_timestamps_sec": [1.0, 6.0, 10.0], "resolution": "512x288", "jpeg_quality": 85},
                },
            },
            "deductions": [],
        }
    }
    errs3 = lint_report.lint_run_facts(rf_mismatch, {"v1_q1"}, set(), audit=audit)
    assert any("input alignment mismatch" in e for e in errs3), errs3

    # low_res_or_low_fps_unverified cannot be Refused / C1
    audit_bad_c1 = {
        "scope_mode": "Trace-Backed",
        "tasks": [
            {
                "task_id": "v1_q1",
                "verdict": "Refused",
                "category": "C1",
                "fault_location": "Input",
                "persistence": "Persistent",
                "evidence": ["frames/f01.jpg"],
                "input_observability": {
                    "evidence_timestamp_sec": 5.0,
                    "sampled_frame_range_sec": [1.0, 10.0],
                    "evidence_in_sampled_input": True,
                    "observability_status": "low_res_or_low_fps_unverified",
                },
                "summary": "Claimed C1 without HD verification.",
            }
        ],
    }
    errs4 = lint_report.lint_audit_json(audit_bad_c1)
    assert any("cannot be Refused/C1" in e for e in errs4), errs4


# ---------------------------------------------------------------------------
# 4 & 5. Two-layer verdict decomposition + Group amplification + Full E2E Fixture
# ---------------------------------------------------------------------------

def test_full_multimodal_e2e_scan_render_lint_zero_errors(tmp_path: pathlib.Path) -> None:
    """Complete synthetic multimodal E2E fixture: scan_traces -> render_report -> lint_report = exit 0, 0 errors."""
    _make_real_jpg(tmp_path / "frames" / "vidA_t2.500.jpg")
    _make_real_mp4(tmp_path / "videos" / "vidA.mp4", duration_sec=3.0)
    (tmp_path / "eval_harness.py").write_text("# line 1\nREGEX = r'^([A-D])$'\n", encoding="utf-8")
    (tmp_path / "prompts.json").write_text("{\n  \"v1_q1\": \"prompt\"\n}\n", encoding="utf-8")

    off = tmp_path / "official_traces"
    ctrl = tmp_path / "control_traces"
    off.mkdir()
    ctrl.mkdir()

    # 4 tasks across 2 video groups (g1: q1, q2; g2: q3, q4)
    # q1: clean Accepted
    # q2: C4 shortcut (blind_text passes 100%, answer leaked in prompt)
    # q3: C5 temporal undersampling (event at 2.9s missed by [0.2, 2.0] sample window)
    # q4: Doubtful / Unverified (low-res/low-fps not yet HD-verified)
    (off / "kimi__frames_only.jsonl").write_text(
        "\n".join([
            json.dumps({"task_id": "g1_q1", "group_id": "g1", "model": "kimi", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}),
            json.dumps({"task_id": "g1_q2", "group_id": "g1", "model": "kimi", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}),
            json.dumps({"task_id": "g2_q3", "group_id": "g2", "model": "kimi", "arm": "frames_only", "role": "official", "passed": False, "reward": 0.0}),
            json.dumps({"task_id": "g2_q4", "group_id": "g2", "model": "kimi", "arm": "frames_only", "role": "official", "passed": False, "reward": 0.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    (ctrl / "kimi__blind_text.jsonl").write_text(
        "\n".join([
            json.dumps({"task_id": "g1_q1", "group_id": "g1", "model": "kimi", "arm": "blind_text", "role": "control", "passed": False, "reward": 0.0}),
            json.dumps({"task_id": "g1_q2", "group_id": "g1", "model": "kimi", "arm": "blind_text", "role": "control", "passed": True, "reward": 1.0}),
            json.dumps({"task_id": "g2_q3", "group_id": "g2", "model": "kimi", "arm": "blind_text", "role": "control", "passed": False, "reward": 0.0}),
            json.dumps({"task_id": "g2_q4", "group_id": "g2", "model": "kimi", "arm": "blind_text", "role": "control", "passed": False, "reward": 0.0}),
        ]) + "\n",
        encoding="utf-8",
    )

    task_ids = ["g1_q1", "g1_q2", "g2_q3", "g2_q4"]
    (tmp_path / "task_ids.json").write_text(json.dumps(task_ids, indent=2), encoding="utf-8")

    # Step 1: scan_traces.py
    rc_scan = scan_traces.main([
        str(tmp_path),
        "--task-ids", str(tmp_path / "task_ids.json"),
        "--full-score", "1",
        "--out", str(tmp_path / "trace_summary.json"),
    ])
    assert rc_scan == 0

    # Step 2: write run_facts.json, candidates.json, audit.json
    align_base = {
        "video_duration_sec": 3.0,
        "frame_timestamps_sec": [0.2, 0.8, 1.4, 2.0],
        "resolution": "320x180",
        "jpeg_quality": 85,
    }
    run_facts = {
        "_meta": {"input_alignment": align_base},
        "g1_q1": {
            "input_alignment": align_base,
            "input_observability": {
                "evidence_timestamp_sec": 1.4,
                "sampled_frame_range_sec": [0.2, 2.0],
                "evidence_in_sampled_input": True,
                "observability_status": "observable",
            },
            "deductions": [],
        },
        "g1_q2": {
            "input_alignment": align_base,
            "input_observability": {
                "evidence_timestamp_sec": 0.8,
                "sampled_frame_range_sec": [0.2, 2.0],
                "evidence_in_sampled_input": True,
                "observability_status": "observable",
            },
            "deductions": [],
        },
        "g2_q3": {
            "input_alignment": align_base,
            "input_observability": {
                "evidence_timestamp_sec": 2.9,
                "sampled_frame_range_sec": [0.2, 2.0],
                "evidence_in_sampled_input": False,
                "min_fps_required": 2.0,
                "sampled_fps": 1.33,
                "observability_status": "missed_by_default_sampling",
            },
            "deductions": [
                {
                    "gate": "strict_mcq_match (official_traces/kimi__frames_only.jsonl:3)",
                    "submitted_excerpt": "kimi submitted B on frames ending at 2.0s (official_traces/kimi__frames_only.jsonl:3)",
                    "expected_or_error": "expected A visible only at videos/vidA.mp4@t=2.9",
                }
            ],
        },
        "g2_q4": {
            "input_alignment": align_base,
            "input_observability": {
                "evidence_timestamp_sec": 1.0,
                "sampled_frame_range_sec": [0.2, 2.0],
                "evidence_in_sampled_input": True,
                "observability_status": "low_res_or_low_fps_unverified",
            },
            "deductions": [
                {
                    "gate": "strict_mcq_match (official_traces/kimi__frames_only.jsonl:4)",
                    "submitted_excerpt": "kimi submitted C on low-res frame (official_traces/kimi__frames_only.jsonl:4)",
                    "expected_or_error": "expected D; small text unreadable at 320x180 (frames/vidA_t2.500.jpg)",
                }
            ],
        },
    }
    (tmp_path / "run_facts.json").write_text(json.dumps(run_facts, indent=2), encoding="utf-8")

    candidates = {
        "g1_q1": [],
        "g1_q2": [
            {
                "id": "F1",
                "claim": "Zero-frame blind_text control solves question via textual answer leak.",
                "trace_check": "control_traces/kimi__blind_text.jsonl:2 passed without seeing frames.",
                "evidence": ["prompts.json:2", "control_traces/kimi__blind_text.jsonl:2"],
            }
        ],
        "g2_q3": [
            {
                "id": "F1",
                "claim": "Decisive visual event occurs at t=2.9s outside default sampled range [0.2, 2.0]s.",
                "trace_check": "official_traces/kimi__frames_only.jsonl:3 failed because target frame was never sampled.",
                "evidence": ["videos/vidA.mp4@t=2.9", "official_traces/kimi__frames_only.jsonl:3"],
            }
        ],
        "g2_q4": [
            {
                "id": "F1",
                "claim": "Small text cannot be verified at 320x180 low resolution.",
                "trace_check": "official_traces/kimi__frames_only.jsonl:4 failed; HD crop unavailable.",
                "evidence": ["frames/vidA_t2.500.jpg@bbox=5,5,40,30"],
            }
        ],
    }
    (tmp_path / "candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    audit = {
        "benchmark": "Synthetic Multimodal Video Bench",
        "version": "v1.0-fixture",
        "modality": "video",
        "scope_mode": "Trace-Backed",
        "trace_sources": [
            "official_traces/kimi__frames_only.jsonl",
            "control_traces/kimi__blind_text.jsonl",
        ],
        "counter_review_method": "Independent HD frame-by-frame Judge verification.",
        "boundaries": ["Synthetic fixture covering all 6 multimodal extensions."],
        "systemic_harness_findings": [
            {
                "id": "H1",
                "title": "Anchored single-char regex rejects reasoning prose",
                "severity": "medium",
                "affected_scope": "mcq_parser",
                "summary": "Upstream regex requires bare single letter; decoupled via unified strict extractor.",
                "evidence": ["eval_harness.py:2"],
            }
        ],
        "group_impact": {
            "scoring_rule": "All-or-nothing per 2-question video group (1 Refused task contaminates entire group)",
            "total_groups": 2,
            "contaminated_groups": 2,
            "mean_worst_case_drop": 1.0,
            "amplification_factor": 2.0,
        },
        "tasks": [
            {
                "task_id": "g1_q1",
                "group_id": "g1",
                "verdict": "Accepted",
                "intrinsic_verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "official_traces/kimi__frames_only.jsonl:1",
                "finding_reviews": [],
                "summary": "Official visual run passed; blind control failed; HD frame confirms ground truth.",
            },
            {
                "task_id": "g1_q2",
                "group_id": "g1",
                "verdict": "Refused",
                "intrinsic_verdict": {"verdict": "Refused", "category": "C4"},
                "category": "C4",
                "fault_location": "Input",
                "persistence": "Persistent",
                "primary_finding": "F1",
                "evidence": ["prompts.json:2", "control_traces/kimi__blind_text.jsonl:2"],
                "finding_reviews": [
                    {
                        "id": "F1",
                        "status": "confirmed",
                        "kind": "defect",
                        "basis": "observed",
                        "receipt": "control_traces/kimi__blind_text.jsonl:2",
                        "reason": "Blind text control solved the task with 0 frames due to prompt answer leak.",
                    }
                ],
                "summary": "Modality shortcut confirmed: 0-frame blind control passes via textual leak.",
            },
            {
                "task_id": "g2_q3",
                "group_id": "g2",
                "verdict": "Refused",
                "intrinsic_verdict": {"verdict": "Refused", "category": "C5"},
                "harness_finding_ids": ["H1"],
                "category": "C5",
                "fault_location": "Input",
                "persistence": "Persistent",
                "primary_finding": "F1",
                "evidence": ["videos/vidA.mp4@t=2.9", "official_traces/kimi__frames_only.jsonl:3"],
                "finding_reviews": [
                    {
                        "id": "F1",
                        "status": "confirmed",
                        "kind": "defect",
                        "basis": "observed",
                        "receipt": "official_traces/kimi__frames_only.jsonl:3",
                        "reason": "Answer appears only at t=2.9s outside default sampled range [0.2, 2.0]s.",
                    }
                ],
                "summary": "Official uniform sampling window [0.2, 2.0]s physically misses decisive event at t=2.9s.",
            },
            {
                "task_id": "g2_q4",
                "group_id": "g2",
                "verdict": "Doubtful",
                "intrinsic_verdict": "Doubtful",
                "category": "Unverified",
                "fault_location": "Blocker",
                "persistence": "Conditional",
                "evidence": ["frames/vidA_t2.500.jpg@bbox=5,5,40,30"],
                "finding_reviews": [
                    {
                        "id": "F1",
                        "status": "unresolved",
                        "kind": "coverage",
                        "reason": "Low-resolution 320x180 preview cannot confirm small text; HD original frame required.",
                    }
                ],
                "summary": "Capped at Doubtful/Unverified pending original HD frame verification (never C1).",
            },
        ],
    }
    audit_path = tmp_path / "audit.json"
    report_path = tmp_path / "audit_report.md"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Step 3: render_report.py
    rc_render = render_report.main([
        str(audit_path),
        "--out", str(report_path),
        "--evidence-root", str(tmp_path),
    ])
    assert rc_render == 0

    md = report_path.read_text(encoding="utf-8")
    assert "### Two-Layer Verdict Breakdown" in md
    assert "### Group-Level Non-Linear Amplification Impact" in md
    assert "2.0x" in md
    assert "`H1`" in md

    # Step 4: lint_report.py
    rc_lint = lint_report.main([
        str(report_path),
        "--audit-json", str(audit_path),
        "--evidence-root", str(tmp_path),
    ])
    assert rc_lint == 0


# ---------------------------------------------------------------------------
# 6. Runner unit tests: hard budget circuit breaker, forbidden model block,
#    sandbox payload, channel splitting, frame extraction & resume
# ---------------------------------------------------------------------------

def test_runner_budget_guard_and_forbidden_model_block(tmp_path: pathlib.Path) -> None:
    # OpenRouter MUST block Gemini, Claude, GPT
    for bad_model in (
        "google/gemini-2.5-pro",
        "anthropic/claude-sonnet-4",
        "openai/gpt-4o",
        "openai/o3-mini",
    ):
        with pytest.raises(ForbiddenModelError):
            assert_model_allowed(bad_model, "https://openrouter.ai/api/v1")

    # Low-cost target models MUST be allowed
    assert_model_allowed("moonshotai/kimi-k3.2-flash", "https://openrouter.ai/api/v1")
    assert_model_allowed("deepseek/deepseek-v4.1-flash-1214", "https://openrouter.ai/api/v1")

    # Hard budget circuit breaker at $0.10
    guard = BudgetGuard(max_budget_usd=0.10, ledger_path=tmp_path / "ledger.json")
    guard.record("moonshotai/kimi-k3.2-flash", 1000, 100, reported_cost=0.06)
    assert guard.snapshot()["spent_usd"] == pytest.approx(0.06)
    with pytest.raises(BudgetExceededError):
        guard.record("moonshotai/kimi-k3.2-flash", 1000, 100, reported_cost=0.05)
    with pytest.raises(BudgetExceededError):
        guard.check_before_call()


def test_runner_hard_sandbox_payload_and_parser_decoupling() -> None:
    msgs = build_sandbox_messages(
        question="What color is the ball?",
        options=["A. Red", "B. Blue", "C. Green", "D. Yellow"],
        arm="blind_text",
    )
    payload = build_sandbox_payload(model="deepseek/deepseek-v4.1-flash-1214", messages=msgs)
    for forbidden in ("tools", "tool_choice", "plugins", "web_search_options", "functions"):
        assert forbidden not in payload

    # Separate raw_content vs raw_reasoning (even with reasoning_content + <think>)
    resp = {
        "choices": [{
            "message": {
                "content": "<think>Wait, option A looks wrong, option B matches frame 4.</think>\nFinal Answer: B",
                "reasoning": "Hidden reasoning step checking frame 4.",
            }
        }]
    }
    raw_content, raw_reasoning = extract_raw_channels(resp)
    assert raw_content == "Final Answer: B"
    assert "Hidden reasoning step" in raw_reasoning
    assert "option B matches frame 4" in raw_reasoning

    grade = grade_mcq_strict(raw_content, "B")
    assert grade["passed"] is True
    assert grade["extracted_answer"] == "B"

    # Answer ONLY inside reasoning with empty content MUST NOT pass strict content grading
    resp_empty = {"choices": [{"message": {"content": "", "reasoning": "Final Answer: B"}}]}
    c2, r2 = extract_raw_channels(resp_empty)
    assert c2 == "" and "Final Answer: B" in r2
    assert grade_mcq_strict(c2, "B")["passed"] is False


def test_runner_frame_alignment_and_resume(tmp_path: pathlib.Path) -> None:
    vid = _make_real_mp4(tmp_path / "sample.mp4", duration_sec=3.0)
    fmeta = extract_aligned_frames(vid, tmp_path / "frames", video_id="v1", num_frames=4, max_width=320, jpeg_quality=85)
    assert len(fmeta["frame_timestamps_sec"]) == 4
    assert fmeta["frame_timestamps_sec"] == compute_uniform_timestamps(fmeta["video_duration_sec"], 4)
    assert all(pathlib.Path(p).is_file() for p in fmeta["frame_paths"])

    tasks = [
        {
            "task_id": "v1_q1",
            "group_id": "v1",
            "video_id": "v1",
            "video_path": str(vid),
            "question": "Pick A.",
            "options": ["A. Yes", "B. No"],
            "answer": "A",
            "subtitle_text": "00:01 Yes",
        }
    ]

    call_count = [0]

    def fake_post(url, headers, payload, timeout_sec):
        call_count[0] += 1
        return {
            "choices": [{"message": {"content": "Final Answer: A", "reasoning": "checked"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 10, "cost": 0.0001},
        }

    ws = tmp_path / "ws"
    with patch("tools.multimodal_runner.client._post_json_sync", side_effect=fake_post):
        res1 = asyncio.run(
            run_ablation(
                tasks=tasks,
                out_dir=ws,
                models=["moonshotai/kimi-k3.2-flash"],
                arms=["blind_text", "frames_only"],
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-test-dummy",
                num_frames=4,
                max_width=320,
                max_budget_usd=1.50,
            )
        )
        assert res1["completed"] == 2
        assert call_count[0] == 2
        # Resume run must skip both already completed tasks (0 new calls!)
        res2 = asyncio.run(
            run_ablation(
                tasks=tasks,
                out_dir=ws,
                models=["moonshotai/kimi-k3.2-flash"],
                arms=["blind_text", "frames_only"],
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-test-dummy",
                num_frames=4,
                max_width=320,
                max_budget_usd=1.50,
            )
        )
        assert res2["completed"] == 0
        assert res2["skipped_resumed"] == 2
        assert call_count[0] == 2

    # Generated workspace MUST scan cleanly with official/control separation
    scan = scan_traces.scan_jsonl_dir(ws, full_score=1.0)
    assert scan["total_trials"] == 1
    assert scan["control_total_trials"] == 1
    assert (ws / "run_facts.json").is_file()


def test_negative_harness_findings_and_group_impact_validation() -> None:
    bad_audit = {
        "benchmark": "VideoBench",
        "version": "v1",
        "scope_mode": "Trace-Backed",
        "systemic_harness_findings": [
            {"id": "H1", "title": "Regex bug", "severity": "extreme", "summary": "bad", "evidence": ["no_line_here"]},
            {"id": "H1", "title": "Dup", "severity": "low", "summary": "dup", "evidence": ["a.py:1"]},
        ],
        "group_impact": {
            "total_groups": 5,
            "contaminated_groups": 0,
            "mean_worst_case_drop": -0.2,
            "amplification_factor": 1.0,
        },
        "tasks": [
            {
                "task_id": "t1",
                "group_id": "g1",
                "verdict": "Refused",
                "category": "C5",
                "fault_location": "Input",
                "persistence": "Persistent",
                "harness_finding_ids": ["H999"],
                "evidence": ["eval.py:1"],
                "summary": "bad",
            }
        ],
    }
    errs = lint_report.lint_audit_json(bad_audit)
    assert any("invalid severity" in e for e in errs), errs
    assert any("duplicate systemic harness finding" in e for e in errs), errs
    assert any("unknown `harness_finding_ids`" in e for e in errs), errs
    assert any("mean_worst_case_drop" in e for e in errs), errs
    assert any("distinct task `group_id` count" in e for e in errs), errs
    assert any("smaller than groups containing Refused" in e for e in errs), errs


# ---------------------------------------------------------------------------
# 7. Adversarial red-team regression tests (Bugs #1-#12)
# ---------------------------------------------------------------------------


def test_adversarial_media_receipt_and_control_symlink_bypasses(tmp_path: pathlib.Path) -> None:
    roots = [tmp_path.resolve()]
    img = _make_real_jpg(tmp_path / "frames" / "f01.jpg", width=80, height=60)
    _make_real_mp4(tmp_path / "videos" / "clip.mp4", duration_sec=2.0)

    # Fake/corrupt image and video files MUST fail reference_file()
    (tmp_path / "frames" / "fake.jpg").write_text("not a real jpeg", encoding="utf-8")
    (tmp_path / "videos" / "fake.mp4").write_text("not a real mp4", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or unreadable image"):
        validation.reference_file("frames/fake.jpg", roots, require_lines=True)
    with pytest.raises(ValueError, match="Corrupt or unreadable audio/video"):
        validation.reference_file("videos/fake.mp4@t=0.5", roots, require_lines=True)

    # Pixel @bbox exceeding image dims fails, normalized [0,1] bbox passes
    with pytest.raises(ValueError, match="exceeds image dimensions"):
        validation.reference_file("frames/f01.jpg@bbox=0,0,500,500", roots, require_lines=True)
    assert validation.reference_file("frames/f01.jpg@bbox=0.1,0.2,0.8,0.9", roots, require_lines=True) == img.resolve()

    # Malformed timestamps, dot-only basenames, and prose spoofs MUST be rejected
    for bad_ref in (
        "videos/clip.mp4@t=1e2",
        "videos/clip.mp4@t=0:75",
        "videos/clip.mp4@t=:::---",
        "..jpg",
        ".png",
    ):
        assert not validation.is_valid_evidence_item(bad_ref), f"Should reject {bad_ref}"
    assert not validation.is_valid_evidence_item("The chart.png is unclear")
    assert validation.is_valid_evidence_item("frames/scene (1).jpg")

    # Media files MUST NEVER pass check_receipt (neither Accepted nor Refused)
    with pytest.raises(ValueError, match="Media file cannot serve as a grading receipt"):
        validation.check_receipt("frames/f01.jpg", "t1", roots, require_pass=True)
    with pytest.raises(ValueError, match="Media file cannot serve as a grading receipt"):
        validation.check_receipt("videos/clip.mp4@t=0.5", "t1", roots, require_pass=False)

    # Symlink under official_traces/ pointing into control_traces/ MUST be blocked by reject_control
    ctrl_dir = tmp_path / "control_traces"
    off_dir = tmp_path / "official_traces"
    ctrl_dir.mkdir(parents=True)
    off_dir.mkdir(parents=True)
    ctrl_file = ctrl_dir / "blind.jsonl"
    ctrl_file.write_text(json.dumps({"task_id": "t1", "passed": True, "reward": 1.0}) + "\n", encoding="utf-8")
    off_file = off_dir / "official.jsonl"
    off_file.write_text(json.dumps({"task_id": "t1", "passed": True, "reward": 1.0}) + "\n", encoding="utf-8")
    (off_dir / "control.jsonl").write_text(
        json.dumps({"task_id": "t1", "passed": True, "reward": 1.0}) + "\n", encoding="utf-8"
    )
    symlink_file = off_dir / "alias.jsonl"
    symlink_file.symlink_to(ctrl_file)

    with pytest.raises(ValueError, match="Control-arm receipt"):
        validation.check_receipt("official_traces/alias.jsonl:1", "t1", roots, require_pass=True, reject_control=True)
    with pytest.raises(ValueError, match="Control-arm receipt"):
        validation.check_receipt("official_traces/control.jsonl:1", "t1", roots, require_pass=True, reject_control=True)

    # Paired execution_receipt mixing official + control or media MUST fail lint_audit_json
    bad_audit = {
        "benchmark": "B",
        "version": "1",
        "scope_mode": "Trace-Backed",
        "tasks": [
            {
                "task_id": "t1",
                "verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "official_traces/official.jsonl:1 and control_traces/blind.jsonl:1",
                "summary": "Paired control bypass.",
            },
            {
                "task_id": "t2",
                "verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "frames/f01.jpg",
                "summary": "Media receipt bypass.",
            },
        ],
    }
    errs = lint_report.lint_audit_json(bad_audit)
    assert any("control-arm" in e.lower() for e in errs), errs
    assert any("media file" in e.lower() for e in errs), errs


def test_adversarial_scanner_shadowing_subtitles_symlinks_and_csv_controls(tmp_path: pathlib.Path) -> None:
    ws = tmp_path / "ws"
    (ws / "official_traces").mkdir(parents=True)
    (ws / "control_traces").mkdir(parents=True)
    (ws / "subtitles").mkdir(parents=True)

    # Subtitle JSONL without task_id (should be skipped without parse_errors!)
    (ws / "subtitles" / "001.jsonl").write_text(
        json.dumps({"start": 0.0, "end": 1.5, "text": "Hello world"}) + "\n", encoding="utf-8"
    )
    # Official + control traces + symlink duplicate
    real_off = ws / "official_traces" / "kimi__frames_only.jsonl"
    real_off.write_text(
        json.dumps({"task_id": "q1", "model": "kimi", "arm": "frames_only", "role": "official", "passed": True, "reward": 1.0}) + "\n",
        encoding="utf-8",
    )
    (ws / "official_traces" / "dup_symlink.jsonl").symlink_to(real_off)
    (ws / "control_traces" / "kimi__blind_text.jsonl").write_text(
        json.dumps({"task_id": "q1", "model": "kimi", "arm": "blind_text", "passed": False, "reward": 0.0}) + "\n",
        encoding="utf-8",
    )
    # Unrelated .patch and unscored summary.json that previously shadowed JSONL directory dispatch!
    (ws / "unrelated.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    (ws / "summary.json").write_text(json.dumps({"note": "workspace metadata"}), encoding="utf-8")

    out_json = tmp_path / "trace_summary.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "scan_traces.py"), str(ws), "--full-score", "1.0", "--out", str(out_json)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["format"] == "jsonl_dir"
    assert summary["parse_errors"] == []
    assert summary["total_trials"] == 1  # Symlink not double-counted
    assert summary["control_total_trials"] == 1

    # Directly scanning control_traces/ or control_traces/kimi__blind_text.jsonl MUST keep role="control"
    direct_dir = scan_traces.scan_jsonl_dir(ws / "control_traces", full_score=1.0)
    assert direct_dir["total_trials"] == 0
    assert direct_dir["control_total_trials"] == 1
    direct_file = scan_traces.scan_jsonl(ws / "control_traces" / "kimi__blind_text.jsonl", full_score=1.0)
    assert direct_file["total_trials"] == 0
    assert direct_file["control_total_trials"] == 1

    # Long-form CSV with role=control vs role=official isolates control arm & computes modality_ablation
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "task_id,model,arm,role,score\n"
        "q1,kimi,frames_only,official,1.0\n"
        "q2,kimi,frames_only,official,0.0\n"
        "q1,kimi,blind_text,control,1.0\n"
        "q2,kimi,blind_text,control,1.0\n",
        encoding="utf-8",
    )
    csv_res = scan_traces.scan_csv(csv_path, full_score=1.0)
    assert csv_res["total_trials"] == 2
    assert csv_res["control_total_trials"] == 2
    assert csv_res["modality_ablation"]["by_arm"]["frames_only"]["pass_rate"] == pytest.approx(0.5)
    assert csv_res["modality_ablation"]["by_arm"]["blind_text"]["pass_rate"] == pytest.approx(1.0)


def test_adversarial_linter_alignment_observability_and_report_tampering(tmp_path: pathlib.Path) -> None:
    # 1. Resolution normalization [640, 360] == "640x360" passes; mismatched resolution or non-numeric timestamps fail
    audit_vid = {
        "benchmark": "VidBench",
        "version": "1",
        "scope_mode": "Mixed",
        "modality": "video",
        "tasks": [
            {
                "task_id": "t_run",
                "verdict": "Doubtful",
                "category": "C5",
                "fault_location": "Input",
                "persistence": "Conditional",
                "evidence": ["eval.py:1"],
                "summary": "run task",
            },
            {
                "task_id": "t_unrun",
                "verdict": "Doubtful",
                "category": "Unverified",
                "fault_location": "Blocker",
                "persistence": "Conditional",
                "evidence": ["eval.py:2"],
                "summary": "unrun source-only task in Mixed audit",
            },
        ],
    }
    rf_ok = {
        "t_run": {
            "input_alignment": {
                "video_duration_sec": 10.0,
                "frame_timestamps_sec": [1.0, 5.0, 9.0],
                "resolution": "640x360",
                "jpeg_quality": 85,
                "models": {
                    "m1": {"frame_timestamps_sec": [1.0, 5.0, 9.0], "resolution": [640, 360], "jpeg_quality": 85},
                    "m2": {"frame_timestamps_sec": [1.0, 5.0, 9.0], "resolution": "640x360", "jpeg_quality": 85},
                },
            },
            "input_observability": {
                "evidence_timestamp_sec": 9.8,
                "sampled_frame_range_sec": [1.0, 9.0],
                "evidence_in_sampled_input": False,
                "observability_status": "missed_by_default_sampling",
            },
            "deductions": [],
        }
    }
    assert lint_report.lint_run_facts(rf_ok, {"t_run", "t_unrun"}, set(), audit=audit_vid) == []

    # Mismatched resolution + non-numeric timestamps in models + observability contradictions MUST fail
    rf_bad = {
        "t_run": {
            "input_alignment": {
                "video_duration_sec": 10.0,
                "frame_timestamps_sec": [1.0, 5.0, 9.0],
                "resolution": "640x360",
                "jpeg_quality": 85,
                "models": {
                    "m1": {"frame_timestamps_sec": [1.0, "bad", 9.0], "resolution": "320x180", "jpeg_quality": 70},
                },
            },
            "input_observability": {
                "evidence_timestamp_sec": 5.0,
                "sampled_frame_range_sec": [0.0, 2.0],  # contradicts [1.0, 9.0]
                "evidence_in_sampled_input": True,      # contradicts missed_by_default_sampling
                "observability_status": "missed_by_default_sampling",
            },
            "deductions": [],
        }
    }
    errs = lint_report.lint_run_facts(rf_bad, {"t_run", "t_unrun"}, set(), audit=audit_vid)
    assert any("non-negative numbers" in e for e in errs), errs
    assert any("resolution mismatch" in e for e in errs), errs
    assert any("jpeg_quality mismatch" in e for e in errs), errs
    assert any("missed_by_default_sampling" in e and "evidence_in_sampled_input" in e for e in errs), errs
    assert any("conflicts with input_alignment.frame_timestamps_sec" in e for e in errs), errs

    # Static image-text `modality: "multimodal"` MUST NOT demand video timestamps
    audit_img = {
        "benchmark": "ImgBench",
        "version": "1",
        "scope_mode": "Source-Only",
        "modality": "multimodal",
        "tasks": [
            {
                "task_id": "img1",
                "verdict": "Doubtful",
                "category": "Unverified",
                "fault_location": "Blocker",
                "persistence": "Conditional",
                "evidence": ["img.py:1"],
                "summary": "static image task",
            }
        ],
    }
    assert lint_report.lint_run_facts({}, {"img1"}, set(), audit=audit_img) == []

    # Invalid intrinsic_verdict category combos + Accepted with unobservable evidence MUST fail
    audit_bad_iv = {
        "benchmark": "VidBench",
        "version": "1",
        "scope_mode": "Trace-Backed",
        "tasks": [
            {
                "task_id": "t1",
                "verdict": "Accepted",
                "category": "None",
                "evidence_basis": "pass-verified",
                "execution_receipt": "official_traces/m.jsonl:1",
                "intrinsic_verdict": {"verdict": "Refused", "category": "Unverified"},
                "input_observability": {
                    "evidence_timestamp_sec": 9.8,
                    "sampled_frame_range_sec": [1.0, 9.0],
                    "evidence_in_sampled_input": False,
                    "observability_status": "missed_by_default_sampling",
                },
                "summary": "contradictory accepted",
            }
        ],
    }
    errs_iv = lint_report.lint_audit_json(audit_bad_iv)
    assert any("intrinsic_verdict" in e for e in errs_iv), errs_iv
    assert any("cannot be Accepted when evidence_in_sampled_input is false" in e for e in errs_iv), errs_iv

    # Report tampering: deleting or mutating Two-Layer Breakdown / Group Impact MUST fail cross-check
    good_audit = {
        "benchmark": "VidBench",
        "version": "1",
        "scope_mode": "Trace-Backed",
        "trace_sources": ["official_traces/m.jsonl"],
        "counter_review_method": "independent review",
        "systemic_harness_findings": [
            {"id": "H1", "title": "Regex bug", "severity": "medium", "summary": "Drops boxed", "evidence": ["eval.py:1"]}
        ],
        "group_impact": {
            "total_groups": 2,
            "contaminated_groups": 1,
            "mean_worst_case_drop": 0.5,
            "amplification_factor": 2.0,
        },
        "tasks": [
            {
                "task_id": "g1_1",
                "group_id": "g1",
                "verdict": "Refused",
                "category": "C4",
                "fault_location": "Input",
                "persistence": "Persistent",
                "intrinsic_verdict": {"verdict": "Refused", "category": "C4"},
                "evidence": ["eval.py:10"],
                "summary": "leaked",
            },
            {
                "task_id": "g2_1",
                "group_id": "g2",
                "verdict": "Doubtful",
                "category": "C5",
                "fault_location": "Evaluator",
                "persistence": "Conditional",
                "intrinsic_verdict": {"verdict": "Accepted", "category": "None"},
                "harness_finding_ids": ["H1"],
                "evidence": ["eval.py:20"],
                "summary": "harness bug only",
            },
        ],
    }
    rendered = render_report.render_markdown(good_audit)
    assert lint_report.lint_report_against_audit_json(rendered, good_audit) == []

    tampered_intr = rendered.replace("| Intrinsic Task Quality | 1 | 0 | 1 |", "| Intrinsic Task Quality | 0 | 1 | 1 |")
    assert any("Intrinsic verdict mismatch" in e for e in lint_report.lint_report_against_audit_json(tampered_intr, good_audit))

    tampered_h = rendered.replace("| `H1` |", "| `H9` |")
    errs_h = lint_report.lint_report_against_audit_json(tampered_h, good_audit)
    assert any("missing from report" in e for e in errs_h), errs_h
    assert any("not in audit.json" in e for e in errs_h), errs_h

    tampered_gi = rendered.replace("| Amplification Factor | 2.0x |", "| Amplification Factor | 1.0x |")
    assert any("Amplification Factor mismatch" in e for e in lint_report.lint_report_against_audit_json(tampered_gi, good_audit))


def test_adversarial_review_batches_merge_preserves_multimodal_fields(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "audit_root"
    root.mkdir()
    (root / "eval.py").write_text("# line 1\n# line 2\n# line 3\n# line 4\n", encoding="utf-8")
    (root / "task_ids.json").write_text(json.dumps(["g1_q1", "g2_q1"]), encoding="utf-8")
    b1 = root / "batches" / "0001"
    b2 = root / "batches" / "0002"
    b1.mkdir(parents=True)
    b2.mkdir(parents=True)

    (b1 / "task_ids.json").write_text(json.dumps(["g1_q1"]), encoding="utf-8")
    (b2 / "task_ids.json").write_text(json.dumps(["g2_q1"]), encoding="utf-8")
    (b1 / "candidates.json").write_text(
        json.dumps({
            "g1_q1": [{
                "id": "F1",
                "category": "C4",
                "fault_location": "Input",
                "claim": "Answer directly leaked in prompt",
                "evidence": ["eval.py:1"],
            }]
        }),
        encoding="utf-8",
    )
    (b2 / "candidates.json").write_text(
        json.dumps({
            "g2_q1": [{
                "id": "C1",
                "category": "Unverified",
                "fault_location": "Blocker",
                "claim": "No execution trace available in Source-Only batch",
                "evidence": ["eval.py:2"],
            }]
        }),
        encoding="utf-8",
    )

    # Distinct _meta.input_alignment per batch (different videos!)
    (b1 / "run_facts.json").write_text(
        json.dumps({
            "_meta": {"input_alignment": {"video_duration_sec": 10.0, "frame_timestamps_sec": [2.0, 8.0], "resolution": "640x360", "jpeg_quality": 85}},
            "g1_q1": {"deductions": []},
        }),
        encoding="utf-8",
    )
    (b2 / "run_facts.json").write_text(
        json.dumps({
            "_meta": {"input_alignment": {"video_duration_sec": 20.0, "frame_timestamps_sec": [4.0, 16.0], "resolution": "640x360", "jpeg_quality": 85}},
            "g2_q1": {"deductions": []},
        }),
        encoding="utf-8",
    )

    (b1 / "audit.json").write_text(
        json.dumps({
            "benchmark": "VidMerge",
            "version": "v1",
            "scope_mode": "Source-Only",
            "modality": "Video",
            "trace_sources": ["none"],
            "counter_review_method": "independent",
            "systemic_harness_findings": [
                {"id": "H1", "title": "Truncation", "severity": "low", "summary": "Cap too small", "affected_scope": ["g1_q1"], "evidence": ["eval.py:1"]}
            ],
            "group_impact": {"total_groups": 1, "contaminated_groups": 1, "mean_worst_case_drop": 1.0, "amplification_factor": 1.0},
            "tasks": [{
                "task_id": "g1_q1", "group_id": "g1", "verdict": "Refused", "category": "C4",
                "fault_location": "Input", "persistence": "Persistent", "evidence": ["eval.py:1"],
                "harness_finding_ids": ["H1"], "primary_finding": "F1",
                "finding_reviews": [{
                    "id": "F1", "status": "confirmed", "kind": "defect", "impact": "material",
                    "basis": "source", "reason": "Verified answer leak directly at eval.py:1",
                    "source_proof": "eval.py:1 directly prints the ground-truth answer inside the prompt",
                }],
                "summary": "leaked",
            }],
        }),
        encoding="utf-8",
    )
    (b2 / "audit.json").write_text(
        json.dumps({
            "benchmark": "VidMerge",
            "version": "v1",
            "scope_mode": "Source-Only",
            "modality": "video",
            "trace_sources": ["none"],
            "counter_review_method": "independent",
            "systemic_harness_findings": [
                {"id": "H1", "title": "Truncation", "severity": "high", "summary": "Cap too small", "affected_scope": ["g2_q1"], "evidence": ["eval.py:2"]}
            ],
            "group_impact": {"total_groups": 1, "contaminated_groups": 0, "mean_worst_case_drop": 0.0, "amplification_factor": 0.0},
            "tasks": [{
                "task_id": "g2_q1", "group_id": "g2", "verdict": "Doubtful", "category": "Unverified",
                "fault_location": "Blocker", "persistence": "Conditional", "evidence": ["eval.py:2"],
                "harness_finding_ids": ["H1"],
                "finding_reviews": [{
                    "id": "C1", "status": "unresolved", "kind": "coverage", "impact": "material",
                    "reason": "No execution trace available in Source-Only batch",
                }],
                "summary": "unrun",
            }],
        }),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "review_batches.py"), "merge", str(root), "--evidence-root", str(root)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    merged_audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    merged_rf = json.loads((root / "run_facts.json").read_text(encoding="utf-8"))

    # Modality case normalized ("Video" + "video" -> "video")
    assert merged_audit["modality"] == "video"
    # Harness finding deep-merged (scope + evidence unioned, severity promoted)
    h1 = merged_audit["systemic_harness_findings"][0]
    assert h1["affected_scope"] == ["g1_q1", "g2_q1"]
    assert h1["evidence"] == ["eval.py:1", "eval.py:2"]
    assert h1["severity"] == "high"
    # Group impact preserved & recomputed over both groups
    assert merged_audit["group_impact"]["total_groups"] == 2
    assert merged_audit["group_impact"]["contaminated_groups"] == 1
    # Distinct per-batch _meta.input_alignment pushed down to each task without clobbering
    assert merged_rf["g1_q1"]["input_alignment"]["frame_timestamps_sec"] == [2.0, 8.0]
    assert merged_rf["g2_q1"]["input_alignment"]["frame_timestamps_sec"] == [4.0, 16.0]
    assert lint_report.lint_audit_json(merged_audit) == []

    # Conflicting H1 title across batches MUST fail merge
    b2_bad = json.loads((b2 / "audit.json").read_text(encoding="utf-8"))
    b2_bad["systemic_harness_findings"][0]["title"] = "Completely Different Bug"
    (b2 / "audit.json").write_text(json.dumps(b2_bad), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "review_batches.py"), "merge", str(root), "--evidence-root", str(root)],
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0
    assert "conflicting" in (proc_bad.stderr + proc_bad.stdout).lower()


def test_adversarial_budget_sandbox_and_concurrency(tmp_path: pathlib.Path) -> None:
    # :online MUST ALWAYS be blocked (even with allow_expensive=True and on non-OpenRouter URLs!)
    with pytest.raises(ForbiddenModelError):
        assert_model_allowed("moonshotai/kimi-k3.2-flash:online", "https://openrouter.ai/api/v1", allow_expensive=True)
    with pytest.raises(ForbiddenModelError):
        assert_model_allowed("kimi-k3.2-flash:nitro:online", "https://api.moonshot.ai/v1", allow_expensive=True)
    for bypass in ("openrouter/auto", "o3:nitro", "chatgpt-4o-latest", "o1-preview", "openai/o4-mini:free"):
        with pytest.raises(ForbiddenModelError):
            assert_model_allowed(bypass, "https://openrouter.ai/api/v1")

    # Non-finite or bool max_budget_usd MUST raise ValueError
    for bad_cap in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True):
        with pytest.raises(ValueError):
            BudgetGuard(max_budget_usd=bad_cap)  # type: ignore[arg-type]

    # Corrupt budget ledger MUST fail closed (never silently reset spent_usd to 0.0)
    corrupt_ledger = tmp_path / "corrupt_ledger.json"
    corrupt_ledger.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        BudgetGuard(max_budget_usd=1.50, ledger_path=corrupt_ledger)

    # bool/NaN reported_cost MUST NOT inject $1.0 or NaN into cost calculation
    assert estimate_cost_usd("deepseek/deepseek-v4.1-flash-1214", 1000, 100, reported_cost=True) < 0.01  # type: ignore[arg-type]
    assert estimate_cost_usd("deepseek/deepseek-v4.1-flash-1214", 1000, 100, reported_cost=float("nan")) < 0.01

    # Concurrency reservation blocks excess in-flight calls before overspending
    guard = BudgetGuard(max_budget_usd=0.05)
    r1 = guard.reserve(0.03)
    with pytest.raises(BudgetExceededError):
        guard.reserve(0.03)  # 0.03 + 0.03 > 0.05
    guard.release(r1)
    r2 = guard.reserve(0.03)
    cost, cap_reached = guard.settle(r2, "moonshotai/kimi-k3.2-flash", 100, 10, reported_cost=0.05)
    assert cost == pytest.approx(0.05)
    assert cap_reached is True

    # Paid trial that trips cap inside run_ablation MUST be saved to JSONL (never discarded!)
    tasks = [
        {"task_id": "q1", "video_id": "v1", "question": "Pick A.", "options": ["A. Yes", "B. No"], "answer": "A"},
        {"task_id": "q2", "video_id": "v1", "question": "Pick B.", "options": ["A. Yes", "B. No"], "answer": "B"},
    ]

    def paid_post(url, headers, payload, timeout_sec):
        return {
            "choices": [{"message": {"content": "Final Answer: A"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.02},
        }

    ws = tmp_path / "cap_ws"
    with patch("tools.multimodal_runner.client._post_json_sync", side_effect=paid_post):
        summary = asyncio.run(
            run_ablation(
                tasks=tasks,
                out_dir=ws,
                models=["moonshotai/kimi-k3.2-flash"],
                arms=["blind_text"],
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-dummy",
                max_budget_usd=0.015,
                concurrency=1,
            )
        )
    assert summary["budget_stopped"] is True
    assert summary["completed"] == 1  # Paid first call was persisted!
    saved_lines = (ws / "control_traces" / "moonshotai_kimi-k3.2-flash__blind_text.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved_lines) == 1


def test_adversarial_client_http200_errors_and_zero_frame_guard(tmp_path: pathlib.Path) -> None:
    # 0-frame visual arm MUST raise ValueError instead of silently degrading to blind text
    with pytest.raises(ValueError, match="requires non-empty frame_paths"):
        build_sandbox_messages(question="Q?", options=["A. 1"], arm="frames_only", frame_paths=[])
    with pytest.raises(ForbiddenModelError):
        build_sandbox_payload(model="moonshotai/kimi-k3.2-flash:online", messages=[])

    # OpenRouter HTTP 200 {"error": {"code": 502}} retries then succeeds
    guard = BudgetGuard(max_budget_usd=1.0)
    client = StatelessMultimodalClient(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-dummy",
        budget=guard,
        max_retries=2,
    )
    calls = [0]

    def flaky_http200(url, headers, payload, timeout_sec):
        calls[0] += 1
        if calls[0] == 1:
            return {"error": {"message": "Upstream gateway timeout", "code": 502}}
        return {
            "choices": [{"message": {"content": "Final Answer: A"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "cost": 0.0001},
        }

    msgs = build_sandbox_messages(question="Q?", options=["A. 1", "B. 2"], arm="blind_text")
    with patch("tools.multimodal_runner.client._post_json_sync", side_effect=flaky_http200):
        with patch("tools.multimodal_runner.client.asyncio.sleep", return_value=None):
            res = asyncio.run(client.infer(model="deepseek/deepseek-v4.1-flash-1214", messages=msgs))
    assert calls[0] == 2
    assert res["raw_content"] == "Final Answer: A"

    # Non-retryable HTTP 200 401 fails fast on attempt 1 (and releases reservation!)
    calls_401 = [0]

    def err_401(url, headers, payload, timeout_sec):
        calls_401[0] += 1
        return {"error": {"message": "Invalid API key", "code": 401}}

    with patch("tools.multimodal_runner.client._post_json_sync", side_effect=err_401):
        with pytest.raises(RuntimeError, match="code=401"):
            asyncio.run(client.infer(model="deepseek/deepseek-v4.1-flash-1214", messages=msgs))
    assert calls_401[0] == 1
    assert guard.snapshot()["reserved_usd"] == 0.0

    # Empty choices payload raises error instead of silent empty_content
    with patch("tools.multimodal_runner.client._post_json_sync", return_value={"choices": []}):
        with patch("tools.multimodal_runner.client.asyncio.sleep", return_value=None):
            with pytest.raises(RuntimeError, match="missing valid `choices`"):
                asyncio.run(client.infer(model="deepseek/deepseek-v4.1-flash-1214", messages=msgs))


def test_adversarial_frames_cache_invalidation_and_traversal(tmp_path: pathlib.Path) -> None:
    vid = _make_real_mp4(tmp_path / "sample.mp4", duration_sec=2.0)
    out_dir = tmp_path / "frames"

    # Path traversal and out-of-range quality MUST be rejected
    for bad_vid in ("../escape", "a/b", "..", ""):
        with pytest.raises(ValueError):
            extract_aligned_frames(vid, out_dir, video_id=bad_vid, num_frames=2, max_width=160)
    with pytest.raises(ValueError, match="jpeg_quality"):
        extract_aligned_frames(vid, out_dir, video_id="v1", num_frames=2, max_width=160, jpeg_quality=150)

    # Changing max_width MUST invalidate cached JPEGs and actually resize frames!
    m1 = extract_aligned_frames(vid, out_dir, video_id="v1", num_frames=2, max_width=320, jpeg_quality=85)
    assert m1["resolution"] == "320x180"
    m2 = extract_aligned_frames(vid, out_dir, video_id="v1", num_frames=2, max_width=160, jpeg_quality=85)
    assert m2["resolution"] == "160x90"

    # probe_video_meta handles format.duration == "N/A" via stream.duration fallback
    fake_proc = subprocess.CompletedProcess(
        args=["ffprobe"],
        returncode=0,
        stdout=json.dumps({
            "format": {"duration": "N/A"},
            "streams": [{"width": 320, "height": 180, "avg_frame_rate": "10/1", "duration": "4.5"}],
        }),
        stderr="",
    )
    with patch("tools.multimodal_runner.frames.subprocess.run", return_value=fake_proc):
        meta = probe_video_meta(vid)
    assert meta["duration_sec"] == pytest.approx(4.5)


def test_adversarial_parser_edge_cases() -> None:
    # 1. Unclosed <think> moves thought text into raw_reasoning, leaving raw_content empty
    resp_trunc = {"choices": [{"message": {"content": "<think>Let me analyze... Final Answer: A"}}]}
    c, r = extract_raw_channels(resp_trunc)
    assert c == ""
    assert "Let me analyze" in r

    # 2. Lowercase English article 'a' MUST NOT be mistaken for option A
    assert extract_strict_mcq_answer("The answer is a red car.", ("A", "B", "C", "D")) == (None, "unparseable")
    assert extract_strict_mcq_answer("The answer is a red car. Final Answer: D.", ("A", "B", "C", "D")) == (
        "D",
        "explicit_label",
    )

    # 3. Out-of-range final answer MUST NOT fall back to an earlier guess
    assert extract_strict_mcq_answer(
        "Initially I thought the answer is A, but now Final Answer: E",
        ("A", "B", "C", "D"),
    ) == (None, "out_of_range_choice")

    # 4. Option/Choice prefix works cleanly
    assert extract_strict_mcq_answer("Final Answer: Option B", ("A", "B", "C", "D")) == ("B", "explicit_label")
    assert extract_strict_mcq_answer("Final Answer: **Option c**", ("A", "B", "C", "D")) == ("C", "explicit_label")

    # 5. grade_mcq_strict MUST NOT misparse "Choice B" as "C"!
    g = grade_mcq_strict("Final Answer: C", "Choice B", valid_choices=("A", "B", "C", "D"))
    assert g["ground_truth"] == "B"
    assert g["passed"] is False
    assert grade_mcq_strict("Final Answer: B", "Choice B", valid_choices=("A", "B", "C", "D"))["passed"] is True
    with pytest.raises(ValueError):
        grade_mcq_strict("Final Answer: A", "", valid_choices=("A", "B", "C", "D"))


def test_adversarial_workspace_preserves_observability_and_detects_arm_drift(tmp_path: pathlib.Path) -> None:
    ws = tmp_path / "ws"
    (ws / "official_traces").mkdir(parents=True)
    # Two official arms for the same model with DIFFERENT frame_timestamps_sec
    (ws / "official_traces" / "kimi__frames_only.jsonl").write_text(
        json.dumps({
            "task_id": "t1", "model": "kimi", "arm": "frames_only", "passed": True, "reward": 1.0,
            "input_alignment": {"frame_timestamps_sec": [1.0, 2.0], "resolution": "640x360", "jpeg_quality": 85},
        }) + "\n",
        encoding="utf-8",
    )
    (ws / "official_traces" / "kimi__frames_with_sub.jsonl").write_text(
        json.dumps({
            "task_id": "t1", "model": "kimi", "arm": "frames_with_sub", "passed": True, "reward": 1.0,
            "input_alignment": {"frame_timestamps_sec": [1.0, 3.0], "resolution": "640x360", "jpeg_quality": 85},
        }) + "\n",
        encoding="utf-8",
    )
    tasks = [{"task_id": "t1", "video_id": "v1", "question": "Q?", "options": ["A. 1"], "answer": "A"}]
    fmanifest = {
        "v1": {
            "video_duration_sec": 4.0,
            "frame_timestamps_sec": [1.0, 2.0],
            "sampled_frame_range_sec": [1.0, 2.0],
            "sampled_fps": 0.5,
            "resolution": "640x360",
            "jpeg_quality": 85,
        }
    }
    rf = build_run_facts_skeleton(ws, tasks, fmanifest)
    # Cross-arm drift MUST be preserved as a separate entry so lint_run_facts flags it
    assert len(rf["t1"]["input_alignment"]["models"]) == 2
    audit_vid = {"modality": "video", "scope_mode": "Trace-Backed", "tasks": [{"task_id": "t1", "verdict": "Accepted"}]}
    errs = lint_report.lint_run_facts(rf, {"t1"}, set(), audit=audit_vid)
    assert any("mismatch" in e.lower() for e in errs), errs

    # generate_audit_workspace MUST preserve Judge-edited input_observability on resume
    generate_audit_workspace(ws, tasks, fmanifest)
    rf_path = ws / "run_facts.json"
    edited = json.loads(rf_path.read_text(encoding="utf-8"))
    edited["t1"]["input_observability"]["evidence_timestamp_sec"] = [3.5, 3.9]
    edited["t1"]["input_observability"]["evidence_in_sampled_input"] = False
    edited["t1"]["input_observability"]["observability_status"] = "missed_by_default_sampling"
    rf_path.write_text(json.dumps(edited, indent=2), encoding="utf-8")

    generate_audit_workspace(ws, tasks, fmanifest)
    after = json.loads(rf_path.read_text(encoding="utf-8"))
    assert after["t1"]["input_observability"]["evidence_timestamp_sec"] == [3.5, 3.9]
    assert after["t1"]["input_observability"]["evidence_in_sampled_input"] is False
    assert after["t1"]["input_observability"]["observability_status"] == "missed_by_default_sampling"

    # load_completed_task_ids(retry_truncated=False) MUST prune error & duplicate rows
    jf = ws / "official_traces" / "err_test.jsonl"
    jf.write_text(
        json.dumps({"task_id": "t1", "error": "timeout"}) + "\n"
        + json.dumps({"task_id": "t2", "passed": False}) + "\n"
        + json.dumps({"task_id": "t2", "passed": True}) + "\n",
        encoding="utf-8",
    )
    done = load_completed_task_ids(jf, retry_truncated=False)
    assert done == {"t2"}
    kept = [json.loads(ln) for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(kept) == 1 and kept[0]["task_id"] == "t2" and kept[0]["passed"] is True


# ---------------------------------------------------------------------------
# 8. Zero-regression verification of upstream golden suite
# ---------------------------------------------------------------------------

def test_upstream_golden_suite_zero_regression() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "self_check_golden.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
