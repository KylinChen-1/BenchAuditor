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
)
from tools.multimodal_runner.client import build_sandbox_messages, build_sandbox_payload
from tools.multimodal_runner.cli import run_ablation
from tools.multimodal_runner.frames import compute_uniform_timestamps, extract_aligned_frames
from tools.multimodal_runner.parser import extract_raw_channels, extract_strict_mcq_answer, grade_mcq_strict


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


def _make_real_jpg(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Minimal valid JPEG bytes (or PIL)
    try:
        from PIL import Image

        im = Image.new("RGB", (64, 48), color=(120, 80, 200))
        im.save(path, format="JPEG", quality=85)
    except ImportError:
        path.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9")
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
# 7. Zero-regression verification of upstream golden suite
# ---------------------------------------------------------------------------

def test_upstream_golden_suite_zero_regression() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "self_check_golden.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
