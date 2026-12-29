"""Hard-sandbox, strictly aligned multimodal evaluation runner for BenchAuditor."""

from .budget import BudgetExceededError, BudgetGuard, ForbiddenModelError, assert_model_allowed
from .frames import compute_uniform_timestamps, extract_aligned_frames, probe_video_meta
from .parser import extract_raw_channels, extract_strict_mcq_answer, grade_mcq_strict
from .workspace import ARM_ROLES, build_run_facts_skeleton, generate_audit_workspace

__all__ = [
    "ARM_ROLES",
    "BudgetExceededError",
    "BudgetGuard",
    "ForbiddenModelError",
    "assert_model_allowed",
    "build_run_facts_skeleton",
    "compute_uniform_timestamps",
    "extract_aligned_frames",
    "extract_raw_channels",
    "extract_strict_mcq_answer",
    "generate_audit_workspace",
    "grade_mcq_strict",
    "probe_video_meta",
]
