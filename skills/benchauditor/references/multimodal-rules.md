# Multimodal & Video Audit Rules (Stage 2 / Stage 3)

Apply these hard rules alongside the core BenchAuditor workflow whenever a benchmark evaluates images, video, or audio.

---

## 1. No `C1` Without High-Resolution Original Media Verification

- **Never refuse a task as `C1` (wrong reference answer) based solely on solver traces, captions, subtitles, or sparse low-resolution thumbnails.**
- Before confirming `C1`, the Judge **must directly inspect the original high-resolution frame(s) or video/audio segment** covering the event in question and cite the decisive media evidence:
  - Image/frame slice: `frames/vid01_t12.50.jpg` or `frames/vid01_t12.50.jpg@bbox=120,40,480,360`
  - Audio/video timestamp: `videos/vid01.mp4@t=12.5` or `videos/vid01.mp4@t=12.0-14.5`
- If the original media is unavailable, corrupted, or only low-fps/low-resolution previews were inspected so the ground truth cannot be visually verified, **cap the verdict at `Doubtful / Unverified`** — never escalate to `Refused / C1`.

---

## 2. Mandatory Temporal Sampling Boundary & Nyquist Observability Check

Every video task with a failing/sub-maximum run or visual observability concern must record `input_observability` and `input_alignment` in `run_facts.json`:

- `input_alignment`: `video_duration_sec`, exact `frame_timestamps_sec`, `resolution`, `jpeg_quality` (identical across all evaluated models).
- `input_observability`: `evidence_timestamp_sec` (point or `[start, end]`), `sampled_frame_range_sec` (`[min, max]`), `evidence_in_sampled_input` (`true`/`false`), optional `min_fps_required`, `sampled_fps`, and `observability_status`.

Separate the three spatiotemporal failure regimes strictly:

| Regime | `observability_status` | Verdict / Category | Criteria |
| --- | --- | --- | --- |
| Official default sampling physically cannot capture the evidence (e.g., key event occurs in the final 1s outside the sampled window, or high-frequency counting exceeds the Nyquist rate of official `max_frames`) | `missed_by_default_sampling` | **`Refused / C5`** | `evidence_in_sampled_input: false` under official benchmark config, verified against original video timestamps |
| Evidence is only visible at higher frame rate / denser sampling than standard evaluation budgets (`min_fps_required > sampled_fps`) | `requires_high_fps` | **`Doubtful / C5`** | High-fps sensitivity without deterministic proof that official protocol forbids sufficient fps |
| Ground truth in the original HD video is valid, but current audit/run only viewed low-fps or low-resolution frames | `low_res_or_low_fps_unverified` | **`Doubtful / Unverified`** | Missing high-res/high-fps verification; **strictly forbidden** from `Refused / C1` |

---

## 3. Modality Shortcut / Bypass Detection (`C4`) & Control-Arm Isolation

- Run modality ablation controls (`blind_text` with 0 frames, `subtitle_only` with 0 frames + transcript/subtitles) in **isolated `control_traces/`** (or tagged `role: "control"`).
- **Control-arm isolation**:
  - Control arms are automatically excluded from official pass rates, `zero_full_credit_tasks`, and `fail-only-verified` triggers.
  - A control-arm receipt can **never** back an `Accepted` verdict.
- **Confirming `C4` (visual modality shortcut / bypass)**:
  - Use `modality_ablation.shortcut_suspect_tasks` in `trace_summary.json` as a Stage 2 lead.
  - Confirm `Refused / C4` when a task designed to evaluate visual/video understanding can be solved systematically without video frames (`blind_text` or `subtitle_only` matches or beats visual arms) due to answer leakage in question phrasing, mutually exclusive distractor giveaways, or verbatim answer exposure in subtitles — supported by observed control receipts and prompt/subtitle citations.
  - Keep pure text-prior lucky guesses (single coincidental MCQ hit out of 4 choices without linguistic/subtitle giveaway) distinct from genuine `C4` shortcuts.

---

## 4. Hard Sandbox, Input Alignment & Two-Layer Output Decoupling

1. **Hard Sandbox**: Evaluated solvers must run via stateless multimodal inference with zero tools, zero live web search, and zero filesystem access. Never mix tool-enabled agent runs with stateless API runs in the same comparison table unless input resolution, frames, and isolation are 100% aligned.
2. **Input Alignment**: All compared models must receive identical `frame_timestamps_sec`, `resolution`, `jpeg_quality`, and prompt text, recorded in `run_facts.json` (`input_alignment`).
3. **Output Protocol Decoupling**:
   - Store `raw_content` and `raw_reasoning` separately in `.jsonl` traces so reasoning-channel differences never masquerade as content failures.
   - Use one unified strict answer extractor for intrinsic task quality evaluation.
   - Record benchmark evaluation-script regex/parsing bugs in top-level `systemic_harness_findings` and separate each task's `intrinsic_verdict` from harness-induced failures rather than treating a 3-line regex bug as the primary defect of every task.

---

## 5. Grouped Non-Linear Scoring Amplification

When a benchmark groups tasks (e.g., 4 questions per video via `group_id`) and applies non-linear group scoring (all-or-nothing or super-linear group rewards), record `group_id` on each task and `group_impact` (`total_groups`, `contaminated_groups`, `mean_worst_case_drop`, `amplification_factor`, `scoring_rule`) in `audit.json` so the report quantifies how single-item defects contaminate entire video groups.
