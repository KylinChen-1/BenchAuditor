# Reviewing existing runs

A **run** is one attempt at a task. A **model trace** records what the model did and may also include the final answer and grading result. The **submission** is what the grader evaluated, such as a file, answer or final application state. The **receipt** is the grading result, including any recorded reasons for deductions. Check for embedded information and match the records by task, attempt and revision. If something is missing, describe the limits on the affected claim and continue without asking the user again.

## Reconstruct scores before deciding

Account for every supplied attempt. Group identical repetitions only after verifying what is identical. Distinguish files indexed, runs inspected and missing evidence. With several attempts, compare the exact component where points diverge. Check which gate or weight changed, whether the underlying work changed and whether that difference was required. Recompute a component in isolation when possible. Separate the recorded score from an estimated correction.

Read the whole sequence of consequential actions, including intermediate writes, later edits, reversals and any checks after submission. Follow changes to the state actually read by the grader. A last-action preview, keyword hit list or success message alone cannot establish the path. Use a script to locate events across long records, then inspect the original events and their context. Do not require a separate screenshot when an action and receipt already settle a specific question.

## Investigate outcomes

- **Nobody earned full credit.** Inspect otherwise strong submissions and the exact reason for each deduction. Check for an incorrect answer key or an unstated requirement. A hard task can also produce many genuine failures.
- **Everyone earned full credit.** Look at an unusually short or incomplete-looking success. Check the submitted work against the main requirement. A short solution can be correct.
- **Some passed and others failed.** Compare a similar pair on the same check. Identify what changed in the submission and trace that difference to the final score.
- **There is no official pass rule.** Compare high and low scores without turning them into pass and fail labels.

Use the index to locate evidence. For each selected run, inspect the complete relevant trace, final submission and grading record. Use code to navigate long logs instead of relying on the first lines. Note how many runs you inspected and which were unavailable.

## Interpret the evidence

| Observation | What to check |
| --- | --- |
| Several solvers ask for the same missing detail | Can the solver discover it in the supplied files? Does a reasonable interpretation lose credit? |
| A correct-looking submission scores zero | Is there another error that independently explains the zero? |
| An incomplete answer earns credit | Which required step was skipped? Does a later check catch it? |
| A solver reads a reference file | Was the file accessible under normal permissions? Did its contents affect the submission? |
| A solver searches the web or queries external repos | Did official rules permit live network or search access? Did the query retrieve the original problem, competition solution, or public reference answer to skip core work? |
| An attempt times out or a tool fails | Was there a submission to grade? Distinguish environment failures from a grader rejecting valid work. |
| A trace shows an early mistake | Did the solver fix it before submitting? The final submission may differ from the plan. |
| `blind_text` or `subtitle_only` control matches or beats visual arms | Check whether question wording, distractors, or subtitles expose the answer without video frames (`C4` modality shortcut). Keep control arms isolated from official pass rates. |
| All visual models fail while reporting they cannot see the target event | Check `input_observability` (`evidence_timestamp_sec` vs `sampled_frame_range_sec` and `min_fps_required`) and inspect original HD frames before deciding between `C5` undersampling, `C1` wrong key, or genuine difficulty. |
| Model reaches the right answer in `raw_reasoning` or prose but loses credit in the official script | Inspect `raw_content` vs `raw_reasoning` and the unified strict extractor; record static parser regex bugs in `systemic_harness_findings` rather than conflating them with intrinsic task quality. |

Treat a model’s explanation as a lead. Check what it actually submitted and how the grader processed it. Never extrapolate a sampled failure rate to uninspected runs.
