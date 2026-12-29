# BenchAuditor 多模态（视频/图像）审计脚手架设计文档

> 目标：在保证原版文本/代码基准审计 **0 回归**的前提下，为 `Benchmarks-Last-Exam/BenchAuditor` 补齐多模态（视频/图像/音视频）审计的 6 项核心能力，并配套一套硬沙盒、强对齐、内置预算熔断的多模态采集 Runner（`tools/multimodal_runner/`）与完整回归/负向单测。

---

## 一、设计原则与兼容保证

1. **零回归（Zero Regression）**：所有新增字段（`role`、`input_observability`、`input_alignment`、`systemic_harness_findings`、`intrinsic_verdict`、`group_id`、`group_impact`、`modality`）均为可选；既有文本/代码 `audit.json` 与 `examples/mini-bench` 渲染结果与上游 `sample-report.md` 保持逐字节一致，既有 96 项 `self_check_golden.py` 单测与 `tools/check_docs.py` 100% 通过。
2. **硬沙盒与强对齐（Hard Sandbox & Strict Alignment）**：
   - **硬沙盒**：被测模型仅走无状态、零工具、零联网、零文件系统访问的纯多模态推理接口。
   - **输入强对齐**：所有被测模型使用完全一致的抽帧时间戳、分辨率、JPEG 质量与 Prompt；精确 `frame_timestamps_sec`、`resolution`、`jpeg_quality`、`video_duration_sec` 自动写入 `run_facts.json` 与轨迹元数据。
   - **输出强对齐**：独立记录 `raw_content` 与 `raw_reasoning`；题质审计采用统一严格答案提取器，评测脚本的正则/解析 Bug 归入 `systemic_harness_findings`，彻底解耦。
3. **成本与角色隔离**：
   - OpenRouter 默认硬熔断上限 `$1.50`（可配置），且代码级内置**贵价模型黑名单**（禁止通过 OpenRouter 调用 `google/gemini*`、`anthropic/claude*`、`openai/gpt*` / `o1` / `o3` / `o4` 等模型），仅放行超低价视觉模型（默认白名单含 `moonshotai/kimi-k3.2-flash`、`deepseek/deepseek-v4.1-flash-1214`）。

---

## 二、模块 1：BenchAuditor 本体 6 项扩展设计

### 1. 媒体证据引用（`skills/benchauditor/scripts/validation.py`、`lint_report.py`）
- 除 `file:line` / `file:start-end` / `http(s)://...` 外，扩展 `parse_media_ref()` 与 `reference_file()`：
  - **本地图像/帧切片**：`.jpg` / `.jpeg` / `.png` / `.webp`，可选 `@bbox=x1,y1,x2,y2`（校验 4 个有限非负数且 `x1 < x2`, `y1 < y2`，且文件非空）。
  - **音视频时间戳**：`.mp4` / `.mkv` / `.webm` / `.mov` / `.avi` / `.wav` / `.mp3` / `.flac` / `.m4a` + `@t=<sec>` 或 `@t=<start>-<end>`（校验 `0 <= start <= end`；当 `require_lines=True` 时音视频文件必须带 `@t=`）。
  - **越界校验**：校验文件位于受信任 `--evidence-root` / `--allow-link-root` 内且存在非空；若系统存在 `ffprobe` 且能读取媒体时长，强制校验 `end_sec <= duration + 0.5`，超时长直接报错。
- 统一导出 `has_evidence_citation(text)` 供 `lint_audit_json()`、`lint_markdown()`、`_has_resolvable_ref()` 复用。

### 2. `.jsonl` 原生目录扫描与对照组隔离（`scan_traces.py`、`lint_report.py`）
- **目录扫描**：`scan_traces.py` 新增 `scan_jsonl_dir(root, ...)`；当目标目录不含 Harbor receipt 但包含 `.jsonl` 轨迹时自动以 `format="jsonl_dir"` 递归扫描。单文件 `scan_jsonl()` 同步支持对照组识别。
- **一等公民 `role` 区分**：
  - 识别规则：位于 `control_traces/` / `controls/` / `control/` 目录下，或记录显式声明 `role: "control"`，或未标 `role` 但 `arm` / `condition` 属于对照臂（`blind_text`、`subtitle_only`、`text_only`、`no_video`、`audio_only`）均归入 `control`；若 `control_traces/` 目录内记录宣称 `role: "official"` 则记录 `conflict`。
- **严格隔离**：
  - 正式分母（`tasks`、`total_trials`、`passed_count`、`pass_rate`、`zero_full_credit_tasks`、`artifact_dossier`）**仅含 `official`**。
  - 对照组独立存入 `control_tasks`、`control_total_trials`、`control_artifact_dossier`。
  - 自动产出 `modality_ablation`（各臂 `by_arm` 通过率、`visual_gain`、`by_task` 对照差值及 `shortcut_suspect_tasks` 列表，辅助 Hunter 定位 C4 模态捷径）。
- **Linter 硬拦截**：
  - `_tasks_requiring_run_facts()` 仅读取 `official` 轨迹，对照组失败不触发 `fail-only-verified` 或 `run_facts` 强制义务。
  - `Accepted` 任务的 `execution_receipt` 若指向 `control` 轨迹，直接报错拦截；若 `trace_summary.json` 中 `artifact_dossier` 混入 `role: "control"` 或 `control_traces/` 路径，直接报错拦截。

### 3. 时空可观测性 Schema（`run_facts.json` + `lint_report.py`）
- `run_facts.json` 单题对象可选扩展：
  - `input_observability`：`evidence_timestamp_sec`（单点或 `[start, end]`）、`sampled_frame_range_sec`（`[start, end]`）、`evidence_in_sampled_input`（bool）、`min_fps_required`（可选正数）、`sampled_fps`（可选正数）、`observability_status`（`observable` / `missed_by_default_sampling` / `requires_high_fps` / `low_res_or_low_fps_unverified`）。
  - `input_alignment`：`video_duration_sec`、`frame_timestamps_sec`（单调非降列表）、`resolution`、`jpeg_quality`（及多模型 `models` 对齐校验）。
- 强校验逻辑：
  - 证据时间戳落于 `sampled_frame_range_sec` 之外却宣称 `evidence_in_sampled_input: true` → 报错。
  - `evidence_in_sampled_input: false` 却给题目判 `Accepted` → 报错。
  - `audit.json` 声明 `modality: "video"` / `"multimodal"` 或题目存在 `input_observability` 时，强制要求 `run_facts.json` 携带完整 `input_alignment` 元数据（缺失 `frame_timestamps_sec` / `resolution` / `video_duration_sec` 或多模型时间戳/分辨率不一致 → 报错）。
- Stage 3 语义三分：
  - 官方默认采样物理拍不到 / 超出奈奎斯特采样率 → `Refused / C5`；
  - 仅高帧率可见（超出常规预算） → `Doubtful / C5`；
  - 原画面有效但当前低帧率/低分辨率未核实 → `Doubtful / Unverified`（严禁误判 C1）。

### 4. 双层裁决拆解（`audit.json`、`render_report.py`、`lint_report.py`、`review_batches.py`）
- `audit.json` 顶层可选 `systemic_harness_findings`（数组：`id`, `title`, `severity`, `affected_scope`, `summary`, `evidence`）；单题可选 `intrinsic_verdict`（字符串或 `{verdict, category, note}`）及 `harness_finding_ids`。
- `lint_report.py` 校验 `systemic_harness_findings` 的唯一 ID、有效严重度与本地证据引用，并校验单题 `intrinsic_verdict` 合法性及 `harness_finding_ids` 引用存在性。
- `render_report.py` 仅当上述字段存在时，在 Section 1 下追加 `### Two-Layer Verdict Breakdown (Harness vs. Intrinsic Task Quality)`，并在 Section 5 标注 `[Intrinsic: ...]`，保持主表结构不变。

### 5. 分组非线性放大统计（`audit.json`、`render_report.py`、`lint_report.py`、`review_batches.py`）
- 单题可选 `group_id`；顶层可选 `group_impact`（`scoring_rule`, `total_groups`, `contaminated_groups`, `mean_worst_case_drop`, `amplification_factor`, 可选 `groups`）。
- 若提供 `group_impact`，`lint_report.py` 校验数值范围并与 `tasks[*].group_id` 分组数和受污染组数交叉核对；若仅提供 `group_id`，`render_report.py` 亦可自动汇总基本受污染组数与放大倍数。
- 在 Section 3 `C1–C5` 主表之后渲染 `### Group-Level Non-Linear Amplification Impact`，不干扰既有 Section 3 校验。

### 6. 多模态审计规则补全（`references/multimodal-rules.md`、`SKILL.md` 及现有 references）
- 新增 `skills/benchauditor/references/multimodal-rules.md`，并在 `SKILL.md`、`failure-patterns.md`、`false-positive-guards.md`、`trace-signals.md` 补齐 4 条硬规范：
  1. 未亲眼高清逐帧核验原媒体严禁判 `C1`；
  2. 强制检查时间采样边界与奈奎斯特采样率（区分 C5 与 Unverified）；
  3. 明确 `C4` 模态捷径（0 帧盲答 / 纯字幕消融对照）判定标准；
  4. 强制硬沙盒、输入强对齐与输出协议解耦铁律。

---

## 三、模块 2：硬沙盒强对齐多模态采集 Runner（`tools/multimodal_runner/`）

目录结构：
```text
tools/multimodal_runner/
├── __init__.py
├── budget.py          # 精确计费账本 + 硬预算熔断（默认 $1.50）+ 贵价模型黑名单拦截
├── frames.py          # ffmpeg/ffprobe 统一参数抽帧、时间戳精确计算、原视频元数据缓存
├── parser.py          # 统一严格答案提取器（MCQ/结构化）+ raw_content/raw_reasoning 分离
├── client.py          # 硬沙盒无状态 OpenAI-compatible 异步客户端（零 tools/search/fs）
├── workspace.py       # 生成 BenchAuditor audit_workspace/（official/control 严格分离 + run_facts.json 骨架）
└── cli.py             # 一键异步并发、断点续传四臂消融 Runner CLI
```

关键保障：
- **四臂消融**：`blind_text`（control）、`subtitle_only`（control）、`frames_only`（official）、`frames_with_sub`（official）。
- **输入强对齐**：按视频只抽一次帧，写入统一 `frames_manifest.json`，同一视频下所有题与所有被测模型共用完全相同的帧文件、时间戳、分辨率与 JPEG 质量。
- **断点续传**：每个 `(model, arm)` 独立写入 JSONL（`official_traces/` 或 `control_traces/`），启动时读取已完成 `task_id` 自动跳过。
- **硬预算熔断**：每次请求前预估最大花费并在返回后按实际 `usage`（含 OpenRouter 返回的 `cost` 字段或模型单价表）累加；触达 `--max-budget-usd`（默认 `1.50`）立即停止新请求并落盘。

---

## 四、模块 3：测试与端到端验证计划

1. **自动化单测（`tests/test_multimodal.py` + `self_check_golden.py` + `tools/check_docs.py`）**：
   - 覆盖全部 6 项扩展正向与负向用例（损坏/缺失图片、越界时间戳、对照组混入正式分母或充当 Accepted receipt、多模态缺少 `input_alignment` 或多模型时间戳不齐、非法 `systemic_harness_findings` / `group_impact`、Runner 预算熔断与贵价模型拦截、断点续传与输出提取解耦）。
2. **合成夹具闭环**：构造完整多模态审计夹具，跑通 `scan_traces.py -> render_report.py -> lint_report.py` 做到 `exit code 0, 0 errors`。
3. **真机端到端示范（外部目录 `/home/antigravity/videomme2_demo_audit/`）**：
   - 从 `MME-Benchmarks/Video-MME-v2` 分层抽取 24 题（6 个视频组），仅用 `moonshotai/kimi-k3.2-flash` + `deepseek/deepseek-v4.1-flash-1214` 跑完四臂消融（总花费 `< $0.30`）；
   - 由本会话内置多模态视觉能力逐帧高清核验异常题，产出完整 `audit.json` / `candidates.json` / `run_facts.json` / `audit_report.md` 并通过 `lint_report.py` 0 报错验收。
