# BenchAuditor 多模态（视频/图像）审计 PR 说明（60 秒速览）

> 分支：`feat/multimodal-support`｜核心代码零第三方依赖｜原有文本/代码审计 **96/96 黄金单测 + `check_docs.py` 0 回归**

---

## 一、本补丁解决审视频/多模态榜的哪 6 个真实卡点？

| # | 真实卡点 | 补丁落地 | 核心文件 |
| --- | --- | --- | --- |
| 1 | **媒体证据无法过审**：原版仅放行 `file:line` / URL，图片帧与视频时间戳被判非法引用 | 原生支持本地图像切片（`.jpg/.jpeg/.png/.webp`，可选 `@bbox=x1,y1,x2,y2`）与音视频时间戳（`.mp4/.mkv/.wav/.mp3@t=<sec\|start-end>`），校验存在非空，有 `ffprobe` 时强制校验时间戳不越界 | [validation.py](skills/benchauditor/scripts/validation.py)、[lint_report.py](skills/benchauditor/scripts/lint_report.py) |
| 2 | **`.jsonl` 目录与对照组污染分母**：盲答（`blind_text`）/纯字幕（`subtitle_only`）混入正式通过率或误触发 `fail-only-verified` | 新增 `scan_jsonl_dir()` 原生扫描多模态 `.jsonl` 目录；一等公民区分 `role: "official"` 与 `role: "control"`（`control_traces/` 自动隔离），不计入正式分母/失败触发，禁止充当 `Accepted` 回执，并自动汇总 `modality_ablation` 差值与 `shortcut_suspect_tasks` | [scan_traces.py](skills/benchauditor/scripts/scan_traces.py)、[lint_report.py](skills/benchauditor/scripts/lint_report.py) |
| 3 | **时空不可见与题目错误混淆**：把"默认抽帧物理拍不到 / 超过奈奎斯特频率"或"低分辨率没看清"误判成 `C1` | `run_facts.json` 新增 `input_observability`（`evidence_timestamp_sec`、`sampled_frame_range_sec`、`evidence_in_sampled_input`、`min_fps_required`、`observability_status`）与 `input_alignment` 强校验，严格区分 **官方采样拍不到（`Refused/C5`）**、**仅高帧率可见（`Doubtful/C5`）** 与 **低帧率未核实（`Doubtful/Unverified`，禁判 `C1`）** | [lint_report.py](skills/benchauditor/scripts/lint_report.py) |
| 4 | **脚本全局 Bug 与题目内生质量混为一谈**：正则或 reasoning 通道截断把好题判废 | `audit.json` 新增可选 `systemic_harness_findings` 与单题 `intrinsic_verdict` / `harness_finding_ids`；`render_report.py` 自动拆出两层裁决对比表 | [render_report.py](skills/benchauditor/scripts/render_report.py)、[lint_report.py](skills/benchauditor/scripts/lint_report.py)、[review_batches.py](skills/benchauditor/scripts/review_batches.py) |
| 5 | **分组非线性计分放大效应不可见**：如 Video-MME-v2 每视频 4 题编组，1 题坏导致整组掉分 | 支持单题 `group_id` 与顶层 `group_impact`（受污染组数、平均最坏掉分、放大倍数），交叉校验并自动在 Section 3 渲染放大表 | [render_report.py](skills/benchauditor/scripts/render_report.py)、[lint_report.py](skills/benchauditor/scripts/lint_report.py) |
| 6 | **多模态 Stage 2/3 审计铁律缺失** | 补全未高清逐帧核验原媒体禁判 `C1`、强制检查时间采样边界、`C4` 模态捷径判定与输入/输出协议强对齐规范 | [multimodal-rules.md](skills/benchauditor/references/multimodal-rules.md)、[SKILL.md](skills/benchauditor/SKILL.md) 及 3 份 `references/` |

---

## 二、如何保证 0 回归与硬沙盒强对齐？

- **文本/代码审计 0 回归**：所有新增 Schema 字段均为可选；未启用多模态字段时，`examples/mini-bench/audit.json` 渲染结果与上游 `examples/sample-report.md` **逐字节一致**，96 项原版黄金单测与 `tools/check_docs.py` 全绿。
- **硬沙盒强对齐采集脚手架（`tools/multimodal_runner/`）**：
  - **硬沙盒**：纯无状态 OpenAI-compatible 推理，代码级剥离 `tools`/`plugins`/`web_search_options`，零联网、零文件系统访问。
  - **输入强对齐**：同一视频只抽一次帧，所有模型共用完全相同的 `frame_timestamps_sec` / `resolution` / `jpeg_quality`，自动写入 `run_facts.json`；若多模型参数不一致或缺失元数据，`lint_report.py` 直接报错拦截。
  - **输出强对齐 + 预算熔断**：独立记录 `raw_content` 与 `raw_reasoning` 并使用统一严格答案提取器；内置硬预算熔断（默认 `$1.50`）与 OpenRouter 贵价模型（Gemini/Claude/GPT）黑名单，支持断点续传与截断重试（`--retry-truncated`）。

---

## 三、一键运行命令

### 1. 跑全量回归 + 多模态正/负向单测（`pytest` + 黄金套件 + 文档检查）
```bash
pytest -v tests/test_multimodal.py
python3 skills/benchauditor/scripts/self_check_golden.py
python3 tools/check_docs.py
```

### 2. 用硬沙盒 Runner 采集四臂消融并跑通 BenchAuditor 全链路
```bash
# 1) 硬沙盒四臂采集（blind_text / subtitle_only 自动入 control_traces/，frames_* 入 official_traces/）
export OPENROUTER_API_KEY="<your-key>"
python3 -m tools.multimodal_runner.cli \
  --manifest tasks.json \
  --out-dir ../audit_workspace \
  --models moonshotai/kimi-k3.2-flash deepseek/deepseek-v4.1-flash-1214 \
  --arms blind_text subtitle_only frames_only frames_with_sub \
  --num-frames 12 --max-width 640 --jpeg-quality 85 --max-budget-usd 1.50

# 2) 原生扫描 .jsonl 目录（自动隔离对照组并计算模态消融差值）
python3 skills/benchauditor/scripts/scan_traces.py ../audit_workspace \
  --task-ids ../audit_workspace/task_ids.json --full-score 1 \
  --out ../audit_workspace/trace_summary.json

# 3) 渲染并 0 报错校验（支持本地高清帧与 ffprobe 时间戳越界检查）
python3 skills/benchauditor/scripts/render_report.py ../audit_workspace/audit.json \
  --out ../audit_workspace/audit_report.md --evidence-root ../audit_workspace
python3 skills/benchauditor/scripts/lint_report.py ../audit_workspace/audit_report.md \
  --audit-json ../audit_workspace/audit.json --evidence-root ../audit_workspace
```

> 示范实测（外部工作区，未入库）：从 `MME-Benchmarks/Video-MME-v2` 分层抽取 24 题（6 个视频组），使用 `moonshotai/kimi-k3.2-flash` + `deepseek/deepseek-v4.1-flash-1214` 跑完 192 组四臂消融仅花费 **`$0.2844`**，经高清逐帧 Judge 盲审产出 `Accepted 7 / Doubtful 9 / Refused 8`（检出 `C1×2`、`C4×2`、`C5×4`，分组污染 4/6 组、放大倍数 `2.0x`），`render_report.py` 与 `lint_report.py` 均 **exit code 0, 0 errors**。
