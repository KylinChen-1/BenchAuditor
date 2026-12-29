"""Hard-sandboxed, stateless OpenAI-compatible multimodal inference client."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import time
import urllib.error
import urllib.request
from typing import Any

from .budget import BudgetGuard, assert_model_allowed
from .parser import extract_raw_channels

SYSTEM_PROMPT = (
    "You are answering a multiple-choice question strictly from the provided input. "
    "Do not guess external facts not present in the input. "
    "End your response with a single line formatted exactly as: Final Answer: <LETTER>"
)


def build_sandbox_messages(
    *,
    question: str,
    options: list[str],
    arm: str,
    subtitle_text: str | None = None,
    frame_paths: list[str] | None = None,
    frame_timestamps_sec: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic, strictly aligned chat messages for one of the four ablation arms."""
    opts_block = "\n".join(str(o).strip() for o in options)
    text_parts: list[str] = []
    if arm == "blind_text":
        text_parts.append("Note: No video frames or subtitles are provided.")
    elif arm == "subtitle_only":
        sub = (subtitle_text or "").strip() or "[No subtitles available for this video]"
        text_parts.append(f"Video Subtitles:\n{sub}")
    elif arm == "frames_only":
        if frame_timestamps_sec:
            ts_str = ", ".join(f"{t:.2f}s" for t in frame_timestamps_sec)
            text_parts.append(f"Sampled video frames in chronological order at timestamps: [{ts_str}].")
    elif arm == "frames_with_sub":
        if frame_timestamps_sec:
            ts_str = ", ".join(f"{t:.2f}s" for t in frame_timestamps_sec)
            text_parts.append(f"Sampled video frames in chronological order at timestamps: [{ts_str}].")
        sub = (subtitle_text or "").strip() or "[No subtitles available for this video]"
        text_parts.append(f"Video Subtitles:\n{sub}")
    else:
        raise ValueError(f"Unsupported ablation arm: {arm!r}")

    text_parts.append(f"Question:\n{question.strip()}\n\nOptions:\n{opts_block}")
    text_parts.append("Respond with the single best option letter formatted as: Final Answer: <LETTER>")
    prompt_text = "\n\n".join(text_parts)

    user_content: Any
    if arm in ("frames_only", "frames_with_sub") and frame_paths:
        blocks: list[dict[str, Any]] = []
        for fpath in frame_paths:
            raw = pathlib.Path(fpath).read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
            })
        blocks.append({"type": "text", "text": prompt_text})
        user_content = blocks
    else:
        user_content = prompt_text

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_sandbox_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build a strictly stateless payload with zero tools, zero search plugins, zero filesystem hooks."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    # Explicitly ensure no tool or plugin fields can ever be attached
    for forbidden in ("tools", "tool_choice", "functions", "function_call", "plugins", "web_search_options"):
        payload.pop(forbidden, None)
    return payload


def _post_json_sync(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


class StatelessMultimodalClient:
    """Async concurrent OpenAI-compatible client with hard sandbox & budget guard."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        budget: BudgetGuard,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        allow_expensive: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        self.api_key = api_key
        self.budget = budget
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.allow_expensive = bool(allow_expensive)

    async def infer(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        semaphore: asyncio.Semaphore | None = None,
    ) -> dict[str, Any]:
        assert_model_allowed(model, self.base_url, allow_expensive=self.allow_expensive)
        self.budget.check_before_call()
        payload = build_sandbox_payload(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Benchmarks-Last-Exam/BenchAuditor",
            "X-Title": "BenchAuditor-Multimodal-Runner",
        }

        async def _run_once() -> dict[str, Any]:
            last_err: Exception | None = None
            for attempt in range(self.max_retries + 1):
                self.budget.check_before_call()
                t0 = time.monotonic()
                try:
                    resp = await asyncio.to_thread(
                        _post_json_sync,
                        self.endpoint,
                        headers,
                        payload,
                        self.timeout_sec,
                    )
                    latency = round(time.monotonic() - t0, 3)
                    raw_content, raw_reasoning = extract_raw_channels(resp)
                    usage = resp.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    c_tok = int(usage.get("completion_tokens") or 0)
                    rep_cost = usage.get("cost")
                    cost_usd = self.budget.record(
                        model,
                        p_tok,
                        c_tok,
                        reported_cost=float(rep_cost) if isinstance(rep_cost, (int, float)) else None,
                    )
                    finish_reason = None
                    choices = resp.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        finish_reason = choices[0].get("finish_reason")
                    return {
                        "raw_content": raw_content,
                        "raw_reasoning": raw_reasoning,
                        "finish_reason": finish_reason,
                        "usage": {
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "total_tokens": int(usage.get("total_tokens") or (p_tok + c_tok)),
                            "reported_cost_usd": rep_cost,
                        },
                        "cost_usd": round(cost_usd, 8),
                        "latency_sec": latency,
                    }
                except urllib.error.HTTPError as exc:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:400]
                    except Exception:
                        pass
                    last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
                    if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        await asyncio.sleep(min(15.0, 1.5 * (2 ** attempt)))
                        continue
                    raise last_err from exc
                except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                    last_err = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(10.0, 1.5 * (2 ** attempt)))
                        continue
                    raise
            assert last_err is not None
            raise last_err

        if semaphore is not None:
            async with semaphore:
                return await _run_once()
        return await _run_once()
