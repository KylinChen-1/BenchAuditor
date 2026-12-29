"""Unified strict answer extractor and raw_content/raw_reasoning channel splitter."""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)


def extract_raw_channels(response_json: dict[str, Any]) -> tuple[str, str]:
    """Extract (raw_content, raw_reasoning) independently without conflating reasoning and final answer."""
    choices = response_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    msg = choices[0].get("message") or {}
    if not isinstance(msg, dict):
        return "", ""

    content = msg.get("content")
    if isinstance(content, list):
        parts = [
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "output_text")
        ]
        raw_content = "\n".join(parts)
    else:
        raw_content = str(content or "")

    reasoning_parts: list[str] = []
    for key in ("reasoning", "reasoning_content"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            reasoning_parts.append(val.strip())
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict):
                txt = item.get("text") or item.get("summary")
                if isinstance(txt, str) and txt.strip():
                    reasoning_parts.append(txt.strip())

    # If a model embedded <think>...</think> inline inside content, separate it cleanly
    inline_thinks = _THINK_BLOCK_RE.findall(raw_content)
    if inline_thinks:
        for block in inline_thinks:
            if block.strip():
                reasoning_parts.append(block.strip())
        raw_content = _THINK_BLOCK_RE.sub("", raw_content).strip()

    raw_reasoning = "\n\n".join(reasoning_parts).strip()
    return raw_content.strip(), raw_reasoning


def extract_strict_mcq_answer(
    raw_content: str,
    valid_choices: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H"),
) -> tuple[str | None, str]:
    """Extract a single MCQ option letter using deterministic, strict rules (content-only)."""
    text = (raw_content or "").strip()
    if not text:
        return None, "empty_content"

    choices = "".join(sorted({c.upper() for c in valid_choices if len(c) == 1 and c.isalpha()}))
    if not choices:
        return None, "no_valid_choices"

    # 1. Exact single option letter (optionally wrapped in parens/bold/period)
    m_exact = re.fullmatch(rf"[*_`\s(\[]*([{choices}])[*_`\s)\].]*", text, re.I)
    if m_exact:
        return m_exact.group(1).upper(), "exact_letter"

    # 2. JSON object with {"answer": "A"}
    if "{" in text and "}" in text:
        for cand in re.findall(r"\{[^{}]{1,200}\}", text):
            try:
                obj = json.loads(cand)
            except ValueError:
                continue
            if isinstance(obj, dict):
                for k in ("answer", "final_answer", "choice", "option"):
                    val = obj.get(k)
                    if isinstance(val, str):
                        mv = re.fullmatch(rf"\s*\(?([{choices}])\)?\.?\s*", val, re.I)
                        if mv:
                            return mv.group(1).upper(), "json_field"

    # 3. Explicit boxed answer \boxed{A}
    boxed = re.findall(rf"\\boxed\{{\s*\(?([{choices}])\)?\.?\s*\}}", text, re.I)
    if boxed:
        return boxed[-1].upper(), "latex_boxed"

    # 4. Explicit final-answer declaration (take the last match)
    explicit = re.findall(
        rf"(?:final\s+answer|correct\s+answer|answer|答案)\s*(?:is|:|：|=)\s*[*_`(\[]*([{choices}])(?![A-Za-z])",
        text,
        re.I,
    )
    if explicit:
        return explicit[-1].upper(), "explicit_label"

    # 5. Standalone letter on the final non-empty line (e.g. "B" or "(B)" or "**B.**")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last = lines[-1]
        m_last = re.fullmatch(rf"[*_`(\[]*([{choices}])(?:\s*[.)\]*_`]+)?", last, re.I)
        if m_last:
            return m_last.group(1).upper(), "final_line_letter"

    return None, "unparseable"


def grade_mcq_strict(
    raw_content: str,
    ground_truth: str,
    valid_choices: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H"),
) -> dict[str, Any]:
    """Grade MCQ strictly on raw_content and return structured grading receipt fields."""
    gt = (ground_truth or "").strip().upper()
    if len(gt) > 1:
        m = re.match(r"^\(?([A-Z])\)?[.\s:]?", gt)
        if m:
            gt = m.group(1)
    extracted, rule = extract_strict_mcq_answer(raw_content, valid_choices=valid_choices)
    passed = bool(extracted is not None and extracted == gt)
    return {
        "extracted_answer": extracted,
        "extraction_rule": rule,
        "ground_truth": gt,
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
    }
