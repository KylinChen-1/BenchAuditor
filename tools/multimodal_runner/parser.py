"""Unified strict answer extractor and raw_content/raw_reasoning channel splitter."""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.S | re.I)
_LEADING_CLOSE_THINK_RE = re.compile(r"^(.*?)</think>", re.S | re.I)


def extract_raw_channels(response_json: dict[str, Any]) -> tuple[str, str]:
    """Extract (raw_content, raw_reasoning) independently without conflating reasoning and final answer."""
    if not isinstance(response_json, dict):
        return "", ""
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

    # 1. Separate closed <think>...</think> blocks inline inside content
    inline_thinks = _THINK_BLOCK_RE.findall(raw_content)
    if inline_thinks:
        for block in inline_thinks:
            if block.strip():
                reasoning_parts.append(block.strip())
        raw_content = _THINK_BLOCK_RE.sub("", raw_content).strip()

    # 2. Separate unclosed <think>... (e.g. truncated at max_tokens) so thought text never leaks into content
    m_unclosed = _UNCLOSED_THINK_RE.search(raw_content)
    if m_unclosed:
        if m_unclosed.group(1).strip():
            reasoning_parts.append(m_unclosed.group(1).strip())
        raw_content = raw_content[: m_unclosed.start()].strip()

    # 3. Separate unmatched leading ...</think> (when chat template pre-opened <think>)
    m_close = _LEADING_CLOSE_THINK_RE.search(raw_content)
    if m_close:
        if m_close.group(1).strip():
            reasoning_parts.append(m_close.group(1).strip())
        raw_content = raw_content[m_close.end() :].strip()

    raw_reasoning = "\n\n".join(reasoning_parts).strip()
    return raw_content.strip(), raw_reasoning


def _normalize_valid_choices(valid_choices: tuple[str, ...]) -> set[str]:
    return {c.upper() for c in valid_choices if isinstance(c, str) and len(c) == 1 and c.isalpha()}


def extract_strict_mcq_answer(
    raw_content: str,
    valid_choices: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H"),
) -> tuple[str | None, str]:
    """Extract a single MCQ option letter using deterministic, strict rules (content-only)."""
    text = (raw_content or "").strip()
    if not text:
        return None, "empty_content"

    choices_set = _normalize_valid_choices(valid_choices)
    if not choices_set:
        return None, "no_valid_choices"

    # 1. Exact single option letter (optionally wrapped in parens/bold/period or Option/Choice prefix)
    m_exact = re.fullmatch(r"[*_`\s(\[]*(?:(?i:option|choice)\s+[*_`(\[]*)?([A-Za-z])[*_`\s)\].]*", text)
    if m_exact:
        ch = m_exact.group(1).upper()
        return (ch, "exact_letter") if ch in choices_set else (None, "out_of_range_choice")

    # 2. JSON object with {"answer": "A"} (take the LAST valid match)
    if "{" in text and "}" in text:
        last_json_ch: str | None = None
        for cand in re.findall(r"\{[^{}]{1,200}\}", text):
            try:
                obj = json.loads(cand)
            except ValueError:
                continue
            if isinstance(obj, dict):
                for k in ("answer", "final_answer", "choice", "option"):
                    val = obj.get(k)
                    if isinstance(val, str):
                        mv = re.fullmatch(r"\s*(?:(?i:option|choice)\s+)?\(?([A-Za-z])\)?\.?\s*", val)
                        if mv:
                            last_json_ch = mv.group(1).upper()
        if last_json_ch is not None:
            return (last_json_ch, "json_field") if last_json_ch in choices_set else (None, "out_of_range_choice")

    # 3. Explicit boxed answer \boxed{A} (take the LAST match before validating membership)
    boxed = re.findall(r"\\boxed\{\s*(?:(?i:option|choice)\s+)?\(?([A-Za-z])\)?\.?\s*\}", text)
    if boxed:
        ch = boxed[-1].upper()
        return (ch, "latex_boxed") if ch in choices_set else (None, "out_of_range_choice")

    # 4. Explicit final-answer declaration (take the LAST match before validating membership;
    # require uppercase letter unless preceded by explicit Option/Choice/选项 so lowercase English 'a' never matches)
    explicit = re.findall(
        r"(?i:(?:final\s+answer|correct\s+answer|answer|答案))\s*(?i:is|:|：|=)\s*"
        r"[*_`(\[]*(?:(?i:option|choice|选项)\s+[*_`(\[]*([A-Za-z])|([A-Z]))(?![A-Za-z])",
        text,
    )
    if explicit:
        g1, g2 = explicit[-1]
        ch = (g1 or g2).upper()
        return (ch, "explicit_label") if ch in choices_set else (None, "out_of_range_choice")

    # 5. Standalone letter on the final non-empty line (e.g. "B", "(B)", "**B.**", "Option B")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last = lines[-1]
        m_last = re.fullmatch(
            r"[*_`(\[]*(?:(?i:option|choice|选项)\s+[*_`(\[]*([A-Za-z])|([A-Z]))(?:\s*[.)\]*_`]+)?",
            last,
        )
        if m_last:
            ch = (m_last.group(1) or m_last.group(2)).upper()
            return (ch, "final_line_letter") if ch in choices_set else (None, "out_of_range_choice")

    return None, "unparseable"


def normalize_ground_truth(
    ground_truth: str,
    valid_choices: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H"),
) -> str:
    """Strictly parse an MCQ ground-truth option letter without mistaking words like 'Choice B' for 'C'."""
    choices_set = _normalize_valid_choices(valid_choices)
    if not choices_set:
        raise ValueError("valid_choices must contain at least one alphabetic option")
    raw = str(ground_truth or "").strip()
    if not raw:
        raise ValueError("ground_truth must be a non-empty option letter")
    m_pref = re.match(r"^(?:option|choice|选项)\s*\(?([A-Za-z])\)?(?:$|[.):\s])", raw, re.I)
    if m_pref:
        gt = m_pref.group(1).upper()
    else:
        m_lead = re.match(r"^\(?([A-Za-z])\)?(?:$|[.):\s])", raw)
        if not m_lead:
            raise ValueError(f"Unparseable MCQ ground_truth: {ground_truth!r}")
        gt = m_lead.group(1).upper()
    if gt not in choices_set:
        raise ValueError(f"ground_truth {gt!r} (from {ground_truth!r}) is not in valid_choices {sorted(choices_set)}")
    return gt


def grade_mcq_strict(
    raw_content: str,
    ground_truth: str,
    valid_choices: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H"),
) -> dict[str, Any]:
    """Grade MCQ strictly on raw_content and return structured grading receipt fields."""
    gt = normalize_ground_truth(ground_truth, valid_choices=valid_choices)
    extracted, rule = extract_strict_mcq_answer(raw_content, valid_choices=valid_choices)
    passed = bool(extracted is not None and extracted == gt)
    return {
        "extracted_answer": extracted,
        "extraction_rule": rule,
        "ground_truth": gt,
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
    }
