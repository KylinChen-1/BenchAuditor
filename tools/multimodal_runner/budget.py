"""Hard budget circuit-breaker and OpenRouter forbidden-model guard."""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import tempfile
import threading
import urllib.parse
from typing import Any

DEFAULT_MAX_BUDGET_USD = 1.50

# Forbidden expensive providers/models when routing through OpenRouter (matched against base model before ':')
_FORBIDDEN_OPENROUTER_RE = re.compile(
    r"(?:^|/)(?:gemini|claude|gpt[-_0-9]|chatgpt|o1(?:$|[-/.])|o3(?:$|[-/.])|o4(?:$|[-/.]))",
    re.I,
)
_FORBIDDEN_OPENROUTER_PREFIXES = (
    "google/",
    "anthropic/",
    "openai/",
    "openrouter/auto",
    "openrouter/router",
)

# Fallback USD pricing per 1M tokens (prompt_usd_per_1m, completion_usd_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "moonshotai/kimi-k3.2-flash": (0.30, 1.20),
    "deepseek/deepseek-v4.1-flash-1214": (0.015, 0.06),
    "deepseek/deepseek-v4.1-flash": (0.05, 0.24),
    "kimi-k3.2-flash": (0.30, 1.20),
    "deepseek-v4.1-flash-1214": (0.015, 0.06),
}


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spend reaches or would exceed max_budget_usd."""


class ForbiddenModelError(ValueError):
    """Raised when a forbidden expensive or search-enabled model is requested."""


def _is_finite_nonneg(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


def _sanitize_nonneg_int(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    try:
        n = int(val)
    except (TypeError, ValueError):
        return 0
    return max(0, n)


def is_openrouter_url(base_url: str) -> bool:
    raw = (base_url or "").strip().lower()
    if not raw:
        return False
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower()
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def assert_sandbox_model(model: str) -> None:
    """Enforce hard-sandbox model hygiene (always blocks web-search suffixes such as :online)."""
    if not isinstance(model, str) or not model.strip():
        raise ForbiddenModelError("Model name must be a non-empty string.")
    parts = [p.strip().lower() for p in model.strip().split(":")]
    if not parts[0]:
        raise ForbiddenModelError(f"Invalid model identifier: {model!r}")
    if any(suffix == "online" for suffix in parts[1:]):
        raise ForbiddenModelError(
            f"Model {model!r} is blocked by hard-sandbox guard: ':online' enables server-side web search."
        )


def assert_model_allowed(model: str, base_url: str, *, allow_expensive: bool = False) -> None:
    """Block web-search suffixes always, and block Gemini/Claude/GPT/auto via OpenRouter by default."""
    assert_sandbox_model(model)
    if allow_expensive:
        return
    if is_openrouter_url(base_url):
        low = model.strip().lower()
        base_model = low.split(":", 1)[0]
        if base_model.startswith(_FORBIDDEN_OPENROUTER_PREFIXES) or _FORBIDDEN_OPENROUTER_RE.search(base_model):
            raise ForbiddenModelError(
                f"Model {model!r} is blocked on OpenRouter by budget guard "
                f"(Gemini/Claude/GPT/auto-router are disallowed; use low-cost vision models such as "
                f"'moonshotai/kimi-k3.2-flash' or 'deepseek/deepseek-v4.1-flash-1214')."
            )


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    reported_cost: float | None = None,
) -> float:
    if _is_finite_nonneg(reported_cost):
        return float(reported_cost)
    base_model = (model or "").strip().split(":", 1)[0]
    p_rate, c_rate = MODEL_PRICING_PER_1M.get(
        base_model,
        MODEL_PRICING_PER_1M.get(base_model.lower(), (0.50, 1.50)),
    )
    p_tok = _sanitize_nonneg_int(prompt_tokens)
    c_tok = _sanitize_nonneg_int(completion_tokens)
    return (p_tok * p_rate + c_tok * c_rate) / 1_000_000.0


def estimate_call_usd(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 512,
) -> float:
    """Conservative per-call USD estimate used to reserve concurrent budget slots before HTTP dispatch."""
    text_chars = 0
    num_images = 0
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            text_chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "image_url":
                    num_images += 1
                elif isinstance(block.get("text"), str):
                    text_chars += len(block["text"])
    est_prompt = max(32, text_chars // 4 + num_images * 600)
    est_completion = max(16, min(_sanitize_nonneg_int(max_tokens) or 512, 512))
    return max(1e-6, estimate_cost_usd(model, est_prompt, est_completion, reported_cost=None))


class BudgetGuard:
    """Thread-safe cumulative API spend tracker with concurrency reservation and hard circuit breaker."""

    def __init__(
        self,
        max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
        ledger_path: pathlib.Path | None = None,
    ) -> None:
        if (
            isinstance(max_budget_usd, bool)
            or not isinstance(max_budget_usd, (int, float))
            or not math.isfinite(float(max_budget_usd))
            or float(max_budget_usd) <= 0.0
        ):
            raise ValueError(f"max_budget_usd must be a finite number > 0 (got {max_budget_usd!r})")
        self.max_budget_usd = float(max_budget_usd)
        self.ledger_path = ledger_path
        self._lock = threading.Lock()
        self.spent_usd: float = 0.0
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.by_model: dict[str, dict[str, Any]] = {}
        self._reserved_usd: dict[int, float] = {}
        self._next_res_id: int = 1
        if ledger_path is not None and ledger_path.is_file():
            self._load_existing(ledger_path)

    def _load_existing(self, path: pathlib.Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Corrupt or unreadable budget ledger {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt budget ledger {path}: root must be a JSON object")
        raw_spent = data.get("spent_usd", 0.0)
        if not _is_finite_nonneg(raw_spent):
            raise ValueError(f"Corrupt budget ledger {path}: invalid spent_usd {raw_spent!r}")
        self.spent_usd = float(raw_spent)
        self.calls = _sanitize_nonneg_int(data.get("calls", 0))
        self.prompt_tokens = _sanitize_nonneg_int(data.get("prompt_tokens", 0))
        self.completion_tokens = _sanitize_nonneg_int(data.get("completion_tokens", 0))
        if isinstance(data.get("by_model"), dict):
            self.by_model = data["by_model"]

    def _effective_spent_locked(self) -> float:
        return self.spent_usd + sum(self._reserved_usd.values())

    def check_before_call(self, estimated_max_usd: float = 0.0) -> None:
        if not _is_finite_nonneg(estimated_max_usd):
            raise ValueError(f"estimated_max_usd must be a finite non-negative number (got {estimated_max_usd!r})")
        est = float(estimated_max_usd)
        with self._lock:
            eff = self._effective_spent_locked()
            if eff >= self.max_budget_usd or (eff + est) > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Hard budget cap reached: spent=${self.spent_usd:.6f}, "
                    f"reserved=${sum(self._reserved_usd.values()):.6f}, "
                    f"cap=${self.max_budget_usd:.2f} (next est=${est:.6f}). Stopping."
                )

    def reserve(self, estimated_usd: float) -> int:
        """Atomically reserve an estimated USD slot before dispatching a concurrent request."""
        if not _is_finite_nonneg(estimated_usd):
            raise ValueError(f"estimated_usd must be a finite non-negative number (got {estimated_usd!r})")
        est = float(estimated_usd)
        with self._lock:
            eff = self._effective_spent_locked()
            if eff >= self.max_budget_usd or (eff + est) > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Hard budget cap reached before call: spent=${self.spent_usd:.6f}, "
                    f"reserved=${sum(self._reserved_usd.values()):.6f}, "
                    f"cap=${self.max_budget_usd:.2f} (next est=${est:.6f}). Stopping."
                )
            res_id = self._next_res_id
            self._next_res_id += 1
            self._reserved_usd[res_id] = est
            return res_id

    def release(self, res_id: int | None) -> None:
        """Release an unused reservation (e.g. after a failed HTTP request)."""
        if res_id is None:
            return
        with self._lock:
            self._reserved_usd.pop(res_id, None)

    def settle(
        self,
        res_id: int | None,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        reported_cost: float | None = None,
    ) -> tuple[float, bool]:
        """Settle a completed call, release its reservation, persist ledger, and return (cost, cap_reached)."""
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens, reported_cost=reported_cost)
        p_tok = _sanitize_nonneg_int(prompt_tokens)
        c_tok = _sanitize_nonneg_int(completion_tokens)
        with self._lock:
            if res_id is not None:
                self._reserved_usd.pop(res_id, None)
            self.spent_usd += cost
            self.calls += 1
            self.prompt_tokens += p_tok
            self.completion_tokens += c_tok
            entry = self.by_model.setdefault(
                model,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "spent_usd": 0.0},
            )
            entry["calls"] += 1
            entry["prompt_tokens"] += p_tok
            entry["completion_tokens"] += c_tok
            entry["spent_usd"] = round(float(entry["spent_usd"]) + cost, 8)
            self._save_locked()
            cap_reached = self.spent_usd >= self.max_budget_usd
        return cost, cap_reached

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        reported_cost: float | None = None,
    ) -> float:
        cost, cap_reached = self.settle(
            None,
            model,
            prompt_tokens,
            completion_tokens,
            reported_cost=reported_cost,
        )
        if cap_reached:
            raise BudgetExceededError(
                f"Hard budget cap reached after call: spent=${self.spent_usd:.6f}, cap=${self.max_budget_usd:.2f}."
            )
        return cost

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            reserved = sum(self._reserved_usd.values())
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_usd": round(self.spent_usd, 8),
                "reserved_usd": round(reserved, 8),
                "remaining_usd": round(max(0.0, self.max_budget_usd - self.spent_usd), 8),
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "by_model": self.by_model,
            }

    def _save_locked(self) -> None:
        if self.ledger_path is None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_budget_usd": self.max_budget_usd,
            "spent_usd": round(self.spent_usd, 8),
            "remaining_usd": round(max(0.0, self.max_budget_usd - self.spent_usd), 8),
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "by_model": self.by_model,
        }
        body = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".budget_ledger.", suffix=".tmp", dir=str(self.ledger_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.ledger_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
