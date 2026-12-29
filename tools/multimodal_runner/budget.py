"""Hard budget circuit-breaker and OpenRouter forbidden-model guard."""

from __future__ import annotations

import json
import pathlib
import re
import threading
from typing import Any

DEFAULT_MAX_BUDGET_USD = 1.50

# Forbidden expensive providers/models when routing through OpenRouter
_FORBIDDEN_OPENROUTER_RE = re.compile(
    r"(?:^|/)(?:google/|anthropic/|openai/|gemini|claude|gpt-|o1(?:$|[-/])|o3(?:$|[-/])|o4(?:$|[-/]))",
    re.I,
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
    """Raised when a forbidden expensive model is requested on OpenRouter."""


def is_openrouter_url(base_url: str) -> bool:
    return "openrouter.ai" in (base_url or "").lower()


def assert_model_allowed(model: str, base_url: str, *, allow_expensive: bool = False) -> None:
    """Block Gemini/Claude/GPT calls via OpenRouter by default to enforce strict budget hygiene."""
    if allow_expensive:
        return
    if is_openrouter_url(base_url):
        low = (model or "").strip().lower()
        if low.startswith(("google/", "anthropic/", "openai/")) or _FORBIDDEN_OPENROUTER_RE.search(low):
            raise ForbiddenModelError(
                f"Model {model!r} is blocked on OpenRouter by budget guard "
                f"(Gemini/Claude/GPT are disallowed; use low-cost vision models such as "
                f"'moonshotai/kimi-k3.2-flash' or 'deepseek/deepseek-v4.1-flash-1214')."
            )


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    reported_cost: float | None = None,
) -> float:
    if isinstance(reported_cost, (int, float)) and reported_cost >= 0:
        return float(reported_cost)
    p_rate, c_rate = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M.get(model.lower(), (0.50, 1.50)))
    return (max(0, int(prompt_tokens)) * p_rate + max(0, int(completion_tokens)) * c_rate) / 1_000_000.0


class BudgetGuard:
    """Thread-safe cumulative API spend tracker with hard circuit breaker."""

    def __init__(
        self,
        max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
        ledger_path: pathlib.Path | None = None,
    ) -> None:
        if max_budget_usd <= 0:
            raise ValueError("max_budget_usd must be > 0")
        self.max_budget_usd = float(max_budget_usd)
        self.ledger_path = ledger_path
        self._lock = threading.Lock()
        self.spent_usd: float = 0.0
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.by_model: dict[str, dict[str, Any]] = {}
        if ledger_path is not None and ledger_path.is_file():
            self._load_existing(ledger_path)

    def _load_existing(self, path: pathlib.Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        self.spent_usd = float(data.get("spent_usd", 0.0) or 0.0)
        self.calls = int(data.get("calls", 0) or 0)
        self.prompt_tokens = int(data.get("prompt_tokens", 0) or 0)
        self.completion_tokens = int(data.get("completion_tokens", 0) or 0)
        if isinstance(data.get("by_model"), dict):
            self.by_model = data["by_model"]

    def check_before_call(self, estimated_max_usd: float = 0.0) -> None:
        with self._lock:
            if self.spent_usd >= self.max_budget_usd or (self.spent_usd + max(0.0, estimated_max_usd)) > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Hard budget cap reached: spent=${self.spent_usd:.6f}, "
                    f"cap=${self.max_budget_usd:.2f} (next est=${estimated_max_usd:.6f}). Stopping."
                )

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        reported_cost: float | None = None,
    ) -> float:
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens, reported_cost=reported_cost)
        with self._lock:
            self.spent_usd += cost
            self.calls += 1
            self.prompt_tokens += max(0, int(prompt_tokens))
            self.completion_tokens += max(0, int(completion_tokens))
            entry = self.by_model.setdefault(
                model,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "spent_usd": 0.0},
            )
            entry["calls"] += 1
            entry["prompt_tokens"] += max(0, int(prompt_tokens))
            entry["completion_tokens"] += max(0, int(completion_tokens))
            entry["spent_usd"] = round(float(entry["spent_usd"]) + cost, 8)
            self._save_locked()
            if self.spent_usd >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"Hard budget cap reached after call: spent=${self.spent_usd:.6f}, cap=${self.max_budget_usd:.2f}."
                )
        return cost

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_usd": round(self.spent_usd, 8),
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
        self.ledger_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
