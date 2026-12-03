"""Projected Kaggle 4xL4 scorer time model and 12-hour run-gate calculations.

Pure standard library implementation calibrated to Kaggle 4xL4 TP4 serial execution
(vLLM 0.19.1, coefficient set tm5-2026-11-19b).

Per-task agent time model (seconds):
    A = c0 + per_call * calls + beta * completion_tokens
        + per_prompt_token * prompt_tokens + per_compaction * compactions + tool_seconds

Compaction-summary charging floor:
    max(per_compaction, per_call + per_prompt_token * prompt + beta * completion)

Full-run wall-clock hours across N hidden tasks:
    H = (startup_s + N * k_hidden * mean(overhead_s + A_i)) / 3600
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

COEFFICIENT_SET = "tm5-2026-11-19b"
SUMMARY_PREFIX = "The following is a conversation history between a user and an AI agent."

LORA_DECODE_FACTOR = 1.18
OVERHEAD_CENTRAL_S = 10.0
OVERHEAD_CONSERVATIVE_S = 30.0
CAP_OVERSHOOT_S = 5.0

GO_MAX_HOURS = 10.0
RISKY_MAX_HOURS = 10.5
HARD_LIMIT_HOURS = 12.0


@dataclass(frozen=True)
class Coefficients:
    """Scorer latency coefficients (seconds) for one Gemma 4 model."""

    model: str
    c0: float
    per_call: float
    per_prompt_token: float
    per_completion_token: float
    per_compaction: float
    measured_on_scorer_hw: bool
    basis: str


COEFFICIENTS: dict[str, Coefficients] = {
    "gemma-4-31b-it-qat-w4a16-ct": Coefficients(
        model="gemma-4-31b-it-qat-w4a16-ct",
        c0=3.0,
        per_call=0.30,
        per_prompt_token=0.0,
        per_completion_token=0.0293,
        per_compaction=22.0,
        measured_on_scorer_hw=True,
        basis=(
            "Kaggle 4xL4 serial TP4 calibration (n=185 uncapped 31B tasks): "
            "29.3 ms/completion token, 22.0 s/compaction, 0.30 s/call."
        ),
    ),
    "gemma-4-12b-it-qat-w4a16-ct": Coefficients(
        model="gemma-4-12b-it-qat-w4a16-ct",
        c0=3.0,
        per_call=0.30,
        per_prompt_token=0.0,
        per_completion_token=0.0147,
        per_compaction=19.0,
        measured_on_scorer_hw=True,
        basis=(
            "Kaggle 4xL4 serial TP4 calibration (n=37 12B tasks): "
            "14.7 ms/completion token, 19.0 s/compaction."
        ),
    ),
    "gemma-4-e4b-it-qat-w4a16-ct": Coefficients(
        model="gemma-4-e4b-it-qat-w4a16-ct",
        c0=1.0,
        per_call=0.15,
        per_prompt_token=0.0,
        per_completion_token=0.0204,
        per_compaction=10.0,
        measured_on_scorer_hw=False,
        basis=(
            "Single-L4 TP1 conservative calibration (n=106 E4B tasks): "
            "20.4 ms/completion token, 0.15 s/call, 10.0 s/compaction."
        ),
    ),
    "gemma-4-e2b-it-qat-w4a16-ct": Coefficients(
        model="gemma-4-e2b-it-qat-w4a16-ct",
        c0=1.0,
        per_call=0.10,
        per_prompt_token=0.0,
        per_completion_token=0.0120,
        per_compaction=8.0,
        measured_on_scorer_hw=False,
        basis=(
            "Single-L4 TP1 conservative calibration (n=105 E2B tasks): "
            "12.0 ms/completion token, 0.10 s/call, 8.0 s/compaction."
        ),
    ),
}


@dataclass(frozen=True)
class RunSetting:
    """Assumptions mapping per-task agent seconds to total 120-task run hours."""

    name: str
    overhead_s: float
    k_hidden: float
    startup_s: float = 1200.0
    n_hidden: int = 120


CENTRAL = RunSetting("central", OVERHEAD_CENTRAL_S, 1.0)
CONSERVATIVE = RunSetting("conservative", OVERHEAD_CONSERVATIVE_S, 1.1)


def coefficients(model: str) -> Coefficients:
    """Return scorer latency coefficients for a supported Gemma 4 model."""
    try:
        return COEFFICIENTS[model]
    except KeyError:
        raise ValueError(f"no scorer coefficients for model {model!r}") from None


def coefficient_table() -> dict[str, Any]:
    """Return the full coefficient table as plain serializable data."""
    return {
        "coefficient_set": COEFFICIENT_SET,
        "lora_decode_factor": LORA_DECODE_FACTOR,
        "models": {m: asdict(c) for m, c in COEFFICIENTS.items()},
    }


def call_breakdown(
    kind: str,
    completion_tokens: int | float = 0,
    *,
    model: str,
    prompt_tokens: int | float = 0,
    lora: bool = False,
    first: bool = False,
    coef: Coefficients | None = None,
) -> dict[str, float]:
    """Decompose projected 4xL4 latency (seconds) of one model request into additive terms."""
    k = coef or coefficients(model)
    beta = k.per_completion_token * (LORA_DECODE_FACTOR if lora else 1.0)
    prompt_s = k.per_prompt_token * float(prompt_tokens or 0)
    decode_s = beta * float(completion_tokens or 0)
    if kind == "summary":
        token_cost = k.per_call + prompt_s + decode_s
        return {
            "c0": 0.0,
            "per_call": 0.0,
            "prompt": 0.0,
            "decode": 0.0,
            "compaction": k.per_compaction,
            "summary_excess": max(0.0, token_cost - k.per_compaction),
        }
    if kind != "agent":
        raise ValueError(f"unknown call kind {kind!r}")
    return {
        "c0": k.c0 if first else 0.0,
        "per_call": k.per_call,
        "prompt": prompt_s,
        "decode": decode_s,
        "compaction": 0.0,
        "summary_excess": 0.0,
    }


def project_call(
    kind: str,
    completion_tokens: int | float = 0,
    *,
    model: str,
    prompt_tokens: int | float = 0,
    lora: bool = False,
    first: bool = False,
    coef: Coefficients | None = None,
) -> float:
    """Return total projected 4xL4 latency (seconds) of one model call."""
    return sum(
        call_breakdown(
            kind,
            completion_tokens,
            model=model,
            prompt_tokens=prompt_tokens,
            lora=lora,
            first=first,
            coef=coef,
        ).values()
    )


def projected_agent_seconds(
    calls: int,
    completion_tokens: int | float,
    compactions: int | float = 0,
    tool_seconds: float = 0.0,
    *,
    model: str,
    prompt_tokens: int | float = 0,
    lora: bool = False,
    tool_cpu_factor: float = 1.0,
    cap_seconds: float | None = None,
    cap_overshoot_seconds: float = CAP_OVERSHOOT_S,
) -> float:
    """Estimate task agent-clock seconds from aggregate counters (for runs without a virtual clock)."""
    k = coefficients(model)
    beta = k.per_completion_token * (LORA_DECODE_FACTOR if lora else 1.0)
    agent = (
        k.c0
        + k.per_call * calls
        + k.per_prompt_token * prompt_tokens
        + beta * completion_tokens
        + k.per_compaction * compactions
        + tool_cpu_factor * tool_seconds
    )
    if cap_seconds is not None:
        agent = min(agent, cap_seconds + cap_overshoot_seconds)
    return agent


def projected_task_seconds(
    agent_seconds: float,
    *,
    overhead_seconds: float = OVERHEAD_CENTRAL_S,
) -> float:
    """Return projected total task wall time T = O + A."""
    return overhead_seconds + agent_seconds


def _as_list(agent_seconds: Iterable[float]) -> list[float]:
    xs = [float(x) for x in agent_seconds]
    if not xs:
        raise ValueError("no tasks provided")
    if any(not math.isfinite(x) or x < 0 for x in xs):
        raise ValueError("agent seconds must be finite and >= 0")
    return xs


def projected_run_hours(
    agent_seconds: Iterable[float],
    setting: RunSetting = CENTRAL,
) -> float:
    """Compute projected full-run hours H = (S + N * k * mean(O + A_i)) / 3600."""
    xs = _as_list(agent_seconds)
    mean_t = statistics.fmean(setting.overhead_s + a for a in xs)
    return (setting.startup_s + setting.n_hidden * setting.k_hidden * mean_t) / 3600.0


def gate_verdict(central_hours: float) -> str:
    """Classify central projected hours into go (<=10.0h), risky (10.0-10.5h), or no-go (>10.5h)."""
    if central_hours <= GO_MAX_HOURS:
        return "go"
    if central_hours <= RISKY_MAX_HOURS:
        return "risky"
    return "no-go"


def _quantile(sorted_xs: Sequence[float], q: float) -> float:
    if not sorted_xs:
        return float("nan")
    pos = q * (len(sorted_xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def bootstrap_run_hours(
    agent_seconds: Iterable[float],
    *,
    n_boot: int = 20000,
    seed: int = 20261119,
    n_hidden: int = 120,
    k_range: tuple[float, float] = (1.0, 1.15),
    startup_range: tuple[float, float] = (600.0, 1200.0),
    overhead_range: tuple[float, float] = (10.0, 30.0),
    limit_hours: float = HARD_LIMIT_HOURS,
) -> dict[str, Any]:
    """Estimate P(run > limit_hours) via seeded bootstrap over tasks, startup, overhead, and scale."""
    xs = _as_list(agent_seconds)
    rng = random.Random(seed)
    hours: list[float] = []
    over = 0
    for _ in range(n_boot):
        k = rng.uniform(*k_range)
        s = rng.uniform(*startup_range)
        o = rng.uniform(*overhead_range)
        total = math.fsum(rng.choices(xs, k=n_hidden))
        h = (s + n_hidden * k * (o + total / n_hidden)) / 3600.0
        hours.append(h)
        if h > limit_hours:
            over += 1
    hours.sort()
    return {
        "p_over_limit": over / n_boot,
        "limit_hours": limit_hours,
        "h_p05": _quantile(hours, 0.05),
        "h_p50": _quantile(hours, 0.50),
        "h_p95": _quantile(hours, 0.95),
        "n_boot": n_boot,
        "seed": seed,
        "k_range": list(k_range),
        "startup_range": list(startup_range),
        "overhead_range": list(overhead_range),
    }


def paired_delta_hours(
    agent_seconds_a: Mapping[str, float],
    agent_seconds_b: Mapping[str, float],
    setting: RunSetting = CENTRAL,
) -> dict[str, Any]:
    """Compute paired Delta H (A minus B) over shared tasks; startup and overhead cancel."""
    common = sorted(set(agent_seconds_a) & set(agent_seconds_b))
    if not common:
        raise ValueError("no common tasks")
    diffs = [float(agent_seconds_a[t]) - float(agent_seconds_b[t]) for t in common]
    scale = setting.n_hidden * setting.k_hidden / 3600.0
    se = (statistics.stdev(diffs) / math.sqrt(len(diffs))) * scale if len(diffs) > 1 else float("nan")
    return {
        "n_common": len(common),
        "delta_hours": statistics.fmean(diffs) * scale,
        "se_hours": se,
        "setting": setting.name,
    }


def task_seconds_summary(
    agent_seconds: Iterable[float],
    *,
    overhead_seconds: float = OVERHEAD_CENTRAL_S,
) -> dict[str, Any]:
    """Return mean, median, p90, and SE of total task seconds T_i = O + A_i."""
    ts = sorted(overhead_seconds + a for a in _as_list(agent_seconds))
    se = statistics.stdev(ts) / math.sqrt(len(ts)) if len(ts) > 1 else float("nan")
    return {
        "n": len(ts),
        "mean": statistics.fmean(ts),
        "median": statistics.median(ts),
        "p90": _quantile(ts, 0.90),
        "se": se,
        "overhead_s": overhead_seconds,
    }


def coefficient_warnings(model: str) -> list[str]:
    """Return calibration warnings if coefficients were not measured on 4xL4 scorer hardware."""
    k = coefficients(model)
    if k.measured_on_scorer_hw:
        return []
    return [
        f"{model}: coefficients were not measured on Kaggle 4xL4 TP4 ({k.basis}). "
        "Virtual time and projected hours are conservative single-L4 bounds."
    ]


def run_report(
    agent_seconds: Mapping[str, float] | Sequence[float],
    *,
    model: str | None = None,
    reference: Mapping[str, float] | None = None,
    bootstrap: bool = True,
    n_boot: int = 20000,
    seed: int = 20261119,
) -> dict[str, Any]:
    """Build a complete scorer-gate report for one evaluation campaign."""
    xs = list(agent_seconds.values()) if isinstance(agent_seconds, Mapping) else list(agent_seconds)
    central = projected_run_hours(xs, CENTRAL)
    rep: dict[str, Any] = {
        "coefficient_set": COEFFICIENT_SET,
        "projection_model": model,
        "coefficients_measured_on_scorer_hw": coefficients(model).measured_on_scorer_hw if model else None,
        "warnings": coefficient_warnings(model) if model else [],
        "n_tasks": len(xs),
        "hours_central": central,
        "hours_conservative": projected_run_hours(xs, CONSERVATIVE),
        "verdict": gate_verdict(central),
        "task_seconds_central": task_seconds_summary(xs, overhead_seconds=OVERHEAD_CENTRAL_S),
        "settings": {s.name: asdict(s) for s in (CENTRAL, CONSERVATIVE)},
    }
    if bootstrap:
        rep["bootstrap"] = bootstrap_run_hours(xs, n_boot=n_boot, seed=seed)
    if reference is not None and isinstance(agent_seconds, Mapping):
        rep["paired_vs_reference"] = paired_delta_hours(agent_seconds, reference)
    return rep
