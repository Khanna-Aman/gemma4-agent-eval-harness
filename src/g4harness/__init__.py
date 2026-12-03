"""Gemma 4 Developer Agent evaluation harness and experimental toolkit."""

from __future__ import annotations

from g4harness.clock import ScorerClock, clock_scope, current_clock
from g4harness.factorial import analyse as analyse_factorial
from g4harness.projection import (
    CENTRAL,
    COEFFICIENT_SET,
    COEFFICIENTS,
    CONSERVATIVE,
    Coefficients,
    RunSetting,
    bootstrap_run_hours,
    call_breakdown,
    gate_verdict,
    paired_delta_hours,
    project_call,
    projected_agent_seconds,
    projected_run_hours,
    run_report,
)
from g4harness.taxonomy import (
    CATEGORY_ORDER,
    UnitRecord,
    classify_unit,
    summarize_units,
)
from g4harness.validator import ValidationReport, validate_bundle

__all__ = [
    "CATEGORY_ORDER",
    "CENTRAL",
    "COEFFICIENT_SET",
    "COEFFICIENTS",
    "CONSERVATIVE",
    "Coefficients",
    "RunSetting",
    "ScorerClock",
    "UnitRecord",
    "ValidationReport",
    "analyse_factorial",
    "bootstrap_run_hours",
    "call_breakdown",
    "classify_unit",
    "clock_scope",
    "current_clock",
    "gate_verdict",
    "paired_delta_hours",
    "project_call",
    "projected_agent_seconds",
    "projected_run_hours",
    "run_report",
    "summarize_units",
    "validate_bundle",
]

__version__ = "1.0.0"
