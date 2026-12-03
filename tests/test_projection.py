"""Tests for the 4xL4 scorer time projection model and run-gate calculator."""

from __future__ import annotations

import math

import pytest

from g4harness.projection import (
    CENTRAL,
    COEFFICIENTS,
    CONSERVATIVE,
    LORA_DECODE_FACTOR,
    bootstrap_run_hours,
    call_breakdown,
    coefficient_table,
    coefficient_warnings,
    coefficients,
    gate_verdict,
    paired_delta_hours,
    project_call,
    projected_agent_seconds,
    projected_run_hours,
    projected_task_seconds,
    run_report,
)

M31 = "gemma-4-31b-it-qat-w4a16-ct"
ME4B = "gemma-4-e4b-it-qat-w4a16-ct"


def test_call_breakdown_agent_and_lora_scaling() -> None:
    base = call_breakdown("agent", 1000, model=M31, first=True)
    assert base["c0"] == pytest.approx(3.0)
    assert base["per_call"] == pytest.approx(0.30)
    assert base["decode"] == pytest.approx(29.3)
    assert project_call("agent", 1000, model=M31, first=True) == pytest.approx(32.6)

    lora = call_breakdown("agent", 1000, model=M31, lora=True, first=False)
    assert lora["c0"] == 0.0
    assert lora["decode"] == pytest.approx(29.3 * LORA_DECODE_FACTOR)


def test_summary_call_floor_and_excess() -> None:
    short_summary = call_breakdown("summary", 200, model=M31)
    assert short_summary["compaction"] == pytest.approx(22.0)
    assert short_summary["summary_excess"] == 0.0

    long_summary = call_breakdown("summary", 2000, model=M31)
    expected_token_cost = 0.30 + 2000 * 0.0293
    assert long_summary["compaction"] == pytest.approx(22.0)
    assert long_summary["summary_excess"] == pytest.approx(expected_token_cost - 22.0)
    assert sum(long_summary.values()) == pytest.approx(expected_token_cost)


def test_projected_agent_seconds_cap_and_task_overhead() -> None:
    uncapped = projected_agent_seconds(25, 7300, compactions=1, tool_seconds=5.0, model=M31)
    expected = 3.0 + 25 * 0.30 + 7300 * 0.0293 + 22.0 + 5.0
    assert uncapped == pytest.approx(expected)
    assert projected_task_seconds(uncapped) == pytest.approx(expected + 10.0)

    capped = projected_agent_seconds(
        50,
        30000,
        compactions=3,
        tool_seconds=10.0,
        model=M31,
        cap_seconds=480.0,
    )
    assert capped == pytest.approx(485.0)


def test_run_hours_gates_and_bootstrap_determinism() -> None:
    secs = [260.0] * 40
    h_central = projected_run_hours(secs, CENTRAL)
    h_cons = projected_run_hours(secs, CONSERVATIVE)
    assert h_central == pytest.approx((1200.0 + 120 * 270.0) / 3600.0)
    assert h_cons > h_central
    assert gate_verdict(9.41) == "go"
    assert gate_verdict(10.25) == "risky"
    assert gate_verdict(10.51) == "no-go"

    b1 = bootstrap_run_hours(secs, n_boot=500, seed=42)
    b2 = bootstrap_run_hours(secs, n_boot=500, seed=42)
    assert b1 == b2
    assert b1["h_p05"] <= b1["h_p50"] <= b1["h_p95"]


def test_paired_delta_and_run_report_warnings() -> None:
    a = {"t1": 200.0, "t2": 260.0, "t3": 300.0}
    b = {"t1": 230.0, "t2": 260.0, "t3": 330.0, "only_b": 400.0}
    delta = paired_delta_hours(a, b, CENTRAL)
    assert delta["n_common"] == 3
    assert delta["delta_hours"] == pytest.approx((-20.0 * 120) / 3600.0)
    assert math.isfinite(delta["se_hours"])

    rep = run_report(a, model=ME4B, reference=b, n_boot=200, seed=7)
    assert rep["coefficients_measured_on_scorer_hw"] is False
    assert len(rep["warnings"]) == 1
    assert rep["paired_vs_reference"]["n_common"] == 3
    assert coefficient_warnings(M31) == []
    assert set(coefficient_table()["models"]) == set(COEFFICIENTS)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="no scorer coefficients"):
        coefficients("unknown-model")
    with pytest.raises(ValueError, match="unknown call kind"):
        call_breakdown("invalid", 10, model=M31)
    with pytest.raises(ValueError, match="no tasks"):
        projected_run_hours([])
    with pytest.raises(ValueError, match="finite and >= 0"):
        projected_run_hours([-1.0])
    with pytest.raises(ValueError, match="no common tasks"):
        paired_delta_hours({"a": 10.0}, {"b": 10.0})
