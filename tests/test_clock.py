"""Deterministic tests for ScorerClock virtual time accounting and asyncio deadlines."""

from __future__ import annotations

import asyncio

import pytest

from g4harness.clock import ScorerClock, clock_scope, current_clock


class FakeTime:
    """Manual monotonic clock for deterministic unit tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def test_virtual_time_freezes_in_call_and_charges_4xl4_latency() -> None:
    ft = FakeTime(1000.0)
    clk = ScorerClock(time_fn=ft)
    assert clk.virtual_elapsed() == 0.0

    clk.start()
    ft.advance(2.0)  # real tool/harness time
    assert clk.virtual_elapsed() == pytest.approx(2.0)

    assert clk.call_begin() is False
    ft.advance(1.5)  # fast A100 call time
    # Frozen while in flight
    assert clk.virtual_elapsed() == pytest.approx(2.0)

    assert clk.call_end(9.0) is False  # projected 4xL4 charge
    assert clk.virtual_elapsed() == pytest.approx(11.0)

    ft.advance(3.0)
    clk.stop()
    ft.advance(50.0)  # frozen after stop
    assert clk.final_virtual == pytest.approx(14.0)
    assert clk.virtual_elapsed() == pytest.approx(14.0)
    assert clk.real_elapsed() == pytest.approx(6.5)
    assert abs(clk.decomposition_residual()) < 1e-9


def test_overlapping_calls_charged_serially() -> None:
    ft = FakeTime(0.0)
    clk = ScorerClock(time_fn=ft)
    clk.start()
    ft.advance(1.0)

    assert clk.call_begin() is False
    ft.advance(0.5)
    assert clk.call_begin() is False
    assert clk.overlap_detected is True
    assert clk.max_depth == 2

    ft.advance(0.5)
    assert clk.call_end(4.0) is False  # depth still 1, virtual stays held at 1.0
    assert clk.virtual_elapsed() == pytest.approx(1.0)

    ft.advance(1.0)
    assert clk.call_end(6.0) is False  # depth hits 0, charges 4.0 + 6.0 = 10.0 serially
    assert clk.virtual_elapsed() == pytest.approx(11.0)
    assert clk.real_in_calls_s == pytest.approx(2.0)
    clk.stop()
    assert abs(clk.decomposition_residual()) < 1e-9


def test_tool_cpu_factor_and_context_scope() -> None:
    ft = FakeTime(10.0)
    clk = ScorerClock(tool_cpu_factor=1.5, time_fn=ft)
    assert current_clock() is None
    with clock_scope(clk):
        assert current_clock() is clk
        clk.start()
        ft.advance(4.0)
        extra = clk.tool_end(4.0)
        assert extra == pytest.approx(2.0)
        assert clk.virtual_elapsed() == pytest.approx(6.0)
        clk.stop()
        assert abs(clk.decomposition_residual()) < 1e-9
    assert current_clock() is None


def test_asyncio_timeout_cancels_when_charge_crosses_virtual_deadline() -> None:
    async def scenario() -> dict[str, object]:
        ft = FakeTime(50.0)
        clk = ScorerClock(time_fn=ft)
        clk.start()
        try:
            async with clk.new_timeout(10.0):
                ft.advance(2.0)
                assert clk.call_begin() is False
                ft.advance(0.1)
                crossed = clk.call_end(15.0)  # 2.0 + 15.0 = 17.0 > 10.0 deadline
                assert crossed is True
                await asyncio.sleep(0)  # delivers scheduled timeout cancellation
                raise AssertionError("expected TimeoutError")
        except TimeoutError:
            clk.stop()
        return clk.snapshot()

    snap = asyncio.run(scenario())
    assert snap["timeout_expired"] is True
    assert snap["cancelled_in_flight"] is True
    assert snap["cancelled_at"] == "in_call"
    assert snap["cap_hit"] is True
    assert snap["agent_virtual_s"] == pytest.approx(10.0)
    assert snap["clamped_by_s"] == pytest.approx(7.0)
    assert abs(float(snap["decomposition_residual_s"])) < 1e-9


def test_before_call_refusal_mid_call_stop_and_unmatched_end() -> None:
    async def run_before_call() -> dict[str, object]:
        ft = FakeTime(0.0)
        clk = ScorerClock(time_fn=ft)
        clk.start()
        try:
            async with clk.new_timeout(5.0):
                ft.advance(6.0)
                refused = clk.call_begin()
                assert refused is True
                await asyncio.sleep(0)
        except TimeoutError:
            clk.stop()
        return clk.snapshot()

    snap = asyncio.run(run_before_call())
    assert snap["cancelled_at"] == "before_call"
    assert snap["timeout_expired"] is True

    ft = FakeTime(20.0)
    clk = ScorerClock(time_fn=ft)
    clk.start()
    assert clk.call_end(1.0) is False  # unmatched call_end logged safely
    ft.advance(3.0)
    assert clk.call_begin() is False
    ft.advance(2.0)
    clk.stop()  # stopped while call is still in flight
    assert clk.final_virtual == pytest.approx(3.0)
    assert clk.real_in_calls_s == pytest.approx(2.0)
    assert abs(clk.decomposition_residual()) < 1e-9
