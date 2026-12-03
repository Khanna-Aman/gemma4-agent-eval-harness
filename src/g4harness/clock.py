"""Virtual scorer clock enforcing projected 4xL4 time caps on faster GPU hardware.

Virtual agent time for one task (seconds since session start):
    virtual = (perf_counter() - real_start) + offset

Each model HTTP request freezes virtual time while in flight, then adds
(projected_charge - real_busy_time) to the offset upon completion. Overlapping
calls are charged serially so wall time never under-counts concurrent requests.
Tools, retry sleeps, and harness code advance at real time (optionally scaled by
tool_cpu_factor). When an asyncio.Timeout deadline is attached, the clock
suspends it during in-flight model calls and re-arms or cancels immediately if
the projected charge crosses the virtual deadline.
"""

from __future__ import annotations

import asyncio as _real_asyncio
import contextlib
import contextvars
import threading
import time as _real_time
from collections.abc import Callable, Iterator
from typing import Any

CURRENT_CLOCK: contextvars.ContextVar[ScorerClock | None] = contextvars.ContextVar(
    "g4harness_clock",
    default=None,
)
_ACTIVE: list[ScorerClock] = []
_ACTIVE_LOCK = threading.Lock()
_EPS = 1e-9


def current_clock() -> ScorerClock | None:
    """Return the active ScorerClock in this async context (or the newest active clock)."""
    clk = CURRENT_CLOCK.get()
    if clk is not None:
        return clk
    with _ACTIVE_LOCK:
        return _ACTIVE[-1] if _ACTIVE else None


@contextlib.contextmanager
def clock_scope(clock: ScorerClock) -> Iterator[ScorerClock]:
    """Bind a ScorerClock to the current execution context and process fallback stack."""
    token = CURRENT_CLOCK.set(clock)
    with _ACTIVE_LOCK:
        _ACTIVE.append(clock)
    try:
        yield clock
    finally:
        with _ACTIVE_LOCK:
            if clock in _ACTIVE:
                _ACTIVE.remove(clock)
        CURRENT_CLOCK.reset(token)


class _ClockTimeout:
    """Async timeout wrapper around asyncio.Timeout that notifies ScorerClock on entry and exit."""

    def __init__(self, when: float | None, clock: ScorerClock) -> None:
        self._inner = _real_asyncio.Timeout(when)
        self._g4_clock = clock

    def reschedule(self, when: float | None) -> None:
        self._inner.reschedule(when)

    def expired(self) -> bool:
        return self._inner.expired()

    def when(self) -> float | None:
        return self._inner.when()

    def state_name(self) -> str:
        st = getattr(self._inner, "_state", None)
        return str(getattr(st, "name", st))

    def raw_handler(self) -> Any:
        return getattr(self._inner, "_timeout_handler", None)

    async def __aenter__(self) -> _ClockTimeout:
        await self._inner.__aenter__()
        self._g4_clock._attach(self)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        expired = self._inner.expired()
        try:
            await self._inner.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._g4_clock._detach(self, expired=expired or self._inner.expired())


class ScorerClock:
    """Thread-safe virtual agent clock for one task execution."""

    def __init__(
        self,
        *,
        tool_cpu_factor: float = 1.0,
        initial_offset: float = 0.0,
        time_fn: Callable[[], float] = _real_time.perf_counter,
        journal_limit: int = 2000,
    ) -> None:
        self._time = time_fn
        self._lock = threading.RLock()
        self.tool_cpu_factor = float(tool_cpu_factor)
        self.initial_offset = float(initial_offset)
        self.offset = float(initial_offset)
        self.real_start: float | None = None
        self.real_stop: float | None = None
        self._frozen: float | None = None

        self.cap_s: float | None = None
        self._t_create: float | None = None
        self.deadline_virtual: float | None = None
        self._timeout: _ClockTimeout | None = None
        self._loop: _real_asyncio.AbstractEventLoop | None = None
        self.timeout_entered = False
        self.timeout_expired = False

        self._depth = 0
        self._busy_start = 0.0
        self._busy_v0 = 0.0
        self._busy_charge = 0.0
        self.max_depth = 0
        self.overlap_detected = False
        self.n_calls_begun = 0
        self.last_end_virtual: float | None = None

        self.real_in_calls_s = 0.0
        self.total_charge_s = 0.0

        self.cancelled_in_flight = False
        self.cancelled_at: str | None = None
        self.expired_virtual: float | None = None
        self.clamped_by_s = 0.0
        self.tool_factor_charge_s = 0.0
        self.journal: list[dict[str, Any]] = []
        self._journal_limit = journal_limit

    @property
    def started(self) -> bool:
        return self.real_start is not None

    @property
    def stopped(self) -> bool:
        return self._frozen is not None

    @property
    def final_virtual(self) -> float | None:
        return self._frozen

    def virtual_elapsed(self, now: float | None = None) -> float:
        """Virtual agent seconds (0 before start, frozen after stop, held during model calls)."""
        with self._lock:
            if self.real_start is None:
                return 0.0
            if self._frozen is not None:
                return self._frozen
            if self._depth > 0:
                return self._busy_v0
            t = self._time() if now is None else now
            return max(0.0, t - self.real_start + self.offset)

    def real_elapsed(self, now: float | None = None) -> float:
        """Wall-clock seconds elapsed since start()."""
        with self._lock:
            if self.real_start is None:
                return 0.0
            end = self.real_stop if self.real_stop is not None else (self._time() if now is None else now)
            return max(0.0, end - self.real_start)

    def virtual_perf_counter(self) -> float:
        """Return a perf_counter-compatible timestamp advancing on virtual time."""
        with self._lock:
            if self.real_start is None:
                return self._time()
            return self.real_start + self.virtual_elapsed()

    def remaining(self) -> float | None:
        """Return remaining virtual seconds before cap_s (or None if uncapped)."""
        if self.cap_s is None:
            return None
        return max(0.0, self.cap_s - self.virtual_elapsed())

    def _log(self, what: str, **kw: Any) -> None:
        if len(self.journal) < self._journal_limit:
            rec: dict[str, Any] = {"what": what, "t": self._time()}
            rec.update(kw)
            self.journal.append(rec)

    def start(self, real_start: float | None = None) -> None:
        """Begin timing an agent session."""
        with self._lock:
            self.real_start = self._time() if real_start is None else float(real_start)
            self.real_stop = None
            self._frozen = None
            self.offset = self.initial_offset
            self.real_in_calls_s = 0.0
            self.total_charge_s = 0.0
            self._compute_deadline()
            self._log("start", deadline_virtual=self.deadline_virtual)
            if self._timeout_active() and self._depth == 0:
                self._rearm()

    def stop(self, real_stop: float | None = None) -> None:
        """Freeze virtual time when the agent session terminates."""
        with self._lock:
            if self.real_start is None or self._frozen is not None:
                return
            self.real_stop = self._time() if real_stop is None else float(real_stop)
            if self._depth > 0:
                self._frozen = self._busy_v0
                self.real_in_calls_s += max(0.0, self.real_stop - self._busy_start)
            else:
                self._frozen = max(0.0, self.real_stop - self.real_start + self.offset)
            self._log("stop", virtual=self._frozen, offset=self.offset)

    def new_timeout(self, delay: float) -> _ClockTimeout:
        """Create an asyncio.Timeout synchronized with this virtual clock."""
        loop = _real_asyncio.get_running_loop()
        when = loop.time() + delay
        with self._lock:
            self.cap_s = float(delay)
            self._t_create = self._time()
            self._loop = loop
            self._compute_deadline()
        return _ClockTimeout(when, self)

    def _compute_deadline(self) -> None:
        if self.cap_s is None or self._t_create is None or self.real_start is None:
            return
        self.deadline_virtual = self._t_create + self.cap_s - self.real_start

    def _timeout_active(self) -> bool:
        t = self._timeout
        return t is not None and t.state_name() == "ENTERED"

    def _attach(self, t: _ClockTimeout) -> None:
        with self._lock:
            self._timeout = t
            self.timeout_entered = True
            self._compute_deadline()
            self._log("timeout_entered", deadline_virtual=self.deadline_virtual)
            if self.real_start is not None and self._depth == 0:
                self._rearm()

    def _detach(self, t: _ClockTimeout, *, expired: bool) -> None:
        with self._lock:
            if self._timeout is t:
                self._timeout = None
            if expired:
                self.timeout_expired = True
                self.expired_virtual = self.virtual_elapsed()
                if self.cancelled_at is None:
                    self.cancelled_at = "outside_call"
            self._log("timeout_exited", expired=expired, virtual=self.virtual_elapsed())

    def _loop_time(self) -> float:
        loop = self._loop or _real_asyncio.get_running_loop()
        return loop.time()

    def _deadline_due(self, v: float) -> bool:
        if not self._timeout_active() or self.deadline_virtual is None:
            return False
        if v >= self.deadline_virtual - _EPS:
            return True
        assert self._timeout is not None
        h = self._timeout.raw_handler()
        if h is None:
            return False
        if isinstance(h, _real_asyncio.TimerHandle):
            return h.when() <= self._loop_time()
        return True

    def _rearm(self) -> None:
        if not self._timeout_active() or self.deadline_virtual is None or self.real_start is None:
            return
        assert self._timeout is not None
        left = self.deadline_virtual - self.virtual_elapsed()
        self._timeout.reschedule(self._loop_time() + left)

    def _fire_now(self) -> None:
        if self._timeout_active():
            assert self._timeout is not None
            self._timeout.reschedule(self._loop_time())

    def _suspend(self) -> None:
        if self._timeout_active():
            assert self._timeout is not None
            self._timeout.reschedule(None)

    def call_begin(self) -> bool:
        """Mark the start of a model call. Returns True if the virtual deadline already passed."""
        with self._lock:
            now = self._time()
            v = self.virtual_elapsed(now)
            if self._deadline_due(v):
                self._fire_now()
                if self.cancelled_at is None:
                    self.cancelled_at = "before_call"
                self._log("call_refused", virtual=v)
                return True
            if self._depth == 0:
                self._busy_start = now
                self._busy_v0 = v
                self._busy_charge = 0.0
                self._suspend()
            else:
                self.overlap_detected = True
            self._depth += 1
            self.max_depth = max(self.max_depth, self._depth)
            self.n_calls_begun += 1
            return False

    def call_end(self, charge: float) -> bool:
        """Finish a model call and add its projected 4xL4 charge. Returns True if deadline crossed."""
        with self._lock:
            now = self._time()
            if self._depth <= 0:
                self._log("call_end_unmatched", charge=charge)
                return False
            self._busy_charge += max(0.0, float(charge))
            self._depth -= 1
            self.last_end_virtual = None
            if self._depth > 0:
                return False
            if self.real_start is None or self._frozen is not None:
                return False
            self.real_in_calls_s += max(0.0, now - self._busy_start)
            v_end = self._busy_v0 + self._busy_charge
            self.offset = v_end - (now - self.real_start)
            crossed = False
            if self._timeout_active() and self.deadline_virtual is not None:
                if v_end >= self.deadline_virtual - _EPS:
                    crossed = True
                    self.clamped_by_s += v_end - self.deadline_virtual
                    v_end = self.deadline_virtual
                    self.offset = v_end - (now - self.real_start)
                    self.cancelled_in_flight = True
                    self.cancelled_at = "in_call"
                    self._fire_now()
                else:
                    self._rearm()
            self.total_charge_s += v_end - self._busy_v0
            self.last_end_virtual = v_end
            self._log(
                "call_end",
                v0=self._busy_v0,
                charge=self._busy_charge,
                crossed=crossed,
                busy_real=now - self._busy_start,
            )
            return crossed

    def tool_end(self, real_s: float) -> float:
        """Apply optional CPU scaling for a tool execution; returns added virtual seconds."""
        extra = (self.tool_cpu_factor - 1.0) * max(0.0, float(real_s))
        if extra == 0.0:
            return 0.0
        with self._lock:
            if self.real_start is None or self._frozen is not None:
                return 0.0
            self.offset += extra
            self.tool_factor_charge_s += extra
            if self._depth == 0 and self._timeout_active():
                if self._deadline_due(self.virtual_elapsed()):
                    self._fire_now()
                else:
                    self._rearm()
            return extra

    def decomposition_residual(self) -> float:
        """Verify accounting: virtual == real - real_in_calls + total_charge + tool_extra + init."""
        with self._lock:
            v = self._frozen if self._frozen is not None else self.virtual_elapsed()
            expected = (
                self.real_elapsed()
                - self.real_in_calls_s
                + self.total_charge_s
                + self.tool_factor_charge_s
                + self.initial_offset
            )
            return v - expected

    def snapshot(self) -> dict[str, Any]:
        """Return a serializable accounting summary of the clock state."""
        with self._lock:
            final = self._frozen
            v = final if final is not None else self.virtual_elapsed()
            cap_hit = bool(self.timeout_expired or (self.cap_s is not None and v >= self.cap_s - 1e-6))
            return {
                "agent_virtual_s": v,
                "agent_real_s": self.real_elapsed(),
                "frozen": final is not None,
                "cap_s": self.cap_s,
                "deadline_virtual_s": self.deadline_virtual,
                "cap_hit": cap_hit,
                "timeout_expired": self.timeout_expired,
                "cancelled_in_flight": self.cancelled_in_flight,
                "cancelled_at": self.cancelled_at,
                "expired_virtual_s": self.expired_virtual,
                "clamped_by_s": self.clamped_by_s,
                "final_offset_s": self.offset,
                "initial_offset_s": self.initial_offset,
                "real_in_calls_s": self.real_in_calls_s,
                "calls_charged_s": self.total_charge_s,
                "tool_cpu_factor": self.tool_cpu_factor,
                "tool_factor_charge_s": self.tool_factor_charge_s,
                "overlap_detected": self.overlap_detected,
                "max_concurrent_calls": self.max_depth,
                "decomposition_residual_s": self.decomposition_residual(),
            }
