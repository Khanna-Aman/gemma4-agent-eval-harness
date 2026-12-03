"""Deterministic 11-class failure-mode taxonomy and tool-call error diagnostics.

Implements the first-match classification rule validated against 468 31B runs
(15/18 tuning agreement, 8/8 grouped blind-holdout agreement) plus trace utility
helpers for argument digests, nested JSON decoding, and consecutive edit-refusal
spiral measurement.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CATEGORY_ORDER: tuple[str, ...] = (
    "model_error",
    "loc_miss",
    "edits_failed",
    "edited_other_files",
    "cap_before_gold_edit",
    "no_source_edit",
    "cap_late_gold_edit",
    "wrong_fix_collection",
    "wrong_fix",
    "broke_p2p",
    "other",
)

EDIT_FAIL_KINDS: frozenset[str] = frozenset(
    {
        "missing_args",
        "old_not_found",
        "multiple_matches",
        "identical",
        "file_not_found",
        "edit_other",
        "write_error",
        "adk_error",
        "bad_args",
        "unparsed",
        "other_error",
    }
)

CAP_STOP_REASONS: frozenset[str] = frozenset({"time_cap", "tool_cap", "turn_cap"})


@dataclass(frozen=True)
class UnitRecord:
    """Normalized per-unit outcome and trace summary used for failure classification."""

    task_id: str
    resolved: bool
    agent_error: str = ""
    stop_reason: str = ""
    gold_opened: bool = False
    gold_any_in_patch: bool = False
    gold_edit_failures: int = 0
    budget_refusals: int = 0
    budget_calls_used: int = 0
    first_gold_edit_call: int | None = None
    gold_files: tuple[str, ...] = ()
    patch_files: tuple[str, ...] = ()
    p2_failure_class: str = ""
    req_not_passed: int = 0
    req_missing: int = 0
    other_failed_nodes: int = 0
    tool_budget: int = 28
    late_edit_from: int = 26

    @property
    def non_gold_source_files(self) -> tuple[str, ...]:
        gold = set(self.gold_files)
        return tuple(p for p in self.patch_files if p and p not in gold and "/" in p)

    @property
    def capped(self) -> bool:
        return (
            self.stop_reason in CAP_STOP_REASONS
            or self.budget_refusals > 0
            or self.budget_calls_used >= self.tool_budget
        )


def args_digest(obj: Any) -> str:
    """Stable 16-hex-character digest pairing observer tool logs with ATIF traces."""
    try:
        raw = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:
        raw = repr(obj)
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:16]


def decode_result(content: Any) -> Any:
    """Unwrap nested JSON-encoded tool observation strings (up to 3 levels)."""
    out = content
    for _ in range(3):
        if not isinstance(out, str):
            break
        s = out.strip()
        if not s or s[0] not in '{["':
            break
        try:
            out = json.loads(s)
        except ValueError:
            break
    return out


def classify_unit(unit: UnitRecord) -> str:
    """Classify one evaluation unit as 'resolved' or one of the 11 failure modes (first match wins)."""
    if unit.resolved:
        return "resolved"
    if unit.agent_error and not unit.agent_error.startswith("Agent exceeded"):
        return "model_error"
    if not unit.gold_opened:
        return "loc_miss"
    if not unit.gold_any_in_patch:
        if unit.gold_edit_failures > 0:
            return "edits_failed"
        if unit.non_gold_source_files:
            return "edited_other_files"
        if unit.capped:
            return "cap_before_gold_edit"
        return "no_source_edit"
    if unit.capped and (
        unit.first_gold_edit_call is None or unit.first_gold_edit_call >= unit.late_edit_from
    ):
        return "cap_late_gold_edit"
    if unit.p2_failure_class == "collection_error":
        return "wrong_fix_collection"
    if unit.req_not_passed > 0 or unit.req_missing > 0:
        return "wrong_fix"
    if unit.other_failed_nodes > 0:
        return "broke_p2p"
    return "other"


def summarize_units(units: Iterable[UnitRecord]) -> dict[str, Any]:
    """Aggregate resolve rate, failure counts, and category shares over a collection of units."""
    items = list(units)
    counts: collections.Counter[str] = collections.Counter()
    for u in items:
        counts[classify_unit(u)] += 1
    total = len(items)
    resolved = counts["resolved"]
    unresolved = total - resolved
    categories: dict[str, dict[str, float | int]] = {}
    for cat in CATEGORY_ORDER:
        n = counts[cat]
        categories[cat] = {
            "count": n,
            "share_of_failures": (n / unresolved) if unresolved else 0.0,
            "share_of_all": (n / total) if total else 0.0,
        }
    return {
        "n_units": total,
        "resolved": resolved,
        "unresolved": unresolved,
        "resolve_rate": (resolved / total) if total else 0.0,
        "categories": categories,
    }


def edit_refusal_spiral(sequences: Sequence[Sequence[bool]]) -> dict[str, dict[str, float | int]]:
    """Measure conditional failure probability of the next edit call given prior refusals in a unit.

    Each element of `sequences` is one unit's ordered sequence of edit-call outcomes
    (True = refused/failed, False = succeeded).
    """
    buckets: dict[str, list[int]] = {
        "prior_0": [0, 0],
        "prior_1": [0, 0],
        "prior_2": [0, 0],
        "prior_3plus": [0, 0],
    }
    for seq in sequences:
        prior_fail = 0
        for failed in seq:
            key = (
                "prior_0"
                if prior_fail == 0
                else ("prior_1" if prior_fail == 1 else ("prior_2" if prior_fail == 2 else "prior_3plus"))
            )
            buckets[key][1] += 1
            if failed:
                buckets[key][0] += 1
                prior_fail += 1
    out: dict[str, dict[str, float | int]] = {}
    for key, (fails, calls) in buckets.items():
        out[key] = {
            "failures": fails,
            "calls": calls,
            "rate": (fails / calls) if calls else 0.0,
        }
    return out


def _as_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in ("1", "true", "yes")


def _as_int(raw: str | None, default: int = 0) -> int:
    try:
        return int(float(raw or default))
    except (TypeError, ValueError):
        return default


def load_units_csv(path: str | Path, *, tool_budget: int = 28, late_edit_from: int = 26) -> list[UnitRecord]:
    """Load normalized UnitRecord objects from a flat CSV file."""
    rows: list[UnitRecord] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            first_raw = (r.get("first_gold_edit_call") or "").strip()
            first_call = int(float(first_raw)) if first_raw else None
            gold_files = tuple(p for p in (r.get("gold_files") or "").split(";") if p)
            patch_files = tuple(p for p in (r.get("patch_files") or "").split(";") if p)
            rows.append(
                UnitRecord(
                    task_id=(r.get("task_id") or "").strip(),
                    resolved=_as_bool(r.get("resolved")),
                    agent_error=(r.get("agent_error") or "").strip(),
                    stop_reason=(r.get("stop_reason") or "").strip(),
                    gold_opened=_as_bool(r.get("gold_opened")),
                    gold_any_in_patch=_as_bool(r.get("gold_any_in_patch")),
                    gold_edit_failures=_as_int(r.get("gold_edit_failures")),
                    budget_refusals=_as_int(r.get("budget_refusals")),
                    budget_calls_used=_as_int(r.get("budget_calls_used")),
                    first_gold_edit_call=first_call,
                    gold_files=gold_files,
                    patch_files=patch_files,
                    p2_failure_class=(r.get("p2_failure_class") or "").strip(),
                    req_not_passed=_as_int(r.get("req_not_passed")),
                    req_missing=_as_int(r.get("req_missing")),
                    other_failed_nodes=_as_int(r.get("other_failed_nodes")),
                    tool_budget=tool_budget,
                    late_edit_from=late_edit_from,
                )
            )
    return rows
