"""Tests for the 11-class failure taxonomy and edit-refusal spiral diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest

from g4harness.taxonomy import (
    CATEGORY_ORDER,
    UnitRecord,
    args_digest,
    classify_unit,
    decode_result,
    edit_refusal_spiral,
    load_units_csv,
    summarize_units,
)


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (UnitRecord(task_id="t0", resolved=True), "resolved"),
        (UnitRecord(task_id="t1", resolved=False, agent_error="HTTP 500"), "model_error"),
        (
            UnitRecord(
                task_id="t2", resolved=False, agent_error="Agent exceeded session timeout", gold_opened=False
            ),
            "loc_miss",
        ),
        (
            UnitRecord(
                task_id="t3", resolved=False, gold_opened=True, gold_any_in_patch=False, gold_edit_failures=2
            ),
            "edits_failed",
        ),
        (
            UnitRecord(
                task_id="t4",
                resolved=False,
                gold_opened=True,
                gold_any_in_patch=False,
                gold_files=("pkg/a.py",),
                patch_files=("pkg/other.py",),
            ),
            "edited_other_files",
        ),
        (
            UnitRecord(
                task_id="t5",
                resolved=False,
                gold_opened=True,
                gold_any_in_patch=False,
                gold_files=("pkg/a.py",),
                patch_files=("repro.py",),  # root repro script is ignored
                budget_calls_used=28,
            ),
            "cap_before_gold_edit",
        ),
        (
            UnitRecord(
                task_id="t6", resolved=False, gold_opened=True, gold_any_in_patch=False, budget_calls_used=10
            ),
            "no_source_edit",
        ),
        (
            UnitRecord(
                task_id="t7",
                resolved=False,
                gold_opened=True,
                gold_any_in_patch=True,
                stop_reason="tool_cap",
                first_gold_edit_call=27,
            ),
            "cap_late_gold_edit",
        ),
        (
            UnitRecord(
                task_id="t8",
                resolved=False,
                gold_opened=True,
                gold_any_in_patch=True,
                p2_failure_class="collection_error",
            ),
            "wrong_fix_collection",
        ),
        (
            UnitRecord(
                task_id="t9", resolved=False, gold_opened=True, gold_any_in_patch=True, req_not_passed=1
            ),
            "wrong_fix",
        ),
        (
            UnitRecord(
                task_id="t10", resolved=False, gold_opened=True, gold_any_in_patch=True, other_failed_nodes=2
            ),
            "broke_p2p",
        ),
        (
            UnitRecord(task_id="t11", resolved=False, gold_opened=True, gold_any_in_patch=True),
            "other",
        ),
    ],
)
def test_classify_all_categories(record: UnitRecord, expected: str) -> None:
    assert classify_unit(record) == expected


def test_summarize_units_and_csv_loader(tmp_path: Path) -> None:
    csv_file = tmp_path / "units.csv"
    csv_file.write_text(
        "task_id,resolved,agent_error,stop_reason,gold_opened,gold_any_in_patch,"
        "gold_edit_failures,budget_refusals,budget_calls_used,first_gold_edit_call,"
        "gold_files,patch_files,p2_failure_class,req_not_passed,req_missing,other_failed_nodes\n"
        "a,1,,,1,1,0,0,10,5,pkg/a.py,pkg/a.py,,0,0,0\n"
        "b,0,,tool_cap,1,0,0,0,28,,pkg/b.py,,,0,0,0\n"
        "c,0,,,1,1,0,0,15,6,pkg/c.py,pkg/c.py,,2,0,0\n",
        encoding="utf-8",
    )
    rows = load_units_csv(csv_file)
    summary = summarize_units(rows)
    assert summary["n_units"] == 3
    assert summary["resolved"] == 1
    assert summary["unresolved"] == 2
    assert summary["categories"]["cap_before_gold_edit"]["count"] == 1
    assert summary["categories"]["wrong_fix"]["count"] == 1
    assert set(summary["categories"]) == set(CATEGORY_ORDER)


def test_edit_refusal_spiral_and_trace_helpers() -> None:
    spiral = edit_refusal_spiral(
        [
            [False, True, True, True, True],
            [False, False],
        ]
    )
    assert spiral["prior_0"]["calls"] == 4
    assert spiral["prior_0"]["failures"] == 1
    assert spiral["prior_1"]["rate"] == pytest.approx(1.0)
    assert spiral["prior_2"]["rate"] == pytest.approx(1.0)
    assert spiral["prior_3plus"]["rate"] == pytest.approx(1.0)

    assert args_digest({"b": 2, "a": 1}) == args_digest({"a": 1, "b": 2})
    assert len(args_digest({"x": "hello"})) == 16
    assert decode_result('"{\\"status\\": \\"ok\\"}"') == {"status": "ok"}
