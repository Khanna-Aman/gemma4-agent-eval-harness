"""Known-answer tests for full 2^k, fractional 2^(4-1), and post-stratified factorial analysis."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from g4harness.factorial import analyse, to_markdown


def _write_units(path: Path, rows: list[dict[str, object]]) -> None:
    fields = ["campaign", "item", "replicate", "task_id", "p2_present", "resolved", "projected_task_s"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_full_2x2_known_answer_contrasts(tmp_path: Path) -> None:
    # True linear model: y = 0.20 + 0.10*A - 0.05*B + 0.04*(A*B), T = 200 + 30*A - 15*B
    units_path = tmp_path / "full.csv"
    arms_spec = {
        "control": [],
        "a": ["a"],
        "b": ["b"],
        "ab": ["a", "b"],
    }
    rows: list[dict[str, object]] = []
    for ti in range(10):
        base_noise = 0.01 * (ti - 4.5)
        for name, on in arms_spec.items():
            sa = 1 if "a" in on else 0
            sb = 1 if "b" in on else 0
            y = 0.20 + base_noise + 0.10 * sa - 0.05 * sb + 0.04 * sa * sb
            t = 200.0 + 30.0 * sa - 15.0 * sb
            rows.append(
                {
                    "campaign": "c1",
                    "item": name,
                    "replicate": 1,
                    "task_id": f"task_{ti}",
                    "p2_present": 1,
                    "resolved": y,
                    "projected_task_s": t,
                }
            )
    _write_units(units_path, rows)

    spec = {
        "name": "known_2x2",
        "factors": ["a", "b"],
        "control": {"units": str(units_path), "item": "control"},
        "arms": {
            "a": {"units": str(units_path), "item": "a", "on": ["a"]},
            "b": {"units": str(units_path), "item": "b", "on": ["b"]},
            "ab": {"units": str(units_path), "item": "ab", "on": ["a", "b"]},
        },
        "n_tasks_run": 120,
    }
    rep = analyse(spec, boot=500, seed=7)
    assert rep["complete_design"] is True
    assert rep["n_tasks"] == 10
    # Main effect of A averaged across B in {0, 1}: 0.10 + 0.02 = 0.12
    assert rep["effects"]["a"]["rate"]["mean"] == pytest.approx(0.12)
    # Main effect of B averaged across A in {0, 1}: -0.05 + 0.02 = -0.03
    assert rep["effects"]["b"]["rate"]["mean"] == pytest.approx(-0.03)
    # 2-factor interaction contrast (ab - a - b + ctrl)/2 = 0.02
    assert rep["effects"]["axb"]["rate"]["mean"] == pytest.approx(0.02)
    assert rep["effects"]["a"]["H_hours"] == pytest.approx(30.0 * 120 / 3600.0)

    md = to_markdown(rep, [])
    assert "# Factorial analysis: known_2x2" in md
    assert "| a |" in md


def test_fractional_resolution_iv_aliases_and_post_stratification(tmp_path: Path) -> None:
    # 2^(4-1) design with generator H = V * R * B (matches competition Round 2)
    units_path = tmp_path / "frac.csv"
    panel_path = tmp_path / "panel.csv"
    arms_def = {
        "control": [],
        "vh": ["v", "h"],
        "rh": ["r", "h"],
        "vr": ["v", "r"],
        "bh": ["b", "h"],
        "vb": ["v", "b"],
        "rb": ["r", "b"],
        "vrbh": ["v", "r", "b", "h"],
    }
    rows: list[dict[str, object]] = []
    panel_rows = [
        ("t0", "gym", "easy", 2.0),
        ("t1", "gym", "easy", 2.0),
        ("t2", "dev", "hard", 6.0),
        ("t3", "dev", "hard", 6.0),
    ]
    with open(panel_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task_id", "set", "stratum", "weight"])
        for pr in panel_rows:
            w.writerow(pr)

    for tid, sname, _st, _w in panel_rows:
        # Effect of V is +0.20 on gym and +0.40 on dev
        v_eff = 0.20 if sname == "gym" else 0.40
        for name, on in arms_def.items():
            y = 0.30 + (v_eff if "v" in on else 0.0)
            rows.append(
                {
                    "campaign": "r2",
                    "item": name,
                    "replicate": 1,
                    "task_id": tid,
                    "p2_present": 1,
                    "resolved": y,
                    "projected_task_s": 250.0,
                }
            )
    _write_units(units_path, rows)

    spec = {
        "name": "r2_res4",
        "design": "fractional",
        "factors": ["v", "r", "b", "h"],
        "max_order": 2,
        "control": {"units": str(units_path), "item": "control"},
        "arms": {
            k: {"units": str(units_path), "item": k, "on": v} for k, v in arms_def.items() if k != "control"
        },
        "strata": {"file": str(panel_path), "weights": "post"},
        "subsets": {"dev_only": {"set": ["dev"]}},
    }
    rep = analyse(spec, boot=300, seed=11)
    assert rep["complete_design"] is True
    assert rep["weighted"] is True
    # Weighted mean of V effect: (4 * 0.20 + 12 * 0.40) / 16 = 0.35
    assert rep["effects"]["v"]["rate"]["mean"] == pytest.approx(0.35)
    assert rep["effects"]["r"]["rate"]["mean"] == pytest.approx(0.0)
    # Resolution IV: V*H is aliased with R*B
    assert "rxb" in rep["aliases"]["vxh"]
    assert "vxh" in rep["aliases"]["rxb"]
    # Subset slice matches dev-only effect
    assert rep["subsets"]["dev_only"]["effects"]["v"]["rate"]["mean"] == pytest.approx(0.40)
