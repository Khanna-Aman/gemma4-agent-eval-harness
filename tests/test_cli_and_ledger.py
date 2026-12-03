"""End-to-end CLI tests, experiment ledger integrity checks, and repository hygiene guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from g4harness.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_validate_summary_and_project(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["validate", str(REPO_ROOT / "agents" / "s03_r2_p2")])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pass"] is True

    rc_bad = main(["validate", str(REPO_ROOT / "agents" / "s01_bf5_t1")])
    assert rc_bad == 1
    payload_bad = json.loads(capsys.readouterr().out)
    assert payload_bad["checks"]["6_no_array_arg_tools"]["pass"] is False

    rc_sum = main(["summary"])
    assert rc_sum == 0
    out_sum = capsys.readouterr().out
    assert "Gemma 4 Developer Agent" in out_sum
    assert "0.15" in out_sum

    proj_in = tmp_path / "secs.json"
    proj_in.write_text(
        json.dumps({"model": "gemma-4-31b-it-qat-w4a16-ct", "agent_seconds": [240.0, 260.0, 280.0]}),
        encoding="utf-8",
    )
    rc_proj = main(["project", str(proj_in), "--boot", "200"])
    assert rc_proj == 0
    proj_out = json.loads(capsys.readouterr().out)
    assert proj_out["verdict"] == "go"
    assert proj_out["n_tasks"] == 3


def test_cli_taxonomy_and_factorial_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    units_csv = tmp_path / "units.csv"
    units_csv.write_text(
        "task_id,resolved,agent_error,stop_reason,gold_opened,gold_any_in_patch,"
        "gold_edit_failures,budget_refusals,budget_calls_used,first_gold_edit_call,"
        "gold_files,patch_files,p2_failure_class,req_not_passed,req_missing,other_failed_nodes\n"
        "t1,1,,,1,1,0,0,8,4,pkg/a.py,pkg/a.py,,0,0,0\n"
        "t2,0,,,0,0,0,0,12,,pkg/b.py,,,0,0,0\n",
        encoding="utf-8",
    )
    assert main(["taxonomy", str(units_csv)]) == 0
    tax_out = json.loads(capsys.readouterr().out)
    assert tax_out["n_units"] == 2
    assert tax_out["categories"]["loc_miss"]["count"] == 1

    fac_csv = tmp_path / "fac.csv"
    fac_csv.write_text(
        "campaign,item,replicate,task_id,p2_present,resolved,projected_task_s\n"
        "c,ctrl,1,t1,1,0,200\n"
        "c,ctrl,1,t2,1,0,200\n"
        "c,arm_a,1,t1,1,1,230\n"
        "c,arm_a,1,t2,1,1,230\n",
        encoding="utf-8",
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "cli_1factor",
                "factors": ["a"],
                "control": {"units": str(fac_csv), "item": "ctrl"},
                "arms": {"arm_a": {"units": str(fac_csv), "item": "arm_a", "on": ["a"]}},
            }
        ),
        encoding="utf-8",
    )
    assert main(["factorial", str(spec_path), "--boot", "100"]) == 0
    fac_json = json.loads(capsys.readouterr().out)
    assert fac_json["effects"]["a"]["rate"]["mean"] == pytest.approx(1.0)

    assert main(["factorial", str(spec_path), "--boot", "100", "--format", "markdown"]) == 0
    fac_md = capsys.readouterr().out
    assert "# Factorial analysis: cli_1factor" in fac_md


def test_experiment_ledger_internal_consistency() -> None:
    ledger = json.loads((REPO_ROOT / "data" / "experiments.json").read_text(encoding="utf-8"))
    tax = ledger["failure_taxonomy_bf5_31b"]
    assert tax["resolved"] + tax["unresolved"] == tax["n_units"]
    assert sum(c["count"] for c in tax["categories"]) == tax["unresolved"]

    stab = tax["task_stability"]
    assert stab["always_solved_4of4"] + stab["flipping_1to3of4"] + stab["never_solved_0of4"] == tax["n_tasks"]

    selected = [s for s in ledger["submissions"] if s["selected"]]
    assert len(selected) == 2
    assert max(s["private_lb"] for s in selected) == ledger["competition"]["final_private_lb"]

    total_units = sum(c["units"] for c in ledger["campaigns"])
    assert total_units == 14294


def test_zero_em_dashes_and_zero_personal_paths() -> None:
    import re

    em_dash = "\u2014"
    forbidden_patterns = (
        re.compile(re.escape(em_dash)),
        re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+/"),
        re.compile(r"/" + r"scratch/users/"),
        re.compile(r"personal-" + r"[a-z0-9]+"),
    )
    text_exts = {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".txt"}

    hits: list[str] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") and part != ".github" for part in p.relative_to(REPO_ROOT).parts):
            continue
        if "__pycache__" in p.parts or p.suffix not in text_exts:
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_patterns:
            if pat.search(content):
                hits.append(f"{p.relative_to(REPO_ROOT)} matched {pat.pattern!r}")
    assert hits == [], f"Repository hygiene violations: {hits}"
