"""Tests for the 9-check static bundle and archive submission guard."""

from __future__ import annotations

import zipfile
from pathlib import Path

from g4harness.validator import validate_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_valid_bundle(root: Path) -> Path:
    (root / "configs").mkdir(parents=True)
    (root / "prompts").mkdir(parents=True)
    (root / "agent.yaml").write_text(
        "name: swe_agent\n"
        "model: gemma-4-31b-it-qat-w4a16-ct\n"
        "instruction: !include prompts/system.md\n"
        "tools:\n"
        "  - run_command\n"
        "  - read_file\n"
        "  - edit_file\n"
        "  - write_file\n"
        "  - get_status\n"
        "  - submit_patch\n"
        "generate_content_config: !include configs/sampling.yaml\n",
        encoding="utf-8",
    )
    (root / "eval_config.yaml").write_text(
        "evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 36\n  max_time_minutes: 8\n  max_turns: 80\n",
        encoding="utf-8",
    )
    (root / "configs/sampling.yaml").write_text(
        "temperature: 0.2\n"
        "max_output_tokens: 8192\n"
        "thinking_config:\n"
        "  thinking_budget: 1024\n"
        "  include_thoughts: true\n",
        encoding="utf-8",
    )
    (root / "prompts/system.md").write_text(
        "Fix the issue cleanly.\n{problem_description}\n{hints?}\n",
        encoding="utf-8",
    )
    return root


def test_shipped_agent_bundles_match_expected_guard_outcomes() -> None:
    for clean_bundle in ("s02_e4b_cf_t0", "s03_r2_p2", "s04_x1_heredoc", "s08_p2t2"):
        rep = validate_bundle(REPO_ROOT / "agents" / clean_bundle)
        assert rep.passed is True, f"{clean_bundle} failed: {rep.to_dict()}"

    # s01 intentionally retains public Budget-Fit V5's array-arg get_code_subgraph tool
    s01 = validate_bundle(REPO_ROOT / "agents" / "s01_bf5_t1")
    assert s01.passed is False
    assert s01.checks["6_no_array_arg_tools"].passed is False
    assert all(c.passed for name, c in s01.checks.items() if name != "6_no_array_arg_tools")


def test_catches_illegal_braces_bad_adapter_and_excessive_tokens(tmp_path: Path) -> None:
    b = _make_valid_bundle(tmp_path / "bad_bundle")
    (b / "prompts/system.md").write_text("Bad template {unexpected_var}\n", encoding="utf-8")
    (b / "agent.yaml").write_text(
        (b / "agent.yaml").read_text(encoding="utf-8") + "adapter: my_gemma4_lora\n",
        encoding="utf-8",
    )
    (b / "configs/sampling.yaml").write_text(
        "max_output_tokens: 16384\nthinking_config:\n  thinking_budget: -1\n",
        encoding="utf-8",
    )

    rep = validate_bundle(b)
    assert rep.passed is False
    assert rep.checks["5_prompt_braces"].passed is False
    assert rep.checks["7_adapter_names"].passed is False
    assert rep.checks["9_generation"].passed is False


def test_zip_validation_rejects_directory_entries(tmp_path: Path) -> None:
    b = _make_valid_bundle(tmp_path / "src_bundle")
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as z:
        for p in sorted(b.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(b).as_posix())
    assert validate_bundle(good_zip).passed is True

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as z:
        z.writestr("configs/", "")
        for p in sorted(b.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(b).as_posix())
    rep = validate_bundle(bad_zip)
    assert rep.passed is False
    assert rep.checks["3_files"].passed is False


def test_catches_bad_budget_and_non_kebab_skill(tmp_path: Path) -> None:
    b = _make_valid_bundle(tmp_path / "bad_budget")
    (b / "eval_config.yaml").write_text(
        "evaluation:\n"
        "  timeout_seconds: 240.5\n"
        "  max_tool_calls: 0\n"
        "  max_time_minutes: 8\n"
        "  max_turns: 80\n",
        encoding="utf-8",
    )
    skill_dir = b / "skills" / "BadSkill_Name"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: BadSkill_Name\n---\n", encoding="utf-8")

    rep = validate_bundle(b)
    assert rep.passed is False
    assert rep.checks["4_skill_names"].passed is False
    assert rep.checks["6_no_array_arg_tools"].passed is False
    assert rep.checks["8_eval_config"].passed is False


def test_missing_target_and_missing_included_sampling_config(tmp_path: Path) -> None:
    missing_rep = validate_bundle(tmp_path / "does_not_exist")
    assert missing_rep.passed is False
    assert missing_rep.checks["3_files"].passed is False

    b = _make_valid_bundle(tmp_path / "missing_include")
    (b / "configs/sampling.yaml").unlink()
    rep = validate_bundle(b)
    assert rep.passed is False
    assert rep.checks["9_generation"].passed is False
