"""Command-line interface for g4harness."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from g4harness.factorial import analyse, to_markdown
from g4harness.projection import run_report
from g4harness.taxonomy import load_units_csv, summarize_units
from g4harness.validator import validate_bundle

DEFAULT_LEDGER = Path(__file__).resolve().parents[2] / "data" / "experiments.json"


def _resolve_default_ledger() -> Path:
    """Locate data/experiments.json for both editable and wheel-installed invocations."""
    if DEFAULT_LEDGER.is_file():
        return DEFAULT_LEDGER
    cwd_candidate = Path.cwd() / "data" / "experiments.json"
    if cwd_candidate.is_file():
        return cwd_candidate
    raise FileNotFoundError("Could not find data/experiments.json. Pass --ledger <path> explicitly.")


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_bundle(args.target)
    print(json.dumps(report.to_dict(), indent=2, default=str))
    return 0 if report.passed else 1


def _cmd_project(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "agent_seconds" in raw:
        agent_seconds = raw["agent_seconds"]
        model = args.model or raw.get("model")
    else:
        agent_seconds = raw
        model = args.model
    rep = run_report(
        agent_seconds,
        model=model,
        bootstrap=not args.no_bootstrap,
        n_boot=args.boot,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_taxonomy(args: argparse.Namespace) -> int:
    units = load_units_csv(args.units_csv, tool_budget=args.tool_budget, late_edit_from=args.late_edit_from)
    summary = summarize_units(units)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_factorial(args: argparse.Namespace) -> int:
    spec: dict[str, Any] = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rep = analyse(spec, boot=args.boot, seed=args.seed)
    if args.format == "markdown":
        print(to_markdown(rep, list(spec.get("metrics", []))), end="")
    else:
        print(json.dumps(rep, indent=2))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger) if args.ledger else _resolve_default_ledger()
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    meta = data["competition"]
    print(f"Competition: {meta['name']} (ended {meta['deadline_utc']})")
    print(f"Selected final picks: {meta['final_picks']} -> Private LB {meta['final_private_lb']:.2f}")
    print("\nSubmissions (Public / Private LB):")
    for sub in data["submissions"]:
        print(
            f"  {sub['id']:4s} | {sub['config']:22s} | pub={sub['public_lb']:.2f} | "
            f"priv={sub['private_lb']:.2f} | {sub['note']}"
        )
    print("\nKey Experiment Campaigns:")
    for camp in data["campaigns"]:
        print(f"  {camp['id']:16s} | {camp['units']:4d} units | {camp['headline']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="g4harness",
        description="Gemma 4 Developer Agent evaluation harness, clock, taxonomy, and bundle guard.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Run the 9-check static guard on a bundle folder or zip.")
    p_val.add_argument("target", help="Path to an agent bundle directory or submission.zip.")
    p_val.set_defaults(func=_cmd_validate)

    p_proj = sub.add_parser("project", help="Project 120-task 4xL4 run hours from per-task agent seconds.")
    p_proj.add_argument(
        "input",
        help="JSON file with a list/dict of agent seconds or {model, agent_seconds}.",
    )
    p_proj.add_argument("--model", help="Gemma 4 model name for coefficient lookup.")
    p_proj.add_argument("--boot", type=int, default=20000, help="Bootstrap resamples (default: 20000).")
    p_proj.add_argument("--seed", type=int, default=20261119, help="Random seed.")
    p_proj.add_argument("--no-bootstrap", action="store_true", help="Skip bootstrap uncertainty calculation.")
    p_proj.set_defaults(func=_cmd_project)

    p_tax = sub.add_parser("taxonomy", help="Classify unit failure modes from a normalized CSV.")
    p_tax.add_argument("units_csv", help="CSV file with per-unit trace summary columns.")
    p_tax.add_argument("--tool-budget", type=int, default=28)
    p_tax.add_argument("--late-edit-from", type=int, default=26)
    p_tax.set_defaults(func=_cmd_taxonomy)

    p_fac = sub.add_parser("factorial", help="Run paired 2^k or fractional 2^(k-1) factorial analysis.")
    p_fac.add_argument("spec", help="Path to JSON factorial specification.")
    p_fac.add_argument("--boot", type=int, default=2000)
    p_fac.add_argument("--seed", type=int, default=20261120)
    p_fac.add_argument("--format", choices=("json", "markdown"), default="json")
    p_fac.set_defaults(func=_cmd_factorial)

    p_sum = sub.add_parser("summary", help="Print the audited competition submission and ablation ledger.")
    p_sum.add_argument("--ledger", help="Optional path to experiments.json.")
    p_sum.set_defaults(func=_cmd_summary)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for g4harness CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
