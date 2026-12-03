"""Generate reproducible publication-grade telemetry figures from data/experiments.json.

Palette: Warm-alabaster systems lab notebook (#F8F7F4 canvas, #1C2128 ink,
#C85A32 terracotta, #2A6F7F slate-teal, #B8862D ochre).
Zero em dashes in all titles, labels, and annotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BG = "#F8F7F4"
CARD = "#FFFFFF"
BORDER = "#DCD8CE"
INK = "#1C2128"
MUTED = "#5A6270"
GRID = "#E7E4DC"
TEAL = "#2A6F7F"
TERRA = "#C85A32"
OCHRE = "#B8862D"
ASH = "#8C95A2"
SLATE_DARK = "#334155"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": CARD,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)


def make_failure_taxonomy_figure(data: dict[str, Any], out_path: Path) -> None:
    """Figure 1: 11-class failure taxonomy, edit refusal spiral, and 4xL4 time breakdown."""
    tax = data["failure_taxonomy_bf5_31b"]
    g6 = data["virtual_clock_calibration_g6"]
    cats = tax["categories"]
    spiral = tax["edit_refusal_spiral"]["conditional_failure_rates_pct"]
    tb = tax["projected_time_breakdown_pct"]

    fig = plt.figure(figsize=(14.4, 7.6), dpi=200)
    fig.patch.set_facecolor(BG)

    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.12, 1.08],
        height_ratios=[1.05, 1.05],
        wspace=0.25,
        hspace=0.48,
        left=0.20,
        right=0.97,
        top=0.83,
        bottom=0.10,
    )

    fig.text(
        0.03,
        0.945,
        "Gemma 4 31B Failure Taxonomy, Edit-Refusal Spiral & 4xL4 Wall-Clock Budget",
        fontsize=14.5,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.905,
        (
            f"Pooled Budget-Fit V5 + s01 baseline: {tax['n_units']} units "
            f"({tax['n_tasks']} sound dev tasks x 2 reps; "
            f"{tax['resolved']} resolved, {tax['unresolved']} failed) | "
            f"Blind holdout agreement: {tax['validation_agreement']['blind_holdout_grouped']}"
        ),
        fontsize=9.3,
        color=MUTED,
    )

    # Panel A: Failure taxonomy horizontal bars
    ax_tax = fig.add_subplot(gs[:, 0])
    _clean_spines(ax_tax)
    labels = [c["label"] for c in cats][::-1]
    shares = [c["share_failures_pct"] for c in cats][::-1]
    counts = [c["count"] for c in cats][::-1]
    keys = [c["key"] for c in cats][::-1]

    colors = []
    for k in keys:
        if k.startswith("wrong_fix") or k == "broke_p2p":
            colors.append(TERRA)
        elif k.startswith("cap_"):
            colors.append(OCHRE)
        elif k in ("loc_miss", "edited_other_files"):
            colors.append(TEAL)
        elif k == "edits_failed":
            colors.append(SLATE_DARK)
        else:
            colors.append(ASH)

    y = np.arange(len(labels))
    bars = ax_tax.barh(y, shares, height=0.64, color=colors, edgecolor="none", alpha=0.92)
    ax_tax.set_yticks(y)
    ax_tax.set_yticklabels(labels, fontsize=9.0)
    ax_tax.set_xlim(0, 48.0)
    ax_tax.set_xlabel("Share of 291 Unresolved Units (%)", fontsize=9.4, fontweight="bold")
    ax_tax.set_title(
        "A. First-Match Failure Taxonomy (n = 291 failed units)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_tax.grid(axis="y", visible=False)

    for bar, s, cnt in zip(bars, shares, counts):
        ax_tax.text(
            s + 0.7,
            bar.get_y() + bar.get_height() / 2.0,
            f"{s:.1f}% (n={cnt})",
            va="center",
            ha="left",
            fontsize=8.4,
            color=INK,
            fontfamily="monospace",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=TERRA, label="Wrong fix / P2P (52.6%)"),
        plt.Rectangle((0, 0), 1, 1, color=OCHRE, label="Budget cap (24.7%)"),
        plt.Rectangle((0, 0), 1, 1, color=TEAL, label="Localization / wrong file (16.5%)"),
        plt.Rectangle((0, 0), 1, 1, color=SLATE_DARK, label="Edit tool failure (4.1%)"),
    ]
    ax_tax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        fontsize=7.9,
    )

    # Panel B: Edit refusal spiral
    ax_sp = fig.add_subplot(gs[0, 1])
    _clean_spines(ax_sp)
    stages = [s["stage"] for s in spiral]
    rates = [s["rate_pct"] for s in spiral]
    xs = np.arange(len(stages))
    sp_colors = [TEAL, OCHRE, OCHRE, TERRA]
    sp_bars = ax_sp.bar(xs, rates, width=0.52, color=sp_colors, alpha=0.92)
    ax_sp.plot(xs, rates, color=INK, marker="o", markersize=4.5, linewidth=1.2, linestyle="--", alpha=0.75)
    ax_sp.set_xticks(xs)
    ax_sp.set_xticklabels(stages, fontsize=8.4)
    ax_sp.set_ylim(0, 126)
    ax_sp.set_yticks([0, 25, 50, 75, 100])
    ax_sp.set_ylabel("Next edit_file refusal (%)", fontsize=8.8, fontweight="bold")
    ax_sp.set_title(
        "B. edit_file Missing-Arg Refusal Spiral (n = 1,580 calls)",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax_sp.grid(axis="x", visible=False)
    for bar, r in zip(sp_bars, rates):
        ax_sp.text(
            bar.get_x() + bar.get_width() / 2.0,
            r + 3.2,
            f"{r:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            fontfamily="monospace",
            color=INK,
        )
    ax_sp.text(
        0.02,
        0.92,
        "481/1,580 calls refused (267 missing old_string; 214 garbled args)",
        transform=ax_sp.transAxes,
        fontsize=7.8,
        color=MUTED,
        va="top",
    )

    # Panel C: Projected 4xL4 time composition + Gate G6 anchor
    ax_tm = fig.add_subplot(gs[1, 1])
    _clean_spines(ax_tm)
    configs = ["s01 (T=1.0)\n9.67 h", "bf5 (T=0.2)\n9.41 h"]
    decode = np.array([tb["s01_decode"], tb["bf5_decode"]])
    comp = np.array([tb["s01_compaction"], tb["bf5_compaction"]])
    overhead = np.array(
        [
            tb["s01_per_call"] + tb["s01_tools"] + tb["s01_other"],
            tb["bf5_per_call"] + tb["bf5_tools"] + tb["bf5_other"],
        ]
    )

    yt = np.arange(len(configs))
    ax_tm.barh(yt, decode, height=0.46, color=TEAL, label="Decode (82-84%)")
    ax_tm.barh(yt, comp, left=decode, height=0.46, color=OCHRE, label="Compaction (11%)")
    ax_tm.barh(yt, overhead, left=decode + comp, height=0.46, color=ASH, label="Calls/tools (6%)")

    for i in range(len(configs)):
        ax_tm.text(
            decode[i] / 2.0,
            yt[i],
            f"{decode[i]:.1f}%",
            va="center",
            ha="center",
            color="#FFFFFF",
            fontsize=8.8,
            fontweight="bold",
            fontfamily="monospace",
        )
        ax_tm.text(
            decode[i] + comp[i] / 2.0,
            yt[i],
            f"{comp[i]:.0f}%",
            va="center",
            ha="center",
            color="#FFFFFF",
            fontsize=8.2,
            fontweight="bold",
            fontfamily="monospace",
        )

    ax_tm.set_yticks(yt)
    ax_tm.set_yticklabels(configs, fontsize=8.6)
    ax_tm.set_xlim(0, 100)
    ax_tm.set_ylim(-1.15, 2.05)
    ax_tm.set_xlabel("Share of Projected 4xL4 Agent Time (%)", fontsize=8.9, fontweight="bold")
    ax_tm.set_title(
        "C. 4xL4 Time Bottleneck & Virtual Clock Anchor", loc="left", fontsize=10.2, fontweight="bold", pad=10
    )
    ax_tm.grid(axis="y", visible=False)
    ax_tm.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 1.01))

    ax_tm.text(
        0.50,
        0.06,
        (
            f"Gate G6 anchor (46 Kaggle tasks): NSCC virtual "
            f"{g6['nscc_mean_agent_s']:.0f}s vs Kaggle {g6['kaggle_mean_agent_s']:.0f}s\n"
            f"Mean calls: {g6['nscc_mean_calls']} vs {g6['kaggle_mean_calls']} | "
            f"Per-task time Spearman r = {g6['per_task_time_spearman_r']:.2f}"
        ),
        transform=ax_tm.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.7,
        color=INK,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": BORDER, "linewidth": 0.8},
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_factorial_and_transfer_figure(data: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Paired factorial effects (with 95% CIs) and local-to-OOD-to-LB transfer gap."""
    effects = data["factorial_effects"]
    transfer = data["transfer_comparison"]

    fig = plt.figure(figsize=(14.4, 7.5), dpi=200)
    fig.patch.set_facecolor(BG)

    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.22, 1.0],
        wspace=0.22,
        left=0.20,
        right=0.97,
        top=0.83,
        bottom=0.12,
    )

    fig.text(
        0.03,
        0.945,
        "Paired Factorial Effects Across 14,294 Evaluation Units & Benchmark-to-Leaderboard Transfer",
        fontsize=14.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.905,
        (
            "Every lever evaluated paired-by-task on NSCC A100s with virtual 4xL4 clock | "
            "Positive, null, and negative results shown honestly"
        ),
        fontsize=9.3,
        color=MUTED,
    )

    # Panel A: Paired factorial effects with 95% CIs
    ax_ef = fig.add_subplot(gs[0, 0])
    _clean_spines(ax_ef)

    n = len(effects)
    y = np.arange(n)[::-1]
    ax_ef.axvline(0.0, color=INK, linewidth=1.0, linestyle="--", alpha=0.65)

    for idx, eff in enumerate(effects):
        yi = y[idx]
        val = eff["effect_pts"]
        lo = eff["ci_lo"]
        hi = eff["ci_hi"]
        adopted = eff["adopted"]
        if adopted:
            col = TEAL
        elif val <= -1.5:
            col = TERRA
        else:
            col = ASH

        ax_ef.plot([lo, hi], [yi, yi], color=col, linewidth=2.2, alpha=0.88)
        ax_ef.scatter([val], [yi], color=col, s=54, zorder=4, edgecolor=CARD, linewidth=0.9)
        ax_ef.text(
            6.5,
            yi,
            f"{val:+.2f} pts ({eff['delta_h']:+.2f}h)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontfamily="monospace",
            color=col if adopted or val <= -1.5 else MUTED,
        )

    ax_ef.set_yticks(y)
    ax_ef.set_yticklabels([e["label"] for e in effects], fontsize=8.8)
    ax_ef.set_xlim(-15.5, 17.8)
    ax_ef.set_xlabel(
        "Paired Resolve-Rate Effect (percentage points, 95% CI)", fontsize=9.2, fontweight="bold"
    )
    ax_ef.set_title(
        "A. Paired Factorial & Adapter Gate Effects (with 120-task dH)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_ef.grid(axis="y", visible=False)

    ef_handles = [
        plt.Line2D([0], [0], color=TEAL, marker="o", linewidth=2.2, label="Adopted into P2"),
        plt.Line2D([0], [0], color=ASH, marker="o", linewidth=2.2, label="Null / under 2 SE"),
        plt.Line2D([0], [0], color=TERRA, marker="o", linewidth=2.2, label="Negative / rejected"),
    ]
    ax_ef.legend(
        handles=ef_handles, loc="upper left", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.0
    )

    # Panel B: Transfer gap across Dev117 -> Gym359 -> OOD148 -> Public LB -> Private LB
    ax_tr = fig.add_subplot(gs[0, 1])
    _clean_spines(ax_tr)

    benchmarks = [
        "Dev-117\n(4 public\nrepos)",
        "Gym-359\n(git-hist\ntasks)",
        "OOD-148\n(110 unseen\nrepos)",
        "Public LB\n(~58 hidden\ntasks)",
        "Private LB\n(~60 hidden\ntasks)",
    ]
    x_tr = np.arange(len(benchmarks))

    series_spec = [
        ("bf5 (T=0.2)", "bf5 (T=0.2)", ASH, "s", "--"),
        ("p2 (s03/s05/s07)", "P2 (tb=1024, 36 calls)", OCHRE, "^", "-."),
        ("p2t2 (s08, tb=2048)", "p2t2 (tb=2048, OOD lead)", TEAL, "o", "-"),
    ]
    by_cfg = {row["config"]: row for row in transfer}
    keys = ["dev117_pct", "gym359_pct", "ood148_pct", "public_lb_pct", "private_lb_pct"]

    for cfg_key, label, col, marker, ls in series_spec:
        row = by_cfg[cfg_key]
        pts_x = [i for i, k in enumerate(keys) if row[k] is not None]
        pts_y = [row[k] for k in keys if row[k] is not None]
        ax_tr.plot(
            pts_x, pts_y, color=col, marker=marker, markersize=7.2, linewidth=2.1, linestyle=ls, label=label
        )

    s01 = by_cfg["s01 (bf5 T=1.0)"]
    ax_tr.scatter(
        [0, 3, 4],
        [s01["dev117_pct"], s01["public_lb_pct"], s01["private_lb_pct"]],
        color=TERRA,
        marker="D",
        s=54,
        zorder=5,
        label="s01 (bf5 T=1.0, pick: 0.15/0.15)",
    )

    ax_tr.axhspan(10.0, 19.0, xmin=0.58, xmax=1.0, color=TERRA, alpha=0.08)
    ax_tr.annotate(
        "Hidden private-repo cliff:\nbench leads shrink ~3x on OOD\nand sit inside 1-draw SD (2.7 pts)",
        xy=(3.05, 15.8),
        xytext=(0.45, 22.0),
        fontsize=8.1,
        color=INK,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": BG, "edgecolor": BORDER, "linewidth": 0.8},
        arrowprops={
            "arrowstyle": "->",
            "color": TERRA,
            "linewidth": 1.15,
            "connectionstyle": "arc3,rad=0.12",
        },
    )

    ax_tr.set_xticks(x_tr)
    ax_tr.set_xticklabels(benchmarks, fontsize=8.3)
    ax_tr.set_ylim(0, 69)
    ax_tr.set_ylabel("Resolve Rate (%)", fontsize=9.2, fontweight="bold")
    ax_tr.set_title(
        "B. Local-to-OOD-to-Leaderboard Transfer Gap", loc="left", fontsize=10.5, fontweight="bold", pad=10
    )
    ax_tr.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=7.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate reproducible telemetry charts.")
    parser.add_argument("--ledger", type=Path, default=Path("data/experiments.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    _apply_style()
    data = json.loads(args.ledger.read_text(encoding="utf-8"))
    make_failure_taxonomy_figure(data, args.out_dir / "failure_taxonomy_and_clock.png")
    make_factorial_and_transfer_figure(data, args.out_dir / "factorial_and_transfer_gap.png")
    print(f"Generated charts in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
