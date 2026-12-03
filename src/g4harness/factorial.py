"""Paired-by-task factorial analyzer for full 2^k and fractional 2^(k-1) designs.

Supports:
- Full 2^k and fractional (e.g. 2^(4-1) Resolution-IV) contrast calculation.
- Alias-chain detection for fractional designs.
- Optional sampling-stratum weighting ('panel' or 'post' post-stratification)
  with stratified standard errors and seeded within-cell bootstrap 95% intervals.
- Direct arm-versus-control paired comparisons and subset slices.

Pure standard library implementation.
"""

from __future__ import annotations

import collections
import csv
import itertools
import math
import os
import random
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

NAN = float("nan")


def _f(x: Any) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _paths(units: str | os.PathLike[str] | list[str | os.PathLike[str]]) -> list[str]:
    items = [units] if isinstance(units, (str, os.PathLike)) else list(units)
    out: list[str] = []
    seen: set[str] = set()
    for u in items:
        key = os.path.realpath(u)
        if key not in seen:
            seen.add(key)
            out.append(str(u))
    return out


def _load_arm(
    units: str | os.PathLike[str] | list[str | os.PathLike[str]],
    item: str,
    metrics: list[str],
) -> tuple[dict[str, dict[str, Any]], int]:
    acc: dict[str, dict[str, list[float]]] = {}
    seen: set[tuple[str | None, str | None, str]] = set()
    dup = 0
    for path in _paths(units):
        if not Path(path).is_file():
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("item") != item or r.get("p2_present") not in ("1", "True", "true"):
                    continue
                res = _f(r.get("resolved"))
                t = _f(r.get("projected_task_s"))
                if res is None or t is None:
                    continue
                task_id = r["task_id"]
                if r.get("replicate") is not None:
                    key = (r.get("campaign"), r.get("replicate"), task_id)
                    if key in seen:
                        dup += 1
                    seen.add(key)
                a = acc.setdefault(task_id, {"y": [], "T": [], **{m: [] for m in metrics}})
                a["y"].append(res)
                a["T"].append(t)
                for m in metrics:
                    v = _f(r.get(m))
                    if v is not None:
                        a[m].append(v)
    out: dict[str, dict[str, Any]] = {}
    for task, a in acc.items():
        row: dict[str, Any] = {
            "y": statistics.fmean(a["y"]),
            "T": statistics.fmean(a["T"]),
            "n": len(a["y"]),
        }
        for m in metrics:
            row[m] = statistics.fmean(a[m]) if a[m] else None
        out[task] = row
    return out, dup


def load_arm(
    units: str | os.PathLike[str] | list[str | os.PathLike[str]],
    item: str,
    metrics: list[str],
) -> dict[str, dict[str, Any]]:
    """Load per-task averaged resolve rate, projected seconds, and optional metrics for one arm."""
    return _load_arm(units, item, metrics)[0]


def load_strata(path: str | os.PathLike[str]) -> dict[str, tuple[tuple[str, str], float]]:
    """Load panel stratification weights from a CSV with columns task_id, set, stratum, weight."""
    out: dict[str, tuple[tuple[str, str], float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = (r.get("task_id") or "").strip()
            w = _f(r.get("weight"))
            if (
                not t
                or r.get("set") is None
                or r.get("stratum") is None
                or w is None
                or not (0 < w < math.inf)
            ):
                raise ValueError(f"{path}: invalid panel row {r}")
            if t in out:
                raise ValueError(f"{path}: duplicate task {t}")
            out[t] = ((r["set"], r["stratum"]), w)
    if not out:
        raise ValueError(f"{path}: empty panel")
    return out


def _stats(vals: list[float], boot: int, seed: int) -> dict[str, float | int]:
    n = len(vals)
    mean = statistics.fmean(vals) if n else NAN
    se = statistics.stdev(vals) / math.sqrt(n) if n > 1 else NAN
    lo = hi = NAN
    if n > 1 and boot > 0:
        rng = random.Random(seed)
        means = sorted(statistics.fmean(rng.choices(vals, k=n)) for _ in range(boot))
        lo = means[int(0.025 * boot)]
        hi = means[min(boot - 1, int(0.975 * boot))]
    return {"mean": mean, "se": se, "lo": lo, "hi": hi, "n": n}


def _wstats(
    vals: list[float],
    cells: list[tuple[str, str]],
    weights: list[float],
    boot: int,
    seed: int,
) -> dict[str, float | int]:
    n = len(vals)
    if not n:
        return {"mean": NAN, "se": NAN, "lo": NAN, "hi": NAN, "n": 0}
    total_w = math.fsum(weights)
    mean = math.fsum(w * v for w, v in zip(weights, vals)) / total_w
    groups: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
    for v, c, w in zip(vals, cells, weights):
        g = groups.setdefault(c, ([], []))
        g[0].append(v)
        g[1].append(w)
    var = 0.0
    for xs, ws in groups.values():
        nc = len(xs)
        s2 = statistics.variance(xs) if nc > 1 else 0.0
        var += (math.fsum(ws) / total_w) ** 2 * s2 / nc
    se = math.sqrt(var)
    lo = hi = NAN
    if n > 1 and boot > 0:
        rng = random.Random(seed)
        cellv = [
            (xs, ws, ws[0] if min(ws) == max(ws) else None) for xs, ws in (groups[c] for c in sorted(groups))
        ]
        means: list[float] = []
        for _ in range(boot):
            sw = 0.0
            swv = 0.0
            for xs, ws, w0 in cellv:
                nc = len(xs)
                if w0 is not None:
                    sw += w0 * nc
                    swv += w0 * math.fsum(rng.choices(xs, k=nc))
                else:
                    idx = rng.choices(range(nc), k=nc)
                    sw += math.fsum(ws[i] for i in idx)
                    swv += math.fsum(ws[i] * xs[i] for i in idx)
            means.append(swv / sw)
        means.sort()
        lo = means[int(0.025 * boot)]
        hi = means[min(boot - 1, int(0.975 * boot))]
    return {"mean": mean, "se": se, "lo": lo, "hi": hi, "n": n}


def _sign(term: tuple[str, ...], on: set[str]) -> int:
    s = 1
    for f in term:
        s *= 1 if f in on else -1
    return s


def _as_str_list(x: Any) -> list[str] | None:
    if x is None:
        return None
    if isinstance(x, str):
        return [x]
    return [str(v) for v in x]


def analyse(spec: dict[str, Any], boot: int = 2000, seed: int = 20261120) -> dict[str, Any]:
    """Run paired factorial contrast and arm-vs-control analysis from a JSON-compatible spec."""
    factors = list(spec["factors"])
    k = len(factors)
    design = str(spec.get("design", "full"))
    if design not in ("full", "fractional"):
        raise ValueError(f"unknown design {design!r} (expected 'full' or 'fractional')")
    max_order = min(k, int(spec.get("max_order", k if design == "full" else 2)))
    metrics = list(spec.get("metrics", []))
    arms: dict[str, dict[str, Any]] = {"control": dict(spec["control"], on=[])}
    arms.update(spec.get("arms", {}))
    for name, a in arms.items():
        bad = set(a.get("on", [])) - set(factors)
        if bad:
            raise ValueError(f"arm {name}: unknown factors {sorted(bad)} (expected subset of {factors})")

    extra: dict[str, dict[str, Any]] = spec.get("extra", {})
    loaded = {name: _load_arm(a["units"], a["item"], metrics) for name, a in {**arms, **extra}.items()}
    data = {name: d for name, (d, _) in loaded.items()}
    duplicate_units = {name: n for name, (_, n) in loaded.items() if n}
    missing_arms = [name for name, d in data.items() if not d]
    missing_design = [m for m in missing_arms if m in arms]

    if design == "full":
        want = {frozenset(s) for r in range(k + 1) for s in itertools.combinations(factors, r)}
        have = {frozenset(a.get("on", [])) for a in arms.values()}
        complete = want <= have and not missing_design
    else:
        complete = not missing_design

    sdef = spec.get("strata") or None
    strata = load_strata(sdef["file"]) if sdef is not None else None
    post = sdef is not None and sdef.get("weights", "panel") == "post"
    if sdef is not None and sdef.get("weights", "panel") not in ("panel", "post"):
        raise ValueError(
            f"invalid strata weights {sdef.get('weights')!r} (expected 'panel' or 'post')"
        )
    subsets: dict[str, dict[str, Any]] = spec.get("subsets") or {}
    if subsets and strata is None:
        raise ValueError("subsets require spec['strata']")

    with_data: set[str] = set().union(*(set(d) for d in data.values())) if data else set()
    unweighted = sorted(with_data - set(strata)) if strata is not None else []
    in_panel: Callable[[str], bool] = (lambda t: t in strata) if strata is not None else (lambda _t: True)
    nonempty = [set(d) for d in data.values() if d]
    common = set.intersection(*nonempty) if nonempty else set()
    tasks = sorted(t for t in common if in_panel(t))

    bf = float(spec.get("board_factor", 0.458))
    bt = float(spec.get("board_tasks", 58))
    nrun = float(spec.get("n_tasks_run", 120))
    startup_s = float(spec.get("startup_s", 1200.0))
    ctrl = data.get("control") or {}

    cell_w: dict[tuple[str, str], float] = collections.defaultdict(float)
    cell_n: collections.Counter[tuple[str, str]] = collections.Counter()
    if strata is not None:
        for c, w in strata.values():
            cell_w[c] += w
            cell_n[c] += 1

    def weights_for(tk: list[str]) -> list[float]:
        assert strata is not None
        if not post:
            return [strata[t][1] for t in tk]
        m = collections.Counter(strata[t][0] for t in tk)
        return [cell_w[strata[t][0]] / m[strata[t][0]] for t in tk]

    def stats(tk: list[str], vals: list[float], s: int) -> dict[str, float | int]:
        if strata is None:
            return _stats(vals, boot, s)
        return _wstats(vals, [strata[t][0] for t in tk], weights_for(tk), boot, s)

    def wmean(tk: list[str], vals: list[float]) -> float:
        if not vals:
            return NAN
        if strata is None:
            return statistics.fmean(vals)
        ws = weights_for(tk)
        return math.fsum(w * v for w, v in zip(ws, vals)) / math.fsum(ws)

    def pair_tasks(d: dict[str, dict[str, Any]], keep: Callable[[str], bool]) -> list[str]:
        base = sorted(set(d) & set(ctrl)) if ctrl else sorted(d)
        return [t for t in base if keep(t)]

    terms = [t for r in range(1, max_order + 1) for t in itertools.combinations(factors, r)]
    on_of = {name: set(a.get("on", [])) for name, a in arms.items()}
    present = [name for name in arms if data.get(name)]
    pattern = {term: tuple(_sign(term, on_of[a]) for a in present) for term in terms}
    key_of = {term: "x".join(term) for term in terms}
    aliases = {
        key_of[t]: sorted(key_of[u] for u in terms if u != t and pattern[u] == pattern[t]) for t in terms
    }
    unestimable = [key_of[t] for t in terms if len(set(pattern[t])) < 2]

    def contrast(term: tuple[str, ...], t: str, v: str) -> float:
        if design == "full":
            s = 0.0
            for name, on in on_of.items():
                s += _sign(term, on) * float(data[name][t][v])
            return s / (2 ** (k - 1))
        plus = [float(data[a][t][v]) for a in arms if _sign(term, on_of[a]) > 0]
        minus = [float(data[a][t][v]) for a in arms if _sign(term, on_of[a]) < 0]
        return statistics.fmean(plus) - statistics.fmean(minus)

    def arms_on(keep: Callable[[str], bool]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, d in data.items():
            if not d:
                continue
            tk = pair_tasks(d, keep)
            mean_t = wmean(tk, [float(d[t]["T"]) for t in tk])
            row: dict[str, Any] = {
                "n_tasks": len(tk),
                "reps": sorted({int(d[t]["n"]) for t in tk}),
                "rate": wmean(tk, [float(d[t]["y"]) for t in tk]),
                "mean_T": mean_t,
                "H_central": (startup_s + nrun * mean_t) / 3600.0,
            }
            for m in metrics:
                mt = [t for t in tk if d[t][m] is not None]
                row[m] = wmean(mt, [float(d[t][m]) for t in mt]) if mt else None
            out[name] = row
        return out

    def effects_on(tk: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if not (complete and tk):
            return out
        for term in terms:
            if key_of[term] in unestimable:
                continue
            dy = [contrast(term, t, "y") for t in tk]
            dt = [contrast(term, t, "T") for t in tk]
            ry = stats(tk, dy, seed)
            rt = stats(tk, dt, seed + 1)
            out[key_of[term]] = {
                "rate": ry,
                "board_tasks": float(ry["mean"]) * bf * bt,
                "board_tasks_se": float(ry["se"]) * bf * bt,
                "H_hours": float(rt["mean"]) * nrun / 3600.0,
                "H_hours_se": float(rt["se"]) * nrun / 3600.0,
            }
        return out

    def vs_control_on(keep: Callable[[str], bool]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if not ctrl:
            return out
        for name, d in data.items():
            if name == "control" or not d:
                continue
            tk = pair_tasks(d, keep)
            dy = [float(d[t]["y"]) - float(ctrl[t]["y"]) for t in tk]
            dt = [float(d[t]["T"]) - float(ctrl[t]["T"]) for t in tk]
            ry = stats(tk, dy, seed + 2)
            rt = stats(tk, dt, seed + 3)
            out[name] = {
                "rate": ry,
                "board_tasks": float(ry["mean"]) * bf * bt,
                "board_tasks_se": float(ry["se"]) * bf * bt,
                "H_hours": float(rt["mean"]) * nrun / 3600.0,
                "H_hours_se": float(rt["se"]) * nrun / 3600.0,
                "tasks_better": sum(1 for v in dy if v > 0),
                "tasks_worse": sum(1 for v in dy if v < 0),
            }
        return out

    rep: dict[str, Any] = {
        "name": str(spec.get("name", "")),
        "factors": factors,
        "design": design,
        "max_order": max_order,
        "complete_design": complete,
        "n_tasks": len(tasks),
        "missing_arms": missing_arms,
        "weighted": strata is not None,
        "weights": ("post" if post else "panel") if strata is not None else None,
        "strata_file": str(sdef["file"]) if sdef else None,
        "unweighted_tasks": len(unweighted),
        "unweighted_task_ids": unweighted[:20],
        "duplicate_units": duplicate_units,
        "cells": [],
        "arms": arms_on(in_panel),
        "effects": effects_on(tasks),
        "vs_control": vs_control_on(in_panel),
        "aliases": aliases,
        "unestimable": unestimable,
        "subsets": {},
    }

    if strata is not None:
        paired = collections.Counter(strata[t][0] for t in tasks)
        rep["cells"] = [
            {
                "set": c[0],
                "stratum": c[1],
                "panel_tasks": cell_n[c],
                "panel_weight": cell_w[c],
                "paired_tasks": paired.get(c, 0),
            }
            for c in sorted(cell_n)
        ]

    for sname, filt in subsets.items():
        assert strata is not None
        sets = _as_str_list(filt.get("set"))
        strs = _as_str_list(filt.get("stratum"))
        strata_map = strata

        def _make_keep(
            allowed_sets: list[str] | None,
            allowed_strata: list[str] | None,
            table: dict[str, tuple[tuple[str, str], float]],
        ) -> Callable[[str], bool]:
            def _keep(task_id: str) -> bool:
                if task_id not in table:
                    return False
                (s, st), _ = table[task_id]
                return (allowed_sets is None or s in allowed_sets) and (
                    allowed_strata is None or st in allowed_strata
                )

            return _keep

        keep_fn = _make_keep(sets, strs, strata_map)
        stk = [t for t in tasks if keep_fn(t)]
        rep["subsets"][sname] = {
            "filter": {"set": sets, "stratum": strs},
            "n_tasks": len(stk),
            "arms": arms_on(keep_fn),
            "effects": effects_on(stk),
            "vs_control": vs_control_on(keep_fn),
        }

    return rep


def _arm_table(arms: dict[str, dict[str, Any]], metrics: list[str]) -> list[str]:
    header = "| Arm | tasks | replicates | rate | mean T (s) | H central |"
    sep = "|---|---|---|---|---|---|"
    if metrics:
        header += " " + " | ".join(metrics) + " |"
        sep += "---|" * len(metrics)
    lines = [header, sep]
    for name, a in arms.items():
        base = (
            f"| {name} | {a['n_tasks']} | {a['reps']} | {100 * a['rate']:.1f}% | "
            f"{a['mean_T']:.1f} | {a['H_central']:.2f} |"
        )
        if metrics:
            ms = " | ".join("-" if a.get(m) is None else f"{a[m]:.2f}" for m in metrics)
            base += f" {ms} |"
        lines.append(base)
    return lines


def _effect_table(effects: dict[str, dict[str, Any]], aliases: dict[str, list[str]] | None) -> list[str]:
    al = aliases is not None
    lines = [
        "| Term | rate effect (pts) | SE | 95% boot | board tasks | SE | dH (h) | SE |"
        + (" aliased with |" if al else ""),
        "|---|---|---|---|---|---|---|---|" + ("---|" if al else ""),
    ]
    for key, e in effects.items():
        r = e["rate"]
        row = (
            f"| {key} | {100 * r['mean']:+.2f} | {100 * r['se']:.2f} | "
            f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | "
            f"{e['board_tasks']:+.2f} | {e['board_tasks_se']:.2f} | "
            f"{e['H_hours']:+.2f} | {e['H_hours_se']:.2f} |"
        )
        if al and aliases is not None:
            row += f" {', '.join(aliases.get(key, [])) or '-'} |"
        lines.append(row)
    return lines


def to_markdown(rep: dict[str, Any], metrics: list[str]) -> str:
    """Format an analyse() result dictionary into a compact Markdown report."""
    frac = rep.get("design", "full") == "fractional"
    lines = [
        f"# Factorial analysis: {rep['name']}",
        "",
        f"Factors: {', '.join(rep['factors'])}. Design: {rep['design']}. "
        f"Paired tasks: {rep['n_tasks']}. Complete: {'yes' if rep['complete_design'] else 'no'}.",
        "",
        "## Arms",
        "",
        *_arm_table(rep["arms"], metrics),
    ]
    if rep["effects"]:
        lines += [
            "",
            "## Effects",
            "",
            *_effect_table(rep["effects"], rep.get("aliases") if frac else None),
        ]
    return "\n".join(lines) + "\n"
