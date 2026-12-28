# gemma4-agent-eval-harness

[![CI](https://github.com/Khanna-Aman/gemma4-agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Khanna-Aman/gemma4-agent-eval-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2A6F7F.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-334155.svg)](./pyproject.toml)

Scorer-faithful evaluation harness, virtual 4xL4 clock, 11-class failure taxonomy, paired factorial analyzer, and pre-submission static guard built for the completed **Google Gemma 4 Developer Agent** Kaggle competition (ended 2 Dec 2026 UTC).

> **Honest Competition Context:** Final score was **0.15 Public / 0.15 Private**, finalized at **Private #2,401 / 7,139** (top 33.6% on 28 Dec 2026; #2,402 / 7,142 at the 5 Dec lock, up 1,938 places from Public #4,340; selected picks `s01` + `s03`; `s08` also scored `0.15 / 0.15`), well behind the top of the leaderboard (`0.22-0.34`, bronze cutoff `#714` in the `0.17` tie block). This repository is published as an AI/ML systems engineering case study documenting the evaluation infrastructure, trace diagnostics, and **14,294 paired evaluation units** across four experimental rounds, including negative results on prompt rewrites, heredoc editing, SVD adapters, and LoRA fine-tuning.

---

## Key Diagnostics & Empirical Progression

![Gemma 4 31B Failure Taxonomy, Edit-Refusal Spiral & 4xL4 Wall-Clock Budget](docs/assets/failure_taxonomy_and_clock.png)

![Paired Factorial Effects Across 14,294 Evaluation Units & Benchmark-to-Leaderboard Transfer](docs/assets/factorial_and_transfer_gap.png)

---

## What Is Inside (`src/g4harness/`)

| Module | Responsibility | Key Invariant / Calibration |
|---|---|---|
| [`clock.py`](src/g4harness/clock.py) | Virtual scorer clock (`ScorerClock`) enforcing Kaggle 4xL4 task time caps on faster A100 GPUs | Freezes virtual time during model calls, charges projected 4xL4 latency serially; Gate G6 matched Kaggle 4xL4 at `268s` vs `275s` (Spearman `r = 0.71`) |
| [`projection.py`](src/g4harness/projection.py) | Pure-stdlib 4xL4 time model (`tm5-2026-11-19b`) and 120-task 12-hour gate | `29.3 ms/tok` decode (31B), `22.0 s` compaction floor, `1.18x` LoRA factor, seeded 20k bootstrap for `P(run > 12h)` |
| [`taxonomy.py`](src/g4harness/taxonomy.py) | Deterministic 11-class failure classifier and conditional edit-refusal spiral meter | Validated on 468 31B runs (`15/18` tuning, `8/8` grouped blind holdout); exposed `5% -> 83% -> 95%` consecutive `edit_file` refusal loop |
| [`factorial.py`](src/g4harness/factorial.py) | Full `2^k` and fractional `2^(k-1)` Resolution-IV paired-by-task analyzer | Post-stratified cell weighting, automatic alias-chain detection, and seeded within-stratum bootstrap 95% CIs |
| [`validator.py`](src/g4harness/validator.py) | 9-check pre-upload static guard (`g4harness validate`) | Blocks vLLM-freezing array-arg tools (`get_code_subgraph`, `run_skill_script`), illegal prompt braces, zip dir entries, bad budgets/adapters |
| [`agents/`](agents/README.md) | 5 declarative YAML + prompt bundles (`s01`, `s02`, `s03/P2`, `s04/X1`, `s08/p2t2`) | Zero competition datasets, raw task snapshots, or model weights committed |

Full system diagrams, statistical derivations, and cluster sandbox details live in [docs/architecture.md](docs/architecture.md).

---

## Audited Experiment & Submission Ledger

All figures below come directly from [data/experiments.json](data/experiments.json) and Kaggle API logs (zero unmeasured estimates).

| Campaign / Submission | Units | Finding / Metric | Decision |
|---|---:|---|---|
| **G6/G7 Calibration (`bf5` vs `s01`)** | 468 | NSCC virtual `268s` vs Kaggle `275s` (`r = 0.71`); `T = 0.2` vs `T = 1.0` null (`-0.4 +/- 2.5 pts`) | Virtual clock validated; `s01` scored **`0.15` pub / `0.15` priv** |
| **Round 1 (31B `2^3` Gym-359)** | 3,590 | `36` tool calls (`+2.30 +/- 0.89 pts`, `+0.75h`); edit-loop escape rule halved edit failures (`-0.25h`) | Adopted into Round-2 base `P2` |
| **Round 1 + SVD (E4B small model)** | 2,520 | Prompt levers null; SVD copy-fix repaired isolated words (`48/48`) but **`+0.00 +/- 2.44 pts`** on Gym (`+0.60h`) | Closed E4B track; allocated both picks to 31B |
| **Round 2 (31B `2^(4-1)` Panel-385)** | 3,080 | `P2` led at `48.1%` (`9.27h`): `+5.0 +/- 1.5 pts` (Gym) and `+6.0 +/- 2.3 pts` (dev) vs `bf5` | Submitted `s03/s05/s07`: `0.13-0.15` pub, **`0.10-0.13` priv** |
| **Round 3 (31B `2^(4-1)` Panel-260)** | 2,392 | Heredoc-only edits (`X`) scored **`-2.02 +/- 1.08 pts`** despite `320/320` synthetic stress-test pass | Rejected `X`; `s04` (`0.15 / 0.13`) confirmed no gain |
| **OOD-148 Wave 1 (110 unseen repos)** | 1,480 | `P2` lead over `bf5` shrank to `+1.7 +/- 2.4 pts`; `p2t2` (`tb=2048`) led at `53.0%` (`9.16h`) | Submitted `s08` (`p2t2`): **`0.15` pub / `0.15` priv** |
| **Gate 4 (31B LoRA vs `p2t2`)** | 764 | LoRA regressed **`-4.05 +/- 3.16 pts`** on OOD-74 and **`-8.97 +/- 2.24 pts`** on Dev-117 (`+1.43-1.65h`) | Rejected (`NO SLOT`); base weights outperformed adapter |

**Core Systems Takeaway:** On public dev and git-history repos, local resolve rates (`38-53%`) run roughly 2-3x above the hidden private-repo leaderboard (`10-15%`). About two-thirds of local prompt/budget gains evaporated on unseen repositories, and single-draw leaderboard noise (`SD ~ 1.6 / 58` tasks) swamped sub-2-point improvements.

---

## Quickstart & Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,charts]"

# Run the deterministic test suite (0 skipped, no GPU or competition data required)
pytest

# Static lint & strict type checks
ruff check src/ tests/ scripts/
mypy src/

# Run the CLI on shipped agent bundles and the experiment ledger
g4harness validate agents/s03_r2_p2
g4harness validate agents/s08_p2t2
g4harness summary

# Regenerate both telemetry figures from data/experiments.json
python scripts/generate_charts.py --ledger data/experiments.json --out-dir docs/assets
```

---

## Repository Structure

```text
src/g4harness/          # Portable Python 3.11+ package (clock, projection, taxonomy, factorial, validator, CLI)
agents/                 # 5 declarative Gemma 4 agent bundles (s01, s02, s03/P2, s04/X1, s08/p2t2)
data/experiments.json   # Single-source audited ledger across 14,294 evaluation units and 7 LB runs
scripts/                # Deterministic Matplotlib telemetry chart generator
tests/                  # 36 deterministic pytest checks (0 skipped, no GPU required)
docs/                   # System architecture deep dive (architecture.md) and embedded PNG figures
```

## License & Scope

Released under the [MIT License](LICENSE). Competition task datasets, private repository snapshots, model weights, and third-party wheelhouses are intentionally excluded.
