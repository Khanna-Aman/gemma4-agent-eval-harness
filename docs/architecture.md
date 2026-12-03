# System Architecture & Empirical Post-Mortem

This document explains the evaluation harness architecture built to iterate on **Google Gemma 4 Developer Agent** (Kaggle, ended 2 Dec 2026 UTC) using offline university HPC GPUs (4xA100-40GB) while faithfully reproducing Kaggle's serial 4xL4 scorer dynamics.

---

## 1. End-to-End Evaluation Pipeline

```mermaid
flowchart LR
    B["Declarative Agent Bundle\n(agent.yaml, eval_config, prompt)"] --> V["Static Guard\n(g4harness.validator: 9 checks)"]
    V --> S["Offline Sandbox & vLLM 0.19.1\n(Apptainer + clean-venv hooks)"]
    S --> C["Virtual 4xL4 Scorer Clock\n(g4harness.clock + projection)"]
    C --> T["ATIF Trace & Tool Logs\n(calls, tokens, compactions, patches)"]
    T --> X["11-Class Failure Taxonomy\n(g4harness.taxonomy)"]
    T --> F["Paired Factorial Engine\n(g4harness.factorial)"]
    C --> G["12-Hour Run Gate\n(central <= 10.0h, P > 12h)"]
```

### Why a Scorer-Faithful Harness Was Necessary
Running stock local evaluations on the 4 public competition repositories produced two systematic distortions:
1. **Hardware speed bias:** An A100-SXM4 decodes ~1.4x faster than Kaggle's 4xL4 TP4 scorer, so wall-clock caps (`max_time_minutes: 8`) rarely triggered locally even on configurations that would time out and score zero on the 12-hour Kaggle scorer.
2. **Environment mismatch:** In a bare sandbox, only 52 of 129 reference patches passed; clean per-task virtual environments with verified PyPI wheels brought reference pass rates to 119/129 (with 8 remaining failures solely from offline `requests` connect-timeout tests and 2 contradictory test suites, yielding 117 sound dev tasks).

---

## 2. Virtual Scorer Clock & 4xL4 Time Projection (`clock.py`, `projection.py`)

### Latency Model (`tm5-2026-11-19b`)
Calibrated on `n = 185` uncapped Kaggle 4xL4 serial 31B runs, each task's agent-clock seconds decompose as:

$$A = c_0 + c_{\text{call}} \cdot N_{\text{calls}} + \beta \cdot N_{\text{completion}} + c_{\text{comp}} \cdot N_{\text{compactions}} + T_{\text{tools}}$$

- **31B coefficients:** $c_0 = 3.0\,\text{s}$, $c_{\text{call}} = 0.30\,\text{s}$, $\beta = 0.0293\,\text{s/token}$ (thinking tokens included), $c_{\text{comp}} = 22.0\,\text{s}$, LoRA multiplier $1.18\times$.
- **Compaction summary floor:** Because ADK compaction summaries inherit thinking settings without an output cap, each summary request is charged $\max(c_{\text{comp}}, c_{\text{call}} + \beta \cdot N_{\text{summary\_tokens}})$ so runaway summaries never under-report cost.
- **Full-run projection:** Over $N = 120$ hidden tasks with startup budget $S = 1200\,\text{s}$ and per-task teardown overhead $O$ ($10\,\text{s}$ central, $30\,\text{s}$ conservative with hidden-difficulty factor $k = 1.1$):

$$H = \frac{S + N \cdot k \cdot \overline{(O + A_i)}}{3600}$$

Submissions required central $H \le 10.0\,\text{h}$ (`go`) or $\le 10.5\,\text{h}$ with explicit review (`risky`), plus seeded 20,000-draw bootstrap checks for $P(H > 12\,\text{h})$.

### Virtual Clock Enforcement (`ScorerClock`)
During execution, `ScorerClock` wraps `asyncio.Timeout`:
- On `call_begin()`, virtual elapsed time is frozen at $v_0$ and the real `asyncio.Timeout` is suspended.
- Concurrent calls accumulate charges serially so parallel tool/model calls cannot under-count 4xL4 latency.
- On `call_end(charge)`, the real busy interval is replaced with the projected 4xL4 `charge`. If $v_0 + \text{charge}$ crosses the virtual deadline, the virtual clock clamps cleanly at the deadline and immediately schedules timeout cancellation.
- Exact accounting invariant checked in unit tests: `virtual == real - real_in_calls + total_charge + tool_extra + initial_offset`.

### Gate G6 Calibration Result
Tested against a 46-task Kaggle 4xL4 anchor (`Budget-Fit V5`):
- Mean agent time: **268 s** (NSCC virtual) vs **275 s** (Kaggle 4xL4).
- Mean model calls: **24.4** vs **25.0**.
- Resolved tasks: **16 and 17 / 46** (two replicates) vs **18 / 46**.
- Per-task time rank correlation: **Spearman r = 0.71**.

---

## 3. 11-Class Failure Taxonomy & The Edit-Refusal Spiral (`taxonomy.py`)

Across 468 pooled baseline 31B runs (`bf5` at `T = 0.2` and `s01` at `T = 1.0`, `top_k = 64`), 177 units resolved and 291 failed. Applying the first-match deterministic classifier in `taxonomy.py` (verified against blind human trace audits: `15/18` tuning, `6/8` strict holdout, `8/8` grouped holdout):

1. **Wrong fix in the right file dominates (52.6% of failures):** 106 wrong fixes (36.4%), 37 pytest collection errors (12.7%), and 10 pass-to-pass regressions (3.4%).
2. **Budget caps bind on 47% of all units:** 50 units hit a cap before making any gold edit (17.2%) and 22 edited the gold file only at calls 26-28 (7.6%). Within the same task (Mantel-Haenszel risk difference), hitting the 28-call cap was the single strongest causal penalty (`-8.7 pts`, 95% CI `[-17.7, 0.0]`).
3. **The `edit_file` refusal loop:** Out of 1,580 `edit_file` calls, 481 (30.4%) were refused by ADK for missing mandatory parameters (267 missing `old_string`, 214 garbled argument keys). Because the tool schema orders arguments alphabetically (`filepath`, `new_string`, `old_string`), colons or quotes inside `new_string` caused the parser to split `old_string` into bogus parameter names.
   - First `edit_file` refusal rate: **5%**.
   - Conditional failure rate after 1 refusal: **83%**; after 2: **76%**; after 3+: **95%**.
   - By contrast, single-argument `run_command` had **0** missing-argument refusals across 4,784 calls.

---

## 4. Paired Factorial Design & Negative Results (`factorial.py`)

Because 62 of 117 dev tasks were never solved in 4 tries and 33 were always solved, unpaired comparisons are dominated by task difficulty variance. Every round therefore ran **paired by task** using `g4harness.factorial`:

- **Round 1 (31B `2^3` on 359 Git-History Gym tasks, 3,590 units):** Increasing tool budget `28 -> 36` calls gained `+2.30 +/- 0.89 pts` (`+0.75h`). Adding an edit-loop escape rule halved failed edits (`1.26 -> 0.60` per unit) and saved `-0.25h`. Combining these with `thinking_budget: 1024`, dropping array-arg graph tools, fast exit after `submit_patch`, and pinning the issue at the prompt tail produced **P2**.
- **Round 2 (31B `2^(4-1)` Resolution-IV on 385 stratified panel tasks, 3,080 units):** Generator `H = V * R * B`. None of the four candidate prompt/budget levers cleared the `+2 SE` adoption rule; `P2` remained the leader at `48.1%` (`9.27h` central), beating `bf5` by `+5.0 +/- 1.5 pts` on Gym and `+6.0 +/- 2.3 pts` on dev.
- **Round 3 (31B `2^(4-1)` Resolution-IV, 2,392 units, Negative Result):** Replacing `edit_file` completely with Python heredoc edits via `run_command` (Lever `X`) passed `320/320` synthetic stress tests and eliminated `edit_file` refusals, yet regressed real-task solve rate by **`-2.02 +/- 1.08 pts`** (95% CI `[-4.2, 0.0]`). Synthetic tool-format stress tests did not predict end-to-end coding performance.
- **E4B Small-Model Track & SVD Copy-Fix Adapter (2,520 units, Negative Result):** Round-1 prompt levers were null (`+0.79` / `-1.77` / `+0.79 pts`). A training-free rank-128 SVD LoRA targeting `per_layer_model_projection` repaired isolated word-copying glitches (`44/48 -> 48/48`) as claimed, yet produced **`+0.00 +/- 2.44 pts`** on 127 Gym tasks and `+1.28 +/- 1.66 pts` on dev117 while slowing A100 decode by ~2x (`+0.60-0.89h`).
- **31B LoRA Gate 4 (764 units, Negative Result):** Paired evaluation of a 31B LoRA adapter against `p2t2` regressed **`-4.05 +/- 3.16 pts`** on held-out OOD fold 0 (74 tasks) and **`-8.97 +/- 2.24 pts`** on Dev-117 while pushing central run hours above the `10.5h` limit (`10.56h` OOD, `11.30h` dev, cap-hit rate jumping `7.4% -> 35.8%`).

---

## 5. Unseen-Repo OOD Bench & Leaderboard Transfer Post-Mortem

To test generalization outside the 4 public dev repos, we assembled an offline unseen-repo benchmark (**OOD-148**: 148 control-verified tasks across 110 repositories, vetted against PyPI SHA-256 hashes and OSV advisories with zero malicious packages).

- On OOD-148 (`1,480` units), P2's `+5 to +6 pt` lead over `bf5` shrank by two-thirds to **`+1.7 +/- 2.4 pts`** (`50.0%` vs `48.3%`), while `p2t2` (`thinking_budget: 2048`) led at `53.0%` (`+4.7 +/- 2.2 pts` vs `bf5`, `47.2%` with repos weighted equally, `9.16h` central).
- On the live Kaggle leaderboard (~58 public / ~60 private hidden private-repo tasks), all seven of our 31B submissions landed between **8 and 9 of 58** (`0.13-0.15` Public LB) and **0.10-0.15** Private LB, with `s01` (`0.15 / 0.15`) and `s08` (`p2t2`, `0.15 / 0.15`) tying for our best private score.
- **Root Lesson:** Prompt and budget engineering reliably fixes mechanical waste (parser loops, runaway calls, timeout crashes), but once decode saturates 82-84% of the wall-clock budget, breaking past the ~15-17% private-repo plateau requires either stronger base reasoning or verified multi-attempt/training breakthroughs that stay inside the 12-hour throughput envelope.
