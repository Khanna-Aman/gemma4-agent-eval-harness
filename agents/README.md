# Declarative Gemma 4 Agent Configurations

Five competition agent bundles illustrating the controlled ablation progression and static validation rules. Every bundle is YAML + Markdown prompt configuration for the Kaggle Gemma 4 ADK harness (zero competition data or weights included).

| Folder | Model | Budget (`calls / min`) | Thinking | Static Guard (`g4harness validate`) | Empirical Outcome |
|---|---|---:|---:|---|---|
| `s01_bf5_t1` | 31B | `28 / 8` | `4096` | Fails Check 6 (`get_code_subgraph` array-arg tool retained to mirror public BF5) | Calibration anchor (`0.15 pub / 0.15 priv`; selected pick) |
| `s02_e4b_cf_t0` | E4B | `28 / 8` | `0` | Pass (9/9) | Small-model baseline (`11.5%` dev117, `13.9%` Gym359; unsubmitted after SVD null) |
| `s03_r2_p2` | 31B | `36 / 8` | `1024` | Pass (9/9) | Round-2 winner (`+5.0 pts` Gym, `+6.0 pts` dev vs BF5; `0.13 pub / 0.10-0.13 priv`; selected pick) |
| `s04_x1_heredoc` | 31B | `36 / 8` | `1024` | Pass (9/9; `envfix` skill stripped here) | Negative-result study: replacing `edit_file` with heredoc `run_command` scored `-2.02 +/- 1.08 pts` in Round 3 (`0.15 pub / 0.13 priv`) |
| `s08_p2t2` | 31B | `36 / 8` | `2048` | Pass (9/9) | OOD-148 leader (`53.0%`, `+4.7 +/- 2.2 pts` vs BF5; `0.15 pub / 0.15 priv`) |

Run `g4harness validate agents/<bundle>` to inspect all 9 static checks as JSON.
