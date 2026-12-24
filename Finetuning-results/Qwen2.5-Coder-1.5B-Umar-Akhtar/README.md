# Qwen2.5-Coder-1.5B — Umar Akhtar

Pilot validation study on MegaBit Trajectories.

Contributed by **Umar Akhtar**.

## Results

The test set has 6 `quarantine` tasks. Scoring passes when `pytest -q` exits
with code 0 and no test files were changed.

| Task | Base | Tuned | pytest code (base / tuned) | Code diff |
|---|---|---|---|---:|
| `1d47fe41d7c98207` | fail, 10 turns | fail, 1 turn | 1 / 1 | 0 |
| `30f1260c8e387714` | fail, 10 turns | fail, 1 turn | 1 / 1 | 0 |
| `47f552c39ae342da` | fail, 10 turns | fail, 10 turns | 1 / 1 | 0 |
| `490a433138e1fe8e` | fail, 10 turns | fail, 1 turn | 5 / 5 | 0 |
| `92eeee01d17788f6` | fail, 10 turns | fail, 10 turns | 1 / 1 | 0 |
| `966101f98864fafa` | pass, 7 turns | pass, 10 turns | 0 / 0 | 0 |
| **Total** | **1/6 (16.7%)** | **1/6 (16.7%)** | | |

Both models pass `966101f98864fafa`. The total delta is 0 tasks.

## Setup

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` (4-bit for local eval) |
| Training data | 68 train episodes (`cpt` + `sft`), 964 windows of 2,048 tokens (~1.92M tokens), 1 epoch |
| Fine-tuning | LoRA rank 16, alpha 32, dropout 0.05, all attention and MLP projections, fp16 on a free Colab T4, lr 1e-4 |
| Adapter | Saved as PEFT and converted to an MLX adapter |
| Eval tasks | 6 `quarantine` tasks at the base commit with the target test diff seeded |
| Eval harness | Local MLX agent harness, 8 dataset tools, test files locked, max 10 turns per task |
| Generation | 384 new tokens per turn, 3,072-token prompt budget |
| Scoring | `pytest -q` exit code 0 and no test files modified |

## Files

- `README.md` — this summary.
- `REPORT.md` — original contributed report.
- `results.json` — machine-readable per-task results and totals.
- `eval/results/base/` — base-model run outputs.
- `eval/results/tuned/` — fine-tuned-model run outputs.
