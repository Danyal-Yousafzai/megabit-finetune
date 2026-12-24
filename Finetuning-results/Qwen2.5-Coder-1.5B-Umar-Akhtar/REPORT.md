# Megabit Trajectories — Pilot Validation Results

**Date:** 2026-12-23
**Goal:** Sanity-check whether `megabit-trajectories` can be used for fine-tuning and evaluation by training a small coding model on its train splits and testing on its quarantine tasks.

## Setup

- **Dataset:** `Sumama-Jameel/megabit-trajectories`, full repo (76 episodes; `verify.py` passes 76/76).
- **Train split:** All 68 `cpt` + `sft` episodes rendered with the Qwen tool chat template, sliced into 964 windows of 2048 tokens (~1.92M tokens), one pass.
- **Model:** `Qwen2.5-Coder-1.5B-Instruct` (4-bit for local eval).
- **Fine-tuning:** LoRA (r=16, alpha=32, dropout=0.05, all attention + MLP projections), fp16 on a free Colab Tesla T4, lr 1e-4, 1 epoch, saved as PEFT and converted to MLX adapter.
- **Eval:** 6 `quarantine` tasks reconstructed at the base commit with the target-commit test diff seeded. Local MLX agent harness with the dataset's 8 tools (`read`, `glob`, `grep`, `edit`, `write`, `bash`, `todo_write`, `todoread`), test files locked, max 10 turns/task, 384 new tokens/turn, 3072-token prompt budget.
- **Scoring:** `pytest -q` exit code 0 and no test files modified.

## Results

| Task | Base pass | Base turns | Tuned pass | Tuned turns | Code diff (both) |
|---|---|---|---|---|---|
| `1d47fe41d7c98207` | fail | 10 | fail | 1 | 0 |
| `30f1260c8e387714` | fail | 10 | fail | 1 | 0 |
| `47f552c39ae342da` | fail | 10 | fail | 10 | 0 |
| `490a433138e1fe8e` | fail (`pytest_code=5`) | 10 | fail (`pytest_code=5`) | 1 | 0 |
| `92eeee01d17788f6` | fail | 10 | fail | 10 | 0 |
| `966101f98864fafa` | pass | 7 | pass | 10 | 0 |
| **Total** | **1 / 6 (16.7%)** | | **1 / 6 (16.7%)** | | |

**Delta: 0 tasks.** Both models passed only `966101f98864fafa`, and that task already passes all 7 tests on the unmodified base commit (test-only target diff). Neither model edited a single file in any of the 12 runs (`diff_len=0`).

On the 4 genuine click tasks that fail at baseline: **base 0/4, tuned 0/4**. `490a433138e1fe8e` fails test collection (`no tests ran`, rc=5) due to an old environment/network-dependent httpbin test and is not informative as a pass/fail task in this harness.

## Qualitative observations

- **Base:** usually emits fenced JSON instead of `<tool_call>` (parsed via fallback); gets stuck repeating placeholder commands such as `read path/to/your/file` for 10 turns.
- **Tuned:** on 2 tasks immediately replies "Done" in one turn without any edits; on others loops on repeated `read`/`glob` calls with malformed output (`<lemma`, `<LM`, stray Chinese tokens). One epoch of plain next-token LoRA on full transcripts appears to have degraded tool-call behavior rather than improved it.

## Caveats

- **Tiny, non-discriminative eval:** n=6; 1 task passes at baseline regardless, 1 task has a broken test setup. Only 4 tasks actually measure a code change, so no statistical conclusion is possible.
- **Training is minimal:** 1 epoch, 964 windows, 1.5B model, all tokens including tool outputs trained as LM loss. A better setup (more epochs/cleaner masking, larger context, more eval tasks) could behave differently.
- **Wall-clock timings** in `eval/results/*/*.json` are inflated by the Mac sleeping mid-run (e.g., hours for a single turn); they do not reflect inference speed. Active generation was ~10–40s/turn.
- **Data provenance/licensing:** generator models in the dataset include `deepseek-v4.1-flash:free` (41), `stealth/space-bunny-alpha` (34), and `codestral-latest` (1); check terms/licensing before redistributing or publishing.
- **Cleaned zip warning:** the 5-episode cleaned archive strips failed commands and recovery; the full repo is the better training source because it retains failures/recovery.

## Bottom line

This pilot **does not show a fine-tuning improvement**: base and tuned both score 1/6, and the only pass is a baseline-passing test-only task. It does confirm the dataset verifies and that quarantine tasks can be reconstructed and run end-to-end, but the eval set needs harder, genuinely failing tasks (and the httpie task needs an environment fix) before it can validate model changes.

## Files

- Base results: `eval/results/base/`
- Tuned results: `eval/results/tuned/`
- Harness: `agent_harness.py`, `run_eval.py`
- Training notebook: `Megabit_Train_Colab.ipynb`
- Adapter: `adapters_colab/`
