# Qwen3-1.7B — Uzain Ahmed

Full fine-tune study of `Qwen/Qwen3-1.7B` on MegaBit coding-agent sessions.

Report date: Dec 10, 2026. Contributed by **Uzain Ahmed**.

## Results

The test set has 6 held-out episodes and 39 turns where the recorded agent
called a tool. Each model got the real context up to that point and generated
the next turn (greedy, 384 new tokens).

| Run | Base model | Eval loss | Proper `<tool_call>` | Any tool call | Same tool as reference | Empty turns |
|---|---|---:|---:|---:|---:|---:|
| v3 fine-tuned | `Qwen/Qwen3-1.7B` | 0.86 | 90% | 92% | 59% | 0 |
| base | `Qwen/Qwen3-1.7B` | 2.20 | 3% | 3% | 3% | 0 |
| v2 fine-tuned | `Qwen/Qwen2.5-Coder-1.5B` | 0.86 | 8% | 59% | 38% | 0 |
| base | `Qwen/Qwen2.5-Coder-1.5B` | 1.60 | 0% | 28% | 13% | 2 |
| v1 fine-tuned | `Qwen/Qwen2.5-Coder-1.5B` | 0.88 | 0% | 0% | 0% | 4 |

Each model is compared with the base model for its own tokenizer template.

## Setup

| | |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` (1.72B parameters) |
| Training | Full fine-tune, 2 epochs, learning rate 1e-5 cosine, 8 windows per step |
| Precision | fp16 with fp32 master weights |
| Data | 68 of 71 episodes kept after filtering; 6 episodes held out for evaluation |
| Merging | 436 text-only narration turns merged into the tool-call turn after them |
| Windows | 8,192 tokens; 356 train windows, 2.59M tokens |
| Loss mask | Assistant turns only, about 262k tokens |
| Hardware | Kaggle 2× T4 (16 GB each), DeepSpeed ZeRO-2, paged 8-bit AdamW, peak about 13 GB of 14.56 GB per GPU |
| Evaluation | Base and fine-tuned run on the same prompts, one process per model |

## Sources

- Model and results: https://huggingface.co/uzainahmed/qwen3-1.7b-megabit
- Code, notebooks, and run log: https://github.com/uzainmalik123/megabit-finetune
- Dataset: https://huggingface.co/datasets/Sumama-Jameel/megabit-trajectories
- Base model: https://huggingface.co/Qwen/Qwen3-1.7B

## Files

- `README.md` — this summary.
- `results.json` — machine-readable table of the results above.
- `report.pdf` — original contributed report.
