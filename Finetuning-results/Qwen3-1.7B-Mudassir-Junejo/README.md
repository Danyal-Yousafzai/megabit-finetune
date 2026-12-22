# Qwen3-1.7B — Mudassir Junejo

Before and after LoRA fine-tune study on
[megabit-trajectories](https://huggingface.co/datasets/Sumama-Jameel/megabit-trajectories).

Contributed by **Mudassir Junejo** — Software Engineer @ Intrapreneur | Agentic
AI | LLMOps | BS AI'27.

## Results

Matched before and after generations on 25 turns from 8 episodes:

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| `valid` | 22/25 (88.0%) | 25/25 (100.0%) | +3 (+12.0 pts) |
| `name` | 5/25 (20.0%) | 19/25 (76.0%) | +14 (+56.0 pts) |
| `schema` | 22/25 (88.0%) | 25/25 (100.0%) | +3 (+12.0 pts) |
| `exact` | 0/25 (0.0%) | 2/25 (8.0%) | +2 (+8.0 pts) |

The before and after files match one-for-one on task, turn, reference tool, and
reference arguments.

## Corpus

MegaBit Trajectories v1 has:

| Item | Value |
|---|---|
| Episodes | 76 |
| Messages | 4,877 |
| Tool calls in samples | 2,669 |
| Tool calls in raw logs | 2,994 |
| Repositories | 6: `attrs`, `cli`, `click`, `libuv`, `packaging`, `tenacity` |
| Tools | 8: `read`, `glob`, `grep`, `edit`, `write`, `bash`, `todo_write`, `todoread` |

Splits:

| Tier | Episodes | Use |
|---|---:|---|
| `cpt` | 66 | continued pretraining |
| `sft` | 2 | supervised training |
| `research` | 2 | study |
| `quarantine` | 6 | kept out of training |

## Evaluation set

The test uses all 8 episodes that the corpus keeps out of training:

| Tier | Episode | Repository |
|---|---|---|
| `research` | `21721c8be6eec2d5` | `attrs` |
| `research` | `4f8401a368bba994` | `click` |
| `quarantine` | `1d47fe41d7c98207` | `click` |
| `quarantine` | `30f1260c8e387714` | `click` |
| `quarantine` | `47f552c39ae342da` | `click` |
| `quarantine` | `490a433138e1fe8e` | `cli` |
| `quarantine` | `92eeee01d17788f6` | `click` |
| `quarantine` | `966101f98864fafa` | `click` |

Together these episodes have 652 messages, 291 assistant turns, and 353 tool
calls. The repositories are 6 `click`, 1 `attrs`, and 1 `cli`.

The study scores 25 assistant turns. `turn` is the 1-based message position in
the episode sample, from 2 to 19. For each turn, `ref_name` and `ref_args` are
the first recorded tool call in that assistant turn.

## Setup

| | |
|---|---|
| Base model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` |
| Adaptation | LoRA rank 16, alpha 32, dropout 0, PEFT 0.22.0 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Evaluation | 8 episodes, 25 turns |
| Metrics | `valid`, `name`, `schema`, `exact` from the generation logs |

## Files

- `README.md` — this summary.
- `results.json` — machine-readable counts and deltas.
- `generations_before.jsonl` — base-model generations and scores (25 rows).
- `generations_after.jsonl` — fine-tuned generations and scores (25 rows).
- `adapter/` — adapter config, tokenizer, chat template, and weight checksum.
