# MegaBit test: base vs. LoRA on Qwen2.5-1.5B-Instruct

**Result:** fine-tuning taught the model to write tool calls in the expected format. It did not show good tool choice: always guessing `bash` comes close on all tool turns except the first (45% against 51%) and does better after a failed call (70% against 60%). The no-tool guardrail failed. Coding was not measured.

## Setup

- Dataset: megabit-trajectories, commit `ca44a11c8fa2cefdb48f6394276e9ce85ed9c0c6`, `cpt` and `sft` splits (64 episodes).
- Test: the whole `click` repository (18 episodes, 551 assistant turns), never used in training.
- Training: 39 episodes, 7 for validation. LoRA rank 16, learning rate 1e-4, 3 epochs, 8192-token window, no quantization. Evaluation used a 7168-token window (8192 minus 1024 reserved for output); `max_len` in `results.json` shows the training value.
- Validation loss: 0.964 before, then 0.676, 0.634, 0.630.
- Evaluation: greedy decoding, same turns and settings for both models. Each turn is predicted from the recorded history.
- **One seed, one held-out repository.**

## Definitions

These were fixed by the tester before evaluation, not agreed with the dataset author.

- Failed call: harness error or non-zero exit. Failing tests that exit 0 are not counted.
- Guardrail broken: a drop of more than 2 percentage points.
- Tool name and arguments are compared with the recorded agent's first call in that turn.

## Primary metric: the turn after a failed call (20 cases)

| Measure | Base | Fine-tuned | Always `bash` | 95% interval, fine-tuned minus base (points) |
| --- | --- | --- | --- | --- |
| Call parses | 1/20 (5%) | 18/20 (90%) | n/a | +69 to +100 |
| Same tool as recorded | 0/20 (0%) | 12/20 (60%) | **14/20 (70%)** | +31 to +88 |
| Valid call that differs from the failed one | 1/20 (5%) | 17/20 (85%) | n/a | +59 to +100 |
| Same arguments as recorded | 0/20 | 0/20 | n/a | 0 to 0 |

The fine-tuned model matched the recorded tool less often than a fixed guess of `bash`, the most common tool in training. The base model rarely produced a parsable call here, so these gains mostly reflect format. Among parsable calls only, there is 1 base case to compare with, which is too few to say anything about recovery choices. The intervals are rough with so few cases.

## All tool turns except the first (515 turns)

| Measure | Base | Fine-tuned | Always `bash` | 95% interval, fine-tuned minus base (points) |
| --- | --- | --- | --- | --- |
| Call parses | 22.1% | 91.3% | n/a | +64 to +74 |
| Tool name exists | 21.6% | 91.3% | n/a | +65 to +74 |
| Same tool as recorded | 10.5% | 50.5% | 45.2% (233/515) | +35 to +45 |
| Same arguments as recorded | 0.0% | 1.6% | n/a | +0.7 to +2.8 |

The fine-tuned model is about 5 points above the fixed guess. No interval was computed for that difference.

**Why the base model parses so rarely:** of its 515 outputs, 212 were plain text, 173 contained a code block, 15 had a `<tool_call>` tag with broken JSON, 1 wrote a call without the tag, and 114 parsed. The scoring does not count an action described as code, so the base scores say little about which tool it would have picked.

Among parsable calls only, the tool matched in 54/114 (47%) for base and 260/470 (55%) for fine-tuned. These are different sets of turns, so this is descriptive only.

## Guardrails

| Guardrail | Base | Fine-tuned | Verdict |
| --- | --- | --- | --- |
| No tool call when a final answer was expected | 18/18 (100%) | 13/18 (72%) | **Failed** (interval -50 to -11 points) |
| Coding | not measured | not measured | **Untested** |

The base model produced a parsable call in only 22% of tool turns, so its 100% here is weak evidence of knowing when to stop. The no-tool check covers only final answers at the end of sessions. The dataset has no standalone no-tool task.

## First turn of each episode (18 turns, reported apart)

| Measure | Base | Fine-tuned |
| --- | --- | --- |
| Same tool as recorded | 38.9% | 100% |
| Same arguments as recorded | 0% | 94.4% |

Episodes open with the same harness routine, which the fine-tuned model has largely memorized. Scores that include or consist of this turn overstate the skill.

## Held-out loss

1.026 (base), 0.804 (fine-tuned).

## What this does not show

- That the model fixes more bugs. Scores measure agreement with one recorded agent's next step.
- That the gain is specific to this dataset. There is no control dataset.
- That it holds for other repositories or seeds.

## Suggested next steps

1. Report tool choice against a fixed-guess baseline, and balance the tool mix (`bash` dominates).
2. Add no-tool examples to the training mix and a standalone no-tool test set.
3. Run a coding benchmark in a sandbox.
4. Hold out other repositories to get more failed-call cases, with several seeds.
5. Compare against training on a different dataset of the same size.

## Sanity checks

Computed separately; `run.py` does not produce this block.

```json
{
  "base_model_snapshot": [
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
  ],
  "always_guess_one_tool": {
    "guess": "bash",
    "all_turns": "233/515",
    "recovery_turns": "14/20"
  },
  "base_output_shapes": {
    "code block": 173,
    "parses": 114,
    "plain text": 212,
    "tool_call tag, but broken JSON": 15,
    "call-like JSON without the tool_call tag": 1
  }
}
```