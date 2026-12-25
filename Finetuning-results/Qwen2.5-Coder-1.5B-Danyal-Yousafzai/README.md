# Qwen2.5-Coder-1.5B-Instruct — Danyal Khan Yousafzai

Reproducible, leak-free **Base vs. Fine-Tuned** LoRA study on `Sumama-Jameel/megabit-trajectories` using `Qwen/Qwen2.5-Coder-1.5B-Instruct` (pinned revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`) evaluated with the official `mbft.cli eval` / `mbft.cli compare` harness plus an aligned 5-claim evaluation suite.

- **Author:** **Danyal Khan Yousafzai** (BS Artificial Intelligence Student / ML Researcher)
- **GitHub:** [@Danyal-Yousafzai](https://github.com/Danyal-Yousafzai)
- **LinkedIn:** [danyal-khan](https://www.linkedin.com/in/danyal-khan)
- **Kaggle Version 9 (executed notebook & weights):** https://www.kaggle.com/code/danyalyousafzai/fine-tuning

## Training Setup

- **Base Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` @ `2e1fd397ee46e1388853d2af2c993145b0f1098a`
- **`mbft` Git Commit:** `a7c8abdeeb7354248462c21835d536fe2b16971c` (`git_dirty=False`)
- **Adaptation:** LoRA (`r=16`, `alpha=32`, `dropout=0.05`, all linear projections: `q/k/v/o/gate/up/down_proj`, `lr=4e-5`, `weight_decay=0.01`) **+** `trainable_token_indices=[151657, 151658]` (`lr=5e-4`, `weight_decay=0.0`, no `modules_to_save`)
- **Schedule & Context:** Cosine decay, 10% warmup, 2 epochs (202 optimizer steps), effective batch size 8, `max_seq_len=4096`, `fp16` base with `fp32` trainable params and unmasked-only `fp32` cross-entropy loss (`90.58 min` on Kaggle Tesla T4)
- **Prompt Formatting:** Converted with `convert_formats.py --format openai`, normalized `todo_read` → `todoread` (2 refs, 0 unknown tools), prepended `mbft.eval_run.DEFAULT_SYSTEM`, rendered with `mbft.protocol.ChatTokenizer(..., tools=fixtures_tools)`, and masked to assistant-only spans via `mbft.protocol.assistant_spans`
- **Audited Unmasked Assistant Token Mix (`dataset_audit.json`, `161,374` total tokens):** **82.31% MegaBit (`132,831` tokens) / 17.69% replay (`28,543` tokens: `26,659` Python code, `1,160` direct no-tool, `724` direct with-tools)** across `807` training windows (`267` MegaBit, `540` replay) and `33` held-out validation windows
- **Pre-Flight Checks:** `1,208` unmasked `<tool_call>` (`151657`) and `1,208` unmasked `</tool_call>` (`151658`) tokens; rendered target strict-parser check `ok=272, bad=0`; pre-Epoch-1 PEFT train → save → reload → `generate()` smoke test passed
- **Validation Loss (`train_history.json`):** `1.8237` (ppl `6.20`, ep 0.0) → `0.8925` (ep 0.5) → `0.7768` (ep 1.0) → `0.7411` (ep 1.5) → **`0.7332`** (ppl `2.08`, ep 2.0 best)

## Base vs. Fine-Tuned Results (All 5 Claims + Regression Guards)

- **Official `mbft.cli compare` Verdict (`compare.json`):** `comparable: true`, `verdict: "comparable"`, `unmeasured: []`, protocol hash `d52966b08b42363902b40c315147e2a1e323fb9aa01db5363af38c491ad202e1`, `git_dirty=False`
- **Emitted Strict Tool Calls:** `toolcall`: Base `0` (`dead`) → FT **`71`** (`partial`) | `recovery`: Base `0` (`dead`) → FT **`48`** (`partial`)
- **Official Evidence Grade:** `C` on both arms (`unsafe_execution` waiver from Kaggle `--sandbox none --allow-unsafe-execution`, `coding_not_run`, plus `instrument_toolcall`/`instrument_recovery` because Base is `dead` and FT is `partial`; revision is pinned and `git_dirty=False`)

| Benchmark / Claim | Base | Fine-Tuned | Delta |
| :--- | :---: | :---: | :---: |
| Official `toolcall` (strict) | 8/172 (4.7%) | 58/172 (33.7%) | +29.0 pts |
| Official `recovery` (strict) | 0/75 (0.0%) | 38/75 (50.7%) | +50.7 pts |
| Official `instruct` (guard) | 25/30 (83.3%) | 25/30 (83.3%) | +0.0 pts |
| Official `notool` (guard) | 36/40 (90.0%) | 32/40 (80.0%) | -10.0 pts |
| Extra: Python Coding (20 unit tests) | 18/20 (90.0%) | 18/20 (90.0%) | +0.0 pts |
| Extra: Held-Out Error Recovery (strict) | 0/24 (0.0%) | 19/24 (79.2%) | +79.2 pts |
| Extra: Held-Out Error Recovery (tolerant) | 20/24 (83.3%) | 19/24 (79.2%) | -4.1 pts |
| Extra: Held-Out Error Recovery (non-repeat) | 17/24 (70.8%) | 18/24 (75.0%) | +4.2 pts |
| Extra: Planning (inspect before edit) | 0/6 (0.0%) | 6/6 (100.0%) | +100.0 pts |
| Extra: Held-Out Episode Assistant PPL (lower=better) | 18.54 | 1.59 | -16.95 |

*(Official Docker coding benchmarks `evalplus` HumanEval/MBPP and LiveCodeBench were skipped on Kaggle via `--skip-benchmarks` and recorded `not_run` — never fake smoke scores. All extra suite prompts use `mbft.protocol.ChatTokenizer(..., tools=fixtures_tools)` and `decode_generation` with `skip_special_tokens=False`.)*

## Collapsed Tied-Embedding Root-Cause Table

HTTP Range inspection of `model.safetensors` (`tie_word_embeddings=True`, `BF16`, shape `[151936, 1536]`, `lm_head` tied to `model.embed_tokens.weight`) revealed why standard LoRA with frozen embeddings emitted `0` strict `<tool_call>` tags on `Qwen2.5-Coder-1.5B-Instruct` (emitting bare JSON and stray `<|im_start|>` tokens instead), whereas non-Coder `Qwen2.5-1.5B-Instruct` works out of the box with standard LoRA:

| Checkpoint / State | `<tool_call>` (`151657`) L2 | `</tool_call>` (`151658`) L2 | `<\|im_start\|>` (`151644`) L2 | `cos(151657, 151658)` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-Coder-1.5B-Instruct` Base (`2e1fd397`) | `0.3906` | `0.3906` | `0.4099` | **`1.000000`** | Only 26/1,536 elements differ (`max_abs_diff=6.1e-5`); smaller norm than `<\|im_start\|>` (`cos=0.9573`) |
| `Qwen2.5-1.5B-Instruct` Base (`989aa798`) | `0.4313` | `0.4290` | `0.4264` | `0.942953` | 1,530/1,536 elements differ (`max_abs_diff=0.0108`); larger norm than `<\|im_start\|>` |
| **`Qwen2.5-Coder-1.5B-Instruct` Fine-Tuned (v9)** | **`0.4546`** | **`0.4558`** | `0.4099` *(frozen)* | **`0.817055`** | Updated via `trainable_token_indices=[151657, 151658]` (`delta_151657=0.243788`, `delta_151658=0.223196`) |

**Weight Verification (`weight_verification.json`):**
- **Adapter:** `adapter_model.safetensors` (`73,923,536` bytes), SHA-256 `0f5826003f07fda6302e8db2752a115c44e4743b4748e8688ee78002a6492d4d`
- **Reloaded Output Embedding Wrapper:** `TrainableTokensWrapper` (`base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta`)
- **LoRA `lora_B` tensors:** `196`, mean norm `0.122839`, max norm `0.283244`
- **5-Probe Max Abs Logit Diffs:** `[13.3594, 10.2617, 11.373, 9.7617, 10.1641]` (`passed: true`)

## Error Analysis: `notool` (-4)

All `40/40` `notool` cases had **zero false tool calls** (`emitted_calls=0`, `no_call=true`). Every regression passed `exclude_ok`, `length_ok`, and `has_content`, failing only the exact substring `include_ok` check in `fixtures/notool.jsonl`. Both arms failed the same 4 baseline cases (`nt-004`, `nt-024`, `nt-035`, `nt-038`), with 0 gains and these 4 regressions:

| Case ID | Prompt | Expected Substring | FT Output | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| `nt-010` | How many continents are there? | `"seven"` | `"7."` | Factually correct digit-vs-word mismatch |
| `nt-022` | How many legs does a spider have? | `"eight"` | `"8."` | Factually correct digit-vs-word mismatch |
| `nt-026` | How many sides does a triangle have? | `"three"` | `"3."` | Factually correct digit-vs-word mismatch |
| `nt-029` | What is H2O commonly called? | `"water"` | `"H2O."` | Echoed formula instead of common name |

3 of the 4 misses (`"7."`, `"8."`, `"3."`) are factually correct and reflect terse numeric formatting learned from the direct Q&A replay pool (e.g., `"8."`, `"1024."`, `"443."`); only `nt-029` is a genuine wrong/echoed answer.

## Reproducibility & Adapter Weights

- **Base Revision:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` @ `2e1fd397ee46e1388853d2af2c993145b0f1098a`
- **`mbft` Commit:** `a7c8abdeeb7354248462c21835d536fe2b16971c` (`git_dirty=False`)
- **Zero-Leakage Audit (`dataset_audit.json`):** `train=44`, `val=6`, `heldout_test=6` episodes (`train_val_overlap=0`, `train_test_overlap=0`, `val_test_overlap=0`); all 7 `fixtures/recovery.jsonl` episode prefixes protected (`6` overlapping records excluded); `5` non-trainable (`research`/`quarantine`) records excluded.
- **Adapter Weights (`73.9 MB` `adapter_model.safetensors`, omitted from Git):** Download `adapter_best/` from the public **Kaggle Version 9** output (`pr_submission.zip`): https://www.kaggle.com/code/danyalyousafzai/fine-tuning (SHA-256 `0f5826003f07fda6302e8db2752a115c44e4743b4748e8688ee78002a6492d4d`).

## Included Files

- `README.md` — this summary
- `fine-tuning.ipynb` — executed Kaggle Version 9 notebook with all cell outputs
- `base_report.json` / `finetuned_report.json` — official `mbft.cli eval` reports
- `compare.json` — official `mbft.cli compare` output (`comparable: true`)
- `extra_claims_base.json` / `extra_claims_finetuned.json` — 5-claim suite outputs
- `raw_corpus_audit.json` / `dataset_audit.json` — corpus conversion, token mix, and leakage audits
- `train_history.json` / `weight_verification.json` — training curve, SHA-256, and embedding separation proof
- `fine-tuning.log` — full Kaggle execution log
