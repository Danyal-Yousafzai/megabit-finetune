# Fine-tuning results

Independent fine-tuning studies on `megabit-trajectories`, grouped by model and
author:

- `Qwen2.5-Coder-1.5B-abdul15x` — Qwen2.5-Coder-1.5B-Instruct, by Abdul Moueed.
  Held-out validation set, 12 episodes: schema validity 75.0% -> 100.0%, tool-name
  accuracy 16.7% -> 91.7%. Notebook and eval JSON are in that directory.
- `Qwen2.5-1.5B-TikaaVo` — Qwen2.5-1.5B-Instruct, by Tikhon Vodyanov.
  Held-out repo, 30 probes: parseable calls 33.3% -> 93.3%, correct tool names
  10.0% -> 36.7%, forced-choice selection unchanged at 40%; HumanEval+ and MBPP+
  within noise; BFCL V4 single-turn 64.2% -> 63.2%.
  Full report: https://github.com/TikaaVo/megabit-tool-adapter/blob/main/REPORT.md
- `Qwen2.5-Coder-1.5B-daimx1214` — Qwen2.5-Coder-1.5B-Instruct, by Daim Ali.
  Held-out fixtures (same protocol both arms, verified comparable): toolcall
  8/172 both, recovery 0/75 both, no-tool 14/40 -> 10/40, instruct 25/30 both;
  total 47/317 -> 43/317. Negative result: 1 epoch of rebalanced SFT did not
  improve the model. Coding benchmarks could not be measured on Kaggle T4.
  Notebook and eval JSON are in that directory.
- `Qwen2.5-1.5B-Instruct-Robert-Christensen` — Robert Christensen, independent
  consultant (Rb Consulting & Development), tested a LoRA fine-tune of
  Qwen2.5-1.5B-Instruct. This was a small test run, not a full evaluation.
- `Qwen3-1.7B-Mudassir-Junejo` — Qwen3-1.7B (4-bit) LoRA study by Mudassir
  Junejo. It covers all 8 episodes the 76-episode corpus keeps out of training
  (2 `research` + 6 `quarantine`): 25 matched turns, `valid` 22/25 -> 25/25,
  `name` 5/25 -> 19/25, `schema` 22/25 -> 25/25, `exact` 0/25 -> 2/25.
  Generation logs and adapter metadata are in that directory.
- `Qwen3-1.7B-Uzain-Ahmed` — full fine-tune of Qwen3-1.7B by Uzain Ahmed. On
  39 tool turns from 6 held-out episodes: eval loss 2.20 -> 0.86, proper
  `<tool_call>` 3% -> 90%, any tool call 3% -> 92%, same tool as reference
  3% -> 59%. PDF report and results JSON are in that directory.
- `Qwen2.5-Coder-1.5B-Umar-Akhtar` — LoRA study of Qwen2.5-Coder-1.5B-Instruct
  by Umar Akhtar. On 6 `quarantine` tasks: base 1/6 (16.7%), tuned 1/6
  (16.7%), delta 0. Report and eval JSON are in that directory.
- `Qwen2.5-Coder-1.5B-Danyal-Yousafzai` — Qwen2.5-Coder-1.5B-Instruct LoRA +
  `trainable_token_indices=[151657, 151658]` study by Danyal Khan Yousafzai.
  Official `mbft.cli compare` (`comparable: true`, pinned base revision,
  `git_dirty=False`): toolcall 8/172 -> 58/172 (+29.0 pts, emitted 0 -> 71),
  recovery 0/75 -> 38/75 (+50.7 pts, emitted 0 -> 48), instruct 25/30 both,
  notool 36/40 -> 32/40 (0 false calls; 3/4 digit-vs-word mismatches).
  Documents and fixes the collapsed `<tool_call>`/`</tool_call>` tied
  embeddings (`cos` 1.000000 -> 0.817055). Executed notebook, eval JSON,
  compare JSON, audits, and log are in that directory; weights on Kaggle:
  https://www.kaggle.com/code/danyalyousafzai/fine-tuning

These are external studies. Their numbers are not produced by this repo's
`eval` command and are not directly comparable to its local reports.

## Contributors

- Sumama Jameel, https://github.com/Sumama-Jameel
- Abdul Moueed, https://github.com/abdul15x, https://www.linkedin.com/in/abdul15/
- Tikhon Vodyanov, https://github.com/TikaaVo, https://www.linkedin.com/in/tikhon-vodyanov-04007b331/
- Daim Ali, https://github.com/Daimx1214, https://www.linkedin.com/in/daimx1214/
- Robert Christensen, https://www.linkedin.com/in/robertc79/
- Mudassir Junejo, Software Engineer @ Intrapreneur | Agentic AI | LLMOps | BS AI'27
- Uzain Ahmed, https://huggingface.co/uzainahmed/qwen3-1.7b-megabit
- Umar Akhtar
- Danyal Khan Yousafzai, https://github.com/Danyal-Yousafzai, https://www.linkedin.com/in/danyal-khan
