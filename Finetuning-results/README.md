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

These are external studies. Their numbers are not produced by this repo's
`eval` command and are not directly comparable to its local reports.

## Contributors

- Sumama Jameel, https://github.com/Sumama-Jameel
- Abdul Moueed, https://github.com/abdul15x, https://www.linkedin.com/in/abdul15/
- Tikhon Vodyanov, https://github.com/TikaaVo, https://www.linkedin.com/in/tikhon-vodyanov-04007b331/
- Daim Ali, https://github.com/Daimx1214, https://www.linkedin.com/in/daimx1214/
- Robert Christensen, https://www.linkedin.com/in/robertc79/
- Mudassir Junejo, Software Engineer @ Intrapreneur | Agentic AI | LLMOps | BS AI'27
