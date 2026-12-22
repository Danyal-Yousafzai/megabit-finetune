# MegaBit LoRA adapter

This folder has the adapter details for the study.

| | |
|---|---|
| Base model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` |
| Adapter type | LoRA (`CAUSAL_LM`) |
| Rank / alpha | 16 / 32 |
| Dropout | 0 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| PEFT version | 0.22.0 |
| Source directory | `qwen3-1.7b-megabit-lora` |

## Files

- `adapter_config.json` — PEFT adapter configuration.
- `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` — tokenizer
  and chat template used with the adapter.
- `adapter_model.safetensors.sha256` — SHA-256 checksum of the weight file
  `adapter_model.safetensors`.
