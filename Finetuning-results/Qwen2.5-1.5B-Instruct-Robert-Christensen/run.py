"""
Base vs. LoRA comparison on agent trajectories in OpenAI chat format.

  python run.py check --data data --test-repo click
  python run.py train --data data --test-repo click --seed 1
  python run.py eval  --data data --test-repo click --adapter out/click-seed1
  python run.py pool  --adapter out/click-seed1 out/packaging-seed1 ...

Episodes come from splits/cpt.json and splits/sft.json (research and quarantine are not used).
One training example = one assistant turn, with the system prompt, the task and as many
recent turns as fit. Loss is computed on that turn only. Eval uses the same windows.
No code from the data is ever executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

# Must be set before torch starts: lets the allocator resize blocks as window lengths vary.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 8192
MAX_NEW = 1024


def exit_codes(sample: Path) -> dict:
    """tool_call_id -> exit_code, read from the raw log next to the sample."""
    raw = sample.with_name(sample.name.replace(".sample.jsonl", ".episode.jsonl"))
    codes = {}
    for line in raw.read_text(encoding="utf-8").splitlines():
        event = json.loads(line) if line.strip() else {}
        if "exit_code" in event and event.get("tool_call_id"):
            codes[event["tool_call_id"]] = event["exit_code"]
    return codes


def load_episodes(root: str) -> list[dict]:
    base = Path(root).resolve()
    episodes = []
    for tier in ("cpt", "sft"):
        for entry in json.loads((base / "splits" / f"{tier}.json").read_text(encoding="utf-8"))["episodes"]:
            path = (base / entry["path"]).resolve()
            if not path.is_relative_to(base):
                raise SystemExit(f"Path outside the data folder: {entry['path']}")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise SystemExit(f"Checksum mismatch: {entry['path']}")
            row = json.loads(data.decode("utf-8"))
            codes = exit_codes(path)
            messages = [dict(m, exit_code=codes.get(m.get("tool_call_id"))) if m["role"] == "tool" else m
                        for m in row["messages"]]
            episodes.append({"id": entry["task_id"], "repo": row["provenance"]["repo_name"],
                             "tier": tier, "messages": messages, "tools": row.get("tools")})
    return episodes


def split(episodes: list[dict], test_repo: str):
    """Hold out one whole repository for test; about 15 % of the rest is validation."""
    test = [e for e in episodes if e["repo"] == test_repo]
    rest = [e for e in episodes if e["repo"] != test_repo]
    rest.sort(key=lambda e: hashlib.sha256(e["id"].encode()).hexdigest())
    n_val = max(3, round(len(rest) * 0.15))
    if not test or len(rest) <= n_val:
        raise SystemExit(f"Bad split: test={len(test)}. Repositories: {sorted({e['repo'] for e in episodes})}")
    return rest[n_val:], rest[:n_val], test


def normalise(message: dict) -> dict:
    m = dict(message)
    if m.get("tool_calls"):
        calls = []
        for call in m["tool_calls"]:
            fn = dict(call.get("function", call))
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except json.JSONDecodeError:
                    pass
            calls.append({"type": "function", "function": fn})
        m["tool_calls"] = calls
    if m.get("content") is None:
        m["content"] = ""
    return m


def failed(message: dict) -> bool:
    """A tool call failed if the harness flagged an error or the command exited non-zero."""
    return bool(message.get("error")) or message.get("exit_code") not in (None, 0)


def failure_before(msgs: list[dict], i: int):
    """If turn i follows a failed tool result, return the calls that failed (possibly []), else None."""
    j, any_failed = i - 1, False
    while j >= 0 and msgs[j]["role"] == "tool":
        any_failed = any_failed or failed(msgs[j])
        j -= 1
    if not any_failed:
        return None
    return [(c["function"]["name"], c["function"].get("arguments")) for c in msgs[j].get("tool_calls") or []]


def windows(episode: dict, tok, max_len: int):
    """Yield (prompt_ids, target_ids, reference_message, failed_calls) for every assistant turn that fits."""
    msgs = [normalise(m) for m in episode["messages"]]
    first_user = next(i for i, m in enumerate(msgs) if m["role"] == "user")
    head = msgs[: first_user + 1]

    def render(messages, generation):
        return tok.apply_chat_template(messages, tools=episode["tools"], tokenize=False,
                                       add_generation_prompt=generation)

    def ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    for i in range(first_user + 1, len(msgs)):
        if msgs[i]["role"] != "assistant":
            continue
        history = msgs[first_user + 1: i]
        while True:
            prompt_text = render(head + history, True)
            full_text = render(head + history + [msgs[i]], False)
            if not full_text.startswith(prompt_text):
                raise SystemExit("Chat template mismatch between prompt and full text. Stop and fix before training.")
            prompt, target = ids(prompt_text), ids(full_text[len(prompt_text):])
            if len(prompt) + len(target) <= max_len:
                break
            if not history:
                prompt = None
                break
            # drop the oldest turn, and never leave a tool result without its call
            history = history[1:]
            while history and history[0]["role"] == "tool":
                history = history[1:]
        if prompt is None:
            yield None
            continue
        # only a recovery turn if the failure is still visible inside the window
        yield prompt, target, msgs[i], failure_before(msgs, i) if history else None


def examples(episodes, tok, max_len):
    out, skipped = [], 0
    for episode in episodes:
        for turn, w in enumerate(windows(episode, tok, max_len)):
            if w is None:
                skipped += 1
            else:
                out.append({"episode": episode["id"], "prompt": w[0], "target": w[1],
                            "ref": w[2], "failed_calls": w[3], "first_turn": turn == 0,
                            "tools": episode["tools"]})
    return out, skipped


def tokenizer(args):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)


def base_model(args):
    import torch
    from transformers import AutoModelForCausalLM
    # Cap PyTorch at 75 % of the card. Without a cap, WSL2 silently spills into system RAM and crawls;
    # with it, cached memory is released first and a real shortage raises an error.
    torch.cuda.set_per_process_memory_fraction(0.75)
    return AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")


def turn_loss(model, ex):
    """Mean cross-entropy over the target turn. Logits are computed only for those positions:
    full-window logits over the whole vocabulary would need several extra GB."""
    import torch
    ids = torch.tensor([ex["prompt"] + ex["target"]], device=next(model.parameters()).device)
    n = len(ex["target"])
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=n + 1).logits
    return torch.nn.functional.cross_entropy(logits[0, -(n + 1):-1].float(), ids[0, -n:])


def mean_loss(model, data) -> float:
    import torch
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ex in data:
            n = len(ex["target"])
            total += turn_loss(model, ex).item() * n
            count += n
    return total / count


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_linear_schedule_with_warmup, set_seed

    set_seed(args.seed)
    tok = tokenizer(args)
    tr, va, _ = split(load_episodes(args.data), args.test_repo)
    train_ex, _ = examples(tr, tok, args.max_len)
    val_ex, _ = examples(va, tok, args.max_len)

    model = base_model(args)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    accum = 8
    steps = max(1, args.epochs * -(-len(train_ex) // accum))
    sched = get_linear_schedule_with_warmup(opt, min(10, steps // 10), steps)
    out = Path(args.out) / f"{args.test_repo}-seed{args.seed}"

    print(f"examples train={len(train_ex)} val={len(val_ex)} steps~{steps}")
    print(f"val loss before training: {mean_loss(model, val_ex):.4f}")
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_ex)
        began = time.time()
        for step, start in enumerate(range(0, len(train_ex), accum), 1):
            group = train_ex[start: start + accum]
            tokens = sum(len(e["target"]) for e in group)
            for ex in group:
                (turn_loss(model, ex) * len(ex["target"]) / tokens).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            if step % 10 == 0 or step == 1:
                print(f"  step {step}/{-(-len(train_ex) // accum)}  {(time.time() - began) / step:.1f} s/step  "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB  "
                      f"held {torch.cuda.memory_reserved() / 1e9:.1f} GB", flush=True)
        loss = mean_loss(model, val_ex)
        print(f"epoch {epoch}: val loss {loss:.4f}")
        if loss < best:
            best = loss
            model.save_pretrained(out)
    print(f"best adapter saved to {out}")


def parse_calls(text: str):
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            obj = json.loads(block)
            calls.append((obj["name"], obj.get("arguments", {})))
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
    return calls


def score(text: str, ref: dict, tools, failed_calls=None) -> dict:
    calls = parse_calls(text)
    expected = [(c["function"]["name"], c["function"].get("arguments")) for c in ref.get("tool_calls") or []]
    if not expected:
        return {"no_tool_when_none_expected": calls == [] and "<tool_call>" not in text}
    valid = bool(calls)
    names = {(t.get("function") or t).get("name") for t in tools or []}
    scores = {"tool_call_parses": valid,
              "tool_name_exists": valid and (not names or calls[0][0] in names),
              "tool_name_matches": valid and calls[0][0] == expected[0][0],
              "arguments_match": valid and calls[0] == expected[0]}
    if failed_calls is not None:  # primary metric: the turn right after a failed tool call
        scores.update({f"recovery_{k}": v for k, v in list(scores.items())})
        scores["recovery_does_not_repeat_failed_call"] = valid and calls[0] not in failed_calls
    return scores


def first_turn_keys(scores: dict, first: bool) -> dict:
    """Every episode opens with the same harness reads, so keep that turn out of the headline numbers."""
    return {f"first_turn_{k}": v for k, v in scores.items()} if first else scores


def run_model(model, tok, data) -> list[dict]:
    import torch
    model.eval()
    model.config.use_cache = True
    rows = []
    for n, ex in enumerate(data, 1):
        ids = torch.tensor([ex["prompt"]], device=next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        rows.append({"episode": ex["episode"], "output": text, "scores": first_turn_keys(score(text, ex["ref"], ex["tools"], ex["failed_calls"]), ex["first_turn"])})
        if n % 25 == 0:
            print(f"  {n}/{len(data)}")
    return rows


def summarise(rows) -> dict:
    keys = sorted({k for r in rows for k in r["scores"]})
    out = {}
    for k in keys:
        values = [r["scores"][k] for r in rows if k in r["scores"]]
        out[k] = {"correct": sum(values), "of": len(values), "pct": round(100 * sum(values) / len(values), 1)}
    return out


def bootstrap(base, tuned, key, n=2000):
    """95 % interval for (tuned - base) in percentage points, resampling whole episodes."""
    per = {}
    for b, t in zip(base, tuned):
        if key in b["scores"]:
            per.setdefault(b["episode"], []).append(int(t["scores"][key]) - int(b["scores"][key]))
    groups, rng, stats = list(per.values()), random.Random(0), []
    for _ in range(n):
        sample = [d for g in rng.choices(groups, k=len(groups)) for d in g]
        stats.append(100 * sum(sample) / len(sample))
    stats.sort()
    return [round(stats[int(0.025 * n)], 1), round(stats[int(0.975 * n)], 1)]


def evaluate(args):
    from peft import PeftModel
    tok = tokenizer(args)
    _, _, te = split(load_episodes(args.data), args.test_repo)
    data, skipped = examples(te, tok, args.max_len - MAX_NEW)
    print(f"test episodes={len(te)} turns={len(data)} skipped={skipped}")

    model = base_model(args)
    base_loss = mean_loss(model, data)
    base_rows = run_model(model, tok, data)
    # saved at once, so a later crash does not lose the slow base pass
    (Path(args.adapter) / "outputs_base_only.json").write_text(json.dumps(base_rows), encoding="utf-8")
    model = PeftModel.from_pretrained(model, args.adapter)
    tuned_loss = mean_loss(model, data)
    tuned_rows = run_model(model, tok, data)

    if base_loss == tuned_loss and all(b["output"] == t["output"] for b, t in zip(base_rows, tuned_rows)):
        raise SystemExit("Base and fine-tuned are identical: the adapter was not applied.")

    summary = {"base": summarise(base_rows), "fine_tuned": summarise(tuned_rows)}
    report = {
        "model": args.model, "revision": args.revision, "adapter": args.adapter, "max_len": args.max_len,
        "test_repo": args.test_repo, "test_episodes": [e["id"] for e in te],
        "turns": len(data), "turns_skipped_too_long": skipped,
        "held_out_loss": {"base": round(base_loss, 4), "fine_tuned": round(tuned_loss, 4)},
        "summary": summary,
        "difference_95pct_interval_points": {k: bootstrap(base_rows, tuned_rows, k) for k in summary["base"]},
    }
    target = Path(args.adapter)
    (target / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (target / "outputs.json").write_text(json.dumps({"base": base_rows, "fine_tuned": tuned_rows}, indent=2),
                                         encoding="utf-8")
    print(json.dumps(report, indent=2))


def pool(args):
    """Combine outputs.json from several held-out repositories (one seed at a time)."""
    base, tuned = [], []
    for folder in args.adapter:
        data = json.loads((Path(folder) / "outputs.json").read_text(encoding="utf-8"))
        base += data["base"]
        tuned += data["fine_tuned"]
    summary = {"base": summarise(base), "fine_tuned": summarise(tuned)}
    print(json.dumps({"folds": args.adapter, "summary": summary,
                      "difference_95pct_interval_points":
                          {k: bootstrap(base, tuned, k) for k in summary["base"]}}, indent=2))


def check(args):
    tok = tokenizer(args)
    episodes_all = load_episodes(args.data)
    repos = {}
    for e in episodes_all:
        repos[e["repo"]] = repos.get(e["repo"], 0) + 1
    print(f"episodes={len(episodes_all)} per repository={repos}")
    parts = split(episodes_all, args.test_repo)
    for label, episodes in zip(("train", "val", "test"), parts):
        data, skipped = examples(episodes, tok, args.max_len)
        lengths = sorted(len(e["prompt"]) + len(e["target"]) for e in data)
        tool_turns = sum(bool(e["ref"].get("tool_calls")) for e in data)
        recovery = sum(e["failed_calls"] is not None and bool(e["ref"].get("tool_calls")) for e in data)
        print(f"{label}: episodes={len(episodes)} turns={len(data)} skipped={skipped} "
              f"with_tool_call={tool_turns} recovery_turns={recovery} median_tokens={lengths[len(lengths) // 2] if lengths else 0} "
              f"max={lengths[-1] if lengths else 0}")
    results = [m for e in parts[2] for m in e["messages"] if m["role"] == "tool"]
    for label, wanted in (("counted as FAILED", True), ("counted as OK", False)):
        picked = [m for m in results if failed(m) is wanted]
        print(f"\n---- test tool results {label}: {len(picked)} ----")
        for m in random.Random(0).sample(picked, min(8, len(picked))):
            print(f"  * error={str(m.get('error'))[:60]!r} exit={m.get('exit_code')}  "
                  + str(m.get("content"))[:160].replace("\n", " | "))
    flagged = sum(bool(m.get("error")) for m in results)
    nonzero = sum(m.get("exit_code") not in (None, 0) for m in results)
    hidden = sum(not failed(m) and "= FAILURES =" in str(m.get("content")) for m in results)
    print(f"\ntest tool results={len(results)} error_flag={flagged} nonzero_exit={nonzero} "
          f"failing_tests_counted_as_OK={hidden}")
    sample = examples(parts[0][:1], tok, args.max_len)[0][0]
    print("\n---- end of one prompt ----\n" + tok.decode(sample["prompt"])[-600:])
    print("\n---- target the model learns ----\n" + tok.decode(sample["target"])[:800])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "train", "eval", "pool"])
    ap.add_argument("--data")
    ap.add_argument("--test-repo")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="out")
    ap.add_argument("--adapter", nargs="+")
    args = ap.parse_args()
    if args.command == "pool":
        if not args.adapter:
            ap.error("--adapter is required")
        return pool(args)
    if not (args.data and args.test_repo):
        ap.error("--data and --test-repo are required")
    if args.command == "eval" and not args.adapter:
        ap.error("--adapter is required")
    if args.command == "eval":
        args.adapter = args.adapter[0]
    {"check": check, "train": train, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
