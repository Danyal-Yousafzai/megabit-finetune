# Changelog

## 0.3.0 - evidence contract and fail-closed gates

- Report schema 4: `evidence` grade (`A`/`B`/`C`/`D`) with waivers,
  provenance and safety; protocol identity must match the served model
  lineage; resolved base revision and git diff hash recorded. The older
  schema is readable only for inspection and is never evidence.
- Real eval refuses a dirty tree, an unpinned hub model or an unsafe
  sandbox unless the matching waiver flag is passed; unsafe runs are grade
  `C` and cannot be compared, verified or selected.
- Tool-call parser: balanced-brace extraction (nested arguments), OpenAI
  shape, string arguments, multiple calls, tolerant bare-JSON before a tool
  result, and a recorded parse error instead of a silent empty list.
  Generation metadata records finish reason, token count and truncation;
  structural tokens are never discarded at decode.
- Leg summaries record emitted calls, cases with calls and an
  instrument state (`live`/`partial`/`dead`). A dead tool instrument is a
  hard compare failure.
- Recovery context uses whole-turn, failure-preserving pruning instead of a
  middle cut; dropped messages, tokens and truncated content are recorded.
- Gates are tri-state (`pass`/`fail`/`not_run`): merge and other
  non-applicable checks are no longer green, compare returns an explicit
  verdict, and forgetting checks every measured general leg, including a
  missing leg as a failure.
- Training: the CLI train dispatch uses a real import; the collate attention
  mask is padded to batch width in both trainers; gradient checkpointing is
  recorded and uses non-reentrant mode with input grads enabled.
- Kaggle configs disable benchmarks (no Docker daemon, no pinned digest) and
  `sandbox: none` cannot run benchmarks at all.
- Contributed machine reports from the earlier harness are labelled
  superseded in `Finetuning-results/STATUS.md`; nothing is deleted or edited.

## Unreleased — production-grade remediation (this repo only; corpus read-only)

- CorpusAdapter reads the tiered `catalog.json` + `splits/` contract; canonical
  bare `task_id` (`megabit-` accepted as alias, never emitted); every sample
  sha256 verified against `catalog.json`, hard error on mismatch; corpus tier /
  `eligible_*` / `flags` / `rule` exposed; unknown contract refused; explicit
  legacy fallback `--corpus-contract v3` (no silent downgrade). No retired
  `training_manifest.json`.
- Corpus owns tier (single owner). Six `sft` rows visible; two supervised rows
  enter SFT with `flags.negative_example` respected; quarantined + research
  never train, even with a flag; `network_dependent`/`quarantine_test_only`
  no longer admitted; no invented annotation. `sft_exclusions.json` regenerated
  (21 briefing-ineligible + 0 schema-invalid; `generated_by` + release digest;
  kit fails on disagreement).
- Tier-aware splitting: trainable filtered before holdout; stratified by tier +
  repository; `eligible_rows`, `excluded_rows`, tier histogram, corpus release
  digest; `split_hash` + `plan_hash`; `train + val + eval == eligible`.
- DatasetGate: 4 fail-closed checks (split overlap, corpus-tier violation,
  message-level fixture leakage both directions, authored shingle collision);
  real `hidden_strings_checked`; no pass on zero checks; wired in.
- Fixtures: provenance (`origin`, `source_episode`, `source_sha256`,
  `split_hash`, schema digest); recovery regenerated eval-only; totals
  172/75/40/30; manifest digest; `fixtures verify/lint`. No data added to git.
- Serialization/template honesty; pinned protocol; `arguments` stored as JSON
  objects (docs corrected); `arguments_raw` kept; kept b37 rejection; no silent
  drop; no synthesized field; honest `not_run`.
- CPT/SFT: assistant-only masking; complete transcripts; authentic
  results/failures; `dropped_turns`; token coverage; CPT not interchangeable
  with SFT; no retraining. T4-safe dtype/attn fallback with reasons preserved.
- Benchmarks: enabled requires pinned `image_digest`; config error at `doctor`;
  ship legs disabled with reason; honest `not_run`; no fake scores; no GPU /
  no network; no paid.
- Evidence pack + release: deterministic manifest; `tools/release.py`
  `verify-release`; tampered artifact fails; no builder import; repo-only.
- Packaging: corpus bundle generated read-only under tiered contract; no
  `training_manifest.json`; versioned name; committed digest; bundle out of git;
  no personal paths.
- Docs generated; stale counts purged; `REMAINING_WORK.txt` removed; isolation
  hardened; offline CPU `make check`.
- Corpus itself + MegaBit engine: **unchanged**; dataset not degraded; no
  historical result deleted; superseded labelled; external results not local.
