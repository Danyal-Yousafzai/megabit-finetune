# Remediation status

Baseline: commit `383a9e7` (no tag, per request), 2026-12-07.
Suite at baseline: 132 passed, 1 skipped, CPU-only and offline.

Dispositions:

- **FIXED**: code change in this repository, with a regression test.
- **VERIFIED**: already correct at the baseline; checked, not changed.
- **EXTERNAL**: the owning artifact is outside this repository; it is a
  separate workstream in its own tree.
- **CLOSED**: intentionally not reopened.

| # | Reported issue, short | Owner | Status |
|---|---|---|---|
| 1 | Protocol model id disagreed with the served model | this repo | FIXED |
| 2 | Zero tool calls parsed on tool-requiring prompts | this repo | FIXED |
| 3 | Forgetting check read one leg only | this repo | FIXED |
| 4 | Compare passed a dead instrument | this repo | FIXED |
| 5 | Null leg details passed as green | this repo | FIXED |
| 6 | Coding gate green while never measured | this repo | FIXED |
| 7 | Merge green with a not-applicable status | this repo | FIXED |
| 8 | Recovery prompts had their middle cut | this repo | FIXED |
| 9 | Base model revision unpinned | this repo | FIXED |
| 10 | Dirty tree recorded, not refused | this repo | FIXED |
| 11 | Unsafe sandbox recorded, not refused | this repo | FIXED |
| 12 | Variable `__import__` in the train dispatch | this repo | FIXED |
| 13 | `--help` could not catch 12 | this repo | FIXED |
| 14 | Collate attention mask was ragged | this repo | FIXED |
| 15 | Gradient checkpointing missing | this repo | VERIFIED, hardened |
| 16 | Fresh clone failed CI | this repo | VERIFIED |
| 17 | Unpushed commits | this repo | VERIFIED |
| 18 | Stale README badges | this repo | VERIFIED |
| 19 | Provider fallback doc described an old roster | engine tree | EXTERNAL |
| 20 | Flow row named five languages, code has nine | engine tree | EXTERNAL |
| 21 | Delivery README said 149 rows, manifest 147 | FT artifacts | EXTERNAL |
| 22 | Kernel docstring named another kernel | FT artifacts | EXTERNAL |
| 23 | Manifest summary fields were stale | FT artifacts | EXTERNAL |
| 24 | Four unrelated things shared one name | FT artifacts | EXTERNAL |
| 25 | No summary card for three earlier data versions | FT artifacts | EXTERNAL |
| 26 | Tool token share rose instead of falling | FT artifacts | EXTERNAL |
| 27 | Harness round marked non-canonical | harness record | EXTERNAL |
| 28 | Two plan-judge calls returned 404 | engine tree | EXTERNAL |
| 29 | Two episode ids not replaced or twinned | corpus tree | EXTERNAL |
| 30-37 | Eight defects already fixed before this program | - | CLOSED |

This register is a record, not a claim: an EXTERNAL item is not fixed by
anything in this repository, and a CLOSED item was not re-investigated.

## Verification (2026-12-07)

- `make check` is green: ruff, mypy (35 files), pytest, fixture verify and
  lint, docs drift.
- Suite grew from 133 collected at baseline to 173 collected: 172 passed,
  1 skipped (the corpus count test needs `MBFT_CORPUS`).
- Wheel `mbft-0.3.0-py3-none-any.whl` built locally, sha256
  `c729cac6d7c520c2a6fd1c0d48dbd4aabab574583d2692c57a9d1a840c131eb1`, and its
  manifest passes `tools/release.py verify-release`.
- The contributed machine reports, read with the legacy flag, now return
  `verdict: incomplete` with exit 2 instead of `comparable: true`.
