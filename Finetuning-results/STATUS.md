# Status of the contributed fine-tuning results

The numbers are preserved exactly as contributed. This file only records
whether they can be used as evidence. Nothing here changes a notebook, a
report or a score.

| Result | Report hashes | Status | Reason |
|---|---|---|---|
| `Qwen2.5-Coder-1.5B-daimx1214` | base `baa2b433eb7012e922519f4877e4a13cb949268037bfef45630c721dd51a4e99`, trained `c9e85a02077cdac08efb428c72f07a8667139645bddcd4e2c47f8abc4f9bf260` | SUPERSEDED, not evidence | Tool-call instrument produced no positive parse in either arm (toolcall 8/172 is exactly the eight no-call fixtures; recovery 0/75). The protocol named a different model than the one served. The base revision was not pinned. The working tree was dirty. Execution ran without a sandbox under an explicit unsafe permission. Coding benchmarks were never measured. The compare and verify gates of that harness did not check any of the above, so their green result does not certify these numbers. |
| `Qwen2.5-Coder-1.5B-abdul15x` | compact result files only | EXTERNAL STUDY | Contributed summary of an independent fine-tune; no machine report from this harness. |
| `Qwen2.5-1.5B-TikaaVo` | compact result files only | EXTERNAL STUDY | Independent study; numbers are not local harness reports and are not comparable to them. |
| `Qwen3-1.7B-Mudassir-Junejo` | compact result files only | EXTERNAL STUDY | Independent study on all 8 episodes the 76-episode corpus keeps out of training (2 research + 6 quarantine), using 25 matched turns. Contributed before/after generation logs and adapter metadata. |
| `Qwen3-1.7B-Uzain-Ahmed` | compact result files only | EXTERNAL STUDY | Independent full fine-tune report and results JSON; model and code are published separately. |
| `Qwen2.5-Coder-1.5B-Umar-Akhtar` | compact result files only | EXTERNAL STUDY | Independent study on 6 quarantine tasks; contributed report and eval JSON. |

The first row can be inspected with the legacy reader
(`mbft compare --allow-legacy`), which returns `verdict: incomplete` rather
than `comparable`. Re-measuring it requires a GPU run under the current
harness; that has not been done.
