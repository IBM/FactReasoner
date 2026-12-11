# Prospective LoCoBench package (10 December 2026)

**Complete:** 45,000/45,000 planned evaluator keys succeeded by 21:52 UTC on
10 December; final offline verification followed on 11 December. See [REPORT.md](REPORT.md)
for results and limitations, [CLAIM_EVIDENCE.md](CLAIM_EVIDENCE.md) for the evidence map,
and [final_verification.json](final_verification.json) for exact completion checks.
No collection needs restarting. The results were integrated into the paper on
11 December; see the [manuscript integration audit](../../docs/arr2027/locobench/NEXT_RESULTS_INTEGRATION_AUDIT_20261211.md).
`REPORT.md` retains the experiment-completion account written before that manuscript revision.

This directory is separate from the original release and E1–E3. The companion manuscript
and pending human-study materials are protected by the source manifest.

- `extraction/`: completed offline X1 diagnostics, per-pair and ladder records, paired
  structure-and-weight oracle recomputations, examples and a compact figure.
- `calls.jsonl`: append-only model attempts, including failures and resource usage.
- `resource_ledger.json`: durable spending/token accounting and in-flight reservations.
- `development-run.log`: development construction and blinded validator progress.
- `package-run.log`: completed controller log, including test collection and final analysis.
- `construction_freeze.json`: written after development; fixes prompts and collection code.
- `evaluation_manifest.json`: written after test admission; fixes complete populations.
- `request_manifest.json`: exact evaluator request keys and prompt hashes, before evaluation.
- `analysis.json` / `REPORT.md`: checked final analysis and report, with complete coverage.
- `analysis_verification_amendment_20261211.json`: offline correction of E4/E5
  type/domain stratification and alignment of formal tests with family-balanced estimates;
  original automatic analysis is retained in `analysis_before_final_verification_20261211/`.

Construction artifacts are in `data/locobench-arr-controls-v2/`. Original data, previous
outputs, and gold annotations are never overwritten. API credentials and headers are
not copied into logs. CB/RITS dollar costs are unknown, not zero.

From the repository root:

```sh
.venv/bin/python scripts/locobench_next_package.py status
.venv/bin/python scripts/locobench_next_progress.py
.venv/bin/python scripts/locobench_next_package.py all
.venv/bin/python scripts/locobench_next_package.py analyze
.venv/bin/python scripts/locobench_next_extraction.py
```

Only one collection controller may run at a time. Completed keys are reused for restart;
failed sample indices are not replaced by later draws. Technical ceilings are $400
reported/reserved gateway spending and 350 million tokens across endpoints. The manifest
records attrition; infeasible control manipulations are reported rather than relaxed.

These experiments do not complete or replace the pending human study.
