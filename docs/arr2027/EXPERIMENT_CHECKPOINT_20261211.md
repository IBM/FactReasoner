# ARR experiment checkpoint: 11 December 2026

This checkpoint records the revised coherence and LoCoBench manuscripts, their
supporting code, and selected artifacts from completed LoCoBench experiments.
Both human studies remain pending; their manuscript sections are placeholders.

## Completed experiment artifacts in Git

- `data/locobench-arr-controls-v1/` and `data/locobench-arr-controls-v2/` contain
  construction candidates, admission records, and local views for E1–E6.
- `results/locobench_arr_experiments_20261209/` includes the E1–E3 analysis,
  aggregate scores and graphs, reports, configuration, amendments, and verification.
- `results/locobench_arr_next_package_20261210/` includes the E4–E6 analysis,
  aggregate scores, ladder observations, evaluation manifest, reports, plots,
  configuration, amendments, and verification. Its `extraction/` directory includes
  the X1 analysis, examples, report, and plots.
- `docs/arr2027/locobench/` includes the paper's tables, figures, cached presentation
  data, protocols, and manuscript integration audits.

These are selected analysis artifacts, not a complete archive of raw model calls.
The append-only API call logs, per-request prompt caches, large request manifest,
detailed extraction JSONL records, interrupted-run directories, and superseded
analysis snapshots remain local. Their omission does not change the saved results.
Recorded hashes describe the original experiment workspace and can refer to files
not included in this checkpoint.

The committed paper sources and figure PDFs can be built without the omitted raw
logs. Re-running statistical analysis from individual model calls requires those
local logs; running collection commands in a fresh checkout can issue new paid
requests and does not recover the original responses.

## Ongoing E7–E12 package

The E7–E12 protocols, selection, design verification, implementation, and focused
tests are committed separately. The active outputs under
`results/locobench_arr_experiments_7_12_20261211/` and construction data under
`data/locobench-arr-controls-v3/` remain local until collection and verification
finish. This checkpoint does not claim that package is complete.

## Private human-study materials

Submitted annotations, answer keys, and coordinator audit reports remain local.
The submission audit utility is included, but individual responses and preliminary
human-study findings are not part of this checkpoint.
