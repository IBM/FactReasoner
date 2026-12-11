# LoCoBench ARR surface-control extension v1

This is a separate, model-validated diagnostic extension of the frozen 48-family ARR panel.
It does not replace or edit `data/locobench-slot3-test`.

- `generation.json`: all structurally valid filler variants and failed structural attempts.
- `candidates.json`: 324 generated full-response candidates from 36 increasing families.
- `manifest.json`: frozen admission decisions, 170 admitted responses, 193 contrasts,
  per-validator votes and one missing validator response. Admission preceded extension scoring.
- `*.infrastructure-abort.json`: the empty snapshot from the denied initial generator;
  this is an infrastructure failure, not an experimental rejection population.

The extension has matched short/long relation improvements, crossed length contrasts,
same-graph length variants, and original-length marker-neutralizing paraphrases. No family
has all six short/long cells, or all nine cells, admitted. Report cellwise attrition and paired
common-cell comparisons; do not interpret unpaired column differences as a length effect.
Some original-length paraphrases do not change the marker count. All are paraphrase contrasts,
not pure token interventions. Semantic admission is model-based; no human-study findings are used.

Source selection, constraints, validator criteria, settings and amendments are in
`docs/arr2027/locobench/EXPERIMENTS_1_3_PROTOCOL.md`. Complete evaluator records and analysis
are in `results/locobench_arr_experiments_20261209`. The manifest and candidate hashes are
recorded in each analysis snapshot. Preserve the frozen files when regenerating results.
