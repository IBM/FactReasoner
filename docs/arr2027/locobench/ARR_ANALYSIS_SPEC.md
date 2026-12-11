# Offline analysis specification — 2026-12-09

Fixed before computing the review follow-up summaries. Implements P1 of the ARR fixing plan
without new model calls, new benchmark instances, relabeling or human-study analysis.

- Use the released test items/families and the existing reference/sweep configurations, including
  both available reasoning settings. Do not add newly available miners outside the published arms.
- Preserve the existing relative `1e-10` tie rule and net-vote endpoints. Add named diagnostics;
  do not replace the old endpoints or select a favorable tolerance/transform.
- Read the last successful stored answer for each item/run or pair/order, matching the reference
  evaluator's retry rule. Require both orders for a pairwise comparison. Compare computed decisions
  with the existing reference evaluator as a consistency check.
- Tabulate explicit `=/=` answers, opposed preferences, one equality plus one preference, and
  consistent preferences, separately for ORDER, CONTROL and Increase. Retain the normalized 3x3
  answer counts. Detect strict preference cycles on complete increasing ladders.
- For every rating configuration report rise/fall/tie, non-tie coverage and conditional rise,
  plus strictly increasing / nondecreasing-with-ties / reversed complete ladders. Compare first
  1, 3 and 5 unweighted ratings wherever all requested runs exist. Compare the five-run weighted
  aggregate with the five-run unweighted aggregate on common items. Do not reconstruct missing
  per-run probability weights from summary standard deviations.
- Estimate identical-input disagreement and mean absolute difference from all pairs of retained
  integer ratings, averaged within each response and then over responses. This is a single-call
  repeat diagnostic, not a repeat of the full three/five-call estimator. No independent second
  five-sample mined aggregate is assumed to exist.
- On gold and the five published mined graph arms, compare LCS with the unweighted signed count
  and the signed sum of the stored probabilities. Compare LCS/Lambda/W separation on identical
  graphs. Include per-type decisions, incomparable pairs, and a deterministic first example of
  each available direction of disagreement; do not select examples by narrative desirability.
- Preserve pooled invariance and separation; additionally report ORDER, CONTROL, equal-type
  invariance, and separation averaged equally over the three Increase x two Invariance types.
- Compare world-verifiable edited-claim ladders with their disjoint complement, including pair,
  ladder and question-cluster counts, per-type composition and overlapping-type contrasts.
  No extrapolation for empty strata. Include raw and type-standardized differences.
- Report each configuration's available item/pair/complete-ladder denominators and conservative
  missing-outcome bounds. Key paired comparisons use common complete observations.
- Report Increase results by type and rung step, with stance/precision changes and the existing
  length/marker diagnostics. Treat cue contrasts as exploratory with unadjusted intervals.
- Use 2,000 question-cluster bootstrap resamples, seed 0, shared across paired statistics. These
  intervals condition on recorded evaluator outputs. Never interpret models as independent
  replications or question-bootstrap intervals as full model-rerun uncertainty.

Artifacts: one reproducible offline generator, a JSON report with source hashes and full counts,
generated LaTeX tables/macros, manuscript definitions and a response matrix. If an input is absent,
report that absence; P2 experiments remain outside this offline revision.
