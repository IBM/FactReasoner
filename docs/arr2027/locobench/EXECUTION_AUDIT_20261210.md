# Prospective package execution — 10 December 2026

Status: **complete**. All 45,000 planned evaluator keys succeeded by 21:52 UTC on
10 December 2026. Automated analysis finished at 21:52:27; final offline verification
and reporting followed on 11 December. See the
[completed report](../../../results/locobench_arr_next_package_20261210/REPORT.md).
Manuscript integration followed on 11 December; see
[the integration audit](NEXT_RESULTS_INTEGRATION_AUDIT_20261211.md).
The frozen design documents retain their original design-stage wording.

The implementation is in `scripts/locobench_next_{common,construction,extraction,analysis,package}.py`.
Outputs are isolated in `results/locobench_arr_next_package_20261210/` and
`data/locobench-arr-controls-v2/`. The source manifest protects 4,981 existing files,
including the companion paper, prior outputs, benchmark data and study materials.

## Completed checks

- Neutral endpoint checks succeeded for all eight evaluator/construction/validation models.
- All 48 selected families reconstruct exactly for the local-view experiment; no alignment
  exclusions were needed. The intended local subgraphs preserve their declared gold order.
- X1 analyzed 11,865 usable saved graphs, separating historical full-release, fresh core
  and extension populations. Fifty-six historical records were excluded for incomplete
  sampling or recorded call errors; the exact IDs and reasons are retained.
- Recomputed LCS agrees with the existing reference calculation to at most 8.33e-16 on
  retained graphs. There are no contradictory annotated pairs in this snapshot.
- X1 retains unassessed predictions in its oracle graphs. Its published-label agreement
  is not human accuracy, and oracle changes jointly alter structure and weights.
- Focused offline tests cover numerical scoring, directed versus symmetric edges,
  unassessed additions, ambiguous factors, graph vote denominators, complete-unit
  rejection, text-only local views, bootstrap pairing, missing samples, restart
  reservations, controller locking, resource ceilings and an end-to-end known outcome.

See [the X1 report](../../../results/locobench_arr_next_package_20261210/extraction/REPORT.md)
for extraction results, with per-pair/contrast records and oracle estimates alongside it.

## Development correction before test construction

The initial implementation incorrectly hard-gated every background claim's stance and
all background annotations on each rewritten response. Development showed disagreement
on unchanged context, which the generator was not allowed to rewrite. The corrected gate
checks all edited endpoint stances and relations, plus two unchanged positive relations
chosen deterministically by claim position. It still checks preservation of every claim,
new links, fluency, scope and references. New-content flags apply to rewritten spans for
matched/decoy units. Distance units rewrite the full text, so their checks remain global.

Gemini sometimes exhausted its 8,192-token validator limit during development. The
amended configuration requests low reasoning effort with the same cap and model. Its
neutral probe passed. All earlier calls remain archived and charged; new validation
keys carry a separate version. Generator attempt keys and limits are preserved.

The bounded queue now keeps available workers busy while slower requests finish. The
controller uses 64 workers, within previous endpoint operating experience. Shared
in-flight reservations enforce the same $400 reported/reserved gateway cost and
350-million-token limits. No ceiling, population, evaluator, or required complete-unit
admission threshold was increased. The exact amendment and runtime configuration are
saved in the run directory and were hashed into the construction freeze.

The implementation also records two presentation details before test construction.
Matched/decoy templates and local-view span alignment use canonical whitespace; non-slot
words and their order stay fixed. E6 full views retain the released formatting, so the
local-view intervention includes that formatting change. The distance manipulation
counterbalances near-layout placement; a late near layout may start earlier in its far
version to fit the prescribed separation. Actual offsets are retained. This must not be
described as independently controlling endpoint position and distance.

## Collection history

Development finished at 15:08 UTC with 3/36 complete units admitted: one matched ladder,
two decoy pairs, and no distance units. These are construction diagnostics on the pilot,
not test-set results. The prompts/settings are frozen in `construction_freeze.json`, and
all 120 planned test units have entered generation.

Test construction finished at 15:36 UTC: 9/48 decoy pairs, 0/48 matched ladders, and
0/24 distance units passed complete-unit admission. All nine admitted pairs came from
the assigned GPT-6.1 generator (2 CHAIN, 4 CONFLICT, 3 SIGN). These controls are
feasibility-limited; they cannot support broad cue, generator, or distance-robustness claims.
All 48 local-view families remain eligible independently of these outcomes.

The controller stopped before its first evaluator call because the graph-prompt builder
omitted a required `mode` argument. The one-line repair supplies `mode="graph"` to the
unchanged v2 prompt. The original source and freeze are preserved; a hash-bound repair
amendment records the change. A test helper also regenerated the local-view file's
timestamp; all item content and view memberships were checked against the original frozen
manifest, and that test now uses a temporary directory. No admission decision changed.
All 12 tests and a complete 45,000-request rendering check passed before resumption.

The frozen request schedule contains 35,760 full-release calls, 8,640 local-view calls,
540 decoy calls and 60 decoy-repeat calls. All these requests completed. The controller
produced paired estimates, coverage, resource curves and figures after collection.
Rejected units and failed attempts remain visible. Feasibility-limited manipulations
are reported as such.

No human-study files or placeholders have been changed.

At 19:03 UTC the collector stopped after network timeouts across endpoints and one CB
HTTP 403, with 23,291/45,000 evaluator keys complete. New neutral checks at 19:22 UTC
succeeded for all three models, and collection resumed at 19:24 UTC from saved keys.
Previous outputs and failed-attempt counts were retained. The post-stop integrity check
also detected a changed macOS `.DS_Store` file; Finder metadata is now tracked separately,
while all 4,975 scientific source, study and prior-result files remain strictly checked.
All 13 focused tests pass. Partial analysis from the interruption is archived under
`interrupted_20261210T1903/`; it is not a final experimental result.

## Final verification — 11 December

- Exact planned and successful evaluator key sets match: 45,000/45,000, including
  every fixed sample index. All 4,500 five-call model/item/repeat groups are complete.
- The 171 failed evaluator attempts remain in the log and accounting. Successful keys
  and nonempty model/response IDs contain no duplicates; 2,996 exact prompt files match
  their frozen hashes.
- Fresh full-release joint pass is 91.1% versus 62.2% for GPT-6, 68.9% versus 41.7% for
  gpt-oss, and 90.6% versus 55.0% for Muse (LCS versus fine ratings, five calls each).
  Signed sums remain competitive; exact invariance remains weak. The report gives
  paired intervals, local-view results, admission limits and measured-resource curves.
- Final review found that the first automatic E4/E5 bootstrap did not stratify by
  primary type/domain as specified. The corrected analysis resamples questions within
  the admitted/eligible cells. E6 point estimates and intervals are unchanged.
- The sign-flip test now weights question-cluster sums to match the family-balanced
  reported estimand. Zero-admission arms are marked not estimable, rather than given
  a numerical p-value. Holm adjustment is retained within each experiment.
- Original analysis and its source are archived under
  `analysis_before_final_verification_20261211/`. No raw calls, frozen prompts,
  admission decisions or construction code changed. The correction and final hashes
  are recorded in `analysis_verification_amendment_20261211.json`.
- Accounted usage is 123,158,319 tokens and $172.13 gateway dollars, below both ceilings,
  with no in-flight reservations. CB/RITS dollar prices remain unknown, not zero.
- Fourteen focused offline tests pass, including a regression check for fixed
  type/domain composition. All 4,975 protected scientific files remain unchanged;
  Finder metadata is tracked separately. The pending human study remains untouched.

The machine-readable final checks are in
[final_verification.json](../../../results/locobench_arr_next_package_20261210/final_verification.json).
