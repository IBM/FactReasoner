# Incompatibility v3: explicit event, speaker, time and quantity scope

V3 improves the auditability of scope decisions and removes several known false
alarms. It is a precision-oriented experimental option, with a mixed recall
tradeoff. **It should not replace v1 as the default or be described as a general
contradiction-recall improvement.** All results use the configured `gpt-6-sol`
service. The ARR paper artifacts and original datasets are unchanged.

## New-item confirmation

V2 proposes candidates; v3 evaluates exactly those candidate pairs. ChatProtect
pairs are verified directly. “Combined” includes logical and contextual findings,
but excludes reported disagreements. Positive counts measure annotated-target
localization; control counts measure document alarms.

| Dataset / label | Paired n | V2 strict | V3 strict | V2 combined | V3 combined |
|---|---:|---:|---:|---:|---:|
| ChatProtect positives | 30 | 16 | 3 | 22 | 23 |
| ChatProtect controls | 20 | 0 | 0 | 0 | 0 |
| ContraDoc positives | 35 | 10 | 4 | 16 | 11 |
| ContraDoc clean controls | 38 | 4 | 1 | 10 | 5 |

For combined findings, the cluster-bootstrap paired differences (v3 minus v2,
2,000 resamples) are:

- ChatProtect positive recovery: +3.3 percentage points, 95% interval −7.7 to +15.2.
- ContraDoc positive recovery: −14.3 points, interval −25.6 to −3.2.
- ContraDoc control alarms: −13.2 points, interval −26.3 to −2.6.

The reduction in ContraDoc alarms comes with lost benchmark positives. The small
ChatProtect gain does not establish a reliable recall improvement. Many previously
strict findings now explicitly require event-identity or exclusivity assumptions;
the strict-only decrease is substantial and must not be hidden by combining labels.

The selection contained 130 items: 30 positive/20 control ChatProtect pairs and
40 positive/40 clean ContraDoc documents. Six v2 items failed at the API content
filter (four positives, two controls), and one additional ContraDoc positive
failed during v3 resolution. These seven are unavailable, not negative detections.
The comparison therefore has 123 complete pairs. For v3 ContraDoc positives, the
full planned-sample combined rate lies between 11/40 and 16/40, depending on the
unavailable items. Reference-endpoint recovery also declines, from 14/28 to 9/28;
annotated-target results are a localization proxy, not semantic adjudications.

The seed is 20261215. Selection excludes all prior pilot/v1/v2 IDs. ContraDoc also
excludes prior source groups and near duplicates at five-word Jaccard ≥0.6.
ChatProtect uses new pairs on previously seen topics: no untouched topics remain.
This is new-item confirmation following development tuning, not a new-topic test.
The final policy was frozen before running v3 confirmation; its hashes are in
[`scope_policy_freeze.json`](scope_policy_freeze.json).

## What changed

1. A resolver extracts two grounded scope frames before any contradiction verdict:
   event/attribute, speaker and commitment mode, situational time, and quantities
   with measure, population, period, aggregation, bounds and units.
2. A separate verifier checks the frames against the original text. It can record
   additional conditional assumptions. Every such conflict remains contextual.
3. When a frame is materially wrong, one bounded repair pass revisits the source,
   followed by independent verification. Original frames and feedback are retained.
   Still-invalid frames remain uncertain; candidate endpoints never change.
4. Code compares supported numeric intervals with exact rational arithmetic,
   including unit/rate conversion and subset-versus-whole constraints. Separate
   state times differ from competing time values asserted for one event.
5. Conflicting attributed accounts have a separate `reported_disagreement` label.
   They remain visible but never enter the author-contradiction graph, even with
   contextual findings enabled. Corrections and retractions are compatible updates.

Normal candidates need two model calls instead of v2's one verification call;
repaired candidates need four, excluding schema retries. Document search is
unchanged from v2. This experiment isolates interpretation and does not test a
larger candidate search budget.

## Development and concrete cases

Development comprises all 159 completed v2 confirmation items plus four previously
observed diagnostic cases. These are retrospective results and informed the
implementation; they are not independent confirmation.

| Dataset / label | n | V2 combined | V3 combined |
|---|---:|---:|---:|
| ChatProtect positives | 41 | 29 | 27 |
| ChatProtect controls | 20 | 0 | 0 |
| ContraDoc positives | 51 | 22 | 20 |
| ContraDoc clean controls | 51 | 9 | 6 |

Useful corrected or preserved interpretations:

- `cdn-wiki_train_29438-orig`: the Hall of Fame biography and other sports databases
  disagree about Wistert's career starts. This is a reported disagreement, without
  an author-contradiction factor.
- `cdn-wiki_train_29157-orig`: “again” and the February dates bound the later
  two-week spell. The January number-one position is compatible. Conflicting
  songwriting accounts are separately retained as reported disagreements.
- `cd-3489738256_3-b`: “up to 600 million” and “100” per second have overlapping
  intervals. The annotation is broader than a strict numeric contradiction.
- `cd-3488771855_1-b`: Buck's happy/unhappy descriptions remain a contextual
  conflict under the stated same-period reading.
- `cp-c_c_glm0.25-3534-d1`: different PhD institutions remain a contextual conflict,
  with same-degree identity recorded explicitly.
- `cd-3489738229_2-b`: San Bruno versus Los Angeles for the pipeline explosion
  remains conditional on one incident/site, rather than being lost because the
  resolver overstated explicit identity.

The first development policy was overly brittle: it rejected some contextual
findings when the resolver omitted an assumption, and immediately abstained on
materially invalid frames. The final implementation adds verifier assumptions
and a single repair pass. Initial outputs are retained in `development_v3` and
the final outputs in `development_v3_repaired`. Unchanged grounded resolver
completions were reused by their exact prompt/cache keys; final verification was
rerun. Initial policy source snapshots are retained locally in `initial_policy`.

## Remaining errors and label-policy choices

The new-item ContraDoc losses include a decision not to search followed by a
search, an immediate-help versus delayed-help narrative, and claims attributed to
a lawyer or the CDC. A decision need not determine the later action, and a report
need not be endorsed, but the detector can also overuse these distinctions to
excuse an intended contradiction. **Separating neutral attribution from endorsed
sourced facts remains unresolved.** The army-assignment ChatProtect example also
shows the model allowing different times that are not explicitly supplied.

Reported disagreements are useful evidence, but counting all of them as document
contradictions reverses much of the control benefit. On confirmation, adding them
to the content-conflict inventory gives 16/35 ContraDoc positives and 11/38 clean
control alarms, versus 11/35 and 5/38 for logical+contextual findings. This is a
different output policy, not a recall gain for the same logical task. Five positive
targets contain reported disagreements; they do not all coincide with the five
lost v2 detections. Full counts are in `comparison.json`.

Numeric arithmetic is conditional on faithful scope extraction. Exact quotes do
not prove correct event identity, attribution, population inclusion, or aggregation.
Unsupported units, imprecise quantities and complex temporal reasoning remain
model-dependent. One development candidate remained uncertain after repair because
the verifier expected a numeric frame for an explicitly estimated quantity while
the resolver appropriately avoided unjustified exact bounds.

For the next iteration, the most useful targets are endorsement scope, avoiding
unsupported event/time separation, and representing approximate quantities without
inventing tolerance bounds. Simply expanding proposals would not address these
verification losses: candidates covered 30/35 confirmation ContraDoc positive
targets, while only 11 were accepted under the combined policy.

## Validation and artifacts

- 104 automated tests passed, covering arithmetic, grounding, attribution,
  conditional assumptions, bounded repair, cache behavior and graph integration.
- Both v2 and final v3 passed all 18 live synthetic scope checks. These are
  development regressions; their success alone is not evidence of improvement.
- All 286 completed final item records and 492 candidate findings were audited:
  frozen input/config/candidate hashes, source quotes, scope schema, deterministic
  verdict replay, recomputed target/reference metrics, graph export and clause
  evidence. No reported disagreement entered either graph.
- Development repaired 9 candidates, of which 8 passed subsequent frame validation;
  confirmation repaired 6, all validated. Validation does not imply a positive
  contradiction verdict. Final records contain 40 reported-disagreement findings.
- Lint and whitespace checks passed. No final v3 completion was truncated; one
  confirmation item was unavailable at the API content filter, in addition to the
  six unavailable candidate-source items.

[`comparison.json`](comparison.json) contains paired counts, clustered intervals,
reported-disagreement diagnostics and audits. `development_transitions.json` and
`confirmation_transitions.json` identify changed item verdicts. Each run directory
contains its frozen manifest, configuration and summary. Dataset links, raw calls,
item records and logs remain local and ignored by Git.

Reproduction entry points (only `run` calls the model API):

```sh
.venv/bin/python scripts/prepare_incompatibility_v3.py
.venv/bin/python -u scripts/run_incompatibility.py run --scope-checks --variant v3 --out results/incompatibility_v3_20261212/scope_checks_v3_repaired --workers 6
.venv/bin/python -u scripts/run_incompatibility.py run --variant v2 --samples 2 --out results/incompatibility_v3_20261212/confirmation_v2 --workers 12
.venv/bin/python -u scripts/run_incompatibility.py run --variant v3 --out results/incompatibility_v3_20261212/development_v3_repaired --candidate-source results/incompatibility_v3_20261212/development_candidates --compare-out results/incompatibility_v3_20261212/development_candidates --workers 8
.venv/bin/python -u scripts/run_incompatibility.py run --variant v3 --out results/incompatibility_v3_20261212/confirmation_v3_repaired --candidate-source results/incompatibility_v3_20261212/confirmation_v2 --compare-out results/incompatibility_v3_20261212/confirmation_v2 --workers 12
.venv/bin/python scripts/analyze_incompatibility_v3.py
```

For application usage and graph semantics, see the
[detector guide](../../docs/arr2027/coherence/INCOMPATIBILITY_DETECTOR.md).
