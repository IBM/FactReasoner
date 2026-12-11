# X1: extraction analysis from saved outputs — 10 December 2026

**Status: designed, not executed. No model calls or human-study data are required.** This is the inexpensive first stage of the [next experiment package](NEXT_EXPERIMENTS_PROTOCOL_20261210.md).

## 1. What is new

The repository already computes pair- and coupling-level precision/recall/F1 in `scripts/arr_slot3_eval.py::extraction`. That routine treats every mined relation absent from gold as a false positive. The new analysis must preserve that historical summary for reproducibility, but **must not interpret absence from a partially annotated graph as proof of an incorrect relation**.

X1 adds (a) a declared annotation universe, (b) recovery on edited versus background pairs, (c) errors on explicit negative pairs, (d) graph/weight changes under unchanged text and transformations, and (e) controlled score recomputations. These address which differences accompany benchmark failures. They measure agreement with the released model-derived annotations, not human-verified extraction accuracy.

## 2. Available inputs and scopes

| Input | Verified availability during design | Use |
|---|---|---|
| `data/locobench-slot3-test/items.jsonl` and `families.json` | 1,192 responses / 240 families | Claims, verdicts, stances, gold relations/non-relations, ladder membership and question clusters |
| `data/locobench-slot3-test/state.json` | Templates, slot definitions, fillers, construction readings/corrections | Identify manipulated pairs and explicitly unlinked filler states; align local text |
| `results/arr2027_slot3_test/arms/{arm}/records/` | 1,192 record files in each of five arms | Saved aggregate relations, weights, senses where present, and existing scores |
| E1–E3 `aggregate_graphs.json` | Seven configurations, three core repeats and one extension aggregate, with incomplete GLM coverage | Compare independent repeats and rewritten-text populations without invoking collection |
| E1–E3 `aggregate_scores.json`, `panel.json`, `analysis.json` | Saved scores, panel, coverage and prior raw-log snapshot metadata | Reproduce endpoints and join graphs to texts/expected comparisons |
| E1–E3 append-only `calls*.jsonl` | Referenced by the existing analysis snapshot | Recover raw sense/direction/band fields only where needed; no new calls |

The five historical arms are `graph_gpt6`, `graph_gptoss`, `graph_llama`, `pair_gptoss`, `pair_llama`. File counts are not assertions that every record is valid: validate record IDs, error fields, duplicate keys, sample counts and graph integrity on ingestion. Match inputs to source hashes. Freeze per-file hashes/committed JSONL byte prefixes when executing X1; never read a changing log as a completed snapshot.

Analyze historical full-release and fresh-panel populations separately. Do not pool their model settings, dates or repeats. Retain GLM's complete-case denominators and the earlier discontinued DeepSeek arm's exclusion. Fresh aggregate files omit discourse senses; coupling/direction analysis is directly available, while sense/band analysis requires the corresponding raw samples or historical `graph_vote` records. Missing metadata stays unavailable.

## 3. Annotation universe and pair identity

For each response, use claim IDs joined to the published claim positions. An unordered endpoint pair is the unit for relation existence. At the coupling level, directed entailment retains its source and target; symmetric couplings are canonically sorted. Do not penalize reversal of a symmetric relation. Separately retain discourse senses, since two senses may compile to the same truth-functional relation.

Build three disjoint sets:

1. **Positive annotated pairs:** published relations with non-`none` truth couplings, after the release's recorded corrections.
2. **Negative annotated pairs:** explicit `non_relations`, discourse-only `none` couplings, and manipulated slot states explicitly declared/read as unlinked in their construction records. A discourse-only relation is negative for a truth factor, not for discourse relation detection.
3. **Unassessed pairs:** every remaining endpoint pair. Report predictions here as *unassessed additions*, not false positives.

Published corrections take precedence over an earlier plan. Detect contradictions between positive and negative annotations and incompatible labels on the same pair. Quarantine those pairs, report them and do not silently select the label that benefits an evaluator. Absence of a pair from one rung's relation list alone does not create a negative label; require its explicit slot-state declaration or annotation. If that evidence is missing, mark the pair unassessed.

For each ladder, define the manipulated pair set from its changing slot assignments and construction records, cross-checking the expected gold difference. CONTROL has a manipulated passage even when its intended coupling is unchanged. ORDER has no relation-edit slots: all annotated pairs are background, and the manipulation is paragraph position. Do not use the observed mined difference to define the manipulated set.

Background is the remaining assessed pairs. Flag gold differences outside the intended manipulated set as specification anomalies, rather than attributing them to extraction. For each rung contrast, only pairs with stable gold labels count toward background-invariance error rates. Retain provenance strata (planned, committee-corrected, manually repaired) where the saved records support them; do not infer provenance from model agreement.

## 4. Measurements

### A. Recovery and explicit negatives

Report the following overall, by ladder type, and for manipulated/background pairs:

- Relation-existence precision/recall/F1 **within the assessed universe**, with TP/FP/FN counts and annotation coverage. Show micro totals and family-balanced rates separately; annotate undefined denominators instead of substituting zero.
- Exact coupling-and-direction recovery on positive annotated pairs.
- A mutually exclusive positive-pair partition: missed relation; wrong coupling; correct directed coupling but wrong direction; exact structural recovery. Predictions with duplicate or incompatible factors get a separate ambiguity flag. A predicted set containing the correct relation plus an extra wrong factor is not exact recovery.
- Factor false-positive rate on explicitly negative pairs, with negatives split into unlinked slots, declared non-relations, and discourse-only links.
- Unassessed additions per response, reported without a correctness label.
- Optional sense confusion on records with the needed metadata. Separate sense disagreements that preserve the compiled coupling from those that change it. Do not require sense identity to count a correct LCS factor.

Bootstrap by question, retaining all repeated rungs of a family. Shared rungs appear once in response-level summaries; ladder-specific summaries may reuse them, but resampling must preserve that dependence. Weight repeated observations within a response before pooling across families. Do not inflate sample size by counting identical background edges across many rungs as independent trials.

### B. Changes where the intended graph is unchanged

For ORDER and CONTROL, and for the unchanged portion of improving ladders, report:

- fractions of assessed pairs whose predicted existence, coupling or direction changes;
- additions/drops/type flips on stable-gold pairs;
- absolute probability changes on structurally matched retained edges;
- changes in the set of unassessed additions, labelled as graph drift rather than annotation error;
- LCS and signed-sum changes on the same saved graphs.

Compare transformed texts against identical-text repeats using the fresh panel's three disjoint graph aggregates. For each response/pair, average eligible repeat comparisons first; use the previous question/run sensitivity scheme and clearly label its three-repeat limitation. Do not pool historical five-sample consensus graphs with independent fresh aggregates as if they were same-setting repeats.

Report structural drift and weight drift separately. Gold strength bands and vote-share weights are not calibrated probabilities of annotation correctness, so this is not a calibration study. E1's single rewritten-text aggregate does not support its own same-text repeat estimate; do not transfer original-panel noise as if measured on the rewritten text.

### C. Link extraction differences to ladder failures

Use all complete ladders, including successful ones, rather than selecting only failures. Tabulate ordering/stability outcomes against:

1. correct recovery of manipulated pairs in all rungs;
2. omission or incorrect structure on manipulated pairs;
3. drift on stable background pairs;
4. weight changes and unassessed additions.

These categories can overlap. Report joint counts instead of an additive percentage attribution. A high correlation with a failure category is descriptive, not proof of the cause of a score error.

### D. Controlled score recomputations

For each complete response, recompute LCS and the signed sum on a two-by-two set of hybrid graphs:

| Graph | Manipulated assessed pairs | Background assessed pairs | Unassessed predictions |
|---|---|---|---|
| Observed | Mined | Mined | Retained |
| Edited-pair oracle | Published gold | Mined | Retained |
| Background oracle | Mined | Published gold | Retained |
| Both oracles | Published gold | Published gold | Retained |

Replacing an assessed negative removes mined factors on that pair. Replacing a positive inserts the published coupling with the published band-midpoint weight. Use the identical fixed claim universe, verdict assignment and prior. Label these as **joint structure-and-weight oracle changes**; their gains do not isolate structure from weights.

Add a weight-only sensitivity on already structurally correct assessed edges by replacing their mined weights with published midpoints. Do not infer gold weights for unassessed edges. Report rescues, newly introduced failures and paired changes, rather than assuming an oracle must improve every mined graph's ranking. Graph interactions make individual repairs non-additive, and the retained unknown part can prevent a fully correct ordering.

These are offline score interventions, not deployable methods, new benchmark entrants or causal estimates of the percentage of errors due to each module. They must not replace the observed-results columns.

## 5. Statistics, examples and validation

Use 5,000 paired question-cluster bootstrap draws, seed 20261210. Keep all configurations/replicates of a sampled question together. Paired method/repair comparisons use common complete observations. Do not pool different populations or treat model families as independent replications. Confidence intervals condition on saved calls except explicitly labelled repeat sensitivity. Analyses are exploratory; report effect sizes and intervals without a large collection of uncorrected significance claims.

Select qualitative examples by a fixed rule: for each available error category, the smallest SHA-256 of `20261210:extraction-example:<dataset>:<item_id>:<pair>` on valid complete observations. Show the relevant text, claims/labels, published annotation, mined relation and score effect. Include a correct-recovery example and a case where a gold repair does not help, if such cases exist. State empty categories rather than searching for a preferred narrative.

Implementation must verify:

- saved item IDs/claim IDs and annotated-pair partitions are consistent;
- symmetric reversals do not count as errors, directed reversals do;
- unassessed additions do not contribute to assessed FP counts;
- a correctly predicted relation plus an incompatible extra factor is not exact recovery;
- explicit discourse-only links stay negative only at the truth-factor level;
- published corrections override earlier plans without erasing their provenance;
- regenerated observed LCS/signed sums reproduce saved scores and rung decisions;
- manipulating one hybrid-graph component leaves every other component unchanged;
- missing repeats/records remain missing and comparisons retain shared denominators;
- examples obey the deterministic selection rule;
- all historical data/results and pending study files retain their starting hashes.

Test these substantive cases with small synthetic graphs and a few saved records. Do not start a collection client. Existing analysis helpers can write caches when called: use a new output directory or read the saved aggregates directly, rather than running an old generator over accepted artifacts.

## 6. Deliverables and scope boundary

Create a standalone offline runner, a source/coverage manifest, per-pair and per-contrast diagnostic records, aggregate JSON with intervals, one compact error plot/table and deterministically selected examples. Expected output location: `results/locobench_arr_next_package_20261210/extraction/`.

The paper should ultimately receive a short finding about which extraction differences accompany its failures, backed by the detailed appendix. The numerical findings are not known at design time. The existing whole-graph F1 remains an archived closed-world comparison; the new restricted-universe analysis must state its different denominator. No new model calls, human-study analysis or changes to benchmark gold labels are part of X1.
