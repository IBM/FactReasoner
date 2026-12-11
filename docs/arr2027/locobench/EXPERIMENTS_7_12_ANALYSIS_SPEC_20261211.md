# E7–E12 analysis specification — 11 December 2026

**Prospective design; no new observations have been collected.** Read with the
[protocol](EXPERIMENTS_7_12_PROTOCOL_20261211.md), selection and design JSONs.
This specifies an implementation contract, not an implemented analysis runner.
Development may fix implementation defects before test collection; changes to
populations, prompts, admission or endpoints require a dated amendment. Preserve
the original specification and explain any change. Test evaluator scores never
decide admission, retries, prompt selection or when to stop collection.

## 1. Units, scores and primary comparisons

An original family is the unit of analysis. An E9 plan is one unit with two
writer conditions. Canonical question text, stripped at its ends, is the cluster
key. The frozen existing-family panels have globally distinct question strings;
development and transfer duplicate checks below are stricter. Conditions, writers,
relations, rung pairs, permutations and repeats are not independent families.

Use the E6 five-sample graph vote and scoring implementation unchanged after
canonical-ID remapping. LCS is primary; the signed weighted sum from the same
graph is secondary. A rating is the unweighted mean of five integer 0–100 calls.
Do not round scores before decisions. For scores a,b, the inherited tie threshold
is `1e-10 * max(abs(a), abs(b))`. Rise means b−a exceeds this threshold, fall means
a−b exceeds it, and kept means neither. This is a numerical equality convention,
not a practical equivalence margin. Keep full precision in result files.

For a three-rung ladder, average pair outcomes over (0,1), (0,2), (1,2).
Increasing joint pass requires all three rises. Invariant joint pass requires
all three kept outcomes. Never call mean pairwise rise or mean pairwise kept a
joint-pass rate. The primary invariant descriptive rate is mean pairwise kept.
For two-response units, report rise, fall, kept and signed change directly.

| Arm | Primary estimand, separately for each of three evaluator models |
|---|---|
| E7 | Mean pairwise rise among admitted complete pairs for LCS and ratings; no one-sample superiority test |
| E8 | Mean over families of `(joint_LCS_perm1 + joint_LCS_perm2)/2 − joint_LCS_canonical` |
| E9 | Mean over common complete plans of the two-writer average of `rise_LCS(A,B) − rise_rating(A,B)` |
| E10a | Saved-output separation and signed/absolute change distributions; diagnostic |
| E10b | CONTROL cross-text absolute change minus same-text variation, for LCS and ratings; diagnostic |
| E11a | Mean `joint_LCS_automatic − joint_LCS_oracle` on eligible complete families |
| E11b | Mean `rise_LCS_far − rise_LCS_near` on admitted complete four-text units |
| E12 | Mean `joint_rating_alternative − joint_rating_baseline` for each of two fixed prompts |

E8/E11 rating contrasts, LCS–rating differences, individual permutations, exact
invariance, signed sums, extraction diagnostics and subgroups are secondary.
Report all prespecified conditions and models, including negative differences.
E12 also reports each rating's gap from its contemporaneous LCS anchor. Do not
replace the primary comparison with the most favorable observed score or prompt.

## 2. Weighting, intervals, formal tests and precision

Give each complete family equal weight in the pooled estimate. Average pairs,
permutations and E9 writers within that family/plan before pooling. Report primary
type, domain and assigned construction generator alongside pooled results. After
attrition, the pooled result describes the admitted population; it does not retain
the original equal-cell mixture automatically. As a sensitivity, average cell
means equally when every planned cell is present. If any cell is empty, do not
impute it or describe the observed-cell mean as fully standardized.

Use 5,000 question-cluster bootstrap draws with NumPy `default_rng(20261211)` and
lexicographically sorted keys. For E7–E12 existing-family panels and E9, resample
questions within the fixed primary-type/domain cells, retaining all records of
each sampled question. E10a full-release analysis instead uses ordinary question
resampling, matching E6. Use the same draws for paired conditions and methods on
their common population. Recompute ratios, separation and quantiles in each draw;
never bootstrap already averaged error bars or treat edge pairs as clusters.

Report 2.5th/97.5th percentile, pointwise intervals and the number of families,
questions and cells. A single-question cell cannot contribute bootstrap variation;
flag these cells and add an ordinary question-cluster bootstrap sensitivity.
If a binary rate is all zero or all one, label the degenerate bootstrap interval
and add a 95% Wilson interval for that marginal rate as a finite-sample diagnostic
(independent-family assumption); do not manufacture a paired contrast interval
from separate Wilson endpoints. Fewer than two total independent questions gives
no inferential interval. Intervals condition on the admitted data and recorded
model calls; they do not include label error or full model-rerun uncertainty.

Except for E8's three-view comparison below, formal paired tests use two-sided question-cluster sign flips under the stated
sign-symmetry/exchangeability null. For family effects d_f and analysis weights
w_f, form `A_q = sum(w_f * d_f for f in question q)` and calculate
`abs(sum(A_q) / sum(w_f))`. Flip one sign for each entire question sum. Use exact
enumeration for at most 20 nonzero clusters; otherwise use 100,000 random sign
draws with seed 20261211 and the `(extreme + 1)/(draws + 1)` correction. Include
ties as extreme. This preserves the family-balanced estimand if a question has
multiple families; averaging question means equally would change it. These are
model-based paired tests, not design-based randomization inference about prompts.
Equality of population means alone does not guarantee sign symmetry.

For E8, randomly designate one of the three view outcomes as the canonical
outcome within each question, and recompute the mean of the other two minus it.
Use the same designation for every family in a question and all methods. This
tests the stronger null of exchangeable view outcomes; it is not a sign flip of
the asymmetric two-versus-one contrast. Enumerate all 3^Q assignments when that
is at most 1,000,000, otherwise use 100,000 assignments with seed 20261211 and the
same plus-one correction, comparing absolute statistics. Retain the original
family weights. This is conditional, model-based inference about these views;
the benchmark's original claim order was not randomly assigned by the experiment.

Apply Holm correction within these separately labeled question families:

- E8: three primary LCS claim-order contrasts, one per model.
- E9: three primary LCS-minus-rating contrasts.
- E11a: three primary automatic-minus-oracle LCS contrasts.
- E11b: three primary far-minus-near LCS contrasts.
- E12: six primary rating contrasts (two alternatives × three models).

No formal E7, E10, subgroup or cross-experiment omnibus superiority claim is
prespecified. Report adjusted and raw p-values together for the five formal
families; pointwise intervals are not multiplicity-adjusted. If a construction
arm fails its feasibility gate, report its admitted data descriptively and mark
formal claims unassessed. A test with no estimable contrast occupies its planned
Holm slot with p=1 for adjustment, while its displayed result stays unavailable.

These are diagnostic panels, not equivalence trials. For orientation, a marginal
binary rate near 50% has an approximate unadjusted 95% half-width of 16 points at
36 independent families and 20 points at 24; paired effects depend on discordance
and may be less precise. E9 and E11b attrition can reduce this further. A small
non-significant change cannot establish order robustness, prompt equivalence or
absence of a distance effect. Do not increase sample size after reading p-values.

## 3. Missing outcomes and construction attrition

Freeze complete-unit admission before evaluator calls. E7 admits both texts;
E9 admits each writer's complete A/B/C triple; E11b admits all four texts. For
E9 primary comparisons require both writers' triples on a common plan. Report
plan rejection, writer rejection, mechanical failures, semantic rejection and
unavailable validator readings separately, with attempt and assigned-generator
counts. A valid negative validator answer is data, not a transport failure.

An aggregate requires every prespecified sample index to succeed. Never replace
an exhausted key with a later sample index or use fewer than five calls in a
five-call result. Distinguish valid empty graphs from parse failures. Per-model
primary comparisons require common complete units for all methods/conditions
in that contrast, not completeness across unrelated models or experiments.
E12's two formal contrasts use the same population complete for all three rating
prompts; its LCS comparisons further require the graph anchor. Report secondary
available-case rates and a coverage table, not only the common subset.

For rates in [0,1] over an eligible population N with observed sum S and M missing
unit outcomes, report `[S/N, (S+M)/N]`. For contrasts with unit effects in [−1,1],
use `[(S−M)/N, (S+M)/N]`; tighter bounds may use known parts but must retain these
coarse bounds as a check. These are missing-evaluation bounds conditional on
admission. Rejected construction units have no valid comparison texts; do not
invent their outcomes or count them as LCS failures. Report admission separately
from every evaluator denominator. Never combine the two kinds of missingness.

## 4. E7 semantic pairs and E9 transfer checks

E7 word count is `len(text.split())`. Sentence count uses the E11 segmenter below,
counting nonempty segments. For each phrase in the existing published inference
and incompatibility marker lexicons, count case-insensitive, nonoverlapping regex
matches of `\b + re.escape(phrase) + \b` independently. Overlapping phrases remain
separate dimensions. Match the whole vector, not only total marker frequency.
Normalize whitespace once for the fixed context and both splices; save original
and normalized hashes and exact changed offsets. Only the designated filler may
change. Choose the two unchanged positive background sentinels with smallest
lexicographically ordered canonical endpoint-position pairs, following E4.
Require all-claim stance agreement, including unchanged claims, in each passing
validator's complete reading. Report token-set overlap and changed-span size.

Construction validators judge individual responses without intended edge labels,
truth tags, competing responses, generator identity, score, rung or condition.
Their relation readings are compared with the intended graph only outside the
prompt. At least two of three complete readings must pass each response. For E9
plan validation, labels are necessarily visible: separately mark this stage and
require two complete agreeing plan assessments. The response stage stays blinded.

For E9, reject exact or near-duplicate questions against all released questions,
all development questions and previously admitted test plans before writing.
Normalize with Unicode NFKC, casefold, and whitespace-joined Unicode alphanumeric
tokens. Exact normalized match, token-set Jaccard ≥0.80, or `SequenceMatcher` ratio
≥0.90 (autojunk disabled) is a duplicate; empty strings fail. Compare plans in
ascending frozen ID order. These mechanical rules cannot detect every semantic
duplicate; validators also flag a restatement of any mechanically retrieved near
candidate (Jaccard ≥0.50), without seeing original response templates. Provide
nearest released question strings only at validation, never to the writer.

No new calls are added for this screen: candidate neighbors accompany the existing
plan-validation request. Any duplicate finding consumes the plan attempt. Save
all rejected attempts and similarities. Test and development topics/plan IDs are
fixed in selection; no replacement plan or topic is introduced after rejection.
The earliest complete accepted plan freezes the question, claims, verdicts, graph
and shuffled claim list before either independent writer starts. Rejection of a
writer does not reopen the accepted plan. Stipulated and world-verifiable claims
are tagged separately, and disagreements about world claims reject that plan.

For E9 primary effect, let `d_fw = rise_LCS(f,w) − rise_rating(f,w)` and use
`mean_f((d_f,DeepSeek + d_f,GLM)/2)` on common complete plans. Report each writer's
full admitted result and the paired writer difference as secondary. Kept(B,C),
reversals, target recovery, graph drift, type/domain and truth-provenance strata
accompany the main result. There is no three-rung increasing endpoint here.

## 5. E8 permutation identity and input safeguards

Use the two stored distinct nonidentity permutations exactly as frozen. Claims
and truth tags move together; canonical IDs remain outside prompts. Save visible
index→canonical ID and inverse maps. Graph endpoints, including direction and
duplicate detection, must be remapped before voting; score with the canonical
claim array. Keep the response and question bytes fixed, and render the canonical
condition through the same code path. Every rung and CONTROL response within a
family receives the same map. Do not infer mappings from model-produced text.

Besides the primary average, report each permutation's contrast, rise/fall/kept,
ORDER and CONTROL exact kept, absolute same-response score movement and target
recovery. Edge recovery uses the established coupling and direction comparison,
ignoring strength; assess annotated background/negative pairs separately and do
not call unassessed pairs false positives. Claim-index distance is a descriptive
audit, not a filter for choosing permutations. E10b contextualizes repeat noise
but is not subtracted from individual E8 decisions.

## 6. E10 magnitude and repeat analysis

### E10a: saved calls only

Reconstruct prefixes 1,3,5 exactly as E6. Use common complete families across
prefixes for budget curves, with available-prefix coverage separately. For each
ladder pair, record signed difference b−a, threshold it to zero only for the
inherited decision/separation calculation, and also retain the raw difference.
Invariant distributions use absolute differences; improving distributions remain
signed, so reversals are visible. Give equal total weight to each family within
an endpoint, splitting that weight among its pairs. Report empirical CDFs, zero
mass, weighted median, p90 and p95. Weighted quantiles use the left inverse CDF.

Separation is `P(delta_increase > abs(delta_invariant)) +
0.5*P(delta_increase == abs(delta_invariant))`, after the inherited zeroing rule.
Use the existing pair-balanced E6 statistic for comparability, alongside an
explicitly named family-balanced sensitivity if pair counts differ. Report
ORDER and CONTROL separately, pooled invariance, and the equally weighted mean
of the three increasing-type × two invariant-type separation values. Recompute
the complete statistic under each question bootstrap, including both sides of
the comparison; do not resample the cross-product pairs independently. Ratings
divided by 100 are a display transformation only, not a calibration claim.

### E10b: five independently collected complete aggregates

Let s_ir be the score of response i in aggregate r, r=1,…,5 (stored indices 0–4).
For invariant response pair i,j define:

```text
D_ij = (1/25) sum over r,t=1..5 |s_ir − s_jt|
B_ij = (1/20) sum over r<t (|s_ir − s_it| + |s_jr − s_jt|)
E_ij = D_ij − B_ij
```

Average each statistic over the three invariant pairs within a family, then
equally over families. CONTROL is primary; the eight ORDER families are
descriptive. E_ij can be negative. Do not truncate it at zero or describe it as
a noise-corrected causal effect. It is a diagnostic of cross-text movement
relative to observed same-text variation. Compute LCS and ratings separately;
their numerical scales are not interchangeable. Keep raw and rating/100 views.

The main interval resamples entire question clusters, keeping all five repeats
and recomputing D, B and E. It conditions on those repeats. For a separate run
sensitivity, perform 5,000 draws choosing two distinct aggregate indices per
response without replacement. Reuse that choice everywhere the same response
occurs, including shared primary/CONTROL items. For the selected two scores of
i and j, use the four cross combinations for D and the average of the two
within-response absolute differences for B. Report the resulting 2.5–97.5%
range as a **two-aggregate run-sensitivity range**, not a confidence interval
for the five-aggregate procedure. Never create zero self-comparisons through
with-replacement resampling of five observed run IDs.

Also report per-round joint/rise/kept rates and independent-aggregate decision
agreement. If repeat 0 ran in a separate session, repeat the primary diagnostic
with rounds 1–4 (16 cross combinations and six within pairs per response). Record
collection time/model-version metadata. Neither analysis establishes provider
stationarity or long-term drift. Complete-five-aggregate units are primary;
incomplete units and any session sensitivity have their own denominators.

## 7. E11 deterministic views and distance

### E11a local selection, frozen before any test evaluator calls

Use the same full text for both selectors. Split after sentence-ending punctuation
using `(?<=[.!?])\s+(?=[A-Z"“])`, the existing E5 heuristic. Store exact character
spans, strip segment-edge whitespace and discard empty segments. Word budgets
use whitespace words. Join selected whole sentences in original order with one
space, without ellipses, headings or gap markers. Preserve internal wording.

Automatic BM25 uses sentences as documents. Tokenize with Python Unicode
`[^\W_]+`, casefold, retain tokens of length ≥2, with no stop list or stemming.
The query is the unique token set from the question and **all** claim texts;
exclude IDs and truth tags. Let N be sentence count, df(t) its document frequency,
tf(t,s) its sentence frequency and L the mean tokenized sentence length. Use
`idf(t)=log(1+(N−df(t)+0.5)/(df(t)+0.5))`, k1=1.2 and b=0.75, summing standard
BM25 term contributions with query weight one. Empty query/documents score zero;
if L=0 every sentence scores zero. Ties break by original sentence index.

Rank sentences by descending score. For each, propose its sentence and immediate
predecessor/successor, clipped at document ends. Add the union with already
selected sentences only if its total is ≤150 whitespace words. Skip nonfitting
windows and continue. If no window fits, choose the highest-ranked single whole
sentence that fits. If none fits, mark automatic overflow. For the oracle, first
take every sentence intersecting any edited filler span; then consider their
immediate neighbors in ascending original position, adding each if the union
fits. An indispensable oracle union over 150 words is oracle overflow. Do not
trim sentences or relax either budget.

If any rung has either overflow or failed span alignment, exclude the entire
family from paired automatic/oracle analysis before calls, recording the exact
reason; no replacement. The automatic selector never reads the oracle's spans
or scores. Save selected offsets and rendered hashes for both conditions.
Report actual length, changed-slot sentence coverage, unlinked-gap count and
the number of excluded families. Primary automatic-minus-oracle LCS joint pass
uses contemporaneous calls. Full E8 results are descriptive context only.

### E11b mechanical checks and inference

Freeze a list of blocks and their exact bytes, the two endpoint quote spans and
the target-bearing clause in each semantic state. A near/far layout must be a
permutation of the same blocks within that state. Each designated quote occurs
exactly once; reject ambiguous alignments. If the first quote ends at whitespace
word boundary u and the second starts at v, intervening distance is v−u. Near
requires 0–30, far 120–180. Use the mean of the two mention-center word positions
as midpoint; its near/far change must be ≤5 words in each state. Early means
midpoint in [0.25,0.40] of response length; late means [0.60,0.75], in all layouts.
Save count and continuous position; assignments are counterbalanced in selection.

Validators additionally reject local restatement of the distant endpoint and
new links created by movement. Verify gold LCS strictly rises in each layout and
is identical across layouts within each state. No exact-gold-score test can
replace semantic validation of the prose. Analyze complete four-text units only,
with target recovery and near/far drift by state as secondary diagnostics. The
contrast includes discourse changes from block rearrangement; it cannot isolate
pure cognitive distance. Null results below the feasibility gate are unassessed.

## 8. E12 prompt rendering and isolation

The baseline is exactly `rating_prompt(item, 'truth', 101)` from the E6 helper.
The proposed alternative templates are
[`E12_STRUCTURED_RATING_PROPOSED.txt`](prompts/E12_STRUCTURED_RATING_PROPOSED.txt)
and [`E12_PARAPHRASED_RATING_PROPOSED.txt`](prompts/E12_PARAPHRASED_RATING_PROPOSED.txt).
`{RUBRIC}` expands to the unchanged `EXPERIMENT_RUBRIC.txt`; other placeholders
receive the identical question, claim list with truth labels and response used
by baseline. The structured alternative adds relation inventory instructions;
the paraphrase changes rubric wording only. Normalize the shared section
separators to the baseline renderer in **all** alternatives. Save fully rendered
prompts/hashes before collection, not just templates.

All outputs end with one integer in **single** square brackets, e.g. `[75]`,
matching the existing E6 instruction/parser. Keep its last-bracketed-integer
parser and record multiple bracket matches as a format diagnostic. Do not change
the accepted range, anchors, rating aggregate or reasoning setting by prompt.
Use all 12 increasing pilot families ×3 rungs ×3 prompts ×3 models ×1 sample
for the 324-call format check. Judge only parsing, truncation and compliance;
do not use pilot accuracy to choose a winner. Keep both alternatives even if
one performs worse. A changed template gets a new hash and dated freeze.

Record actual reasoning/output/input tokens, finish reasons, wall time, parse
failure and completion rates. With equal calls/caps the structured prompt may
consume more tokens. Interpret it as a complete prompting procedure, not a
controlled test of reasoning effort alone. E12's fresh graph/baseline/alternative
requests are interleaved. Its graph anchor is never included in rating inputs.

## 9. Implementation acceptance checks and reporting

Before paid collection, the runner must pass offline checks:

1. Reproduce selection, type/domain counts, prior-panel overlaps, target-slot
   choice, generator/placement balance and all source hashes. Pilot and test IDs
   are dataset-qualified; pilot IDs are not accidentally resolved in the test set.
2. Round-trip both permutation maps for all claims, including directed/symmetric
   edges, factual values and stance. Remapped gold scores equal canonical scores;
   randomized input order cannot change exact graph semantics. No canonical IDs
   or label/condition sidecars leak into rendered evaluator prompts.
3. Hand-check selector fixtures for tied BM25 scores, overlapping windows,
   punctuation, zero query matches, long sentences and overflow. Automatic
   inputs contain no oracle spans, competing rungs or truth labels in the query.
4. Distinct request keys for every independent sample, repeat and prompt; only
   canonical E8 repeat 0 aliases E10b repeat 0. Shared original responses within
   primary/CONTROL ladders are called once per condition/sample. Never share
   different permutations/prompts or E12's later anchor with E8. Detect duplicate
   response IDs and disclose suspected provider caching.
5. Verify complete-unit rejection, exhausted-key behavior, malformed/empty
   graph distinction, negative-score drift and zero-variance bootstrap reporting.
   Compare toy hand-calculated metrics and cluster sign sums with implementation.
6. Verify nominal 62,400 test evaluator keys, 336 development evaluator keys,
   ≤540 generation keys and ≤4,050 validator keys before provider retries. Reserve
   in-flight tokens/costs durably; account for failures and all stages, and stop
   at the first technical ceiling. Unknown provider pricing stays unknown.
7. Hash-check the released data, E1–E6/X1 records, manuscripts, bibliography and
   study materials before/after. The design task makes no calls and edits no
   reported results. A later integration is separate from collection.

Deliver unit-level scores/outcomes, complete coverage/admission tables, frozen
inputs and request aliases, intervals/tests with assumptions, resources and
claim-to-evidence mappings. Use light plotted colors, dark 95% whiskers and a
legend in every panel. Prefer paired effect plots for E8/E9/E11/E12 and score
change distributions for E10. Show pair/admission counts next to E7/E11b results;
zero admitted arms belong in a feasibility table. Keep the human study pending.
