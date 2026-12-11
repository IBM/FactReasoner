# LoCoBench experiments E7–E12 — design, 11 December 2026

**Status: design only. No new model calls, candidate responses or experimental results.**
This package follows the completed E1–E6 and X1 work. Its purpose is to test the
remaining semantic, presentation, transfer and stability questions, not to obtain
an LCS win. Null, reversed and feasibility-limited findings are valid outcomes.
The human study remains pending and is outside this package.

The deterministic populations, claim permutations and request estimates are in
[`experiments_7_12_selection.json`](experiments_7_12_selection.json) and
[`experiments_7_12_design.json`](experiments_7_12_design.json). Statistical definitions
and implementation checks are in the [analysis specification](EXPERIMENTS_7_12_ANALYSIS_SPEC_20261211.md).
The offline design builder is `scripts/locobench_design_experiments_7_12.py`.

## 1. Questions, priorities and limits

| Experiment | Question | Main comparison | Scope of the answer |
|---|---|---|---|
| E7 — semantic pairs | Can evaluators distinguish a relation change with stance and selected surface counts fixed? | Two complete, validated responses per family | Sensitivity to the stated relation within the admitted population; not freedom from all lexical cues |
| E8 — claim order | Does the supplied claim arrangement help the evaluator? | Canonical claim list versus two fixed random permutations | Robustness to list order and renumbering; not evidence that positions alone solve the task |
| E9 — new writing | Does the comparison extend to new questions and independently written templates? | LCS and ratings on new plans realized by two generators | Transfer to these generators and plans, not unrestricted natural responses |
| E10 — stability | How large are score changes, and how much is repeat variation? | Saved E6 separation/distributions; five independent complete aggregates on a subset | Practical scale of changes and sampling variability under the observed configuration |
| E11 — context | Can a fixed automatic selector find useful passages, and does separation of endpoints hurt? | Automatic versus oracle local views; far versus near semantic pairs | Localization under supplied claims; controlled distance and placement diagnostics |
| E12 — rating prompts | Does a stronger structured judge or a rubric paraphrase change the gap? | Two fixed alternatives versus a contemporaneous baseline rating | Prompt sensitivity of the stated single-response procedures |

The **core package** is E10a offline, E8, E10b and the admitted E7 pairs. E9, E11
and E12 form a separately reported extension. This ordering is about research
priority and readiness, not whether earlier results favor a method. Fix the
enabled scope and request schedule before evaluator outputs are inspected.
Construction failures in one arm do not cancel independent arms or trigger
unplanned replacement cases.

## 2. Shared evaluator configuration and data protection

Use the three E6 evaluator configurations unchanged:

| Short name | Full model name | Setting |
|---|---|---|
| GPT-6 | GPT-6-Sol | Existing provider defaults, with returned metadata recorded |
| gpt-oss | gpt-oss-120b | Temperature 0.7 |
| Muse | Muse-Spark-Open-816B-A42B-NVFP4 | Minimum requested effort; returned reasoning can remain |

Each graph aggregate contains five new independent calls. Each rating is the mean
of five new integer 0–100 ratings. Keep the E6 graph prompt, truth-aware baseline
rubric, taxonomy, vote and weight rules, 0.55 resolved-conflict discount, clipping,
flat prior and verdict-world LCS. Compute the signed sum from the same graphs as
a secondary result without additional calls. Graph requests have a 16,000-token
output cap; all rating prompts have a 4,096-token cap. These settings do not make
actual tokens, reasoning effort or costs equal.

Reuse E6 outputs only for **E10a offline** and planning. E8's canonical anchor is
fresh, so a claim permutation is not confounded with a different collection
period. E10b explicitly shares that new canonical aggregate as repeat 0. E12
collects its own contemporaneous graph and baseline-rating anchor because the
extension may run later. Its new ratings must not be compared as a causal prompt
change against an earlier collection period.

Use new outputs under `results/locobench_arr_experiments_7_12_20261211/` and new
constructed data under `data/locobench-arr-controls-v3/`. Preserve the release,
E1–E6, X1, companion manuscript and study files. No old admission decision,
missing sample, numerical result or source annotation is overwritten.

## 3. Fixed panels and prospective transfer plans

The selection builder uses only released family metadata, prior-panel membership
and a SHA-256 ordering, never evaluator outcomes. It requires a CONTROL ladder,
selects globally distinct stripped questions, and prioritizes questions absent
from both earlier panels. Within each primary-type/domain cell, choose four
increasing families or three ORDER families. No failed family is replaced later.

| Use | Families | Composition | Previously used panel questions |
|---|---:|---|---:|
| E7 | 48 | Four per increasing-type/domain cell | 4 |
| E8 | 48 | Three per cell across CHAIN, CONFLICT, SIGN and ORDER | 3 |
| E10b | 32 | First two E8 families per type/domain cell | 2 |
| E11a, E11b, E12 | 24 each | First two increasing families per type/domain cell | 2 |

There are no SIGN/Social Sciences questions unused by both earlier panels, so
strict disjointness would remove a whole cell. The small overlap is declared
before outcomes. **All these panels reuse released families**: even a question
unused by E1/E4 already has full-release evaluations. None is a new held-out test.
E8's primary and CONTROL ladders have 240 unique responses, 36 increasing ladders,
12 ORDER ladders and 48 CONTROL ladders. E10b contains 160 responses, 24 increasing,
8 ORDER and 32 CONTROL ladders.

E9 instead reserves 24 new plan IDs, two per increasing-type/domain cell, with
topics fixed in the selection file. Actual questions, claims and templates have
not been generated. Development uses six separate new plans and never enters
the test population. Exact and near-duplicate checks against development and
all released questions occur before test admission (analysis specification).
The transfer test is prospective with respect to its generated text, not a
claim that its topics or task definition were never seen before.

The selection file also freezes the 12 released increasing pilot families,
their six-family distance subset, and six prospective transfer development
slots. Pilot questions do not overlap this package's selected test questions.
The released pilot covers only one domain per increasing type, so it supports
development checks rather than a cross-domain validity claim.

## 4. E7 — simpler, complete semantic pairs

### Intervention

For each of the 48 selected increasing families, construct **one two-response
pair**, changing one designated relation. The target slot is fixed by a hash
ordering of edited slots. Use the middle primary rung as the fixed surrounding
text; other slot states remain unchanged. Canonicalize whitespace identically
for both members and retain the unedited words and their order exactly.

| Type | Lower member | Higher member | Stance requirement |
|---|---|---|---|
| CONFLICT | Endorsed incompatibility between the two true claims | Discourse-only or unlinked presentation | Same stance for every claim |
| CHAIN | Unlinked or discourse-only presentation | Endorsed inference between the same true claims | Same stance for every claim |
| SIGN | Bare denial of the false claim without grounding in the true claim | Refutation grounded in the true claim | The false claim is denied in both |

Hold claims, verdicts, all stances and stance-aware factual precision fixed.
Within each pair, match full-response whitespace word count, sentence count
under the frozen segmenter, and the count of each phrase in the published marker
lexicons. **There is no prescribed absolute filler length and no blanket ban on
all markers.** Jointly write the two natural versions, then repair unequal
counts within the same bounded unit attempt process. This removes the old
requirement to hit an externally imposed per-slot length or six-cell design.
It does not weaken the semantic admission requirement. Record lexical overlap
and the exact changed span; matched counts do not imply identical language.

For each type/domain cell, alternate GPT-6.1 and DeepSeek with reasoning disabled:
24 assigned families each, fixed across retries. These generators rewrite old
contexts, so E7 itself is not the independent-template test. Relations must be
drawn in ordinary subject-matter prose, without simply announcing compatibility
between “claims/statements,” inventing attributions or adding third-claim links.
Quotation or negation is not automatically treated as absence of a relation.

### Admission and feasibility gates

Debug on 12 excluded pilot families (four per type, with six assigned to each
generator). Permit three complete-pair generation attempts, each at most one
provider attempt. Before test generation, require at least eight admitted pilot
pairs, at least two per type and at least three from each generator. Otherwise
record the development failure and leave E7 test construction unrun under this
version. Changing a failed design requires a separately dated development
amendment, not a post-result relaxation of the test gates.

Use GPT-6 Luna, Gemini 3.1 Pro at low effort and Llama 3.3 as blinded validators.
Each reads one full response, the claims and the indicated span; it does not see
the competing response, intended relation, type, generator or expected order.
At least two validators must pass the complete required reading: edited relation,
direction, endpoint stance, preservation of all claims, no new links/claims,
scope/reference validity, absence of relation-announcing metadiscourse, and
fluency at least 4/5. Two deterministic unchanged positive background relations
are sentinels; the unchanged rest is checked by exact splice preservation.
Report all readings, not just the majority. Resolve no test disagreement using
evaluator scores. Exact gold scoring must verify the desired rise.

The earliest valid **complete pair** is admitted; partial pairs never count.
Report all admitted pairs, but label population conclusions feasibility-limited
if fewer than 24 pairs, fewer than six per type, fewer than eight per assigned
generator, or an empty type/domain cell remain. Do not infer robustness across
generators from a pooled result dominated by one generator.

Primary outcome: strict rise on admitted pairs, separately for each evaluator.
Report rating and LCS differences, target-edge recovery, reversals/ties, assigned
generator and type strata, plus exact cue audits. This is a pair experiment;
do not label its success rate as three-rung joint pass. Retain E4's zero/nine
admission findings unchanged.

## 5. E8 — claim-order permutation

Keep each of the 240 responses byte-for-byte identical. Evaluate the original
claim list and two fixed uniformly sampled nonidentity permutations, recorded
in the selection JSON. Use each permutation consistently for every response in
the same family. Do not select permutations because they separate gold endpoints,
look difficult, or produce a large score change.

Display claims in the chosen order and renumber their visible positions 1…n.
For the rating prompt, move truth labels with their claims. Keep internal
canonical claim IDs in a private mapping, never in the evaluator prompt.
Map returned graph endpoints back to those canonical IDs **before voting,
gold comparison or scoring**. Factual values and relation direction must map
with identities, not with the old displayed positions. The graph scorer uses
the canonical claim array. Offline round-trip and gold-score checks must prove
that this transformation changes no intended graph or score.

Primary contrast: per-family mean LCS joint pass across the two permuted views
minus canonical LCS joint pass, on the 36 increasing families. Ratings are a
secondary comparison. Report both
permutations individually, ORDER/CONTROL kept, same-response score movement,
edited/background recovery and the distribution of claim-index distances.
Use the 32-family canonical repeats from E10b to contextualize sampling movement,
without subtracting noise from individual outcomes. The experiment jointly
changes list order and visible numbering, so it cannot separate those two effects.
Two sampled permutations also do not establish invariance to every ordering.

Claim positions are constant within a source ladder and cannot by themselves
explain its correct ordering. The question is whether the canonical arrangement
provides useful search structure or a representation cue to the extractor.

## 6. E9 — new questions and independent templates

Construct 24 new plans with 12–14 claims, two false claims, supplied verdicts and
a small background graph. GPT-6.1-Sol is the planner; it receives only the task
definition, assigned topic/type and schema, not released fillers or reference
scores. Before any evaluator calls, validators check claim-label consistency
with the question and the complete proposed relation inventory. Stipulated
truth values must be explicit and tagged; world claims require committee
agreement, with disputed plans rejected. This remains model validation, not
human accuracy or a substitute for the pending study.

For each plan, **DeepSeek with reasoning disabled and GLM at low effort write
independent full templates** from the same question, claims and graphs. Neither
sees the other's prose or the released templates. There is no endpoint-adjacency
requirement in the supplied claim list; its order is fixed by an outcome-blind
permutation of the planned claim IDs. Texts have a 350–650 word target range;
unlike E7, word/marker matching is not an admission condition.

Each writer produces three responses: lower A, improved B, and C, which
paraphrases a specified unchanged background relation in B. All three share
claims, labels and stance. A→B uses the E7 semantic intervention; B→C preserves
the whole intended graph. Primary outcomes are rise(A,B) and kept(B,C), not
the original three-increasing-rung joint-pass metric.

The three validators inspect every response independently of its intended
labels, reading the designated target and the proposed assessed pair universe,
and checking omissions, extra relations, stance, fluency and references. All
three responses must pass for a writer/plan unit. Require exact intended graph
ordering and invariance. Up to three plan attempts and three writing attempts
per writer/plan are permitted, without replacing the fixed plan IDs or topics.

Development uses six new plans, two per type. Proceed to test construction only
if each writer admits at least four development triples and at least three
plans, covering all types, are complete for both writers. Test analysis reports
each writer's admitted population, as well as the **common complete plans**
used for paired writer comparisons and the primary pooled LCS–rating contrast.
Fewer than 16 common plans, fewer than four per type or a missing domain is
feasibility-limited. Do not change writers after seeing evaluator performance.

Test whether the LCS–rating rise difference persists on these new texts. Differences
from historical benchmark rates are descriptive because content and population
also change. The two writers are conditions on the same plans, not 48 independent
questions or a random sample of all model families.

## 7. E10 — stability magnitude and independent repeats

### E10a: offline first

Use all complete E6 aggregates at the fixed 1/3/5 prefixes. Report the existing
separation statistic, including separate ORDER and CONTROL comparisons, for LCS,
fine ratings and signed sums. Plot signed improving changes and absolute invariant
changes, including their zeros, medians and 90th/95th percentiles. For display,
ratings may be divided by 100; keep raw values as well. Equal bounded ranges do
not imply equal calibration. Show the original exact-kept measure alongside these
distributions; do not replace it with a tolerance chosen after seeing results.

No API calls are needed. Five samples in one E6 aggregate cannot be split into
independent five-call replicates. These intervals condition on the saved calls.

### E10b: five complete aggregates

On the fixed 32-family subset, collect four additional disjoint five-call graph
and five-call rating aggregates. Together with E8 canonical repeat 0 this gives
five aggregates per response, 25 graph calls and 25 ratings in total. Interleave
all response versions and tasks within randomized family/round blocks; do not
collect all low rungs before high rungs. No model setting or prompt changes
between repeats. If a later collection session is unavoidable, record the
session/round and report a sensitivity comparison excluding the earlier anchor.

Compare cross-text absolute changes with same-text repeat changes, using all
25 cross-repeat combinations and the ten within-response repeat pairs. These
combinations are not independent observations. The primary diagnostic is
CONTROL excess change; ORDER has only eight families and is descriptive.
Report complete-repeat denominators, raw distributions, per-repeat ordering and
question/run uncertainty. Five repeats improve the noise estimate but do not
justify an equivalence claim or a claim about long-term provider drift.

## 8. E11 — localization and a smaller distance experiment

### E11a: automatic versus oracle local views

Use the original primary rungs of the fixed 24-family subset (72 texts),
independently of E7 admission. Both local views have a fixed 150-word budget and
retain the full supplied claims; only the oracle can inspect slot spans.

- **Automatic:** a fixed sentence BM25 selector uses the question and claim texts,
  without truth labels, gold edges, slot IDs, competing rungs or evaluator scores.
  It ranks sentences and adds their one-sentence neighbors within budget. The
  exact tokenizer, ranking and tie rules are in the analysis specification.
- **Oracle:** include all sentences intersecting the edited passages, then add
  immediate neighbors in text order while budget remains. If the indispensable
  edited sentences exceed 150 words, exclude the whole family from all paired
  E11a comparisons before evaluation, and report it without replacement.

Also exclude a family if the automatic selector cannot retain any whole sentence
within budget, or if any rung's span alignment fails. Freeze these exclusions
before calls, independently of evaluator performance.

Keep sentence wording and original order, using the same joining convention
for both selectors. Report actual retained word counts and target-span coverage;
the equal maximum budget need not give identical realized length. Full responses
reuse the fresh E8 anchor as a descriptive reference. The primary automatic-minus-
oracle LCS contrast uses contemporaneous local-view calls; ratings are secondary.
Comparisons to full text
also change text length and joining/formatting, so do not call them pure distance
or context-length effects. This tests one declared automatic selector, not an
upper bound on autonomous retrieval or claim extraction.

### E11b: four-cell distance units

For each of the fixed 24 candidates, independently of E7 admission, build two
semantic states at two layouts: lower-near, higher-near, lower-far, higher-far.
Use a common new block scaffold grounded in the selected claims, rather than
trying to preserve every original sentence. The target uses the E7 semantic
intervention; background relations are fixed and internal to movable blocks.
All four texts preserve claims, truth labels and stance.

Within each state, near/far layouts contain the exact same blocks and relation-
bearing clause. They differ only in block order. Endpoints are 0–30 versus
120–180 intervening whitespace words apart, without a complete local restatement
of the distant endpoint. Preserve the midpoint of endpoint mentions within five
words between layouts; early/late midpoint assignments are counterbalanced
across generators and type/domain cells in the selection file. Record both
endpoint positions and distances. Moving endpoints still changes discourse
organization; midpoint control does not isolate a pure cognitive-distance effect.

Develop on six excluded pilot families, two per type. Proceed only with four
complete development units and at least one per type. Use the same three blinded
validators, with global claim/stance, reference, added-link and fluency checks
on all four responses. Require exact gold rise in both layouts and identical
gold scores across layouts within each state. Admit complete four-cell units
only. Up to three construction attempts per unit; no replacement candidates.
Fewer than 12 admitted test units, fewer than three per type or a missing domain
is feasibility-limited. A failed gate is not evidence of no distance effect.

Primary contrast: far-minus-near LCS strict rise on common complete units, with
the rating contrast secondary. Report
target recovery and within-state near/far drift. The experiment has pairs, not
three-rung ladders; no three-rung joint-pass result is implied.

## 9. E12 — structured and paraphrased rating prompts

Use all 120 original responses from the fixed 24 increasing families and their
CONTROL ladders. Evaluate three single-response rating prompts, five calls each:

1. The exact E6 truth-aware baseline.
2. The same rubric and input block plus a brief, evidence-grounded relation
   inventory before the final integer rating. The judge receives no gold graph,
   target edge, required number of relations or intermediate LCS value.
3. A plain-language paraphrase of the same rubric, without the inventory instruction.

The two proposed templates are [structured rating](prompts/E12_STRUCTURED_RATING_PROPOSED.txt)
and [paraphrased rating](prompts/E12_PARAPHRASED_RATING_PROPOSED.txt). All prompts use
the same anchors, 0–100 integer scale, information, 4,096-token cap, model settings
and the existing single-bracket `[integer]` parser. Use the 12 excluded increasing pilot families
only for a one-call-per-prompt/model/rung format check: 324 requests. Report both
alternatives; do not select the best prompt on test outcomes or tune the scale.
Any semantic wording change during development is versioned and frozen before test.

Collect five fresh graph samples and five fresh baseline ratings for these texts
in the same session as the alternatives. This costs more than reusing E8 but avoids
mixing collection periods in the prompt comparison. The graph anchor supports a
contemporaneous LCS comparison; it does not imply the judge has the graph as input.

Primary contrasts: each alternative minus baseline joint pass, within model,
on common complete increasing families. Report exact CONTROL kept, separation,
truncation/completion, per-call tokens and latency too. Equal call counts and caps
do not equalize realized effort. Do not pool models as independent replications
or call the best observed alternative a validated new judge.

## 10. Freezes, failures and execution order

1. Verify source hashes and reproduce selection/permutation maps. Run E10a offline.
2. Perform neutral endpoint checks and bounded development. Fix semantic prompts,
   mechanical gates, parser behavior and automatic-selector parameters before test.
3. Freeze E7/E9/E11b construction settings and complete-unit admission; freeze all
   E8/E11a input transformations before scoring. No evaluator result controls admission.
4. Freeze exact rendered prompts, request keys, populations and source hashes.
   E8 canonical/permuted requests and E10b rounds are interleaved. E12's anchor and
   alternatives are interleaved independently if the extension runs later.
5. Collect all eligible prespecified keys up to the fixed ceilings, checkpointing
   after every attempt. Complete inference, attrition and resource reports before
   revising manuscript claims. No human-study analysis is run.

Request keys include dataset, experiment/condition, family or prospective plan,
writer where relevant, canonical item, repeat and sample. Shared keys have an
explicit alias manifest. Up to three provider attempts fill an evaluator or
validator key; a valid negative validator reading is not retried to seek agreement.
Generator failures consume the current unit attempt. Disable provider response
caching, retain returned identifiers/settings and detect duplicate response IDs.
Later sample indices never replace exhausted ones. Missingness and construction
rejection are separate, with common-complete comparisons and available-case results.

## 11. Request counts and resources

Counts below assume all planned construction units pass. Five graphs and five
ratings for three models cost 30 requests per input text; retries are additional.

| Component | Planned inputs | Evaluator requests |
|---|---:|---:|
| E10a saved-output analysis | All E6 aggregates | 0 |
| E7 complete semantic pairs | 48 × 2 texts | 2,880 |
| E8 canonical, shared with E10b | 240 texts | 7,200 |
| E8 two permutations | 240 × 2 inputs | 14,400 |
| E10b four additional repeats | 160 texts × 4 | 19,200 |
| **Core package** | | **43,680** |
| E9 two independent writers | 24 plans × 2 writers × 3 texts | 4,320 |
| E11a two local views | 24 families × 3 rungs × 2 | 4,320 |
| E11b distance units | 24 families × 4 texts | 2,880 |
| E12 two alternative rating prompts | 120 texts × 2 prompts × 3 models × 5 | 3,600 |
| E12 contemporaneous graph/rating anchor | 120 texts | 3,600 |
| **Extension** | | **18,720** |
| **Full package** | | **62,400** |

Additional evaluator development requests: 12 GPT-6 claim-order smoke checks
(one pilot family per type × two permutations × two graph samples) and 324
rating-format checks. Construction maxima, including three unit attempts:

| Arm | Development/test units | Generator keys | Validator keys before transport retries |
|---|---|---:|---:|
| E7 | 12 / 48 pairs | 180 | 1,080 |
| E9 | 6 / 24 plans; two three-text writers each | 270 | 1,890 |
| E11b | 6 / 24 four-text units | 90 | 1,080 |
| Total | | 540 | 4,050 |

E9 includes up to 90 planning calls and 270 plan-validation keys, plus 180
writing calls and 1,620 response-validation keys. A validator key has at most
three provider attempts. Up to 24 neutral probes are additional. The full
provider-attempt ceiling is **200,922**, not the expected number of calls.

Extrapolating E6 accounted usage gives approximately **161 million evaluation
tokens and $209 in accounted GPT-6 gateway usage** for all 62,400 evaluator keys.
Development, construction and probes are additional; new text lengths and
structured outputs may change the estimate. CB/RITS prices are unknown, not zero.
The JSON records per-model estimates and their source, not a total-price quote.

Proposed technical ceilings remain **$400 accounted/reserved gateway dollars**
and **350 million accounted/reserved tokens across all endpoints**, covering
every stage, failure and in-flight reservation. These are execution limits for
this design, not a user-specified spending budget. Stop at the first limit and
report incomplete coverage without increasing it. Construction attrition reduces
actual evaluator requests; it must not be hidden as a completed robustness test.

## 12. Deliverables

Release exact transformed-input maps, complete-pair/plan admission records,
frozen prompts, append-only attempts, graph/rating aggregates, all denominators,
paired intervals, resource totals and a claim-to-evidence table. Recommended
figures show paired claim-order effects, score-change distributions, semantic
pair results with admission counts, and transfer/localization comparisons. Use
light colors, dark 95% whiskers and per-panel legends. Empty construction arms
belong in an admission table, not an effect plot.

This design creates no new evidence. The manuscript keeps the verified E1–E6/X1
results until this package has been implemented, collected and checked.
