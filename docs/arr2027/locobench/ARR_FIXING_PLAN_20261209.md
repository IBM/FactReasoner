# LoCoBench fixing plan after ARR-style review — 2026-12-09

**Status: P0 and available P1 work implemented (2026-12-09); P2 deferred.**
See [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) for the response matrix, evidence, validation
and remaining experimental limits. Independent repeat aggregates and per-run weighted ratings
were unavailable; those limits are stated explicitly rather than replaced with new calls. The plan below addresses W1–W7 in
[ARR_REVIEW_20261209.md](ARR_REVIEW_20261209.md). The review was based only on the manuscript and
appendix. Consequently, references below to reusable records are conditional on their availability;
no claim about what the implementation stores has been assumed.

The goal is to make the benchmark's measurement contract precise, strengthen the inexpensive
empirical controls, and improve presentation. Preserve the original benchmark version and human
study. The study remains pending; its absence is not a weakness to fix. Do not alter assignments,
annotations, protocol, claims, labels or admission rules to improve results.

## Priorities and dependencies

| Priority | Work | Addresses | New model calls/data? |
|---|---|---|---|
| P0 | Correct terminology, scope, theorem strictness, prompt-comparison interpretation and presentation | W1–W3, W5, W7 | No |
| P1-A | Separate explicit pairwise equality from vote cancellation | W2 | No, if individual order-level answers are retained |
| P1-B | Diagnose rating resolution, aggregation and available test–retest variation | W2–W3 | No, to the extent repeated outputs already exist |
| P1-C | Compare graph scoring rules using the same mined graphs | W4 | No, if graphs/weights are retained |
| P1-D | Check separation sensitivity and distinguish score/vote protocols | W5 | No, if response scores or graphs are retained |
| P1-E | Add disjoint subgroup comparisons, coverage and statistical conventions | W6 | No, if item-level outputs and metadata are retained |
| P1-F | Report existing-data evidence by type and rung step; identify unresolved confounds | W1 | No |
| P2 | Matched-rubric calls, independent repeat mining, counterbalanced diagnostic extension | Residual W1–W3 | Yes; a separate experimental extension |
| Final | Integrate findings, rebuild and inspect, maintain claim-to-evidence map | All | No |

P0 and P1 are the recommended manuscript-revision package. P2 is needed for stronger claims
about causal cue independence or rerun reliability, but need not block a carefully scoped
resource paper. If a P1 analysis is impossible with retained outputs, record the gap and narrow
the affected claim; do not substitute invented evidence or silently launch P2.

## P0. Fix the interpretation and the paper's immediate defects

### P0.1 State the diagnostic contract once

Use §§1, 3.4 and 5 to distinguish:

- The guaranteed direction of a specified edit on a gold graph.
- A system's observed ability to recover that direction from the supplied inputs.
- Observed equality/stability under a specified output and aggregation convention.
- General logical-coherence ability, which these tests do not establish.

Keep the paper about local material-relation edits embedded in long-form responses. Preserve the
explicit exclusion of inference validity and relevance. Report surface-confounded types as such;
do not describe the shortcut-open subset as an independently controlled test. Label gold-LCS
success and the Lambda admission margin as construction/implementation checks.

**Acceptance:** abstract, results and conclusion make no causal attribution to relation reasoning,
truth labels, paragraph changes or extraction noise that the reported comparison cannot isolate.

### P0.2 Retain the correct proof and repair the strictness statement

In §3.4 replace “every monotone score” with “every score strictly increasing under these
satisfied-addition/violated-removal edits.” Keep Appendix A.2's proof and its fixed-world,
full-support and finite-positive-penalty assumptions. An explicit proposition statement would make
the premises easier to find; no new general theorem is needed.

Keep separate the gold-graph guarantee, observed mined-graph behavior and numerical tie rule.
The asserted world remains a label-dependent convention, not an independent estimate of all
of the response's possible commitments.

**Acceptance:** the constant-score counterexample no longer contradicts the wording, and no
claim about changed worlds or incomparable graphs is presented as a consequence of the proof.

### P0.3 Qualify comparisons using the actual prompts

Add a concise rubric/input column to the configuration inventory. Classify G-Eval and generic
argument-coherence prompts as related-target baselines. Identify the truth-aware material-relation
prompt as the aligned single-response anchor.

State explicitly that existing text-only versus truth-aware results change both instructions
and supplied information. They are not a clean truth-label ablation. Retain the useful evidence
from aligned truth-aware ratings; do not dismiss their shortcomings as merely a rubric mismatch.

Keep pairwise judgments and reusable response scores in distinct panels/blocks. Use “net tie”
for the current pairwise invariance statistic until explicit-equality results are also shown.
Present the 50% line as a binary-preference reference, or replace it with protocol-specific nulls;
never imply that every scoring/aggregation procedure has the same chance rise rate.

### P0.4 Repair layout and navigation

- Use explicit “text,” “truth-aware,” and run/aggregation labels where repeated model names are
  otherwise ambiguous in Figure 4 and the tables.
- Add numerical joint-pass columns to a readable sweep table; split rating and pairwise blocks
  if necessary rather than making the table smaller.
- Split Figure 9 into legible panels/pages, or use the numerical tables as the full inventory
  and retain a smaller sweep summary.
- Improve the page-27 float arrangement so Table 8 can use appropriate width without leaving
  an almost empty column. Keep main-body text within eight pages without reducing its font size.
- Correct Table 10's sweep-summary reference from Figure 4 to Figure 9 (or its revised successor).
- Mark both marker lexicons as developed after reading the fillers; retain the distinction
  between the short and expanded variants without implying the short one was held out.
- Add exact model/checkpoint identifiers, provider/revision dates, effective settings,
  candidate-pair rules and modal tie-breaking where known. Explicitly identify settings that
  were not recorded rather than filling them in from current defaults.

## P1. Strengthen the evaluation from existing outputs

Before computing new results, inventory the retained response-level scores, individual ratings,
order-level pairwise answers, graphs and metadata. Fix the analysis definitions and output tables
in a short analysis note. Preserve the existing results and show diagnostics alongside them;
do not choose thresholds, transforms or subsets according to which improves the ranking.

### P1-A. Decompose pairwise equality and inconsistency

Normalize each presentation's answer to earlier rung / equal / later rung, and retain the two
answers separately. For each model/protocol and ORDER/CONTROL, report:

1. Equal in both presentations.
2. Opposed preferences that cancel in the net vote.
3. One equality and one preference.
4. The same preference in both presentations.
5. Missing/invalid output counts.

Provide a joint answer table or equivalent counts. Keep the original net-vote result for
comparability, and add a separately named explicit-equality endpoint. Report swapped-order
consistency on Increase pairs as well. Opposed outcomes alone do not establish the cause
(position bias versus stochastic variation), so avoid that attribution.

**Acceptance:** a reader can reconstruct the reported net-tie percentage and see how much of it
is explicit equality. An always-left hypothetical judge gets no explicit-equality credit. If
only net votes survive, state that this decomposition is unavailable; zero cannot be decoded
into its component judgments.

### P1-B. Diagnose granularity and available sampling variation

For every single-response configuration, report rise, fall and tie counts, non-tie coverage and
rise conditional on a non-tie. Conditional accuracy must always appear with its coverage so an
almost-always-tied system cannot look strong by abstaining.

For increasing ladders distinguish strict success, a nondecreasing order with ties, and an
actual reversal. Retain strict joint pass; do not replace it with a measure on which a constant
score obtains full credit. For pairwise preferences, also identify inconsistent cycles where
applicable.

Where individual repeated ratings exist, compare the same model/rubric using common available
run counts and unweighted ratings. Separate probability weighting from the number of runs.
Use prespecified first-k aggregates and/or all eligible subsets, not a favorable run selection.
Report the aligned truth-aware configurations separately from generic rubrics.

Use repeated identical-input scores to characterize the same-text noise floor at the aggregation
level actually supported by the records. Distinguish variation across sampled questions from
variation across evaluator reruns. Do not bootstrap a single five-sample graph ensemble and call
it an independent second five-sample ensemble. Five individual ratings do not yield two
independent five-rating means either.

**Acceptance:** the headline describes failures of strict ordering under a stated rating protocol;
readers can distinguish reversals, limited score resolution and repeat variability. Missing
independent repeats remain an explicit limit on causal interpretation of invariance failure.

### P1-C. Add matched-graph scoring controls

For each retained graph-miner arm, evaluate the same extracted graphs at the same verdict world
with at least:

\[
S_{\mathrm{count}}=N_{\mathrm{support}}-N_{\mathrm{conflict}},\qquad
S_{\mathrm{weighted}}=\sum_r p_r\left(\mathbf1_{\mathrm{support}}-
\mathbf1_{\mathrm{conflict}}\right),
\]

alongside LCS. Ignore no-coupling relations consistently. Use the same available items, weights
and question-cluster resamples. This needs no new extraction calls.

Report the full endpoint set and per-type results; additionally compare scorers on graph pairs
classified as incomparable. Include small qualitative examples of disagreements drawn from
already reported or releasable cases.

**Acceptance:** conclusions distinguish what extraction contributes from what the scoring rule
contributes. If simple counts perform similarly, present that as an informative benchmark result.
Do not tune the benchmark, weights or admission rule to restore a preferred scorer's advantage.

### P1-D. Examine separation without treating different quantities as interchangeable

For identical graph outputs, report separation under Lambda, W and LCS while preserving the
same pair sets. Within each fixed family these are order-equivalent, so strict-order decisions
should agree apart from the declared numerical tie convention; differences in separation reveal
sensitivity to the size/scale of score changes. Document any numerical exceptions.

Compare integer and probability-weighted ratings where both are available. Present net-vote
separation in a separate protocol block. Add per-type or prespecified equally weighted
summaries so the 708 CONTROL and 180 ORDER pairs do not disappear behind one pooled number.
Keep the original pooled result for reproducibility.

A tolerance sweep can describe score stability, but label it a sensitivity analysis. Do not
select a common practical-equivalence threshold on the test set; the response score scales
have different meanings. Same-input variability, when available, is a separate reference.

Explain that scalar joint pass has two independent ordering conditions because the third
comparison follows by transitivity, while pairwise judgments can be cyclic. Protocol-specific
nulls, if shown, must state their assumptions rather than use an unexplained 50% reference.

**Acceptance:** the main ranking narrative does not rest on one favorable nonlinear readout;
response-score and vote-based statistics are identified as distinct operational conventions.

### P1-E. Complete robustness, coverage and uncertainty reporting

**Disjoint truth-status groups.** Compare the 489 world-verifiable edited-claim pairs directly
with the 51 remaining Increase pairs. Report numbers of pairs, ladders and question clusters,
point estimates and cluster intervals. Examine type/step composition and stratify where there
is overlap; do not extrapolate through empty strata. The small complementary group may support
only an imprecise conclusion. Replace subset-versus-overall closeness as the main robustness
argument; it may remain a descriptive fact.

**Coverage.** Add per-configuration scored items, answered Increase/Invariance pairs and complete
increasing ladders. For key comparisons, show the common available population. Include simple
all-missing-fail/all-missing-pass bounds if useful; do not assume a small aggregate missing-call
rate means every row has the same denominator.

**Cue intervals.** State the exact pooled risk-difference estimator, stratum weights, handling of
empty cells and bootstrap procedure. Mark post-hoc intervals as exploratory and unadjusted, or
apply a declared multiplicity procedure within a clearly defined comparison family. Do not count
correlated model configurations as independent experimental replications.

**Uncertainty scope.** Label question-bootstrap intervals as conditional on the realized model
outputs. Add repeated-run uncertainty only where the records support it, and keep it distinct
from sampling across questions.

**Acceptance:** every headline result has a recoverable population and configuration; the two
truth-status groups and the exploratory status of the cue findings are directly visible.

### P1-F. Improve the diagnosis of existing cue confounds

Report increasing-ladder results by type and rung step, especially SIGN's derivation-removal
step versus its refutation/denial step. Identify where stance/factual precision changes and where
it stays fixed. Keep the shortcut baselines beside these results.

Audit the overlap available for length/marker contrasts before fitting conditional models. For
CONFLICT, the reported lack of overlap means the current data cannot separate cue removal from
the intended relation edit. No regression or matched subset can manufacture the absent control.
Treat the 83 shortcut-open pairs as exploratory evidence about those two composites only.

**Acceptance:** each result is attributed to the observable contrast. Confounding that is inherent
in the current release remains a documented limitation, not a purportedly fixed issue.

## P2. Optional experimental extension for broader claims

These are additional experiments, not prerequisites for completing P0/P1 and not actions already
performed by this review. Plan their sample, models, budget and analysis before obtaining outputs.
Preserve the original release and pending human-study materials.

1. **Matched-rubric/input experiment.** Use one material-relation rubric for every condition.
   Compare response-only, response-plus-claims and response-plus-claims-and-verdicts, with the
   same rating format and sampling settings. This separates rubric, decomposition and verdict
   information more cleanly than the current prompts. A finer or continuous rating condition
   can test granularity separately; do not replace 1–5 solely because the result is more favorable.
2. **Independent repeat-mining control.** On a prespecified representative subset, obtain at
   least two independent aggregates at the same mining/sample budget for identical texts.
   Compare those differences with ORDER/CONTROL differences. Use genuine independent calls,
   not recycled samples or cache hits. Estimate the additional variation associated with the
   textual change without treating all rerun noise as a textual failure.
3. **Counterbalanced diagnostic slice.** Create a separately versioned extension with
   length/marker-matched edits and decoys where feasible. Retain the original release unchanged.
   Validate the intended edit without selecting examples for a particular evaluator's success.
   Do not pretend the SIGN denial step can leave the denied claim's stance unchanged; use
   complementary contrasts or restrict the inference to the stance-preserving step.
4. **Broader-context coverage, if claimed.** Add or test cases requiring background or distant
   dependencies. An oracle-localized slot-only diagnostic may measure local sufficiency, but
   must disclose its privileged knowledge of edited spans. Long responses alone do not establish
   a need for long-range reasoning.

If P2 is deferred, retain the narrower claims and list the remaining experimental questions
explicitly. Completing the existing human study is a separate process and is not bundled into
this plan as a remedy for these automated-evaluation confounds.

## Integration and completion checks

1. Freeze the current PDF and numerical tables as the comparison baseline.
2. Complete P0 and inventory the records needed by P1; log unavailable information.
3. Run the prespecified P1 analyses, without new calls or modifications to benchmark/study data.
4. Rewrite the abstract and results around the final evidence, including unfavorable diagnostics.
5. Put operational definitions and denominators in Appendix C; put comparisons and sensitivity
   analyses in Appendix D; preserve the A–F structure and the pending-study status.
6. Update the figure/table generators and attached tables together, then rebuild and inspect the
   rendered PDF, including the main figure, sweep, appendix float placement and all cross-references.
7. Deliver a response matrix mapping W1–W7 to changes, evidence and remaining limitations.

A successful revision must make explicit equality distinguishable from net cancellation,
strict-order failures distinguishable from ties, and extraction distinguishable from graph
scoring where the records permit. It must not claim that P0 wording fixes have supplied missing
experimental controls. Preserve all human-study placeholders and leave unrelated workspace
changes intact.
