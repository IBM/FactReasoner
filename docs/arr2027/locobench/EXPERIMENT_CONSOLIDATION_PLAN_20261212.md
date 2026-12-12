# LoCoBench experiment consolidation plan

Implemented on 12 December 2026; see the
[implementation audit](CONSOLIDATION_AUDIT_20261212.md). The original planning
crosswalk below retains archival experiment codes for provenance. The paper
uses descriptive experiment names throughout.

Prepared 12 December 2026 from the current manuscript and completed experimental
artifacts. This is a revision plan; it does not change the paper, experimental
results, protocols, or human-study materials.

## 1. Organizing argument

Organize the presentation around questions about evaluator behavior, rather than
the chronology of E1–E12. The central argument is:

> LoCoBench separates recognizing an intended relation improvement from staying
> stable under an invariant change. Graph extraction followed by LCS orders the
> released ladders better than the tested direct ratings, including a fresh
> comparison with equal call counts. However, extraction, input presentation,
> passage selection, and repeat variability affect performance. These diagnostics
> explain what the benchmark measures and where its evidence remains limited.

Keep the compact companion-paper framework before the benchmark description.
LCS remains the main **evaluator score**; joint pass remains the primary
**benchmark ordering measure**. Introduce these roles explicitly. The paper's
contribution remains the benchmark, not a claim that LCS is uniquely successful.
Mention competitive simpler graph scores briefly, with details in the appendix.

Retain the ten-model single-response sweep and the one representative GPT-6
pairwise response control. Explain that the latter sees both versions and solves
an easier comparison task. Do not introduce additional pairwise judges into the
main narrative. Keep human-validation sections as pending placeholders.

## 2. Evidence inventory and where it belongs

Create one experiment map that connects the reader's question, manipulation,
population, outcome, and source ID. Experimental IDs remain useful for provenance
but no longer determine the section headings.

| Reader's question | Existing evidence | Role in the revised presentation |
|---|---|---|
| Can a score recover the intended ordering? | Gold-graph checks; historical reference; ten-model judge sweep; GPT-6 pairwise control | Benchmark sanity check, broad comparison, and easier-task control |
| Does the comparison survive a stronger rating baseline? | E6 fresh full-release five-call LCS versus five-call 0–100 ratings | Primary comparison; separate from unequal-call historical sweep |
| Are invariances preserved, and how large are failures? | Historical exact kept; E6; E10a distributions and separation | Show exact equality alongside the magnitude of score movement |
| How much variation occurs without changing the text? | E2 three complete repeats; E10b five complete repeats | Shared stability discussion; retain separate populations and uncertainty procedures |
| Do rating resolution, supplied information, or prompts matter? | E3 factorial design; E12 contemporaneous baseline and two fixed alternatives | One judge-design section; distinguish the manipulated factors |
| Does the supplied claim order matter? | E8 canonical list and two permutations | Show both permutations and the primary average contrast |
| Does shorter, relevant context help, and can it be selected automatically? | E5a full/passage/window views; E11a automatic/oracle views | One context section, with the two experiments clearly separated |
| What extraction changes accompany failures? | X1 assessed target/background relations, weights, repairs; new extraction diagnostics | Mechanistic diagnostics supporting the context and stability discussion |
| Can surface cues explain ordering? | Surface baselines; E1; E4a matched ladders; E4b decoys; E7 semantic pairs | Report admitted comparisons and the limits imposed by construction failures |
| Does relation distance matter? | E5b and E11b attempted controls | Feasibility result only; no estimated distance effect |
| Does performance transfer to new questions and writers? | E9 pilot construction | Unassessed after the failed development gate; no transfer claim |
| Are gains specific to LCS, or worth additional computation? | Historical score variants/readouts; E6 matched-graph variants and 1/3/5-call resources; E10a | Short main-text qualification; one appendix treatment |
| Do findings differ by edit type or truth provenance? | Historical per-type, world-verifiable/stipulated, and domain analyses; new prespecified subgroups | Secondary appendix results with their actual denominators |

All completed experiments remain findable. Consolidation removes duplicate
explanations and displays, not negative findings or inconvenient coverage limits.

## 3. Main-paper structure

### Evaluation setup

Use one short setup section covering independent response scoring, supplied
information, LCS extraction/aggregation, direct ratings, benchmark measures, and
uncertainty. Distinguish three sources of evidence:

1. The historical full-release reference and broad judge sweep.
2. The fresh full-release comparison with matched call counts (E6).
3. Controlled diagnostic panels, including the newly completed ablations.

State that the panels reuse released families and can overlap; they are not
independent held-out test sets. Put their membership, overlap, settings, coverage,
and inferential differences in one appendix protocol section. Avoid repeating
sampling and bootstrap descriptions under every result.

### Results, in this order

1. **Recovering the intended orders.** Keep Figure 3's broad comparison and the
   compact E6 table as the central results. The E6 LCS-minus-rating joint-pass
   differences are +28.9 points for GPT-6, +27.2 for gpt-oss, and +35.6 for Muse.
   Describe these as differences between complete procedures at equal call
   counts, not equal tokens, cost, or reasoning effort. End with a brief note
   that simpler scores on the same extracted graphs remain competitive.
2. **Stability under invariant changes.** Combine exact kept, E10a movement
   magnitudes, and E10b same-text repeats into a single account. A failure of
   exact equality and a large practical change are different observations.
   Use a short quantitative summary in the main text and defer the distributions
   and repeat analysis to the appendix.
3. **Sensitivity to evaluator inputs.** Briefly summarize E3, E8, and E12:
   resolution and supplied information matter; claim-order changes can move
   results in opposite directions; the tested prompt changes give mixed,
   uncertain improvements. These diagnose the specified procedures, not every
   possible rating prompt. Present conditions fully in the appendix.
4. **Finding the relevant context.** Link E5a's construction-guided local views
   with E11a's automatic-versus-oracle comparison. E11a supplies a direct test of
   one fixed BM25 selector under a 150-word maximum budget, retaining the full
   claim list. It does not establish a limitation of all retrieval methods or
   prove long-range reasoning. Give this result a compact main-text display.
5. **Scope of the controls.** Close with one concise paragraph on the sparse
   admitted surface controls and the unassessed distance/transfer questions.
   Use one appendix admission table for the full construction record.

Update the abstract, introduction, conclusion, and limitations together, so that
none retains an earlier package's interpretation as the conclusion for all runs.
Keep the main text near its current seven-page length. Replace existing material
and move detail to the appendix rather than shrinking typography.

The planned main-result displays are the existing broad sweep figure, the
three-model E6 comparison table, and one compact E11a comparison. Do not add a
separate main-paper plot for every ablation.

## 4. Appendix organization

Keep the short-name → full-model-name table at the beginning, with no API
identifiers or reasoning on/off suffixes. Settings belong in a separate protocol
table, because a short model name can have different configurations across runs.

Then use the following sequence, matching the main paper:

1. **Framework and benchmark construction:** compact LCS details, ladder
   definitions, exact checks, admission, release statistics, examples, and label
   provenance. Preserve the distinction between mathematical guarantees on
   intended graphs and model-derived validation of prose.
2. **Evaluation protocol and experiment map:** populations, family/question
   counts, overlap, inputs, model settings, call budgets, aggregation, metrics,
   uncertainty, missingness, and the source-ID crosswalk.
3. **Ordering results and evaluator comparisons:** broad sweep, reference
   extractors, fresh matched-call comparison, the single pairwise control,
   per-type results, and relevant truth-status subgroups.
4. **Stability and repeatability:** E6 exact kept, E10a distributions, E10b
   independent repeats, and the earlier E2 results as a separate supporting
   panel. Clearly label their different interval procedures.
5. **Input and judge-design ablations:** E3 resolution/information, E8 claim
   permutations, and E12 rating prompts, each with its complete conditions.
6. **Context and extraction diagnostics:** E5a, E11a, target-span coverage and
   retained length, then X1 and the new assessed-relation diagnostics. Distinguish
   oracle passage selection from oracle replacement of extracted graph records.
7. **Surface controls, distance, and transfer feasibility:** E1/E4 admitted
   comparisons and one combined admission table covering E4a, E4b, E5b, E7,
   E9, and E11b. Give failed development gates their own stage and denominator.
8. **Score variants and resources:** define variants once; compare them on the
   same graphs; place call-budget/token curves and resource accounting together.
9. **Human validation: pending**, followed by prompts and reproducibility details.

Split the current package-based `appendix_experiments.tex` and
`appendix_next_experiments.tex` into these thematic modules. Rework
`appendix_reference.tex`, `appendix_diagnostics.tex`, and
`appendix_extraction_audit.tex` to avoid duplicate results. Preserve useful labels
or provide explicit replacement cross-references. Keep chronological protocols
and audit files as provenance outside the reader-facing narrative.

## 5. Tables and plots

| Content | Display | Reason |
|---|---|---|
| Ten-model sweep and reference systems | Retain Figure 3's light bars and dark capped 95% whiskers | Broad comparison remains easy to scan |
| Fresh matched-call full-release comparison | Compact three-model table with LCS, rating, and paired difference | Exact headline values and uncertainty fit without another large plot |
| Automatic versus oracle selection | Main-text paired-effect plot for LCS; appendix grouped rate bars and a table of differences | Shows the primary paired result without confusing marginal with paired intervals |
| Exact equality and score movement | Appendix kept-rate summary plus empirical CDFs for improving, ORDER, and CONTROL changes | Shows point mass at zero, reversals, and magnitude rather than only strict failures |
| Same-text versus cross-text variation | Appendix model panels for same-text movement, cross-text movement, and excess with intervals | Makes the repeat baseline explicit; use separate axes for LCS and raw 0–100 ratings |
| Claim-order ablation | Grouped bars for canonical and both permutations; small paired-contrast table | Prevents opposite permutation effects from disappearing in their mean |
| Rating inputs, resolution, and prompts | Separate related panels for E3 and E12, with all prespecified conditions | Keeps different panels and manipulations distinguishable |
| Extraction diagnostics | Compact target/background/assessed-negative panels; repair table and a few existing examples | Links failures to interpretable graph changes without implying complete gold annotation |
| Construction feasibility | One table with stage, candidate unit, attempted/admitted count, and evaluability | A failed gate cannot be represented as zero evaluator accuracy |
| Call budgets and resources | Lines for 1/3/5 calls and measured token use; compact resource table | Shows trends and the difference between equal calls and equal resources |

Use one visual style across old and new figures: light fills, dark whiskers,
stable labels and colors for the same meanings, readable fonts at final size,
and a legend in every panel. Conditions should also be distinguishable by labels
or marker shape. Keep count/percentage units and uncertainty types explicit.
Do not put unrelated effects with different units on one common axis.

Raw LCS and rating changes have different scales. If ratings/100 are shown,
identify this as a display transformation, not score calibration. Preserve signed
improving changes so reversals remain visible. Separate ORDER and CONTROL.

## 6. Interpretations that require particular care

### Context selection is the strongest new primary result

On 24 families, automatic-minus-oracle LCS joint pass is:

| Model | Difference, percentage points [pointwise 95% CI] | Holm-adjusted p |
|---|---|---:|
| GPT-6 | −58.3 [−70.8, −45.8] | 0.000366 |
| gpt-oss | −45.8 [−58.3, −33.3] | 0.006836 |
| Muse | −45.8 [−58.3, −33.3] | 0.006836 |

Describe the tested selector, actual retained lengths, and target-span coverage.
An equal maximum budget does not imply identical realized length. GPT-6's oracle
rate is 100% on this small panel: its degenerate bootstrap interval must not look
like population certainty. Prefer the paired contrast for the main display;
label degenerate marginal intervals and provide the stored Wilson diagnostic.

### Claim-order averaging can conceal sensitivity

For gpt-oss, canonical joint pass is 69.4%, compared with 50.0% and 86.1% for
the two permutations. The primary mean contrast is only −1.4 points. Show all
three views and the individual changes; do not infer robustness from cancellation.
The primary E8 Holm-adjusted p-values are 0.328, 1.000, and 0.139 for GPT-6,
gpt-oss, and Muse. Muse's pointwise interval excludes zero, but its adjusted test
does not meet 0.05. Keep descriptive intervals and formal tests distinct.

### Prompt results do not select a new winning judge

gpt-oss's paraphrased-rating change is +25.0 points [8.3, 41.7], but the raw
paired-test p-value is 0.0703 and Holm-adjusted p is 0.4219. No primary E12
contrast passes its planned Holm threshold. Report the mixed observed effects
and uncertainty; neither superiority nor equivalence follows. Retain baseline,
structured, and paraphrased ratings and their contemporaneous LCS anchor.
Do not substitute a prompt selected after seeing results into the E6 comparison.

### Repeat evidence now needs a qualified summary

E2's earlier nested intervals all included zero. E10b uses a different panel,
five complete aggregates, and question-cluster intervals conditional on those
repeats. For CONTROL, Muse LCS excess movement is 0.00299 [0.00133, 0.00461];
GPT-6 and Muse ratings also have positive pointwise intervals. GPT-6 and gpt-oss
LCS CONTROL intervals include zero. Report both experiments with their own scope,
not an all-experiments assertion that edits produce no excess movement.
Show the separately named run-sensitivity ranges; the 25 cross-repeat comparisons
are not 25 independent observations. ORDER has only eight E10b families.

### Construction failure is not a model score

E7 admitted 0/12 development candidate pairs, E9 0/12 development writer units,
and E11b 0/6 development distance units. Their test construction was not run.
They provide no new semantic-control, transfer, or distance-effect estimate.
Keep them distinct from E4a's 0/48 test units, E4b's 9/48 admitted decoy pairs,
and E5b's 0/24 test units. Preserve source definitions of each candidate unit.
The 52,320/52,320 successful evaluator keys mean complete coverage of the eligible
new evaluation arms, not successful completion of every proposed manipulation.

## 7. Population and statistical consistency

- Preserve source estimands, denominators, missingness rules, precision, and
  bootstrap settings. Standardizing presentation does not justify silently
  recomputing older results with a new method or pooling different panels.
- Record overlap explicitly. The E7–E12 selection spans 60 distinct released
  questions; E8 uses 48 families, E10b 32, and E11a/E12 24 each. Their increasing
  subsets and invariance counts differ. Some questions were used in prior panels.
- E10a reanalyzes E6 outputs; it is not an independent replication. E10b repeat 0
  shares E8's canonical calls. E12 has a fresh contemporaneous anchor. Count
  shared calls and responses only once in collection totals.
- Distinguish family, question cluster, ladder, response pair, call, and complete
  aggregate. Never count permutations, repeat comparisons, writers, or relations
  as independent question samples.
- Use paired differences on common eligible populations. Marginal error-bar
  overlap is not the significance test. Keep pointwise intervals separate from
  Holm-adjusted formal tests and descriptive sensitivities.
- Preserve GLM and other historical coverage shortfalls. Complete recent runs do
  not retroactively repair missing earlier outcomes.
- Keep joint pass, pairwise rise/kept, and separation distinct. Separation depends
  on the chosen score readout; an exact tie convention is not a practical margin.
- Keep benchmark annotations, graph-oracle repairs, and pending human evidence
  distinct. Partial assessed-negative labels do not define a complete gold graph.

## 8. Implementation stages

1. **Freeze the evidence map.** Inventory every displayed result and its source
   JSON key, file hash, population, method/configuration, units, denominator,
   interval type, and main/appendix destination. Mark shared inputs and
   construction status. Verify the new `final_verification.json` and retain the
   original results and protocols unchanged.
2. **Build a presentation layer.** Add a single consolidation renderer, using
   existing analysis JSONs and saved observations. Generate a consolidated
   presentation manifest, numerical macros, compact tables, and thematic figures.
   Render saved estimates directly. Any additional aggregation needed for a
   display must retain the specified estimand and be documented as an offline
   presentation calculation, never a new model evaluation.
3. **Revise the main paper.** Implement the five-question narrative, integrate
   the new findings selectively, and revise the abstract/conclusion/limitations
   to the same scope. Retain the compact LCS framework and the human placeholder.
4. **Rebuild the appendix.** Move content into the thematic sequence, write shared
   design information once, merge duplicated tables/plots, and add the experiment
   crosswalk. Keep full settings and complete secondary results discoverable.
5. **Audit the presentation.** Check every number and claim against the evidence
   map; compare main and appendix wording; verify all labels, references, legends,
   units, populations, and uncertainty. Build the PDF and visually inspect every
   changed page and figure at manuscript size. Use targeted numerical/renderer
   checks and the relevant existing analysis tests if supporting code changes.
6. **Record the checkpoint.** Save a consolidation audit and stage the manuscript,
   renderer, figures, and selected verified new result artifacts deliberately.
   New finalized artifacts inside ignored run folders require explicit staging.
   Keep raw API logs, answer keys, and individual human submissions local.

No new paid experiments are required for this consolidation. The companion
coherence manuscript and both studies' responses and pending conclusions remain
outside this revision.

## 9. Source documents and acceptance criteria

Current manuscript sources: `main.tex`, `sec_evaluation.tex`, `sec_results.tex`,
`appendix.tex`, `appendix_reference.tex`, `appendix_experiments.tex`,
`appendix_next_experiments.tex`, `appendix_diagnostics.tex`, and
`appendix_extraction_audit.tex`.

Principal numerical sources, relative to the repository root:

- `docs/arr2027/locobench/reference_results.json` and `review_followup.json`.
- `results/locobench_arr_experiments_20261209/analysis.json`.
- `results/locobench_arr_next_package_20261210/analysis.json`,
  `evaluation_manifest.json`, `extraction/analysis.json`, and `final_verification.json`.
- `results/locobench_arr_experiments_7_12_20261211/analysis.json`,
  `E10a/analysis.json`, `E10a/pair_changes.json`, `extraction_diagnostics.json`,
  `original_manifest.json`, `development_gates.json`, and `final_verification.json`.
- The retained E1–E3, E4–E6/X1, and E7–E12 protocols and analysis specifications.

Acceptance requires one readable argument, one authoritative setup explanation,
and one clear home for each result. Every E1–E12 arm and X1 must be represented
in the experiment map, including unassessed arms. Every displayed number must
trace to verified evidence. The main paper and appendix must agree on the
claims, populations, metrics, model names, and limitations. Human-study sections
must still state that results are pending.
