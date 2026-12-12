# LoCoBench experiment consolidation audit

Completed 12 December 2026. This revision implements the
[consolidation plan](EXPERIMENT_CONSOLIDATION_PLAN_20261212.md).

## Presentation

The main results follow five questions: recovering intended orders, preserving
invariances, sensitivity to evaluator inputs, finding relevant context, and the
scope of construction controls. The appendix follows the same order, with one
shared account of populations, overlapping panels, call budgets and inference.
Experiment codes remain only in archival paths and machine-readable source keys.

The main paper retains the ten-model single-response sweep and one GPT-6 pairwise
response control. It pairs the fresh full-release comparison table with a compact
plot of the automatic-minus-oracle selection effects. LCS remains the main graph
score; joint pass remains the main ordering measure. Simpler graph scores remain
competitive, with their comparison and resource accounting grouped in the appendix.

Six new plots show context-selection effects, absolute selection rates, claim
permutations, rating instructions, repeat movement, and score-change distributions.
Bars have light fills and dark capped interval whiskers; every panel has a legend.
Repeat and score-change plots keep LCS and raw rating scales separate. Tables
retain exact paired differences, corrected tests, coverage and construction limits.
Chronological appendix wrappers are retired; original protocols remain archived.

## Interpretation checks

- The full-release comparison matches five calls per method, not tokens or
  reasoning effort. Its three joint-pass gaps remain positive after correction.
- Automatic passage selection performs worse than the construction-guided oracle
  in all three primary tests. The comparison concerns one fixed BM25 selector,
  supplied claims and a common maximum word budget, with unequal realized lengths.
- Both individual claim permutations are displayed. The average is not evidence
  of order robustness; no primary claim-order test passes Holm correction.
- All fixed prompt conditions and their fresh LCS anchor are retained. None of
  the six prompt contrasts passes its planned Holm correction. Pointwise intervals
  and conditional paired tests are distinguished.
- Five-repeat excess movement, the earlier three-repeat study and the separate
  two-aggregate sensitivity ranges retain their own populations and estimands.
  The text no longer treats every invariance failure as sampling noise.
- Zero-admission construction arms have no evaluator-effect estimate. Failed
  development gates are distinguished from failed test construction and missing
  evaluator calls. No distance or new-writer transfer result is claimed.
- Extraction agreement uses assessed model-derived annotations; unassessed pairs
  are excluded. Diagnostic replacements are not presented as causal attribution.

## Verification

The offline renderer checks the saved analysis hashes against their final
verification records. An independent audit checked all 113 evidence entries,
all 18 numerical macros, 11 presentation-source hashes and three analysis-input
hashes, including the final raw call log. It independently reconstructed the
18 weighted empirical distributions and 18 family-weighted extraction summaries,
checked selection coverage, and verified the Holm and repeat-sensitivity wording.
Two consecutive renders produced byte-identical outputs for all 15 generated
assets, tables and numerical files.

The focused experiment suite passed: **39 tests** across
`test_locobench_experiments.py`, `test_locobench_experiments_analysis.py`,
`test_locobench_next_package.py` and `test_locobench_712.py`.
The only test warning was an unrelated dependency deprecation.

The final PDF builds without undefined citations or references, duplicate labels,
LaTeX warnings or overfull boxes. Text extraction finds no rendered experiment
codes. The main narrative ends on page 7. The main pages, revised appendix
displays and opening model-name table were visually inspected for readability,
clipping and legends. `consolidation_verification.json` records the final PDF
hash and page count.

Byte-for-byte comparison with the pre-revision snapshot confirms that 11,434
experiment-archive files, 213 companion-paper files and 65 additional human-study
files are unchanged. The main human-study and ethics placeholders are retained;
the human-study appendix is unchanged. No model calls or new inferential tests
were performed for this revision.

The [completed-experiment checkpoint](../EXPERIMENT_CHECKPOINT_20261212.md)
defines which final analyses are saved in Git. Rebuilding the PDF needs only
the paper assets; reproducing the raw-data analysis requires the local archives.
Private annotations and keys are excluded.

## Editorial follow-up: abstract and introduction

The abstract was shortened to 147 words. The introduction now states the
benchmark and evaluation-protocol contribution explicitly and places it alongside
factuality, discourse coherence, consistency, behavioral testing and metric
perturbation studies. The two newly used citations were already verified in the
reference audit; no bibliography entries were added. Other manuscript sections,
including the human-study placeholders, are unchanged. The PDF rebuild is clean,
with the main narrative ending on page 7; the full document is now 58 pages.
No experiments or experiment tests were rerun for this editorial change.

## Figure 3 follow-up: companion-paper surface baselines

Five baselines now follow the pairwise control in a separate pale-yellow block:
RC proxy, full discourse-marker count, factual precision, entity proxy and
response length. These are the five surface baselines in the companion paper's
main LoCoBench figure. The legend, caption and appendix definitions identify
their inputs and interpretation; bars retain dark capped 95% whiskers.

The four previously available rows reuse their saved reference values and
intervals exactly. The entity proxy's omitted intervals were computed offline
from saved scores with the reference question-cluster bootstrap: 2,000 draws,
seed 0, 240 families in 230 question clusters. An independent implementation
verified joint pass, exact kept and separation, including all interval endpoints.
No model calls or hypothesis tests were added.

All 33 existing figure series and the other figure-provenance records are
unchanged. The companion manuscript and human-study placeholders are unchanged.
`figure3_surface_data.json` stores the five added rows, source hashes and bootstrap
settings. The renderer's `--figure3-only` option updates this figure without
rewriting other manuscript assets.

## Figure 3 prose follow-up

The introduction and evaluation setup now include all five surface baselines.
The main results explain their partial recovery of intended orders and why
nearly perfect invariance scores need not imply sensitivity to improvements.
The marker lexicon's post-hoc design is explicit. The appendix separates the
five plotted baselines from the additional composite and sentence-NLI
diagnostics, and the experiment map and input table include their inputs and
zero evaluator-call budget.

All added percentages were checked against `figure3_surface_data.json`.
The abstract and human-study/ethics placeholders are unchanged. The PDF builds
without warnings or unresolved references; the main narrative still ends on
page 7. The full PDF has 59 pages. The revised main pages, appendix input table
and baseline discussion were inspected for readability. Figure assets, saved
results and the companion manuscript are unchanged. No experiments or experiment
tests were rerun for this prose-only change.

## Section 6 findings summary

Section 6 now closes with a short summary of the ordering advantage, competitive
graph-score variants, surface-baseline results, weak exact stability, input and
context sensitivity, and the limits of the construction controls. Its numerical
range reuses the verified five-call comparison macros. No new findings are added.
Only the results section changes in the manuscript source; human-study placeholders
remain unchanged. The PDF builds without warnings and the summary fits on page 7;
the conclusion now ends on page 8. The full document remains 59 pages. The summary
and following page were visually inspected. No experiments or experiment tests
were rerun for this addition.
