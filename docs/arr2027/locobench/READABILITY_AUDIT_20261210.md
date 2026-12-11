# LoCoBench readability and structure revision

Implemented on 2026-12-10. Final verified PDF: **45 pages**, with the main conclusion
on **page 7**, within the eight-page limit. The starting PDF had 75 pages and its
conclusion on page 8.

## What changed

- Rebuilt the main narrative around motivation, a compact probabilistic LCS background,
  the benchmark, evaluation setup, and experiments. Four section files now keep these
  parts separate and easier to maintain.
- Introduced the ladder through one worked answer before defining families, slots and
  fillers. Simplified the five-type diagram to show the expected score behavior at the
  supplied truth labels; moved detailed stance conventions into Appendix A.
- Added the normalized relation model and exact LCS definition, neutral-value interpretation,
  and assumptions behind the elementary-edit guarantee. The appendix retains its short proof.
  Definitions and variant formulas were checked against the companion framework.
- Made LCS the main graph score and brought the ten-model single-response sweep into the
  main figure: 30 rating conditions, two reference LCS extraction configurations, and the
  one truth-aware GPT-6 pairwise control. The text explains the control's easier comparison
  task and different information and call budget.
- Kept a short, accurate variants discussion. Clause evidence, independent evidence and
  the signed sum use the companion paper's definitions. The fresh weighted count is the
  signed sum; the unweighted count is an additional baseline. No new clause-evidence or
  independent-evidence experiment is implied.
- Reorganized the appendix to follow the main argument. Additional experiments now have
  their own top-level section, shared design map, and consistent question/design/result/
  interpretation structure. Operational collection history follows the results in the
  reproducibility section.
- Replaced exhaustive displayed comparisons with five vector plots and four compact tables.
  Full historical tables, multi-model pairwise records, raw calls and numerical reports
  remain available. Figure source data and hashes are saved in presentation_data.json.
- Simplified construction checks, limitations and explanatory prose. Removed repeated
  result tables and outdated references to unfinished collection. Updated the README
  and offline regeneration workflow.

## Main claims and attached support

| Claim | Support in the revised paper | Saved source |
|---|---|---|
| LCS increases under the specified fixed-graph edits | Section 3; Appendix A factor model and proof | Companion framework; existing LoCoBench proof |
| The five ladder types have specified graph behavior | Section 4; running example and ladder diagram; Appendix B | Released family records and exact graph checks |
| Single-response judges struggle to order complete ladders | Figure 3; Appendix D settings and available denominators | reference_results.json, original sweep |
| The pairwise control receives an easier task | Section 5; Appendix D.4 input, aggregation and equality explanation | Existing truth-aware GPT-6 pairwise records |
| Matched surface counts retain LCS ordering signal, with strong admission limits | Appendix E.2 and Figure 7 | Fresh analysis.json, E1 |
| Repeated identical-text evaluation contributes substantial score variation | Appendix E.3 and Figure 8 | Fresh E2 analysis; nested question/run intervals |
| Finer truth-aware ratings trade ordering against exact stability | Appendix E.4 and Figure 9 | E3 paired common-population differences |
| Truth labels do not consistently improve single-response ordering | Appendix E.4 and Figure 10 | E3 claims/truth contrasts under a fixed rubric |
| Simpler graph scores remain competitive | Appendix D.5 and its compact table | review_followup.json; fresh same-graph differences; companion variant results |

Intervals that include zero are not described as equivalence. The original evaluation
and fresh 48-question panel retain separate populations, settings and run counts.
GLM's reduced graph coverage is reported in text, tables and plot denominators.
The main figure reports joint pass, kept and separation; rise and per-type behavior
remain in the text and appendix. Primary metrics and the tie convention are unchanged.

## Verification

- Final offline refresh completed successfully at 2026-12-10 13:21:58 UTC.
- **13 existing experiment/analysis tests passed.**
- LaTeX: no undefined references/citations, duplicate labels, overfull boxes or oversized
  floats. The complete conclusion ends on page 7.
- Visually inspected the main comparison and the surface, repeatability and rating plots;
  corrected overlapping legends and kept appendix figures with their experimental sections.
- Checked new claim directions, intervals and denominators against the saved analyses.
  Verified that the main plot contains exactly one pairwise response-judge condition.
- All **313 protected experiment inputs** match their original hashes. A separate baseline
  of **276 coherence-paper and human-study files** also matches.
- The main human-study placeholder is byte-for-byte unchanged, as are the appendix study
  file, study materials and ethics statement. No study annotations were inspected or analyzed.
- No new model calls, benchmark-label changes or modifications to the companion paper.
- Python compilation checks and git diff --check passed.

The accepted PDF and analysis hashes are recorded in
results/locobench_arr_experiments_20261209/verification.json.
The new scripts/locobench_presentation.py generates the displayed figures and compact tables.
The finish script now regenerates that presentation and checks the eight-page limit
using the actual conclusion page, rather than requiring it to fall on page 8 exactly.
