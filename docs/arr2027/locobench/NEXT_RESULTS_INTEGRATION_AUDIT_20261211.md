# E4–E6 and X1 manuscript integration — 11 December 2026

The completed experiment package is integrated into `main.tex` and the attached appendix.
The main paper still ends on page 7; the complete PDF is 54 pages. No new model calls or
statistical recomputation were needed for this revision. The human-study sections and
materials remain pending and unchanged.

## Main-paper changes

- Table 2 gives the fresh full-release comparison: five graphs versus five truth-aware
  integer 0–100 ratings for GPT-6, gpt-oss and Muse, with paired difference intervals.
- The abstract, evaluation setup, results, conclusion and limitations now distinguish
  E6 from the earlier reference/sweep and the two separate 48-family panels.
- Brief findings cover the persistent ordering gap, weak exact stability, oracle local
  views, competitive signed sums, and the unresolved surface/distance controls.
- The earlier single-response sweep and the one GPT-6 pairwise control are retained.

## Appendix changes

- Appendix D adds X1: assessed versus unassessed pairs, historical extraction coverage,
  edited/background recovery (Figure 7), and paired diagnostic replacements (Table 11).
  Exact recovery ignores weight; agreement is with model-derived labels, not humans.
- The brief variants subsection adds the E6 signed-sum comparison (Table 13).
- Appendix E now maps E1–E6 once and separates their populations, sampling and inference.
  E4–E6 details state complete coverage, 5,000-draw intervals, stratification, multiplicity,
  admission failures, independent repeats, and the limits of oracle localization.
- E4/E5 admission appears as counts (Table 18), not empty or misleading effect plots.
  E5a absolute rates and word counts (Table 19) accompany paired local-view gains (Figure 12).
- E6 ordering/stability (Figure 13), resource totals (Table 20) and nested sampling-budget
  curves (Figure 14) distinguish equal calls from equal tokens or reasoning effort.
- Appendix G records collection settings, development amendments, recovery and final
  verification. It points to exact released prompts and frozen request records.

## Rendering and checks

`scripts/archive/locobench/locobench_next_paper.py` reads the checked results and generates `numbers_next.tex`,
`tab_next_*.tex`, four `fig_next_*.pdf` assets and `next_presentation_data.json`. Three checked
figures are copied unchanged; the context figure reverses the sign and interval endpoints
of full-minus-local differences to show gains from shorter views. There is no new inference.
Plots retain light colors, dark 95% whiskers, panel legends and the established short names.

All displayed numerical records and the corrected-test statements match the saved analysis.
All 5,965 X1 source hashes and 4,975 protected scientific-file hashes match. The main human
and ethics placeholders and the human-study appendix are unchanged byte for byte. The
companion paper, original benchmark, prior experiments and new raw calls are unchanged.

The PDF builds without undefined references/citations, duplicate labels, oversized floats
or overfull boxes. The main table, extraction diagnostics and context/resource figures were
visually inspected. `next_results_integration_verification.json` records source/PDF hashes,
figure/table locations and the full checks. The experiment-completion report remains a
historical record from before manuscript integration; this audit records the later revision.
