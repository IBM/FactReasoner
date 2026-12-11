# Figure 3 and model naming revision audit

Implemented and verified on 2026-12-10.

## Changes

- Figure 3 now uses grouped horizontal bars with light fills and dark, capped 95%
  question-cluster bootstrap intervals. The three panels retain their 0–100% scales,
  model order, two LCS rows, 30 single-response conditions and one GPT-6 pairwise control.
  Bars start at zero. Saved asymmetric and collapsed intervals are drawn directly;
  caps keep zero-valued results visible without inventing bar length.
- A swatch legend replaces the marker legend. The caption describes the bars and
  intervals and links to the model-name key. Inputs and call budgets remain explicit.
- The appendix opens with a two-column **Short name → Full model name** table, including
  GPT-6 → GPT-6-Sol. It contains ten models and no API identifiers. The stable
  `tab:model-ids` label now points here. Appendix lettering A–G is unchanged.
- `scripts/locobench_model_names.py` supplies common display names to the five plots,
  four compact result tables, model-name key and fresh-experiment table renderer.
  Included prose also uses these names. Model labels have no on/off/low/minimum suffixes.
- Settings remain separate and explicit: DeepSeek and Nemotron enable reasoning in
  Figure 3 and disable it in the fresh panel; GLM uses low effort; fresh Inkling and
  Muse use minimum requested effort but still return reasoning. Results are not pooled.
- Exact API identifiers and reproducibility limits moved to Appendix G. Generator and
  committee identities remain distinct. Historical records and configuration keys
  retain their original setting distinctions.
- The extraction paragraph now points to the archived graph-level Llama 3.3 result,
  rather than incorrectly claiming it appears in the compact per-type table.

## Verification

- Inspected Figure 3 both alone and at manuscript size, the appendix opening, the
  appendix plot labels and the reproduction text. Light fills leave whiskers visible;
  no model labels contain the removed setting suffixes.
- All five figures' complete saved data records match the current-task baseline,
  including all 33 Figure 3 conditions and every confidence endpoint. All numerical
  cells in the four compact and twelve fresh-experiment tables are unchanged.
- The four numerical macro files are byte-identical to the baseline. An offline
  analysis refresh updated its source hash; it did not change any plotted record.
- All 313 experiment-protection hashes and 220 current-task protection hashes match.
  The main source file, human-study appendix, study materials and companion coherence
  paper are unchanged. The human study remains pending in Section 7 and Appendix F.
- All 13 existing experiment/analysis tests pass. No model calls were made.
- The final LaTeX log has no undefined references/citations, overfull boxes, duplicate
  labels, oversized floats or caption warnings. The main conclusion still ends on
  page 7. The PDF has 46 pages; Figure 3 is on page 6 and the model key opens the
  appendix on page 10.

Final verification: `2026-12-10T13:42:49.535046+00:00`.
Final PDF SHA-256: `e1bf9349f350e1ddd40d75b2bc5f11269dc9aa2d47c1e3f1b42f1916bad4e9f1`.

Artifacts: `main.pdf`, `figures/fig_benchmark_evaluators.pdf`, `tab_model_names.tex`.
The current-task baseline and inspection images are in
`/private/tmp/locobench-figure3-20261210/`.
