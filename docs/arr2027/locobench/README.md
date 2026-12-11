# LoCoBench benchmark paper (ARR)

This paper presents LoCoBench as a benchmark for evaluators that score one response at a
time. LCS is the main graph score; its probabilistic framework and simpler variants come
from the companion coherence paper. The main results feature the single-response judge
sweep, a fresh full-release five-call comparison and one truth-aware GPT-6 pairwise control.

The human study is **unfinished**. Section 7 and Appendix F retain their pending placeholders
and report no findings. No study annotations or analysis are needed to regenerate this paper.
The readability revision is documented in [READABILITY_AUDIT_20261210.md](READABILITY_AUDIT_20261210.md).
The Figure 3 and naming revision is documented in [FIGURE3_NAMING_AUDIT_20261210.md](FIGURE3_NAMING_AUDIT_20261210.md).
The complete bibliography check is documented in [REFERENCE_AUDIT_20261210.md](REFERENCE_AUDIT_20261210.md),
with source records in `reference_verification.json`.
Earlier audits describe earlier drafts.

The completed E4–E6/X1 experimental package was designed in
[NEXT_EXPERIMENTS_PROTOCOL_20261210.md](NEXT_EXPERIMENTS_PROTOCOL_20261210.md), with the offline
[extraction-analysis specification](EXTRACTION_ANALYSIS_SPEC_20261210.md).
`next_experiments_selection.json` records the selected families and input hashes;
`next_experiments_design.json` records configurations, comparisons and resource estimates.
These design files preserve the pre-collection protocol. Execution is complete:
all 45,000 planned evaluator keys succeeded on 10 December at 21:52 UTC, and final
offline verification followed on 11 December. The
[completed report](../../../results/locobench_arr_next_package_20261210/REPORT.md)
covers X1, the full-release fine-rating comparison, 48 local-view families and nine
admitted decoy pairs. No complete matched or distance units passed admission; those
controls are feasibility-limited. See the
[execution audit](EXECUTION_AUDIT_20261210.md) and the isolated
[run directory](../../../results/locobench_arr_next_package_20261210/README.md).
The package is now integrated: a compact main-paper table gives the five-call comparison,
Appendix D adds X1 extraction diagnostics, and Appendix E adds E4--E6 methods and results.
See [NEXT_RESULTS_INTEGRATION_AUDIT_20261211.md](NEXT_RESULTS_INTEGRATION_AUDIT_20261211.md)
for numerical, protected-file and PDF checks.

The proposed **E7–E12 package is design only; no new calls have run**. See the
[protocol](EXPERIMENTS_7_12_PROTOCOL_20261211.md),
[analysis specification](EXPERIMENTS_7_12_ANALYSIS_SPEC_20261211.md),
[`experiments_7_12_selection.json`](experiments_7_12_selection.json) and
[`experiments_7_12_design.json`](experiments_7_12_design.json).
The core covers semantic pairs, claim-order permutations and score stability;
the extension covers new questions/writers, automatic localization/distance and
rating-prompt robustness. E10a uses saved calls; nominal new test evaluation is
43,680 requests for the core or 62,400 including the extension, plus development
and construction. The existing-family panels are released-data diagnostics;
only E9 proposes new questions/templates. Human-study work remains outside scope.
Reproduce the design offline with
`.venv/bin/python scripts/locobench_design_experiments_7_12.py`.
This builder writes design/selection JSONs only; it is not an experiment runner.
The [design audit](EXPERIMENTS_7_12_DESIGN_AUDIT_20261211.md) records reproducibility
and preservation checks.

## Sources and reading order

`main.tex` contains the abstract, introduction, related work, study placeholder and closing
sections. It includes `sec_background.tex`, `sec_benchmark.tex`, `sec_evaluation.tex` and
`sec_results.tex`. The attached appendix follows the main argument:

| Appendix | Sources | Contents |
|---|---|---|
| Opening key | `tab_model_names.tex` | Short names and full model names; no API identifiers |
| A | `appendix_framework.tex` | LCS, relation map, proof, truth labels and stance |
| B | `appendix_ladders.tex`, `appendix_construction.tex` | Worked families and validation |
| C | `appendix_release.tex` | Datasheet, composition, schema and metrics |
| D | `appendix_reference.tex`, `appendix_miners.tex`, `appendix_extraction_audit.tex`, `appendix_diagnostics.tex` | Judge settings, extraction and X1 diagnostics, one pairwise control, brief variants and cue diagnostics |
| E | `appendix_experiments.tex`, `appendix_next_experiments.tex` | E1--E6: surface controls, repeats, rating design, local context, full-release fine ratings and resources |
| F | `appendix_human.tex` | Human validation: pending |
| G | `appendix_prompts.tex`, `appendix_model_details.tex`, `appendix_collection.tex` | Reproduction, request identifiers, collection amendments and exact prompts |

The main figure is `figures/fig_benchmark_evaluators.pdf`: light horizontal bars with dark,
capped 95% question-cluster confidence intervals. Four `fig_controls_*.pdf` figures
explain E1--E3. Four `fig_next_*.pdf` figures add extraction, local-context, fresh
full-release and resource diagnostics. They use light colors, dark 95% whiskers and
panel-specific legends. Admission failures are reported in a table rather than empty
plots. The paper uses compact `tab_presentation_*.tex` and `tab_next_*.tex` tables;
full historical and experiment tables remain available in the sources but are not duplicated
in the attached appendix. Model and condition selection in the plots is fixed in the renderer,
not sorted or filtered by performance. Only truth-aware GPT-6 is shown as a pairwise response
judge; claim-pair relation extractors are a different operation.

`scripts/locobench_model_names.py` defines the manuscript's model names. The presentation
renderer uses it for the historical/E1--E3 plots, compact result tables and opening name key;
the fresh-experiment table renderer also uses it. Reasoning and sampling settings are
described separately. Historical analysis labels and raw configuration keys retain their
original setting distinctions.

## Data and complete numerical results

- `reference_results.json`: full-release rates, intervals and sweep configurations.
- `review_followup.json`: historical diagnostics, same-graph controls and source hashes.
- `results/locobench_arr_experiments_20261209/analysis.json` and `REPORT.md`: all fresh
  conditions, denominators, intervals, missing calls and resource accounting.
- `presentation_data.json`: source hashes and every numerical record used by the five plots.
- `next_presentation_data.json`: checked E4--E6/X1 sources, displayed values and local-view plot transformation.
- `next_results_integration_verification.json`: manuscript integration checks and final PDF hash.
- `numbers_lb.tex`, `numbers_ref.tex`, `numbers_review.tex`, `numbers_experiments.tex`, `numbers_next.tex`:
  generated numerical macros; do not edit values by hand.

Raw results and full pairwise comparisons are retained even where the paper's presentation
has been narrowed. The original benchmark and companion paper are preserved. Missing calls
remain missing under the fixed three-attempt protocol; they are not filled to improve plots.

## Build

From this directory, with TeX Live and `latexmk` installed:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -outdir=/private/tmp/locobench-build main.tex
```

Inspect the log and PDF before copying `/private/tmp/locobench-build/main.pdf` to `main.pdf`.
Build outputs belong in the temporary directory, not beside the manuscript sources.

## Regenerate the presentation offline

Run from the repository root. Use the project Python for analysis and a Python environment
with Matplotlib for figures:

```sh
.venv/bin/python scripts/locobench_experiments_analysis.py
.venv/bin/python scripts/locobench_experiments_paper.py
python scripts/locobench_presentation.py
.venv/bin/python -m pytest -q tests/test_locobench_experiments.py tests/test_locobench_experiments_analysis.py
```

The first two commands regenerate the fresh analysis, macros and archival tables. The third
reads the saved JSON files to generate the five vector plots, four compact result tables and
the opening model-name key. It
makes no model calls and does not recompute scores. Historical reference results do not need
to be rerun for a presentation change. To recompute them deliberately, use
`scripts/locobench_reference.py all --out /private/tmp/locobench-reference-check` and compare
the generated outputs before replacing the accepted JSON. Use
`scripts/locobench_review_followup.py --out /private/tmp/locobench-review-check` for historical
diagnostics. Prompts remain verbatim; do not edit their text to improve prose.

To regenerate the E4--E6/X1 presentation from the checked saved analysis, without
model calls or statistical recomputation:

```sh
MPLCONFIGDIR=/private/tmp/locobench-next-mpl .venv/bin/python scripts/locobench_next_paper.py
```

This writes the new numerical macros, tables, four figures and source manifest. It checks
the analysis hash against the completed run's verification record. The source analysis and
the raw experiment records are unchanged by manuscript integration. The older refresh
command below covers E1--E3; run the new presentation renderer as well when rebuilding
all manuscript assets.

The complete fresh-result refresh, figure generation, tests, protected-file checks and PDF
build can be run together. Pass a Python executable with Matplotlib to the presentation flag:

```sh
.venv/bin/python scripts/locobench_experiments_finish.py --once \
  --presentation-python /path/to/python-with-matplotlib \
  --build-dir /private/tmp/locobench-build
```

The final step copies `main.pdf` only after references, overflow and the eight-page main-body
limit pass. `verification.json` records the actual conclusion page, PDF hash and result counts.
The study placeholder and study files are preserved. This workflow never runs study analysis.
