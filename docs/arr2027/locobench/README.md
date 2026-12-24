# LoCoBench benchmark paper (ARR)

The paper presents LoCoBench as a diagnostic benchmark for evaluators that score
one response at a time. LCS is the main graph score; joint pass is the primary
ordering measure. The companion coherence paper supplies the probabilistic
framework and simpler graph-score variants.

Experiments are organized by purpose: recover intended orders, preserve
invariances, assess input sensitivity, find relevant context, and identify limits
of the controls. Experimental codes occur only in archival source names and JSON
keys, not in the paper's experiment names.

The human study is reported on the three annotators who have finished (1, 4 and 5; prereg
deviation D11) in Sec. 5.5, App. D and supplement SD. Copy each finished annotator's exports from
`study/locobench-study/bundles/annotator_<k>/results/` to
`study/locobench-study/exports/annotator_<k>/task{1,2}.json` (gitignored), then run the
registered analysis and the paper renderer, which write `study/locobench-study/results/` and
`numbers_study_results.tex` (`\sr` macros) plus `figures/fig_study.pdf`:

```sh
.venv/bin/python scripts/locobench_study_analyze.py
uv run --with matplotlib .venv/bin/python scripts/locobench_study_results.py
```

Study keys and exports are private; the renderer prints aggregates only.

## Completed evidence

- Historical reference evaluations, a ten-model single-response judge sweep,
  and one truth-aware GPT-6 pairwise response control.
- A seven-model panel covering surface cues, independent evaluator repeats,
  rating resolution and supplied information. Historical missing outputs remain
  explicitly reported.
- A fresh full-release comparison using five graph calls and five fine ratings
  per response with GPT-6, gpt-oss and Muse; construction-guided local views;
  admitted stance-preserving decoys; and an offline extraction audit. All 45,000
  planned evaluator keys succeeded.
- Claim-list permutations, five independent complete evaluations, automatic/oracle
  passage selection and two alternative rating instructions. All 52,320 planned
  eligible test keys succeeded; analysis and verification finished on 12 December.
- Saved-output distributions of score changes and separation across call budgets.
- Construction limits: matched semantic pairs, new-question writer controls and
  a four-text distance design failed development gates and did not advance to
  test construction. Earlier matched-ladder and six-text distance controls also
  admitted no complete test units.

Panels reuse released families and may overlap. Saved-output analysis is not a
fresh replication. Equal calls do not mean equal tokens, cost or reasoning effort.

## Reading order

`main.tex` includes `sec_background.tex`, `sec_benchmark.tex` and
`sec_evaluation.tex`, then the appendix (`appendix.tex`). The
appendix keeps only what a main-text statement points to or needs; everything else is in
the separate supplementary material (`supplement.tex`), as in the coherence paper. The
paper never `\ref`s the supplement (it says "the supplementary material"); the supplement
refers to the paper's labels through `xr-hyper`. Both input `preamble.tex` and `numbers.tex`.

The appendix follows the main paper (restructure of 2026-12-24,
`APPENDIX_RESTRUCTURE_PLAN_20261224.md`); the supplement extends it section by section (SB.4
extends B.4) and holds everything that does not fit the appendix's 20 pages. Rules: only what the
main text points to or needs; no pointers to files or unseen records; one name per run (Table
`tab:panels`).

| App. | Source | Contents |
|---|---|---|
| A | `appendix_framework.tex` | LCS factor model and the elementary-edit guarantee (Sec. 3) |
| B | `appendix_benchmark.tex` (inputs `appendix_ladders`, `_worlds`, `_controls`, `_construction`, `_release`) | B.1-B.5 follow Sec. 4.1-4.5: the f009 family, truth labels and stance, surface controls, construction and validation (`fig:pipeline`, `fig:gates`), the release |
| C | `appendix_evaluation.tex` (inputs `appendix_protocol`, `_ordering`, `_stability`, `_judge_inputs`, `_context`) | C.1-C.4 follow Sec. 5.1-5.4: measures, evaluators (model names), main results and cues, diagnostics (C.4.1-C.4.4) |
| D | `appendix_human.tex` | Human validation: protocol and results (Sec. 5.5) |

The supplementary material:

| Supp. | Source | Contents |
|---|---|---|
| SA | `supp_background.tex` (inputs `supp_constructs`) | Logical coherence and related constructs |
| SB | `supp_benchmark.tex` (inputs `supp_ladders`, `supp_benchmark_controls`, `supp_benchmark_construction`, `supp_format`) | Gold graphs and further worked families, surface controls in detail, construction details, data format |
| SC | `supp_evaluation.tex` | Further analyses of the evaluation, following C.1-C.4 |
| SD | `supp_human.tex` | Human validation: per-combination, per-reader and rescoring tables |
| SE | `supp_prompts.tex` | Every prompt behind a reported result, verbatim (`prompts/`, exported by `scripts/locobench_export_prompts.py`; checked by `tests/test_locobench_prompts.py`) |

No costs are reported anywhere in the paper; the only model-call count is the release build (`\lbCalls`, App. B.5).

## Render and build

From the repository root, with the completed experiment archives present:

```sh
.venv/bin/python scripts/locobench_consolidate_paper.py
```

This reads verified analyses and frozen observations without model calls or new
inferential tests. It writes thematic figures, macros, tables and
`consolidated_presentation_data.json`, recording hashes, source keys and display
values. New coverage/recovery summaries are descriptive. Legacy figures retain
checked assets and provenance in `presentation_data.json` and
`next_presentation_data.json`. Their old renderers describe earlier layouts and
should not overwrite consolidated manuscript sources; unused ones are in
`scripts/archive/locobench/` (see its README).

Every number in the hand-written prose is a macro. `numbers_text.tex`,
`numbers_design.tex` and `numbers_study.tex` are generated from `numbers_spec.json`
(source file, extraction expression and display format per macro; provenance and
source hashes in `numbers_provenance.json`), without model calls and never from the
study key:

```sh
.venv/bin/python scripts/locobench_paper_numbers.py
```

`scripts/locobench_check_paper.py --pdf <built PDF>` fails on any literal number in
the prose, any cost term or internal gateway identifier, and pending text outside
the human-study sections, and reports the main-paper page budget.

To update only the main comparison figure, including the five surface baselines
from the companion paper:

```sh
.venv/bin/python scripts/locobench_presentation.py --figure3-only
```

This uses `figure3_surface_data.json` and preserves other presentation assets.
The optional `--refresh-surface-data` flag rebuilds that cache from saved scores,
using the reference question-cluster bootstrap for the entity proxy; it makes no
model calls and requires the local baseline archives.

The cue forest plot of App. F.1 (`figures/fig_cues.pdf`) reads
`reference_cues.json`, which `scripts/locobench_reference.py all` writes:

```sh
.venv/bin/python scripts/locobench_cue_figure.py
```

Build the paper and then the supplementary material (which reads the paper's labels),
keeping intermediate files outside the source tree; the script fails on any undefined or
multiply defined reference in either:

```sh
docs/arr2027/locobench/build.sh            # default output: /private/tmp/locobench-paper
```

The checked-in assets suffice for the PDF build. A Git checkpoint is not a
complete raw-response archive: recomputing inference or rendering all original
observations requires the corresponding local archives. Collection commands can
issue paid requests and are unnecessary for rebuilding the paper. See
[the checkpoint boundary](../EXPERIMENT_CHECKPOINT_20261212.md).

## Provenance and audits

Original design/analysis specifications and result directories retain their
archival names, settings and hashes. The completed final collection is under
`results/locobench_arr_experiments_7_12_20261211/`; its `final_verification.json`
anchors the analysis and raw calls. Earlier analyses are under
`results/locobench_arr_experiments_20261209/` and
`results/locobench_arr_next_package_20261210/`.

The [consolidation plan](EXPERIMENT_CONSOLIDATION_PLAN_20261212.md) and
[implementation audit](CONSOLIDATION_AUDIT_20261212.md) describe this revision.
The [reference audit](REFERENCE_AUDIT_20261210.md) and
`reference_verification.json` document the bibliography check. Earlier audits
describe earlier drafts; their old page counts and experiment-status statements
are not the current paper status.
