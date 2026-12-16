# LoCoBench benchmark paper (ARR)

The paper presents LoCoBench as a diagnostic benchmark for evaluators that score
one response at a time. LCS is the main graph score; joint pass is the primary
ordering measure. The companion coherence paper supplies the probabilistic
framework and simpler graph-score variants.

Experiments are organized by purpose: recover intended orders, preserve
invariances, assess input sensitivity, find relevant context, and identify limits
of the controls. Experimental codes occur only in archival source names and JSON
keys, not in the paper's experiment names.

The human study is **unfinished**. The main-paper section and appendix retain
pending placeholders and contribute no findings. Study submissions and keys are
not inputs to the renderer and remain private.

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

`main.tex` includes `sec_background.tex`, `sec_benchmark.tex`,
`sec_evaluation.tex` and `sec_results.tex`. The appendix follows the main argument:

| Source | Contents |
|---|---|
| `tab_model_names.tex` | Opening short-name → full-model-name mapping; no API identifiers |
| `appendix_framework.tex` | LCS framework, relation compilation, proof, truth and stance |
| `appendix_ladders.tex`, `appendix_construction.tex` | Worked ladders and construction checks |
| `appendix_release.tex` | Composition, schema, benchmark measures and missingness |
| `appendix_eval_protocol.tex` | Experiment map, populations, settings, coverage and inference |
| `appendix_reference.tex`, `appendix_miners.tex` | Ordering comparisons, extractors and one pairwise control |
| `appendix_stability.tex` | Exact kept, change magnitudes, five-repeat and earlier three-repeat evidence |
| `appendix_judge_inputs.tex` | Rating resolution/information, claim order and rating instructions |
| `appendix_context.tex`, `appendix_extraction_audit.tex` | Local views, automatic selection and assessed-relation diagnostics |
| `appendix_controls.tex` | Surface cues, admitted controls, distance and transfer feasibility |
| `appendix_resources.tex` | Same-graph variants, score readouts, call budgets and resources |
| `appendix_human.tex` | Human validation: pending |
| `appendix_prompts.tex`, `appendix_model_details.tex`, `appendix_collection.tex` | Reproducibility, request settings, amendments and exact prompts |

Chronological experiment wrappers are retired. Detailed numerical tables and
original protocols remain as provenance rather than being repeated in the
appendix. Model names follow `scripts/locobench_model_names.py`; reasoning
settings are described separately from model identity.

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
should not overwrite consolidated manuscript sources.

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

Build from this directory, keeping intermediate files outside the source tree:

```sh
latexmk -pdf -interaction=nonstopmode -outdir=/private/tmp/locobench-paper main.tex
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
