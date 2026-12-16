# Archived LoCoBench scripts

Moved here on 2026-12-16. Nothing in the live tree imports or calls them, and the
paper's numbers (`docs/arr2027/locobench/numbers_spec.json`) do not read them. They
are kept for provenance; most expect to run from `scripts/`, so move one back
before running it.

| Script | Why archived |
|---|---|
| `locobench_next_paper.py`, `locobench_experiments_paper.py`, `locobench_experiments_finish.py` | Earlier paper renderers. Their tables and macros were hand-edited since; re-running would overwrite them. |
| `locobench_figures.py` | Renders a reference figure the paper no longer includes. |
| `locobench_712_progress.py`, `locobench_next_progress.py` | Progress monitors for completed collections. |
| `locobench_fix_sign_assertion.py`, `locobench_slot3_reset_families.py`, `merge_locobench_repair.py` | One-off repairs, already applied to the release. |
| `eval_locobench_lcs.py`, `summarize_locobench_graph.py`, `run_locobench_graph_dev.sh`, `run_locobench_mined_release.sh` | Dev-set and pre-release (100-family) mining runs. |
| `locobench_rung_evidence_check.py`, `locobench_rung_reading_check.py`, `locobench_gold_swap.py` | Early rung-realization checks, superseded by the committee readings. |

Still live and **not** to be re-run in full, because they also overwrite newer
manuscript files: `locobench_reference.py` (imported by other scripts and read by
`numbers_spec.json`), `locobench_review_followup.py` and `locobench_presentation.py`
(use only `--figure3-only`; see `docs/arr2027/locobench/README.md`).
