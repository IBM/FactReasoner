This directory preserves the sources before the appendix audit approved on 2026-12-13.
Files end in `.txt` so they are not mistaken for active manuscript inputs. None is included
in `main.tex` or `supplement.tex`.

The revision removes the twelve-test planning ledger (former Table 20), GDTB/QT30
evaluation (former D.8 and Table 31), the omnibus Figure 3 table (former Table 19),
pair-level McNemar diagnostics (former Table 13), ASAP score-level summaries (former
Table 27), duplicated empirical rows in the theory comparison, and the unfinished
human-study protocol. It condenses ASAP source-world and grader branches, Touché's
structured-input comparison, and the detector repair ablation (former Figure 9).
Failed-test disclosures, controls, core numerical results and modeling limitations remain
in the active appendix. Main Figure 3 and its original relation miner are unchanged.

The complete pre-edit `appendix_external.tex.txt` records all twelve planned tests and
their outcomes, including the two GDTB tests. Pre-edit appendix and renderer sources
preserve the removed descriptions and plotting choices; data and generated numeric
sources remain in their original locations. In particular:

- `results/incompatibility_v2_figure3a_20261212/` contains the three-policy comparison
  and secondary conflict-layer swap.
- `results/contradoc_repairs_20261212/` contains the full repair ablation and availability audit.
- `results/ext/` contains the original natural-text experiments, including Touché's
  structured-input branch (`touche_talls`).
- `figures/fig_incompatibility_repairs.pdf` remains an archived figure asset in the
  paper directory; it is no longer included in the paper.

The live renderers reproduce the retained appendix plots and tables. Archived renderers
record the previous presentation and are not invoked by the manuscript build.
