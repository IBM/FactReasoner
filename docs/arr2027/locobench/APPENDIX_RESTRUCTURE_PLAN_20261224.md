# LoCoBench paper: compact appendix (<= 20 pages) and mirrored supplement (plan, 2026-12-24)

Status: PROPOSED, not implemented. Same rules as the coherence paper's restructure of the same day
(docs/arr2027/coherence/APPENDIX_RESTRUCTURE_PLAN_20261224.md).

## Starting point (build of 2026-12-24: main.pdf 38 pages, supplement 22)

Appendix = pp. 14-38, about 24.5 pages, 22 floats: Model Names + A Score (1.5) | B Worked Ladders (2) |
C Construction (4) | D Release (1.5) | E Protocol (2.5) | F Main Results and Equal Calls (3) |
G Stability (2) | H Evaluator Inputs (2.5) | I Passage Selection (2.5) | J Surface Controls (2) |
K Human Validation (3.5, untouched while the study is pending).
The main text (incl. Limitations) points to 28 appendix labels. A-J must shrink from ~21 to ~16.5 pages.

## Rules

1. Mirror the main paper: A <-> Sec. 3, B <-> Sec. 4 (B.k <-> 4.k), C <-> Sec. 5.1-5.4 (C.k <-> 5.k;
   C.4.x <-> the paragraphs of 5.4), D <-> Sec. 5.5 (App. K's file, moved but not edited).
   Sec. 2 (Related Work) has no appendix.
2. Every main-text pointer still lands in the appendix; when an analysis moves, a 1-3 sentence
   statement with the same macros keeps the label. Main text is not edited.
3. Supplement is overflow only, with the same skeleton: SA.k extends A.k, SB.k extends B.k, ...;
   prompts last (SE). Nothing in main.tex \ref's the supplement; locobench_check_paper.py must pass.
4. No new runs; numbers only via generated macros; no costs; no construction-record or file pointers
   (12-21 rules); App. K text untouched.
5. Measure: first appendix page to last line, incl. D. Target <= 20.

## New appendix (targets in pages)

**A. The Logical Coherence Score (Sec. 3) - 1.2**
- Factor model, tab:compile, elementary-edit proposition + proof (app:score). (A.2 Truth labels moves to B.2.)

**B. The LoCoBench Benchmark (Sec. 4) - 6.3**
- B.1 One Answer, Three Versions (4.1) - 1.0: the CONFLICT family f009 in full (app:families).
  -> SB.1: gold relation graphs of the increasing ladder (fig:gold-r0/r1/r2); further worked ladders (S2).
- B.2 Five Ladder Types (4.2) - 0.7: truth labels and stance, fig:worlds (app:worlds).
- B.3 Scope of the Expected Order (4.3) - 1.6: surface controls, now App. J: matched surface cues
  (app:ex-surface, tab:ex-admission, fig:ex-surface) and matched ladders / stance-preserving decoys
  (app:next-surface), condensed to design + results.
  -> SB.3: available comparisons in full; construction and admission of the controls.
- B.4 Construction and Validation (4.4) - 2.2: fig:pipeline; planning, gold checks, writing, blind
  reading, admission, exhaustive alternatives, label and stance repairs (condensed); fig:gates
  (pass rates and agreement).
  -> SB.4: ORDER construction details (2 floats); tab:readings; filler-check details.
- B.5 The Release (4.5) - 0.8: contents, provenance and use, fig:composition (app:release).
  -> SB.5: tab:topics; data format and indexing (S3).

**C. Experimental Evaluation (Sec. 5.1-5.4) - 9.0**
- C.1 Task and Measures (5.1) - 1.2: pairs and ties, the four measures, pairwise control, missing
  cases, uncertainty, tests (app:protocol).  -> SC.1: sensitivity conventions (S4.7).
- C.2 Evaluators (5.2) - 1.2: tab:model-ids (now the unnumbered "Model Names" opener), judge sweep
  (app:sweep), relation extraction (app:miners), tab:config.
  -> SC.2: additional evaluators (S4.1); collection notes (S8).
- C.3 Main Results (5.3) - 1.2: surface-baseline definitions and results; do evaluators follow
  the cues (app:cues, app:cue-results, fig:cues), condensed.
  -> SC.3: results by ladder type, pairwise control, truth-status groups, SIGN-step cues, simpler
  scores on the same graphs (S4.2-S4.6); which extraction differences accompany failures (S7).
- C.4 Diagnostic Experiments (5.4) - 5.4, opening with runs and subsets (app:panels, tab:panels):
  - C.4.1 Equal call counts - 1.3: design, results (app:next-full), tab:next-types, token use
    (app:budgets, tab:next-resources), kept and separation at equal calls (now G.1, tab:stability-summary).
    -> SC.4.1: sampling budgets (S5.2).
  - C.4.2 Sources of instability - 1.2: five complete evaluations (app:five-repeats,
    app:stability, tab:repeat-summary, fig:five-repeats).
    -> SC.4.2: earlier seven-model repeat study (S6); size of score changes (S5.3).
  - C.4.3 Evaluator inputs - 1.5: rating resolution and supplied information (app:resolution,
    app:ex-factorial, fig:ex-resolution, tab:panel-results), claim order (app:claim-order,
    fig:claim-order), rating instructions (app:rating-prompts, fig:rating-prompts); designs condensed.
    -> SC.4.3: seven-model subset description and design details; fig:ex-information;
    matched semantic pairs (S5.5).
  - C.4.4 Relevant context - 0.8: passage selection design and results, fig:selection (app:selection).
    -> SC.4.4: selector details, tab:local-coverage; full responses vs construction-guided views (S5.1);
    relation recovery under selection (S5.4).

**D. Human Validation Protocol (Sec. 5.5) - 3.5** (App. K's file, unchanged text)

Total target: 1.2 + 6.3 + 9.0 + 3.5 = 20.0 pages.

**If over 20, trim in this order:** (1) fig:five-repeats and fig:ex-resolution, whose main panels
are already in main-text Figs 4-5 (kept on 12-18 by user choice; needs the user's OK); (2) fig:gates
to text; (3) tab:config folded into tab:panels; (4) the f009 family listing shortened to its slots.

## Supplement (overflow only, ~27-30 pages)

SA Background: Further Details (S1 related constructs; any proof detail moved from A) |
SB Benchmark (SB.1, SB.3, SB.4, SB.5 as above) | SC Evaluation (SC.1-SC.4.4 as above) |
SE Verbatim Prompts (S9; \setcounter so the letter skips D, which has no supplement part).

## Implementation steps (after approval)

1. Tag `locobench-pre-compact`.
2. New entry files: appendix_score.tex (A), appendix_benchmark.tex (B), appendix_evaluation.tex (C),
   each \input-ing the existing unit files re-headed to their new level; appendix_human.tex input as D.
   Supplement entry files supp_background.tex (SA), supp_benchmark.tex (SB), supp_evaluation.tex (SC),
   supp_prompts.tex (SE).
3. Move units, write the short kept statements, update captions that point to moved floats.
4. Build with build.sh (it greps correctly here), run scripts/locobench_check_paper.py and
   tests/test_locobench_prompts.py; main-text pages 1-9 unchanged apart from appendix numbers;
   appendix <= 20 pages (gs render).

## Status (2026-12-24): implemented, not committed

Result: main.pdf 38 -> 33 pages; appendix pp. 14-33 = 20 pages (A 1.2, B ~6.5, C ~8.4, D unchanged ~3.5);
supplement 22 -> 28 pages (SA p.1, SB pp.1-9, SC 9-17, SE prompts 17-28; no SD; SB.2 skipped).
0 undefined refs/citations, 0 multiply defined, 0 errors, 0 overfull boxes; locobench_check_paper.py and
tests/test_locobench_prompts.py pass. Main text unchanged; appendix names (e.g. "App. B.3.1" for "App. J.1")
reflow it slightly: the Conclusion starts two lines later (p.9).
fig:five-repeats and fig:ex-resolution stayed in the appendix (no user OK to move them); fig:five-repeats is
drawn at 0.92 textwidth so that its float page fits. Deviations: tab:topics stayed in B.5 (Sec. 4.5 points
there); tab:ex-admission and fig:ex-surface moved to SB.3; tab:repeat-summary, tab:next-resources,
fig:ex-information, tab:local-coverage moved to SC; matched semantic pairs went to the SC.4 opener.
Files: new appendix_benchmark.tex (B), appendix_evaluation.tex (C), appendix_worlds.tex (B.2);
supp_background.tex (SA), supp_benchmark.tex (SB), supp_evaluation.tex (SC, folds supp_ordering,
supp_diagnostics, supp_repeats, supp_extraction, supp_collection). Tag before: locobench-pre-compact.
