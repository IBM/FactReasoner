# Plan: split the LoCoBench appendix into appendix + supplementary material (2026-12-16)

Same strategy as the coherence paper (`docs/arr2027/coherence`, split of 2026-11-30):

- `main.tex` = main text + **appendix**. The appendix keeps only material that a main-text
  statement points to or needs in order to be checked: definitions, construction and
  validation, the release, the protocol of the reported experiments, and the result behind each
  §6 claim.
- `supplement.tex` = a separate PDF with **everything else**: all prompts, extra worked
  examples, exploratory and historical analyses, data-format and collection details.
- **No reference from the paper into the supplement.** Neither the main text nor the appendix
  `\ref`s a supplement label; they say "the supplementary material". The supplement refers to
  the paper's sections, tables and figures through `xr-hyper` (`\externaldocument[][nocite]{main}`).
- Supplement numbering is S1, S2, ... for sections, tables and figures. It has a shared
  preamble, its own bibliography, and the float settings of the coherence supplement.
- `build.sh` builds main first, then the supplement, and fails on undefined or multiply defined
  references in either.

Current state: the appendix runs pp. 13–64 of the build (52 pages, including 10 pages of prompts).

## 1. Unit-by-unit classification

"Main" means the main text or a main-text float points to the unit; "app" means only other
appendix units do.

| Unit (current) | Lines | Pointed to by | Decision | Reason |
|---|---|---|---|---|
| A.1 Factor model and guarantee | 70 | main (§2) | **appendix** | definitions behind §2 |
| A.2 Truth labels and stance | 26 | main (§3) | **appendix** | stance convention; also gets `fig:worlds` (below) |
| A.3 Scope and related constructs (`tab:notions`) | 42 | none (main pointer commented out) | **supplement** | no main-text claim depends on it |
| B intro + B.1 f009 CONFLICT | 127 | main (§3) | **appendix** | the running example |
| B.2 Gold relation graphs (f009) | 188 | app | **appendix** | completes the running example |
| B.3 CHAIN f224, B.4 SIGN f003, B.5 ORDER f055 | 218 | none | **supplement** | further worked examples; `fig:worlds` moves from B.4 to A.2 |
| C Construction and validation | 117 | main (§3, §4) | **appendix** | thresholds, repairs, admission |
| D.1 Datasheet, D.2 Composition and statistics | 153 | main (§3) | **appendix** | |
| D.3 Data format and indexing (`app:schema`) | 44 | app | **supplement** | user documentation, not evidence |
| E Evaluation protocol (map, measures, evaluators, relation extraction, surface baselines, populations, the panel designs) | 391 | main (§5) | **appendix** | protocol of every reported experiment |
| F.1 Results by ladder type | 27 | app | **supplement** | breakdown not cited in §6 |
| F.2 Pairwise-control diagnostics | 19 | app | **supplement** | §6.1 reports the control from Fig. 3 |
| F.3 Fine ratings and equal call counts (`app:next-full`) | 11 | main (Table 2) | **appendix** | Table 2 points to it |
| F.4 Truth-status groups | 11 | none | **supplement** | |
| F.5 Surface baselines and edit types | 42 | main (§6.1) | **appendix** | |
| F.6 Comparison with simpler scores | 62 | main (§2, §6.1) | **appendix** | |
| F.7 Related score readouts | 10 | app | **supplement** | |
| F.8 Sampling budgets and token use | 48 | app | **appendix** | supports §6.1 "graph extraction consumes more tokens"; you asked to keep the token counts |
| G.1 Exact equality and size of changes | 55 | main (§6.2) | **appendix** | |
| G.2 Five independent complete evaluations | 67 | main (§6.2) | **appendix** | |
| G.3 Earlier seven-model repeat study | 60 | app | **supplement** | historical; superseded by G.2 |
| H.1–H.3 Evaluator inputs (resolution, claim order, rating instructions) | 172 | main (§6.3) | **appendix** | Holm results behind §6.3 |
| I.1 Local views, I.2 Automatic vs oracle selection | 151 | main (§6.4) | **appendix** | |
| I.3 Extraction differences behind failures | 90 | app | **supplement** | exploratory |
| J.1–J.3 Surface controls and construction limits | 196 | main (§6.5, Conclusion) | **appendix** | |
| K Human validation protocol | 131 | main (§7) | **appendix** | |
| L.1 Released artifacts, L.2 Settings, L.3 Model calls | 125 | main (§5) | **appendix** | |
| L.4 Collection notes | 37 | app | **supplement** | operational history |
| M Verbatim prompts (33 files) | 128 | main (§3) | **supplement** | your request, as in the coherence paper |

## 2. Resulting structure

**Appendix** (about 31 pages, down from 52)

- A The Logical Coherence Score: A.1 factor model and guarantee; A.2 truth labels and stance (with `fig:worlds`)
- B Worked Example: B.1 the f009 family; B.2 gold relation graphs of its CONFLICT ladder
- C Construction and Validation
- D The Release: D.1 datasheet; D.2 composition and statistics
- E Evaluation Protocol (unchanged)
- F Ordering Results: fine ratings and equal call counts; surface baselines and edit types; simpler scores; sampling budgets and token use
- G Stability and Repeatability: exact equality and size of changes; five complete evaluations
- H Sensitivity to Evaluator Inputs (unchanged)
- I Context Selection: local views; automatic versus oracle selection
- J Surface Controls and Construction Limits (unchanged)
- K Human Validation Protocol
- L Reproducibility: released artifacts; request settings; model calls

**Supplementary material** (about 21 pages), in paper order

- S1 Logical Coherence and Related Constructs (former A.3)
- S2 Further Worked Ladders: CHAIN f224, SIGN f003, ORDER f055
- S3 Data Format and Indexing (former D.3)
- S4 Further Ordering Analyses: by ladder type, pairwise-control diagnostics, truth-status groups, related score readouts
- S5 Earlier Seven-Model Repeat Study (former G.3)
- S6 Extraction Differences behind Context Failures (former I.3)
- S7 Collection Notes (former L.4)
- S8 Verbatim Prompts (all of M, plus the missing prompts; see §4)

## 3. Mechanics

1. **Files.**
   - `supplement.tex`: header and settings copied from the coherence supplement, with an opening paragraph on S-numbering. Section bodies go in `supp_constructs.tex`, `supp_ladders.tex`, `supp_format.tex`, `supp_ordering.tex`, `supp_repeats.tex`, `supp_extraction.tex`, `supp_collection.tex`, `supp_prompts.tex`.
   - Moved text is cut from the appendix files without rewording, except for the reference fixes in step 3. `appendix_prompts.tex` and `appendix_extraction_audit.tex` are emptied and moved to `archive/`.
2. **Shared numbers.** `main.tex` `\input`s nine `numbers_*` files itself. These move into a new `numbers.tex`, which both `main.tex` and `supplement.tex` input.
3. **References** that would point into the supplement become "the supplementary material". Found so far:
   - `sec_benchmark.tex:101` (prompts)
   - `appendix_construction.tex:9,96` (prompts)
   - `appendix_protocol.tex:21,58,79,84,223` (extraction audit, pairwise diagnostics, earlier repeats, readouts, collection)
   - `appendix_ordering.tex:9` (`tab:ref-types`)
   - `appendix_stability.tex:125`, `appendix_controls.tex:96`
   - `appendix_reproducibility.tex:9,41` (schema, collection)
   - the commented line in `main.tex:131`, which is deleted

   `build.sh`'s undefined-reference check (main must be 0) catches anything missed.
4. **Text fixes.** The B intro no longer promises three more worked families; it points to the supplementary material. The F and G openings drop their mentions of the moved subsections.
5. **Tooling.**
   - `build.sh`, as in the coherence paper.
   - `scripts/locobench_check_paper.py` also lints `supplement.tex` for literal numbers, costs and internal identifiers. It also fails if the paper `\ref`s any label that only the supplement defines.
   - A prompt-coverage test, like the coherence paper's `tests/test_arr_prompts.py`: the exported prompts must match the code (rerun `scripts/locobench_export_prompts.py`), and every exported prompt must be `\promptfile`'d in the supplement or listed as excluded with a reason.
6. **Docs.** The README reading-order table is split into an appendix table and a supplement table, with the build command. The plan records progress, and the memory note records the split.

## 4. Decisions (user, 2026-12-16)

1. Related constructs (A.3): **supplement** (S1); the commented pointer in `main.tex` is deleted.
2. Prompts: the supplement reproduces **all 37** exported prompts, adding `EVAL_JUDGE_PAIR`
   (pairwise control) and `INSERT_S4_LAYOUT_{CONFLICT,CHAIN,SIGN}` (beside the slot inserts).
   The coverage test then needs no exclusion list.
3. Sampling budgets and token use (F.8): **appendix**.
4. Data format (D.3): **supplement** (S3).

## 5. Checks

- Both documents build. Main has 0 undefined and 0 multiply defined references, and the supplement resolves every paper reference.
- The main text is unchanged except for the reference rewording. Page budget unchanged; main text ends on p. 8.
- No content lost: the sentences of the old PDF are contained in the new main PDF plus supplement PDF (order-insensitive sentence diff, ignoring renumbered references).
- Lint is clean on both documents, `locobench_paper_numbers.py --check` is clean, and the prompt-coverage test passes.
- Generated examples are unchanged except for their new `\input` locations.

## 6. Progress

- 2026-12-16: implemented as planned, with two adjustments.
  - `appendix_prompts.tex` and `appendix_extraction_audit.tex` were renamed with `git mv` to
    `supp_prompts.tex` and `supp_extraction.tex` (history kept) instead of being archived.
  - `EVAL_JUDGE_PAIR` (response-only pairwise judge) is **not** reproduced: the plan's note that
    it produced Fig. 3's pairwise control was wrong (that is `EVAL_JUDGE_PAIR_TRUTH`, already
    shown), and no reported result uses it. It is listed as excluded, with that reason, in
    `tests/test_locobench_prompts.py`, as the coherence paper did. The three
    `INSERT_S4_LAYOUT_*` inserts are reproduced.
  - Moved `app:` labels were renamed `supp:`, so a stale paper reference fails the build.
  - `locobench_export_prompts.py` now also exports the three `EXPERIMENT_*` prompts and has
    `--check`; the two frozen `E12_*` templates are checked against the frozen design's
    SHA-256 hashes.
  - Results: main 49 pages (was 64), supplement 18 pages; 0 undefined/multiply defined refs and
    0 overfull boxes in both; main text still ends on p. 8; lint (both documents, including the
    new no-supplement-ref rule), numbers check and the 4 prompt tests pass; every sentence of the
    pre-split PDF is in the paper or the supplement.
