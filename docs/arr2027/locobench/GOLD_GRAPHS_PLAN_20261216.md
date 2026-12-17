# Plan: gold relation graphs of one increasing ladder (App. B)

Goal: a new App. B subsection that shows the three responses of one increasing ladder, with
(i) each response text annotated with its claims and (ii) the gold relation graph of each
response. Graphs use the node/edge format of the Voyager figure in the coherence paper
(`docs/arr2027/coherence/figures/voyager-pair.tex`), so the two papers look the same.

## 1. Which ladder

**f009 CONFLICT** (recommended). It is the running example (Fig. 1) and already the fully
worked family in App. B. Its three rungs are the cleanest increasing case:

| rung | item | gold edges (coupling ≠ none) | conflicts | gold LCS |
|---|---|---|---|---|
| r0 | f009-t0 | 8 (4 ent, 2 con, 1 cnc, 1 eqv) | 2 | 0.151 |
| r1 | f009-t1 | 7 | 1 | 0.343 |
| r2 | f009-t2 | 6 | 0 | 0.849 |

Verdict and asserted worlds coincide here, so one truth assignment per graph suffices.
Alternative: f224 CHAIN (8 → 9 → 10 edges, adds supports; uses all five couplings, including exc).

## 2. Figure format (one `figure*` per rung, three in total)

Same building blocks as the Voyager pair:
- **Text box** (`\colorbox` + `\parbox`, `\scriptsize`): the full response (about 450 words),
  with `\claimref{i}` after each claim's span. The edited slots are shaded as in App. B
  (`\slotfill`). Connective phrases that express a gold relation are set in `\emph{}`, as in
  Voyager.
- **Graph** (TikZ): all 14 claims as nodes, `atomtrue` (white) or `atomfalse` (grey), with the
  $x^*{=}1$/$0$ labels (`prlab`). Edges follow the Voyager styles:
  `ent` arrow for entailment, `con` dashed for contradiction; colour `sup` (blue) when the
  relation is satisfied and `cnf` (red) when violated; width `relw=p_r` and a weight label
  (`wlab`) with $p_r$ = the midpoint of the gold strength band (as the scorer uses).
  Relations with coupling *none* are dropped, as in the coherence paper.
- **Edit markers**: in r0 and r1, numbered orange markers (`chgnum`, `chglead`, `chglab`) on the
  conflict edges that the next rung removes; the text box marks the same slots.
- **Score line**: gold LCS of the rung under the graph.
- **Node layout fixed across the three rungs** (only edges change), so the reader sees the
  removed conflict edges directly.

New edge styles are needed for couplings the Voyager figure does not draw. Proposed, using
the coherence paper's symbols: `eqv` double-headed arrow, `cnc` and `exc` plain lines with a
small \eqv/\cnc/\exc label at the midpoint. A shared legend goes in the first caption.

## 3. Implementation

1. **Styles**: copy the coherence paper's `\tikzset` block (atom, atomtrue, atomfalse, ent,
   con, sup, cnf, prlab, wlab, relw, chg*) and `\claimref` into `preamble.tex`. Add `eqv`,
   `cnc`, `exc` and the macros `\con`, `\eqv`, `\cnc`, `\exc`. No name clashes with the
   current LoCoBench styles (checked: only `\cp` exists, with the same meaning).
2. **Claim alignment** (no model calls). Only 49% of claims occur verbatim in responses, so:
   deterministic fuzzy matching of each claim to a clause of the response (token overlap /
   `difflib`), tag placed at the clause end. Low-confidence matches go to a hand-checked
   override file `examples/claimspans_f009.json`; the generator fails if a claim is unplaced
   or placed twice.
3. **Generator**: new `gold_graphs(fid, ladder)` in `scripts/locobench_paper_examples.py`
   writes `examples/graphs_f009.tex` (three figures). Edges, weights, signs and LCS come
   from `E.gold_relations` / `E.score_item`, the scorer behind the App. B rung table.
   Node positions come from a small hand-written layout file
   `examples/layout_f009.json` (14 coordinates, tuned once).
   The rest of the script's output stays byte-identical (checked by diff).
4. **Appendix**: new subsection after f009 in `appendix_ladders.tex`,
   "Gold Relation Graphs of an Increasing Ladder" (`\label{app:gold-graphs}`), with two
   sentences of text and the three figures. The f009 block currently shows "Response t1 in
   full" and a gold-relations table; the new figures make both redundant. Drop them (compact
   mode) or keep the table as the exact listing (decision below).
5. **Pointer**: Fig. 1 caption, "gold graphs of all three rungs in App.~\ref{app:gold-graphs}"
   (one clause; check the page budget).

## 4. Checks

- Edge count, couplings and signs in each figure equal `gold_relations(item)`; LCS on each
  figure equals the App. B rung table (0.151 / 0.343 / 0.849).
- Every claim tagged exactly once per response; the tags are reviewed by reading the
  three rendered texts.
- Build clean (no overfull boxes; figures fit on a page), lint clean, main text still
  within 8 pages, other example files unchanged.
- Visual check of the rendered pages (PNG) against the Voyager figure.

## 5. Decisions (user, 2026-12-16)

1. Ladder: **f009 CONFLICT**.
2. Per-relation contribution bars: **omitted**; each figure shows text, graph and gold LCS.
3. f009 block: **drop "Response t1 in full", keep the gold-relations table** as the exact listing.
4. Fig. 1: **unchanged** (appendix only), so step 3.5 (caption pointer) is dropped unless the
   page budget allows it.

## 6. Progress

- 2026-12-16: implemented. Styles in `preamble.tex`; `gold_graphs()` in
  `scripts/locobench_paper_examples.py` writes `examples/graphs_f009.tex` from the hand-written
  `examples/gold_graphs_f009.json` (node layout, connective phrases; no tag anchors were
  needed: the automatic alignment places all 14 claims in every rung). New App. B subsection
  `app:gold-graphs`; "Response t1 in full" dropped from the f009 block, gold-relations table
  kept. The script no longer writes the archived template/filler files. Checks: edges,
  violated relations and gold LCS match `gold_relations` and the rung table in every rung;
  each claim tagged exactly once; all other generated examples byte-identical. The four
  evaluator-input figures moved from `[!t]` to `[!tp]` to remove a 13pt float overflow the
  longer appendix caused.

