# Coherence paper: appendix revision plan (2026-12-22)

Goal: the appendix of `main.tex` keeps only results and details that directly support the main
paper; everything else moves to `supplement.tex`. No new runs, no changes to data or numbers
(all numbers stay macros), no main-text changes except pointer fixes. App. (human study,
`appendix_human.tex`) is left untouched while the study is pending.

## Keep test

An appendix item stays if (a) a main-text sentence, caption, Limitations or Ethics points to it,
(b) it states a definition, proof or design that a kept item needs, or (c) it supplies a number
that the main text quotes. Everything else moves to the supplement with a `supp:` label; kept
text refers to it in words ("the supplementary material"), never by `\ref`.

## Audit (from the label map: every main-text pointer into the appendix)

The main text points into 45 appendix labels, so nearly every unit is cited. The theory appendix
(framework, properties, proofs, variants) is all definitions and proofs the main text relies on and
stays as is. The moves below are the follow-up analyses that no main-text statement uses.

| # | Item (current place) | Decision | Why |
|---|---|---|---|
| M1 | Dedicated incompatibility detection on ContraDoc/ChatProtect (`appendix_incompatibility.tex`, 231 lines, 3 figures, 1 table) | move whole file to the supplement (`supp_incompatibility.tex`) | exploratory follow-up; no main-text pointer; Fig. 3a uses the original miner |
| M2 | The asserted world on SIGN ladders (LoCoBench, 42 lines) | move | main text reports verdict-world results only |
| M3 | Verdict errors: injected noise (+ `tab:noise`) and the fallible verifier | move | Limitations cites only the single-flip result; these compare variants under errors |
| M4 | Deduplicated sum (end of "Equivalence and direct tests") | move | side result |
| M5 | Tie rule: why the tolerance is relative (absolute-tolerance counterexample) | move to the supplement's "Robustness of the tie rule"; keep the definition | detail behind a definition |
| M6 | ChatProtect sign check (implementation check) | move | not cited |
| M7 | SummEval: the variants | move | main reports LCS only on SummEval |
| M8 | ASAP: source-verification check and the ceiling on good essays | move to the supplement's "Essays" section; keep "support dominates the signal" (main quotes it) | not cited |
| M9 | Webis: what the association captures (judge-controlled partials, rhetorical quality) | move | main cites only the length-partial correlation and similar-length pairs |
| M10 | Touché: mechanism table (`tab:argq-mech`), its explanation, and the cross-validated ceiling and genre cue | move; keep data, AUC table, results and points (i)-(ii) | Limitations cites only "not a fallacy detector" |
| M11 | Pointers to unseen material: "built by a script in the supplementary code", "ledger retained in the experiment archive" | reword | the reader cannot see them |

Kept items that pointed to a moved item are reworded (tab:lb-ladders caption, priors section's
verifier stand-in, variants-nesting table caption, natural-text appendix intro, Webis and Touché
summaries). Supplement references to moved labels are renamed to the new `supp:` labels.

## Verification

Build both documents; 0 undefined references and citations in the main log (grep the log:
`build.sh` counts with `rg`, which this shell lacks); no `\ref` from `main.tex` to a `supp:`
label; compare page counts before (main 61 pages) and after.

## Status (2026-12-22)

Applied M1-M11 as planned. main.pdf 61 -> 55 pages, supplement 24 -> 30 pages; 0 undefined
references, citations or errors in either final log; no main-text change. `appendix_incompatibility.tex`
was renamed (git mv) to `supp_incompatibility.tex` and is input at the end of `supp_external.tex`.
Moved labels: supp:ext-incompatibility (+ supp:incompatibility-*), supp:asserted-sign,
supp:verdict-errors, supp:noise, supp:dsum, supp:cp-sign, supp:summeval-variants,
supp:webis-captures, supp:touche-mech, supp:argq-mech.
