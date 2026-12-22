# Limitations revision plan (2026-12-22)

Goal: rewrite `\section*{Limitations}` in main.tex so it states the benchmark's main
limitations plainly, ordered by importance, each tied to a result in the main text or
appendix. Rules kept: every number is an existing macro (no literals, no new macros
expected); no `\ref` into the supplement ("the supplementary material" in words); no costs.
ACL Limitations do not count toward the page limit; target ~550-650 words (now ~430).

## Problems with the current section

- Out of date: "The independent human study remains pending" (the main text, Sec. 5.5, now
  reports the two-reader interim analysis).
- Reads as a list of caveats with no ranking; the most consequential limits (synthetic,
  single-generator data with model-derived labels; preliminary human validation; surface
  cues that beat every judge) carry the same weight as minor ones (bootstrap conditioning).
- Missing limits the results show: little headroom for graph-based evaluators at the top;
  exact `kept` mostly measures rerun noise; reader-committee disagreement on rejected fillers;
  the CONFLICT reader split; ORDER/CONTROL narrowness; frozen API model snapshots.
- Obscure lines that refer to work the paper does not report: "No validated distance or
  new-question writer comparison was obtained." -> drop.

## Proposed structure (six paragraphs, most important first)

1. **Synthetic data and model-derived labels.** One model (Claude Opus 5) writes every text; the
   committee includes a later model from the same vendor, and the GPT-6 extractor shares a vendor
   with GPT-6.1. Labels come from model judgments plus deterministic and manual repairs
   (\lbGoldCorr{} gold relations corrected, \lbAltManual{} alternative pairs decided by hand,
   label/stance repairs; App. C). \lbStipClaimPct\% of claims have stipulated truth values.
   English, academic-style answers from \lbTopics{} topics in \lbDomains{} domains, with fixed
   claim counts and lengths: a diagnostic, not a sample of natural responses or error rates.
   Families share templates and style; \lbDupFamilies{} families repeat a question.
2. ~~Human validation~~ DROPPED (user, 2026-12-22): no human-study content in the
   Limitations until the full study is reported.
3. **Scope of the construct.** Material relations only (an entailment between two true claims
   counts even if the premise is irrelevant); CONFLICT edits only incompatibilities the response
   states between true claims; SIGN only true-to-false links; ORDER only self-contained paragraphs
   (no premise moved away from its conclusion); CONTROL three wordings of one entailment. The
   ordering guarantee holds on the gold graphs, not on graphs re-extracted from edited text.
   Claims are supplied, so claim extraction and factual verification are untested. Edits are
   local, so long responses alone do not show a need for long-range reasoning.
4. **Surface cues.** The edits move length, markers and, on SIGN, factual precision; on CONFLICT
   every step shortens the text and drops a marker, so no cue contrast is possible there. The
   marker count passes \rfMarkFullJoint\% of ladders, more than any judge (lexicon built after
   reading the fillers). \lbMetaConflict{} of \lbMetaConflictN{} linked CONFLICT fillers discuss
   the claims explicitly. The controls are sparse: \exAdmitted/\exCandidates{} matched responses,
   no complete matched family and intervals that include zero; no matched ladder and
   \txDecoyPairsWord{} decoy pairs, all from one generator, in the second attempt. Shortcuts are
   not ruled out.
5. **What the measures can show.** Headroom at the top is small: GPT-6 LCS passes \rfLcsGptJoint\%
   and oracle passages lift it to \coGptSelectionOracle\%, and each ladder has only three rungs
   with one difficulty level per type, so the benchmark separates judges from graph-based
   evaluators better than it ranks strong graph-based ones. Exact `kept` mostly reflects rerun
   noise (\coRepeatSameShareMin--\coRepeatSameShareMax\%), not sensitivity to the edit, and
   separation depends on each score's scale, so neither compares stability across evaluators in
   calibrated units.
6. **Evaluation settings and statistics.** (Condensed from the current paragraph.) Sweep run
   counts and rubrics differ; provider defaults are not fully recorded and API models may change
   or be retired; equal calls are not equal tokens; diagnostic subsets are small (24-48 families),
   reuse released families and sometimes questions, and are not held out; intervals condition on
   saved outputs; small or nonsignificant differences are not equivalence; opposite permutation
   effects can cancel; the selection result concerns one lexical selector; other prompts,
   selectors and sampling settings may change the results.

## Kept unchanged

Conclusion ("Two limits remain ..."), Introduction's last paragraph, Ethics Statement.

## Status

Applied 2026-12-22 as five paragraphs (1, 3-6); build and lint clean.

## Verification

`./build.sh` (0 undefined refs); `locobench_check_paper.py` lint (no literals, no supplement
refs); check the rendered section.
