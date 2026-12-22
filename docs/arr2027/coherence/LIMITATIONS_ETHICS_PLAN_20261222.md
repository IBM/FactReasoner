# Coherence paper: Limitations and Ethics revision plan (2026-12-22)

Files: `sec_end.tex` (Limitations, Ethics Statement). Rules kept: numbers only via existing
macros; no `\ref` into the supplement; Limitations and Ethics do not count toward the page
limit, so the Conclusion's position on p.8/9 is unaffected. No human-study content in the
Limitations (user, 2026-12-22).

## Limitations: problems with the current section

- Long (~1,300 words, 8 paragraphs) and not ranked; the framework's own limits are spread among
  dataset details (Touché, ExpertQA, ASAP reweighting).
- Mentions the human study ("nor has a human study yet checked ...") -> remove.
- Missing framework-level limits that Sec. 2 makes but never states as limits: only binary
  truth values and binary (pairwise) relations; a fixed sense taxonomy with fixed relation
  tables; weights are band midpoints, not calibrated probabilities.
- "as in material implication" lacks the relevance-logic citation used in App. (anderson1975).

## Limitations: proposed structure (six paragraphs, framework first; target ~850-950 words)

1. **What LCS measures.** Truth-functional (material) relations: a support into a true conclusion
   is satisfied by any premise, so premise relevance and inferential validity are not modeled
   (cite anderson1975); an explicit non-sequitur between true claims raises LCS about as often as
   a valid inference (App. nonseq). Not a fallacy detector (Touché, one sentence), not discourse
   coherence (restatements earn support; SummEval), not argument quality: on natural text its
   signal is mostly the density of mined support (ASAP relation count; Webis similar-length pairs).
2. **Scope of the guarantee.** Monotone only for fixed claims and a fixed committed world;
   incomparable graphs get a netted score with no guaranteed order, and no strictly monotone score
   can do better there (App. converse). Across different claim sets (every natural-text test) LCS
   is a reading on a common scale, not an order, and moves with pi(x*), so unlinked claims change it
   (Lambda and clause evidence do not). The necessity results fix the relation tables and the
   world, not the functional form.
3. **Modeling choices.** (Partly new.) Claims are binary and relations join two claims, so graded
   truth, relations among three or more claims and a contradiction inside one claim cannot be
   represented. The sense taxonomy and its relation tables are fixed design choices. Weights are
   strength-band midpoints and uncalibrated (App. weight-sensitivity). The interaction term has no
   shown accuracy advantage over clause evidence, can discount an inference from a refuted
   claim's premise (Lemma contested), and is what bounds repeated support; near saturation the
   logistic compresses real steps (gold rises above LCS = 0.89 fall below tau). Equal-weight
   complementary constraints cancel. Exact LCS needs Z_R (#P-hard in general; exact here only
   because graphs are small); clause evidence is linear but does not bound support.
4. **Dependence on extracted relations.** (Condensed.) The guarantee concerns the graph, not the
   text: weaker miners leave more pairs outside it (391/540 ordered as declared with GPT-6, 31/540
   with pairwise Llama); re-extraction keeps only 52-60% of invariances with the best miners and at
   most 5% with others; on natural text the miner finds 54% / 25% of inserted ContraDoc /
   ChatProtect contradictions and re-mining the same text moves 64% of ContraDoc scores beyond
   tau; juxtaposed contradictions are labelled Refutation; no score can stop a miner from
   hallucinating support.
5. **Dependence on verdicts.** (Condensed.) The score inherits the factuality pipeline's errors: one
   flipped verdict moves gold LCS by a median 0.235, more for high-degree claims; unverifiable
   claims count as false; main evaluations use flat priors; natural-text tests mostly read the
   all-true world, and where verdicts exist no benefit from the verdict world is shown.
6. **Scope of the evidence.** (Shortened; no human study.) LoCoBench is synthetic, from one
   generator and one committee, with explicit markers and supplied claims, and vendors shared with
   the miner, so mined-graph results there are optimistic; gold-graph results hold by construction.
   Other miners (DeepSeek, Muse) match GPT-6, but Llama graphs make LCS fall on 29% of increases.
   No natural-text dataset rates logical coherence; four of the twelve tests fixed before mining
   fail with GPT-6, and the follow-ups are exploratory. ExpertQA and ASAP caveats in one sentence
   each. The miner, judges and committee are proprietary APIs, so outputs may not be reproducible
   over time; scoring-time figures do not establish API latency or cost.

Dropped as too fine-grained for the main Limitations (still in the appendix): the pairwise miner's
near-certain weights pinning LCS near 0, the recall-by-sentence-scope detail, the ASAP IPW number.

## Ethics Statement: proposed revision (mirror the LoCoBench paper)

Order and wording follow the LoCoBench statement, with the coherence-specific parts kept:
1. Intended use: the score is for evaluating and diagnosing generated text, not for grading student
   writing; a high score is not evidence of truth (kept).
2. LoCoBench data: synthetic expert-style answers with no personal information; every response states
   false claims by design, each is labelled, and the responses should not be used as sources of fact
   or for training without those labels (LoCoBench wording).
3. External data: public datasets under their licenses (Table ext-data); ASAP 2.0 essays by students in
   grades 6-10 under CC BY 4.0, text and scores only, no demographic metadata; essays and the
   transcribed copyrighted source article sent to commercial APIs, source not redistributed (kept,
   tightened).
4. APIs and release: generation, validation, extraction and judging used commercial model APIs under
   their terms of service, which users of the data should also respect (LoCoBench wording).
5. Annotators: replace "the human study is unfinished and contributes no results to this draft" with
   the LoCoBench sentence: "The human annotators took part voluntarily in our human study and received
   no payment for the task."
6. LLM assistance: keep the disclosure that LLMs were used for editing assistance (ARR asks for it;
   the LoCoBench statement lacks it, see open points).

## Open points for the user

- Release licence: the LoCoBench statement says "code and data will be released under Apache-2.0".
  Should the coherence statement say the same for its code (the scorer and evaluation scripts)?
- LoCoBench's Ethics has no LLM-assistance disclosure; add the same sentence there for consistency?
- Sec. 3.3 and App. (app:human) still say the study is unfinished; out of scope here.

## Verification

`./build.sh` (0 undefined refs in main); check the Conclusion still ends in the first half column of
p.9 (should be unaffected); render and read both sections.

## Status (2026-12-22)

Applied. User decisions: code released under Apache-2.0 (stated in the Ethics Statement); the
LLM-assistance disclosure was dropped (it is a question in the submission form), and none is added
to the LoCoBench paper. Limitations ~1,010 words with markup; build clean (0 undefined refs/cites).
