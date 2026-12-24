# Coherence paper: compact appendix (<= 20 pages) and mirrored supplement (plan, 2026-12-24)

Status: PROPOSED, not implemented. Supersedes the 12-22 decision to keep the theory appendix whole.

## Starting point (build of 2026-12-24, main.pdf 55 pages)

Appendix = pp. 14-55, about 42 pages:
A Framework 13.5 | B Experimental Methods 3.5 | C LoCoBench 12 | D Natural Text 11 | E Human (stub) | F Related 2.5.
The main text points to 45 appendix labels (17 of them from Limitations). Supplement: 30 pages (S1-S6).

## Rules

1. **Mirror the main paper.** A <-> Sec. 2 (A.1-A.6 <-> 2.1-2.6), B <-> Sec. 3.1, C <-> Sec. 3.2,
   D <-> Sec. 3.3, E <-> Sec. 4. Inside B and C the subsections follow the main-text paragraphs.
2. **Keep test.** An item stays if the main text quotes its number or result, or a kept item needs
   it (definition, design). If a main-text statement points to a result whose full analysis moves,
   the appendix keeps 1-3 sentences that state that result (same macros), so **every main-text
   pointer still lands in the appendix and the main text is not edited.**
3. **Statement => proof.** Every result stated in the main text or in the appendix keeps its proof
   in the appendix. A proposition that moves takes its proof with it.
4. **Supplement = same skeleton.** Sections SA-SE; SA.2 extends A.2, and so on. Each supplement
   subsection opens by naming the appendix unit it extends (xr-hyper ref). SF = all prompts.
5. Unchanged: no new runs, numbers only via macros, no \ref from main.tex into the supplement,
   labels of kept items unchanged (moved items get `supp:` labels).
6. **Measure.** Appendix length = first appendix page to last appendix line, from the build log
   and a gs render. Target <= 20 pages including a 1.5-page human-study reserve. If over, trim in
   this order: E to 0.5 page, C.5 tables to text, B.4 dominance figure to text, A.6 variant proofs
   condensed.

## New appendix (targets in pages; ~75 source lines/page)

**A. Probabilistic Logical Coherence: Details and Proofs (Sec. 2) - 8.0** (now 13.5 + miners)
- Notation table (tab:notation).
- A.1 Claims and the Committed World (2.1) - 0.6: assertion polarity; all-true world (short);
  relation to other notions (sec:notions).
  -> SA.1: why verdict polarity; the longer all-true-world discussion.
- A.2 Relations and Their Sign (2.2) - 1.2: tab:couplings; compile map; signs; negated claims;
  why weights stay below 1 (app:weights, condensed).
  -> SA.2: couplings and natural logic; the Voyager responses in full; senses by example.
- A.3 Estimating Relations (2.3) - 0.9: pairwise and graph-level miners, votes and weights, gold
  weights and worlds (now B.1-B.3; app:estimation moves here).
  -> SA.3: pairwise miner in detail, precision mechanisms, configuration.
- A.4 The Coherence MRF (2.4) - 0.3: sign-definiteness.
  -> SA.4: the check reading; MRF by example; why monotonicity needs sign-definite tables.
- A.5 The Coherence Order and the Score (2.5) - 3.0: order + Lemma lem:order; requirements;
  normalization; weight of evidence (short); LCS as a function of Lambda (prop + proof);
  edit identity and monotonicity proofs; Thm thm:necessity + Prop prop:unique with proofs;
  converse (two props + proofs); Prop prop:props with proofs, incl. complexity and approximate inference.
  -> SA.5: the readout world; why not count relations; what is not forced; what the score adds
  on incomparable graphs; deciding comparability; attribution; plus current S1.3-S1.5, S2.
- A.6 LCS and Its Simpler Variants (2.6) - 2.0: setup (condensed) and cost; decomposition proof;
  clause evidence, independent evidence, signed sum (props + short proofs); nesting +
  Lemma lem:contested with proofs; priors and uncertain verdicts (posteriors as priors; one
  sentence on soft verdicts); which variant (tab:which).
  -> SA.6: tab:vr; nesting table and examples; soft-verdict proposition + proof; tab:score-choice;
  current S3.

**B. LoCoBench: Setup and Full Results (Sec. 3.1) - 5.5** (now 12 + 2 of methods)
- B.1 Models, Baselines and Judges (3 intro, 3.1 Setup) - 1.2: tab:model-ids; baseline
  definitions (condensed); judges incl. pairwise control; scoring cost (tab:scoring-cost, short).
  -> SB.1: ten-model judge sweep + tab:baselines; judges given more information; call counts.
- B.2 Data and Decision Rule (Data, Setup) - 0.9: data in brief, tab:lb-ladders, pairs, labels;
  tie rule, resolution, intervals.  -> SB.2: what admission selects; robustness of the tie rule.
- B.3 Gold Graphs (Gold graphs) - 0.8: tab:bytype; tab:signsteps; implementation check.
  -> SB.3: tab:ladders; asserted world on SIGN; SIGN rung by rung; one ladder end to end.
- B.4 Mined Graphs (Mined graphs) - 1.4: fig:ladders-miners; fig:dominance; extraction quality
  and across vendors (F1 quoted in Limitations); invariance on mined graphs.
  -> SB.4: weights near 1 pin the score; dominance in detail.
- B.5 Variants and Baselines (Variants and baselines) - 0.9: tab:signed; tab:equiv;
  decomposition on LoCoBench (contested-premise cases); the padding result of the constructed
  edits; weight sensitivity (one paragraph); surface cues of text baselines.
  -> SB.5: constructed edits in full; tab:weight-sensitivity; dedup sum; decomposition figure;
  judge-result reconciliation and intervals.
- B.6 Verdicts, Priors and Non-sequiturs (Limitations) - 0.4: single flips; priors and soft
  verdicts (summary); non-sequitur control.  -> SB.6: tab:priors; injected noise, fallible verifier.

**C. Natural Text: Setup and Full Results (Sec. 3.2) - 4.0** (now 11)
- C.1 Data and Protocol - 0.9: tab:ext-data (licenses, Ethics); settings; paired comparisons;
  planned vs exploratory analyses (app:ext-analysis-status).
- C.2 Detected Contradictions (para a) - 1.0: datasets; found/missed; tab:pipeline; recall and
  false alarms; second miner (one sentence).
  -> SC.2: tab:ext-contradoc, tab:ext-chatprotect; insertion controls; score and baseline
  comparisons; ContraDoc paired; ChatProtect sign check; dedicated incompatibility detector.
- C.3 Discourse Coherence: SummEval (para b) - 0.4.  -> SC.3: variants; gpt-oss.
- C.4 Paragraph Reordering (para c) - 0.4: matched designs, tab:ext-order-matched.
  -> SC.4: tests fixed before mining; original design.
- C.5 Essay and Argument Quality (para d) - 1.0: ASAP partial correlation, reweighting,
  tab:asap-corr, support dominates, scope; Webis association and similar-length pairs;
  Touché result (not a fallacy detector).
  -> SC.5: ASAP pipeline and robustness; fig:argq; Webis/Touché data and measures; current S6.6-S6.8.
- C.6 The Verdict World (Limitations) - 0.4: ContraDoc test fails; ChatProtect two populations;
  Refutation labeling; ExpertQA summary.  -> SC.6: ChatProtect and ExpertQA figures; sensitivity.

**D. Human Study (Sec. 3.3) - 1.5 reserved.**  -> SD: what the study tests (current S3.8), materials.

**E. Related Work in Detail (Sec. 4) - 1.0:** the paragraphs closest to the contribution
(claim-level factuality; consistency and contradiction detection; reasoning-chain evaluation;
argument quality and argumentation; probabilistic logic and inconsistency measures).
  -> SE: full version (adds discourse coherence, epistemology, LLM judges).

**Supplement SF. Prompts** (all 18, unchanged; tests/test_arr_prompts.py).

Total target: 8.0 + 5.5 + 4.0 + 1.5 + 1.0 = 20.0 pages. Supplement grows from about 30 to about 50 pages.

## Implementation steps (after approval)

1. Tag `coherence-pre-compact`.
2. Split files along the new skeleton: appendix_{framework,locobench,external,human,related}.tex and
   supp_{framework,locobench,external,human,related,prompts}.tex; methods move into A.3/B.1.
3. Move units and write the short kept statements; rename moved labels `supp:`.
4. Supplement: `\thesection` -> `S\Alph{section}`, one opening line per subsection naming the unit it extends.
5. Build with build.sh; grep logs (rg missing): 0 undefined refs/citations in both; no main->supp refs;
   main text pages 1-9 byte-identical in layout (gs render); appendix <= 20 pages.

## Status (2026-12-24): implemented, not committed

User decisions: supplement is overflow only (no superset); related work (E) moved wholly to the supplement
(SE, label supp:related; Sec. 4 now says "The supplementary material includes more details.").
Result: main.pdf 55 -> 30 pages; appendix pp. 12-30 = 19 pages (A 8.0, B 5.4, C 3.9, D stub);
supplement 30 -> 60 pages (SA pp.1-16, SB 17-28, SC 29-43, SD 44, SE 45-46, SF 47-60).
0 undefined refs/citations, 0 multiply defined, 0 errors, 0 overfull boxes in both logs; no main->supp \ref;
main-text pages 1-9 unchanged except reflow from shorter appendix numbers (p.7 +1 line).
Deviations from the plan: notation table moved to SA; Voyager responses in full stayed in A.2 (Fig. 1 caption
points to it); prop:lcs-lambda(v), prop:indep(ii), prop:nesting(e) moved to SA as stated results with proofs;
tab:equiv and tab:asap-corr moved to the supplement for space (results stated in text).
Files: appendix_mining.tex -> appendix_estimation.tex (A.3) + appendix_setup.tex (B.1); supp_theory,
supp_variants, supp_mining folded into supp_framework.tex; new supp_human.tex, supp_prompts.tex
(tests/test_arr_prompts.py now reads it), supp_related.tex (was appendix_related.tex). Tag before: coherence-pre-compact.
Known overlap: SC.2/SC.5/SC.6 keep the original full paragraphs next to their tables, partly repeating C's condensed text.
