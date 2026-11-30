# Proposed fixes for the LoCoBench paper (2026-11-28)

The fixes follow REVIEW.md (IDs L1–L27). They are ordered by phase.

**Data changes reach both papers.** Any change to `data/locobench-slot3-test/` changes the coherence
paper's numbers too: re-run its regeneration chain, `/tmp/cohrev7/regen.sh`, or its successor.

## Phase 0: decisions needed first

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | **Page limit** (L4). ARR long papers have 8 pages of content. | (a) Restructure to 8 pages, following the budget in §1. (b) Keep the long form and submit elsewhere. | **(a)**: required for ARR. |
| D2 | **Overlap with the companion** (L5, L24). | (a) Make this paper self-contained: define Λ/LCS and state the monotonicity theorem in §3 in about 6 lines. Replace the companion's figure and tables with a regenerated, benchmark-centred table. Say plainly that the score is the companion's. (b) Keep the reuse. | **(a)**: avoids a dual-submission flag. |
| D3 | **Stance semantics** (L2, L8). | (a) Add a stance `entertained` for claims that occur only inside a disjunction or alternative. A claim the response asserts and then refutes gets `asserted` plus a new `retracted` flag, or is re-atomized. Recompute the asserted world. (b) Keep the labels and state the convention ("asserted = mentioned"), with the asserted world reported as a lower bound. | **(a)**. It needs a re-annotation pass: deterministic disjunction detection plus a committee vote with manual checks, offline except for the vote. |
| D4 | **Label repairs** (L6, L7, L9). | (a) Repair them: relabel the ruled-out TRUE members; run the alternative-pair procedure on all 240 disjunctive pairs and the 9 lone alternative members, restricted to the response's own text; re-atomize or re-sense the 19 families with attribution "Refutations"; tag every claim as world-verifiable or stipulated. (b) Document them only. | **(a)**. f193 must be fixed regardless, because the earlier relabel introduced that error. |
| D5 | **Surface confounds** (L1, L13, L17). | (a) Report only: add the shortcut baselines and define a "hard" subset (CHAIN plus SIGN's derive→no-link step, after length and marker controls). (b) Also generate new data: length- and marker-matched fillers, decoy rungs (Contrast/Concession against unlinked; a bare-denial SIGN rung; temporal against causal connectives), and a novel-content budget per filler. | **(a) now, (b) for a later release** (v1.1). (b) needs API generation, about $100–200, and re-validation. |
| D6 | **Human study** (W8, L3). | (a) Run it before submission with non-author annotators, after fixing the design (§E). (b) Remove every `[TBD]`, reduce §9 to a short "pre-registered protocol" paragraph, and move the rest to the appendix. | **(a)** if there is time, otherwise **(b)**. Never submit with `[TBD]`. |

## Phase A: text corrections (no runs)

1. **Abstract** (L4, L3, L5, claims table).
   - Cut from 306 to at most 200 words.
   - Replace "LLM judges miss about half of the increases" with the measured split: absolute judges
     at 47–62%, mostly ties; the pairwise judge with truth values at 93% / 91%.
   - Write "by construction" for the gold result.
   - Fix "added and removed conflicts".
   - Replace "never the generator" with "none is the generator, one shares its vendor".
2. **§3.2 item 5 and §8** (L1): rewrite "cannot pass by length / content / factuality" and "only SIGN
   and the invariances discriminate" using the measured shortcuts.
3. **§8, other claims:**
   - "every miss … cannot rank" (L18): give the split 11 / 3 / 2, and restrict the claim to GPT-6
     graphs.
   - "judges none" (L3).
   - "surface cues solve two types" (L20 of the evaluation review): markers 98% on CONFLICT, length
     91% on CHAIN.
   - "LLM judges" must say what each judge sees.
4. **Admission** (L22): describe the replacement of 10 CONTROL-only families, and fix the
   "fillers never regenerate a template" sentence.
5. **The construct** (L12): state the material-coupling assumption explicitly, and that relevance is
   not modelled. Name the non-sequitur risk in the Limitations.
6. **Vendors and monoculture** (L14, L15): add the Opus 5 / 5.5 and GPT-6 / 6.1 overlap, the stock
   phrasing and the duplicate questions to the Limitations.
7. **Stipulated truth** (L9): drop "stand in for an error-free factuality pipeline" for hypothetical
   families, or qualify it.
8. **Anonymity** (L5):
   - Remove "the authors" as annotators, "Our score" / "(ours)" and internal paths.
   - Rename "slot3" and "taxonomy v2" in the schema text.
   - Rename the pipeline stages to plain names (G1–G4, D1–D3, C1–C4), keeping the old IDs as
     aliases in App. A.
9. **Ethics:** fix the payment sentence (annotators are not paid crowdworkers); add the terms of
   service and license; state the status of the ethics review.
10. **Minor numbers and wording** (review §2, Minor):
    - 89% first reading (with 88% as all readings); the V4 sub-gate at 92%;
    - "exactly two rare senses";
    - unique relations, 2,830, beside 10,636;
    - 11,610 calls;
    - 1,680 admitted fillers (drop the 7 stray `base` keys);
    - pool and filler size ranges;
    - the 369 against 380 word bounds;
    - "+0 / one-based" claim indexing.
11. **Committee agreement** (Minor): report SV1 κ 0.95, SV5 κ 0.84 and the per-rater accuracy.
12. **Related work** (L27): add FBI, Perturbation CheckLists, ContraDoc, CoheSentia, SNaC, Laban et
    al. 2021, REVEAL, Wachsmuth et al. 2017, Stab & Gurevych 2017, Jin et al. 2022, and the
    synthetic logic datasets (FOLIO, ProofWriter, RuleTaker, LogicNLI), as one positioning
    paragraph. Datasheets is already in the bib.

## Phase B: restructure to 8 pages (D1, D2)

| Section | Content | Pages |
|---|---|---|
| Abstract | ≤ 200 words | – |
| 1 Introduction | Motivation; the construct in one paragraph; 3 contribution bullets (design, pipeline, release with usage). Fig. 1 at the top of p. 2, with shared context shown in grey. | 1.4 |
| 2 Related Work | Merge §2 and §3.2. Table 2 becomes a column-width 5-row table, or moves to the appendix. Add the missing work. | 0.6 |
| 3 Coherence Ladders | Claims, relations and worlds, plus **Λ/LCS defined and the monotonicity theorem stated** (L24). Table 1. One worked rung example (the current Fig. 7, compressed). Slots and fillers. The five types (Fig. 2, enlarged labels). What a declared order means, said plainly: it is a statement about the gold graphs under the compile map. | 1.7 |
| 4 Construction | Generation and validation merged; plain stage names; Fig. 3; gate rates in one sentence; Fig. 4(a) and Table 3 to the appendix. | 1.4 |
| 5 Release and Use | Table 4 with a better caption; Fig. 5(a–b) with a legible legend. **Using LoCoBench** (L25): inputs, headline metrics, the tie rule, a *joint per-ladder score*, the reference rows. **Datasheet summary** (L26). | 1.2 |
| 6 Reference Results | A regenerated, benchmark-centred table: per type × {length, marker count, factual precision, the shortcut composite, response-level NLI, judges with and without truth values (absolute and pairwise), one gold-graph score, one mined-graph score}, with increases, falls and invariances, ties, and family-bootstrap intervals. Three short findings paragraphs. The gold row is labelled a sanity check. | 1.0 |
| 7 Human Validation | Results if run (D6a), or a 0.3-page protocol pointer (D6b). | 0.35 |
| 8 Conclusion | – | 0.2 |

After the Conclusion: Limitations, then Ethics (unnumbered).

**Cut entirely:** §7 "One family" (Fig. 6 to App. B, Fig. 8 to App. F), the response-counting
equation, the duplicated Fig. 8 caption, and the vote counts (to the appendix).

**Appendix order:**
- A. Datasheet
- B. Data format: the schema; every field documented; the a0 indexing
- C. Statistics
- D. Construction details: gates, thresholds, corrections, alternatives and relabels, committee agreement
- E. Worked families
- F. Reference evaluation in detail
- G. Human study
- H. Prompts, unwrapped

## Phase C: data fixes (offline, plus a small vote; D3, D4)

1. **Labels** (L6, L7). Use `scripts/locobench_alt_relabel.py`, generalized.
   - **Prompt:** restrict it to the response text and the claims it asserts, not the pool's holdings
     (the cause of f193).
   - **Disjunctive pairs:** run it over all 240 disjunctive pairs. Co-necessity holds if at least one
     member is true; relabel only a member the response or a holding rules out.
   - **Lone members:** run it over the 9 lone alternative members.
   - **Listed families:** fix f042, f052, f067, f076, f111, f112, f175, f186, f193 and f159 by hand,
     with the reason recorded.
   - **Attribution "Refutations":** re-atomize them to the refuted content (FALSE) so that they
     become supports, or relabel their sense as Contrast with no factor. Record each change.
   - **Afterwards:** re-check the gate. Any ladder that no longer clears 0.05 nats is dropped or
     documented.
2. **Stances** (L2, L8).
   - Detect disjunction-only mentions deterministically: "either … or", "at least one of",
     "exactly one of", "one of those must".
   - Mark those claims `entertained`.
   - Mark a claim the response asserts and then refutes `retracted`.
   - Recompute `sign_assertion`, report the asserted world with and without the new categories, and
     document the convention.
3. **Verifiability tag** (L9): add to every claim `verifiable: world | stipulated`, using a regex for
   unnamed case entities plus committee confirmation. Report results by tag.
4. **Hygiene** (L10, Minor):
   - Drop or regenerate the stale `assertion` fields in `families.json`.
   - Drop the 7 stray `base` keys.
   - Fix f012's CJK text.
   - Document every field (App. B).
   - Ship the exact duplicate-question groups in the README and cluster the bootstrap by question.
5. **Regenerate everything:** the LoCoBench paper's four scripts, the study bundles (deviation D4 in
   the pre-registration), and the coherence paper chain.

## Phase D: new analyses (offline; L1, L18–L23)

1. **Shortcut baselines** (in `scripts/arr_slot3_eval.py` or a new `scripts/locobench_shortcuts.py`):
   - negative length;
   - sentence count;
   - the three-phrase regex;
   - stance-aware factual precision;
   - their lexicographic composite;
   - the full marker lexicon, flagged as written after seeing the data.
2. **Hard subset:** pairs on which the composite ties or errs, and which length and markers do not
   decide. Report every system on it.
3. **Response-level NLI:** sentence pairs of the response, with an open NLI model; no API needed if
   run locally.
4. **Baseline labels:** rename the DiscoScore rows "noun-grid (DiscoScore-style)", and mark the
   claim-list NLI and ROSCOE rows as constant by construction (or drop them).
5. **Joint per-ladder score:** a ladder passes only if all three pairs are right. Report it with
   ties as half as a sensitivity row; family-bootstrap intervals; paired differences for the
   headline comparisons.
6. **Per-metric tolerance:** calibrate to noise (the seed-s.d. rule) or use ranks. Fix the Fig. 9
   caption and table mismatch.
7. **Dominance split:** 391 forward, 144 incomparable, 3 backward, 2 equal, per miner.
8. **Verdict-aware judges:** report them (absolute and pairwise) with their prompts in App. A.

## Phase E: human study (D6)

If it is run (D6a):
1. **Annotators:** at least 3 per item who are not authors and are naive to the design (for example
   graduate students outside the project). Authors run the pilot only.
2. **Brief:** remove the list of typical differences and the "do not reward a connective" sentence.
   Use a neutral definition. Optionally add a no-definition arm.
3. **Statistics:** cluster by ladder (permutation or mixed-effects tests; n ≈ 30 ladders). H2 passes
   only if agreement exceeds disagreement *and* the lower bound of the agreement rate over all
   pairs is above 0.5. Report ties. Give H3 a criterion. Reweight H1 to the admitted population.
4. **Coverage:** add a stance task (including disjunctions, alternatives and asserted-then-refuted
   claims), a fixed-relation sample, the label audit for world-verifiable families, and the
   heuristic-resistant subset.
5. **Disclosure:** report D2 (the key opened before annotation) in the paper.
6. **Paper text:** put the results in §7 and the full protocol in App. G. The Limitations must say
   who the annotators are.

If it is not run (D6b): remove every `[TBD]` and say in the abstract and the Limitations that all
labels in this version are model-made and that human validation is a released, pre-registered
protocol.

## Phase F (optional, v1.1): de-confounded data (D5b)

- **Fillers:** length- and marker-matched fillers per slot; a deterministic novel-content budget;
  META_RE extended; the V3 whitelist removed; the "the claim that" phrasing banned.
- **Decoy ladders:** Contrast/Concession against unlinked (invariant); temporal against causal
  connectives; a SIGN bare-denial rung.
- **Diversity:** more generators (at least two vendors); diverse question genres; stock phrases
  banned (and the gate's message suggesting "cannot be squared" removed).
- **ORDER:** relations that cross paragraphs; templates without cross-references.

## Order of work

D1–D6 → Phase A → Phase C (data) → Phase D → Phase B (restructure, using the new numbers) →
Phase E → a fresh review of the rebuilt paper.

**Effort:** A–D about 1–1.5 days; Phase E about 2–3 days, depending on the annotators; Phase F about
3–5 days.
