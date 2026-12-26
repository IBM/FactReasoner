# LoCoBench: review of 2026-12-25 and fixing plan

Five independent reviewers read only the PDFs (main.pdf 33 pp., supplement.pdf 29 pp., built 12-25):
presentation, theory/proofs, experiments, benchmark + human study, and an ARR meta-review
(Soundness 3, Excitement 2.5, Overall 2.5 = borderline Findings, Confidence 4).

## A. Consolidated weaknesses (deduplicated, most severe first)

### Blocking (policy; any one can sink the submission)
- **B1 Anonymity.** App. A.1 footnote links `github.com/radum2275/merlin` (flagged by 4 of 5 reviewers).
- **B2 Page limit.** The main content ends at about 40% of p. 9 (Conclusion l. 615), about 0.7 page over 8.
- **B3 Annotator ethics (ARR checklist D1-D5).** Missing: recruitment, relation to the authors, expertise,
  consent, IRB or exemption, a justification for unpaid work of 3.5-4 h, and per-reader attention-check
  outcomes.
- **B4 Companion paper.** App. A and the reference entry say it is "included in the supplementary
  material"; supplement.pdf does not contain it.
- **B5 Data licence.** Apache-2.0 (a software licence) for model-generated data, with provider terms
  only mentioned in passing.

### Major
- **M1 The comparison is tilted toward graph extraction, and the benchmark does not test LCS as such**
  (all 5 reviewers).
  - (a) The expected order is a dominance order on graphs, so any monotone graph score orders every
    ladder. On the same GPT-6 graphs the signed sum gets 95.0% against LCS's 92.2% (Table S5), and in the
    equal-call run every LCS-minus-signed-sum interval includes 0 (Table S6). Yet the abstract, Table 2
    ("LCS beats ratings") and the conclusion credit LCS.
  - (b) The generator prompt (S4) prescribes per-sense cue phrases ("cannot be squared with", "rules
    out", "shows", "led to"), and the graph-miner prompt lists the same cues as sense definitions.
  - (c) The committee's SV1/SV5 task is almost the miner's task, GPT-6.1 (same vendor as GPT-6) is on
    the committee, and rewrite-until-admitted is a selection effect. Humans pass 23/30 rejected fillers.
  - (d) The gap sits mostly in CHAIN, which encodes the construct's own axiom: any entailment added
    between true claims is credited.
- **M2 Surface shortcuts are underplayed.**
  - Markers rise on 97.8% of CONFLICT pairs and length on 90.6% of CHAIN pairs. The post-hoc composite
    rises on 97.2% and 96.7%; its joint pass is never reported.
  - Every CONFLICT step shortens the text and drops a marker.
  - The lexicon was written after reading the fillers.
  - "Simple baselines at most 49%" pools away the per-type picture.
- **M3 The judge headline is mostly about protocol, resolution and localization.**
  - "At most 41%" is for 1-5 single-response ratings. With 0-100 ratings and five calls, GPT-6 reaches
    62%; on edited passages only it reaches 89.6% (Table S13). The pairwise judge reaches 86%.
  - Call counts are uneven: open-weight judges average 3 calls, frontier judges make 1, and Table 5 never
    says which judge is which.
  - G-Eval rates "structure", so moving on ORDER is a construct mismatch, not a failure.
  - No reasoning or decoding settings are given. Committee models are not used as judges, and the
    paper does not say why.
- **M4 Human study: the wording overstates the results, and reporting is incomplete.**
  - "Agree with every declared increase they do not tie", "oppose none" and "validates the labels" hide
    that reader A opposes the declared order on 14/18 CONFLICT pairs. "Almost every pair" is false for
    B (14/18). Preference α is 0.48.
  - 67/69 LCS vs 36 for GPT-6 direct compares against the weakest judges. It omits the truth-aware and
    pairwise rows, and it is essentially rise on the human-endorsed subset.
  - The pre-registered Bradley-Terry fit is "not reported", with no deviation logged.
  - "Lower bound 0.94" sits next to the unweighted 94%. The reweighted bound may be anti-conservative
    (7/7 strata get zero variance); the unweighted Wilson bound is 0.86.
  - Per-type H2 p < 0.001 with 8 ladders per type: the permutation scheme needs stating.
  - "The committee errs toward discarding, not admitting" is not identified without known-bad items.
  - CONTROL non-equal judgements lean 15:2 toward the earlier rung, so the wordings are not
    perceptually equivalent.
  - Task 2 (side by side, highlighted, false claims listed) is easier than the judges' task. The brief
    is not shown, and ORDER is not validated.
  - The roster sentence ("the fifth, a registered rater, did not take part ...") is unreadable, and
    "reader D" and "the addendum annotator" are not tied together.
- **M5 Reproducibility gaps.**
  - The 0.55 factor ("resolved conflict relations", App. C.4.1; "resolved-edge discount", SC.4.2) is
    undefined. It is 1 minus the miner's 0.45 concession discount.
  - LCS/gpt-oss is 61% in the reference run and 68.9% in the equal-call run, which are different graph
    samples, and the paper never says so.
  - The Llama 3.3 graph-level result is mentioned ("uses all 240 families") but never reported.
  - Figure 3 has no numeric table, so "0-41%", "36-60%" and "up to 92%" cannot be checked.
  - Model names, snapshots, decoding and reasoning settings are missing.
  - The admission margin is never given ("fixed/clear margin").
  - Weights depend on the vote share c_r: a counterexample shows a structurally perfect extraction can
    reverse a step.
- **M6 Scope and generalization.**
  - One generator, one genre (dispute adjudication; every pool has holding claims), about 450 words
    with one-sentence edits, and adjacent slot endpoints. "Long-form" is a stretch.
  - Truth labels are never validated; some come from response text, ALT votes or hand decisions, which
    contradicts "never from a later output".
  - Ladder type is confounded with domain (e.g. SIGN 7 Social vs 20 Natural).

### Moderate (theory, presentation, positioning)
- **T1 Proposition (App. A.1).** It is correct, as verified both numerically and analytically. Gaps:
  - Strengthening and weakening (claimed in §4) are not proved.
  - p < 1 is needed: with a hard background factor the gain is 0. The band is written [0.85, 1].
  - "Removing reverses adding" needs q to be computed under the reduced graph.
  - The fact that every ladder step is an elementary edit is a data premise, not a consequence.
  - SIGN (r0 to r2) needs a two-edit corollary.
  - "Monotonicity theorem" (App. D) and "Proposition" (A.1) name the same result.
  - "Proper set" should be "proper subset"; "penalties" is undefined; ℛ is undefined in §3;
    "mapped to [0,1]" should be (0,1).
  - Missing extras that would help: the dominance-order characterization; the exact tie of
    asserted-world SIGN rungs; a proof of the tie-rule transitivity; naming D-B as an energy distance.
- **T2 Terminology drift.**
  - Increasing / improving / increase pairs; invariance / relation-preserving / invariant pairs.
  - "Kept" is both a measure and a verb; "rise rise".
  - "Primary" and "control" are each overloaded; there are two different "committees".
  - "Fine rating" is never defined.
  - CONTROL and "admitted" are used before they are defined, and §4.1 forward-references the types.
  - SIGN filler labels in SB.1.3 (conflict / no link / support) do not match Fig. 8 (derives / refutes).
- **T3 The main text leans on the appendix.**
  - The pipeline is anchored on Fig. 9 and the model names are in Table 5, both in the appendix.
  - "Question cluster" is undefined in the main text.
  - §5.4 packs about six diagnostics with different subsets and model sets.
  - The estimands differ silently: rates are pair-pooled in the sweep and family-weighted in the
    diagnostics.
- **T4 Related work.** Missing: SummEdits, LLMBar, JudgeBench, RewardBench, ProcessBench/PRM800K, judge
  biases (Wang et al. 2023, length-controlled AlpacaEval, self-preference), MLN/PSL/Maieutic prompting,
  and philosophical coherence measures (only in Table S1). There is no positioning sentence on pairing
  improving with invariance edits.
- **T5 Diagnostic over-reach.**
  - BM25 vs oracle has no full-text row on the same 24 families, and the conclusion calls it a limit of
    LCS.
  - The claim-order test averages permutations, so opposite effects cancel (gpt-oss 50 vs 86).
  - "Averaging is the remedy" is untested for exact kept.
  - Equal calls are not equal tokens (about 1.5x).
- **T6 Smaller items.**
  - The truth-status split (58% vs 31%, SC.3.3) is hidden in the supplement.
  - Repairs have no counts or timeline.
  - The 1,680 admitted fillers vs the 1,600 first readings in Fig. 10b need reconciling.
  - Separation is scale-dependent across evaluators.

### Minor: typos and layout
- Figures:
  - Fig. 1 font size.
  - Fig. 3: the 50 line and the bar order.
  - Fig. 5 axis labels.
  - Fig. 7: (a) the whiskers are not the tested bound; (b) the per-reader denominators are not given.
  - The Fig. S6 legend.
- Tables:
  - Table 2's caption.
  - Table 7: "C.4.1, C.4.1".
  - Table 9 says "families" for ladders.
  - "180 improving families".
- Typesetting:
  - Sans-serif sense names.
  - Nested citation parentheses.
- Style:
  - US/UK spelling mix.
  - "preregistered" vs "pre-registered".
  - Mixed percentage precision.
- Supplement:
  - Blank gaps and floats on supplement pp. 1-4.
  - "Earlier seven-model study" history wording.
- References:
  - Venue formats.
  - "Lorefact".

## B. Fixing plan

Ground rules (unchanged): every number via generated macros; no new data generation; the paper never
\ref's the supplement; frontier judges stay at default reasoning; no costs in the PDFs.

### Phase 0: blocking policy fixes (text only)
1. Replace the Merlin URL with "link withheld for review" (B1); grep both PDFs for other identifying
   strings.
2. Ethics/annotators paragraph in App. D plus a sentence in the Ethics statement (B3). **Needs facts from
   you.**
3. Licence: data CC-BY-4.0 plus provider terms, code Apache-2.0 (B5). **Needs your decision.**
4. Companion paper: attach it as a separate anonymized supplementary file, or change the wording to
   "submitted as separate supplementary material" (B4). **Needs your decision.**
5. Pre-registration: state where the hash-committed registration lives (anonymized repository) and its
   date relative to data collection.

### Phase 1: framing (abstract, intro, §5.3, §5.5, conclusion, limitations)
1. Reframe the main contrast as "explicit relation-graph extraction scored by a monotone graph score vs
   holistic ratings". Report the signed sum (and the unweighted count) next to LCS in the main results,
   and say that the ladders cannot distinguish LCS from other monotone scores (dominance order). Make
   the Table 2 caption neutral.
2. Qualify the judge headline. "At most 41%" is for 1-5 single-response ratings; also give 62% (0-100,
   five calls), 89.6% (edited passages) and 86% (pairwise). State that judges mostly fail to resolve
   small local edits.
3. Per-type surface picture in the main text (CONFLICT and CHAIN are nearly solved by cues), plus the
   composite's joint pass. Discuss CHAIN as a construct choice.
4. Human study wording:
   - Use "supports the edited links and declared orders on a sample" instead of "validates the labels".
   - Report judgement-level agreement and the per-reader CONFLICT split in §5.5, plus one clause in the
     abstract and intro.
   - Fix "almost every pair".
   - Move the reweighted vs unweighted H1 bound into a clear sentence.
   - Soften the committee interpretation of κ.
   - State that Task 2 is pairwise and highlighted, i.e. it validates direction, not difficulty.
   - Note the CONTROL lean.
   - Replace the roster sentence with a plain one (and drop it once annotator 3 is in; Phase 5).
5. Limitations additions:
   - Cue lexicon shared between the generator and miner prompts.
   - The committee as a selection filter for LLM-recoverable links.
   - Truth labels not human-checked, plus counts by source.
   - ORDER not validated by people.
   - One genre and the domain/type imbalance.
   - "Long-form" scoped to about 450-word answers with local edits.

### Phase 2: theory (App. A.1, §3, §4)
1. Restate the Proposition with p_r in (0,1), the band [0.85, 1), "proper subset", q under the reduced
   graph, and a one-line strengthening/weakening derivation.
2. Add a lemma: the data premise (rungs differ only in slot relations), plus a corollary for chains of
   edits (SIGN r0 to r2).
3. Add a remark characterizing the coherence order as a dominance order on graphs: any monotone score
   orders every ladder, so the benchmark validates extraction, not the aggregator.
4. Add a remark that the asserted-world SIGN rungs tie exactly (derive = refute).
5. In App. C.1, prove that two adjacent strict orders imply the third under the relative tie rule.
6. Define ℛ in §3, use (0,1) for the scale, and use one name for the result.
7. Define the concession discount (0.55 = 1 - 0.45) and where it applies (mined graphs only; the gold
   graphs use band midpoints).
8. Give the admission margin and the number of ladders rejected only for falling below it.

### Phase 3: re-analysis from saved outputs (no new model calls)
1. Numeric table for Figure 3 (all evaluators, four measures) in App. C, including Muse LCS and the
   Llama 3.3 graph-level LCS (report it, or drop the mention).
2. Judges at equal calls: rescore every judge from its first call only (and at 3 calls where saved).
3. Rise / tie / fall breakdown per judge.
4. Per-type joint pass, rise and kept for all surface baselines, including the composite's joint pass.
5. LCS variants on the same saved graphs: structure only (c_r = 1), no concession discount, signed sum,
   unweighted count.
6. Stratify rise by gold step size (and by committee vote pattern, if recorded).
7. Explain the gpt-oss 61% vs 68.9% gap (different graph samples) in the text.
8. Reconcile the 1,680 admitted fillers with the 1,600 first readings.
9. Human study (analyzer and results scripts):
   - Judgement-level and per-reader agreement per type, and α per type.
   - Table S16 gains the truth-aware and pairwise rows.
   - The pre-registered Bradley-Terry fit.
   - Write out the per-type test scheme.
   - Report H1 both unweighted (Wilson) and reweighted, with the method.
10. Tables 5 and 6: a role column (generator / committee / judge / extractor / validator), an
    open-weight flag, and settings where recorded. State why the committee models are not judges.

### Phase 4: presentation and page limit
1. Reach 8 pages:
   - Merge Figs. 4-6 into one compact three-panel figure (or move two to the appendix).
   - Move the asserted-world paragraph to App. A.
   - Split §5.4 and trim the claim-order and prompt-rewording diagnostics to one sentence each.
   - Cut the conclusion to about 8 lines.
   - Remove the duplicate human-study numbers from the contributions list.
2. A short terms box or table in §4 (ladder, rung, family, slot, filler, admitted, increasing pair,
   invariance pair), with one term each throughout.
   - Rename "kept" (as a verb) in the miner text.
   - Reserve "control" for CONTROL.
   - Define "fine rating" and "question cluster".
3. Captions:
   - Fig. 3: the 50 line, bar order and model classes.
   - Fig. 5 axis labels.
   - Fig. 7: (a) whiskers vs the tested bound; (b) per-reader denominators, and which reader is the
     addendum annotator.
   - The Fig. S6 legend.
4. Related work: add the missing citations (T4) and one positioning sentence on pairing improving with
   invariance edits.
5. Typos and layout:
   - The full list from the reviews.
   - US spelling throughout.
   - One percentage precision in the main text.
   - Supplement float placement on pp. 1-4.
   - Reference venue formats.
   - SIGN filler labels in SB.1.3.
6. Appendix ≤ 20 pages: overflow from Phase 3 tables goes to the supplement.

### Phase 5: human study completion (when annotator 3 arrives, before Jan 4)
- QC the exports, copy them, and rerun the registered analysis. Annotator 3 becomes a registered reader
  and annotator 5 only substitutes.
- Regenerate the macros and Fig. 7.
- Simplify the roster sentence and log the deviation in the pre-registration.
- Rebuild, lint and render-check.

### Optional Phase 6: new evaluator runs (API calls; your decision)
Not new data, but new model calls:
- (a) The LCS miner with a cue-free prompt (GPT-6 and gpt-oss, on the release or a subset): a direct
  test of the shared-cue concern.
- (b) Probability-weighted G-Eval (gpt-oss logprobs), or rename the current prompt "G-Eval-style".
- (c) One committee model as a judge, with the caveat stated.
- (d) An NLI or consistency baseline (local model, e.g. AlignScore/SummaC-style).

### Not planned (needs new data or annotation; handled in framing and limitations)
- A natural-response study.
- A second generator.
- Length- and marker-matched CONFLICT ladders.
- Human validation of ORDER.
- An expert fact-check of truth labels.
- A single-response human rating condition.
- Ladders built from committee-rejected fillers.
- Analysis of annotators' free-text reasons (it would mean reading item-level answers).

## C. Status (2026-12-25)
- Phases 0-4 implemented. Main text ends on p. 8 (Limitations starts p. 9); appendix pp. 14-36
  (about 23 pages, relaxed limit); supplement 29 pages; 0 undefined refs, 0 overfull boxes, lint clean.
- Moved out of the main text: passage-localization judge result (App. C.5), rescoring of evaluators
  against readers, Bradley-Terry and alpha (App. D); Figs. 4-6 dropped from the main text.
- Margin now stated as 0.05 nats on the log-odds change; the never-firing concession discount is
  removed from text and Table rv-variants. Table 5 gains weights/calls columns and settings.
- Pre-registration log: D13 records the fresh rerun and the post-hoc implementation of the
  secondary analyses.
- Not done (number-free or optional): truth-label provenance counts and committee vote-pattern
  counts (would need generated macros); Fig. 1 font; supplement float placement left as is.
- On hold: Phase 5 (annotator 3) and Phase 6 (new API runs).
- Phase 6 (12-25, user-approved subset): (a) cue-free miner prompt on the 48 diagnostic families,
  GPT-6 and gpt-oss, 2,380 calls, all valid (protocol CUEFREE_PROTOCOL_20261225.md, script
  scripts/locobench_cuefree.py, output results/locobench_cuefree_20261225, macros
  numbers_cuefree.tex). Joint pass 94->90 (GPT-6) and 71->67 (gpt-oss), both -4 with intervals
  [-15,+6] and [-21,+12], Holm p 1.00; gpt-oss's two cue-listing draws differ by 15 points.
  Reported in App. C.3, one clause in Sec. 5.3, and Limitations (Surface cues).
  (b) sweep G-Eval defined as a G-Eval-style prompt without probability weighting.
  (c) skipped. (d) existing NLI baselines now reported in App. C.3.
