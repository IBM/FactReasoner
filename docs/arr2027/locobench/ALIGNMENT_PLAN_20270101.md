# Alignment plan: appendix, supplement, Limitations and Ethics (2027-01-01)

Goal: after the first submission-ready draft, make the appendix and the supplement match the
main paper, make sure every appendix result a main-text statement cites actually supports it, and
align Limitations and the Ethics Statement with the main paper and the appendix.

Source: three read-only audits (appendix vs. main text; supplement vs. main text and appendix;
Limitations/Ethics vs. both), spot-checked by hand. Rules that apply throughout: numbers only
via macros; the paper and appendix never `\ref` the supplement; no costs; no annotator timing;
main text strictly 8 pages (Conclusion on p.8); rebuild with build.sh and copy the PDFs after
every phase.

Current state: main 40 pp. (main text 1-8, references 10-14, appendix **15-40 = 26 pp.**, target
<= 20 pp. since 2026-12-24), supplement 29 pp. 0 undefined refs, lint clean.

---

## Decisions (answered 2027-01-01)

- D1: move unneeded items to the supplement (recommended list below), keep Figure 9, re-measure.
- D2: release the pseudonymized judgments and the analysis script; bundles and key are not released.
- D3: ethics review "not applicable" (volunteer annotators, no personal data); no AI-assistance line.
- D4, D5: recommended defaults (SA.1 stays in the supplement with the intro claim amended;
  Limitations trimmed to ~750-800 words).

## Decision details

- **D1. Appendix length (26 pp. vs. the 20-page target).** Recommended: move to the supplement
  the items no main-text statement needs: rating instructions (fig. + Holm table rows), step-size
  paragraph and tab:rv-steps, NLI baselines paragraph, tab:rv-onecall and its paragraph, the
  gpt-oss weighted reference-run sentence, the Bradley-Terry and rescoring analyses of App. D,
  the glossary table. Keep Figure 9 (ref-main-full; you asked for it). Re-measure afterwards; if
  still over 20 pp., propose a second list. Alternative: accept ~24 pp.
- **D2. What of the human study is released.** App. D says the annotator bundles and the gold
  key are "released", but the bundles contain the 30 committee-rejected fillers and the key
  encodes committee verdicts, which conflicts with "no construction records in the release".
  Recommended: release the pseudonymized judgments (readers A-E, item ids) and the analysis
  script; state that bundles and key are not released. Alternative: release them and amend the
  release description.
- **D3. Ethics facts only you can supply:** ethics-review status (IRB/exempt/not applicable),
  whether to keep "volunteer, unpaid" and add a one-line justification, and whether to add an
  AI-assistance disclosure (writing/coding assistants), which the ACL checklist asks about.
- **D4. Supplement SA.1 ("Logical Coherence and Related Constructs") has no appendix
  counterpart.** Recommended: keep it in the supplement and change the supplement's intro claim
  ("each subsection extends the appendix subsection with the same letter and number") to allow
  it. Alternative: move the table into App. A (costs appendix space).
- **D5. Limitations length (~1,100 words).** Recommended: trim to ~750-800 words while adding
  the missing items of Phase 4.

---

## Phase 1: main-text corrections (small; keep the Conclusion on p.8)

1. `sec_evaluation.tex` Judge inputs: broken double reference "(App. C.4.3 C.4.3)" ->
   `(App.~\ref{app:logprob})`.
2. Logprob sentence: the result is GLM only, and joint pass *rises* (\lpGevalGlmSampled ->
   \lpGevalGlmJoint) through tie-breaking while kept falls to \lpGevalGlmKept. Reword to
   "for GLM, weighting raises joint pass only by breaking ties, and kept falls to ...".
3. Equal calls: "Ratings increase roughly on half of adjacent pairs" -> "on about half of the
   chain pairs but rarely on all three pairs of a ladder" (what App. C.4.1 says).
4. Rerun noise: make the "reliably above zero" phrasing say "its interval excludes zero", to match
   the asterisk in Figure 4 and App. C.4.2 (GPT-6 LCS's 12% is a point estimate whose interval
   includes zero).
5. Missing pointers: Muse LCS (`Table~\ref{tab:rv-fig3}`); "truth labels add no measurable
   benefit" (`App.~\ref{app:ex-factorial}`); local-view result (say it is the surface-control
   subset, point to App. C.4.4 once Phase 2d adds its design).
6. "Equal call budgets" (Sec. 5.2 lead-in, intro bullet) -> "equal call counts", since token
   budgets were dropped.
7. Typos in the contribution bullets: "rue to" and "With strong relation extractors order,".
8. Figure 3 caption says "dashed line"; Figure 9 says "dotted line": align.
9. Conclusion: "Human judgments validate the edits and their expected ordering" -> "validate the
   edited links and the declared directions in a side-by-side setting" (what the study tests).

## Phase 2: appendix alignment

**2a. App. D (human study): remove leftovers and rule violations.**
- Sample/assignment text still uses the addendum framing ("of the first four annotators", "the
  fifth annotator ... a fourth reading") -> "each item has three or four of the five
  annotators, dealt so that overlaps and type mix are balanced; \srFillersFour{} fillers and
  \srPairsFour{} pairs have four readings".
- Residual pre-registration wording: "confirmatory" (Table 7 caption), "planned H1 power",
  "Consequences are fixed in advance", "As planned", "secondary analyses" -> neutral wording
  ("primary tests", "set before the analysis", "design's H1 power").
- Timing (policy): remove the practice minutes and the projected hours / session minutes /
  hour cap / timed-practice fallback; retitle "Materials and budget" -> "Materials".
- Release statement per D2; reword "The pipeline kept every filler it rejected" as internal.
- Fix macros: invariance-pair count uses `\sdTaskTwoIncPairs` (should be `\srCtlPairs`);
  "All five annotators" -> `\srReadersAll{}`; "trained annotators not involved in building
  the benchmark" stated as fact if true.
- Support the main-text numbers: add raw H4 counts (\srRejPass of \srRejected) and reader A's
  conflict counts to App. D, as Sec. 5.3 cites them.

**2b. Lambda in App. A and B.** App. A never uses Lambda although Sec. 3 and App. B now set the
admission margin on it: state that LCS is increasing in Lambda, and write the elementary-edit
gain in Lambda. Fix the self-contradictory "The margin is set on Lambda, but it does not select
for LCS" (App. B.4) -> "does not favor LCS over other order-respecting scores: ...".

**2c. Rerun noise (App. C.4.2).** Figure 11 uses orange for D (total change), while main
Figure 4 uses orange for the *extra* change D - B. Redraw Figure 11: D in neutral gray, D - B in
orange; caption: the labels are Figure 4's blue share. Quote B and D for GPT-6 LCS in the text,
since Sec. 5.2 cites them (they are otherwise only in the supplement table).

**2d. Localization (App. C.4.4).** Sec. 5.2 cites the local-view result, but its design and
table (tab:next-local) are only in the supplement. Move a 3-4 sentence design paragraph and the
small table into C.4.4.

**2e. Definitions the appendix relies on.** tab:rv-cues lists Claim count, Markers short, RC
proxy, NLI contradiction, ROSCOE SC without definitions: add one line each in App. C. Add the
world-verifiable result (Limitations cites it) to App. C.3 with its macros.

**2f. Structure mirrors Sec. 5.** Move surface-baseline definitions to C.2 (as Sec. 5 defines
them in its opener); move the ties table and its sentence to C.3 (Sec. 5.1 Supporting analyses
cites it); order C.3 like 5.1. Retitle C.4.1 "Equal Calls", C.4.2 "Rerun Noise"; merge C.4.3 and
C.4.4 as "Judge Inputs" (scale, logprob, supplied information, localization) and put
claim-order and rating instructions in a final "Further Checks" subsection (or the supplement,
per D1). Give the cue-free paragraph its own label (app:cues currently shares C.3's top). Add
Sec. 5.2 to the seven-model row of tab:panels. Update stale "Sec. 5.3/5.4/5.5" comments.

**2g. Length.** Apply D1, rebuild, re-measure.

## Phase 3: supplement alignment

**3a. Stale or contradictory statements.**
- SD: "makes the control lean ... reliable" -> "the lean rests largely on one reader"; retitle
  "Secondary analyses" -> "Rescoring the reference evaluation"; "only planned quality criterion"
  -> "only quality criterion"; "in study order" -> "Readers A-E are the five annotators".
- SC.2: the claim that the paper "does not report" the Llama 3.3 graph miner, the post-hoc
  composite and response-sentence NLI is false (the appendix reports them): reword.
- Canonical run names from tab:panels everywhere ("three-model diagnostic runs", "Earlier
  study", "Repeat study on the seven-model subset", "extension admission/scoring",
  "automatic/oracle subset", "seven-model repeat study"); add one sentence that the seven-model
  core repeats (three aggregates, 1-5 ratings) have wider intervals than the repeat subset, so
  "all intervals include zero" there does not contradict App. C.4.2.
- "GPT-6.1-Sol" -> "GPT-6.1"; "Extends App. cues and Section ..." -> one appendix part.
- SE: "contemporaneous baseline", "rating-prompt comparison" -> App. C.4.3 names.

**3b. Structure ("SA-SD follow the appendix").** Handle SA.1 per D4; move SB.1.3 (the f003
sign family, which App. B.2 points to) to SB.2; merge the surface-control "Control construction"
paragraph into SB.3 and drop the failed "matched semantic pairs" pilot (or mark it as a
development note); rename the supplement label `app:gold-graphs` -> `supp:gold-graphs`.

**3c. Duplicates.** Delete tab:variants-brief (duplicates tab:rv-variants); cut tab:ref-types
to the rows/columns not in tab:rv-cues; remove sentences repeated verbatim from App. B.3, B.4,
C.2 and C.4.3 (SB.3, SB.4, SC.2.1, SC.4.3), keeping only added details.

**3d. Prompts (SE) missing for reported results.** Add the cue-free miner prompt
(`results/locobench_cuefree_full_20261225/prompt_cuefree.txt` -> `prompts/`); export the
surface-control subset generator and validator prompts from
`scripts/locobench_next_construction.py` and add them; rename "Surface-control generator" ->
"Matched-surface-cue rewriter (App. B.3.1)"; drop the "pairwise outputs" clause for the
diagnostic rubric (no pairwise diagnostic is reported); "Selected GPT-6 pairwise control" ->
"Pairwise GPT-6 control (truth-labeled claims)"; decide on the claim-pair miner prompts with 3a.
Keep `scripts/locobench_export_prompts.py --check` and its test passing.

**3e.** Once 2d/2e are done, the supplement's "nothing here is needed to follow the paper" and
"every prompt behind a reported result" become true; re-check both.

## Phase 4: Limitations and Ethics

**Limitations: fix.** Human validation: say five annotators (readers A-E), three or four per
item, Task 1 (\srFillers fillers) and Task 2 (\srFamilies families); name readers A, C, E as in
Sec. 5.3. Rerun noise: use the Sec. 5.2 wording (noise >= \coRepeatSameShareMin%, rewording <=
\coRepeatAddedShareMax%) and add that three evaluators react slightly to rewording and ORDER is
descriptive only. Rerun draws: "a few points" understates gpt-oss's gap (~8 points); use one
precision. "Some linked fillers discuss the claims explicitly" -> "Most" (\lb count is ~90%).
Scope: "admission margin is computed on LCS" -> on Lambda (Eq. lambda), which LCS transforms
monotonically.

**Limitations: add.** The design's three readings per item plus a fifth annotator's readings,
all analyzed (items have three or four readings); low Task 2 agreement (alpha \srAlphaPref,
conflict below chance) and majorities that rest on two or three readers where one reader
dissents; committee-people agreement only kappa \srHFourKappa; the earlier-wording lean on
CONTROL (mostly one reader), hinting the rewordings are not perfectly equivalent for people;
study size (five annotators, \srFamilies of \lbFamilies families); cite the Muse LCS check in
the committee-vendor sentence and note one judge shares the generator's vendor; BM25 scope
(selection subset size).

**Limitations: trim** (per D5): SIGN asserted-world detail, matched-surface/decoy details (one
sentence pointing to App. B.3), the two repeated "intervals condition on saved outputs"
sentences, genre/type-imbalance sentence, the partly repeated "home advantage" list.

**Ethics Statement.** Make the release tense match App. B.5 ("is released"); add open-weight
model licences and that released texts are model outputs subject to provider terms; annotator
treatment (written brief, practice, attention checks, pseudonymized as A-E, no personal data),
ethics-review status and compensation per D3; intended use and misuse (point to App. B.5: not
evidence of coherence on natural responses; texts contain deliberate falsehoods); AI-assistance
line per D3. Release contents per D2.

## Phase 5: verification

build.sh (0 undefined refs, 0 multiply defined, 0 overfull boxes in both); lint 0 problems; no
`\ref` from paper/appendix into `supp:` labels; Conclusion on p.8; appendix page count against
D1; prompt export check; copy main.pdf and supplement.pdf into this directory. Check whether any
changed sentence is shared with the companion coherence paper and flag it (no edits there
without your OK).

Order: decisions -> Phase 1 -> 2 -> 3 -> 4 -> 5, rebuilding after each phase.

## Status (2027-01-01, end of session)

- Phase 1 done; Conclusion ends on p.8.
- Phase 2 done except 2g: the appendix is pp. 15-39 (25 pp.) after the D1 moves (glossary, step
  size, single-call judges, rating instructions, Bradley-Terry/rescoring -> supplement). The
  gpt-oss weighted-reference sentence stays in C.2 (it defines how reported runs were scored).
  C.4 is now Equal Calls / Rerun Noise / Judge Inputs (incl. localization) / Claim-List Order.
- Phase 3 done: SB.2 added (f003), SC.4.4 merged into Judge Inputs, surface-control construction
  + pilot note moved to SB.3, tab:variants-brief dropped, verbatim duplicates removed, prompts
  added (cue-free miner, surface-control generator/tasks/validator; export --check and tests pass).
- Phase 4 done: Limitations rewritten (~900 rendered words), Ethics rewritten per D2/D3.
- Phase 5: builds clean, lint 0, one definitional sentence shared with the coherence paper (intro).
- 2g closed (user: "close the 5 page gap"): appendix now pp. 15-34 = 20 pp. Moved to the
  supplement: f009 template/fillers/gold relations (generator now writes family_f009_core/_detail),
  Label Studio screenshots, tab:next-types (Sec. 5.2 now cites App. C.4.1 prose), fig:cues,
  tab:panel-results, tab:ablation-tests, fig:claim-order, tab:topics, fig:gates, Task 1 option
  mapping, sign/control AC1; App. D prose tightened (power sentence and key-opening detail dropped).
