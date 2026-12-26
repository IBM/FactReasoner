# LoCoBench paper: second review (2026-12-25) and fixing plan

Five PDF-only reviewers (presentation, theory, experiments, human study, area chair) scored the
revised paper 3.5 / 3.5 / 3.5 / 3.5 / 3.0. The math was verified numerically and is correct; no
numerical contradictions were found. The remaining issues are framing, scope and a few reporting
errors. Constraints carried over: main text 8 pages; every number from a generated macro; no new
data; no \ref into the supplement; annotators described only as "annotators" unless the user
decides otherwise; Phase 5 (annotator 3) still pending.

## A. Weaknesses (consolidated, with IDs)

### Errors (confirmed in the sources)
- **E1 Fig. 4b counts all readings** (incl. reader D's fourth readings) while its caption says
  "two or three readers" and the text uses the primary analysis (CONTROL earlier: figure 17,
  text 15; `per_reader()` in `scripts/locobench_study_results.py` uses every reading).
- **E2 Pre-registered consequence not carried out.** App. D: "a filler that fails with people is
  flagged in a release update and every result is re-run without its family". Four admitted
  fillers failed; no rerun is reported.
- **E3 Per-type H2 test misdescribed.** Table 18 says "ladder-clustered permutation test (per type,
  Holm)"; the per-type Holm p-values come from the pair-level exact sign test
  (`locobench_study_analyze.py`), which ignores clustering. Table 18 also promises per-type 95%
  intervals that App. D does not give.
- **E4 Subset naming slips (introduced in the last round).** App. C.3 cue-free paragraph says "the
  diagnostic selection" for what Table 13 calls the surface-control subset; the passage-only judge
  result (89.6 vs 52.1) sits in the 24-family selection-subset paragraph of App. C.4.4 but comes
  from the 48-family surface-control subset. Also "(App. C.4.3, C.4.3)" on p. 8 and Table 13's
  "15 graph and 9 ratings" vs Table S10.
- **E5 Overclaims.** Contributions: "explicit relation graphs recover them whatever the
  aggregation" (fails for the unweighted count and Llama 3.3 graphs); contributions and conclusion:
  "every evaluator moves on relation-preserving edits" (factual precision 99.8%, entity proxy
  99.7% kept); conclusion "a simple weighted sum ... does as well as LCS" (fails for Llama 3.3).
- **E6 Theory statements.** (a) The "Lemma" is a data premise the gate is never said to check (the
  code does: `slots.compare` requires each rung strictly above the previous in the dominance
  order); (b) the Remark's class excludes the unweighted count as defined; (c) the asserted-world
  SIGN profile is V-shaped (r0 > r1 by Prop. (i), r0 = r2 under the symmetry hypotheses), not just
  "derive = refute"; (d) the smallest step is reported in LCS units only, the margin in nats;
  Fig. 6 still says "a clear margin"; (e) "incomparable" needs "in either direction".

### Design and scope (drive the scores)
- **W1 Construct.** Truth-functional coherence; SIGN is ordered only through truth labels
  (soundness-like); any monotone support-minus-conflict score passes by design; title and abstract
  say "logical coherence" without the qualifier.
- **W2 Home-field advantage of graph scoring.** Gold claim list supplied; miner shares the
  generator's taxonomy; LLM-committee admission; LCS-specific admission margin; the cue-free check
  is underpowered.
- **W3 Surface cues not controlled.** CONFLICT confounded with length and markers; marker count
  beats every judge; matched controls failed.
- **W4 Judge result is partly protocol.** Ties dominate; passage-only judges reach 89.6%; no
  tie-tolerant metric; unequal call budgets in Fig. 3 (frontier one call, open-weight three).
- **W5 Intervals ignore rerun variance** (gpt-oss LCS 61 vs 69 across runs).
- **W6 Human study.** Side by side with highlights; preference alpha 0.48; on CONFLICT pairwise
  agreement is below chance and the order passes partly because reader D (substitute) outvotes
  reader A; no registered-raters-only analysis; CONTROL 15 vs 2 lean uninterpreted; abstract's
  "85% of judgements" unhedged; H1's registered bound is the optimistic bootstrap.
- **W7 Scope and shelf life.** One generator, one genre, ~450 words, graph evaluators at 92-100%.
- **W8 Companion-paper boundary.** What is new here vs the companion paper is not stated.
- **W9 Annotator reporting** (ARR checklist D1-D5): consent, ethics review, expertise, relation to
  the authors, unpaid ~4 h.
- **W10 Presentation.** §5.4 needs the appendix; terminology drift; Fig. 3 pastel colours; small
  caps and sense-name fonts; UK/US mix; reference formats; Fig. 1 font; Fig. 2 ORDER row; Fig. 7
  legend; Fig. 10 caption vs legend; degenerate [0,0]/[100,100] intervals in Table 9.
- **W11 Related work.** Formal-epistemology coherence measures (Shogenji 1999, Fitelson 2003,
  Bovens & Hartmann 2003, Olsson 2005), LLM-judge criterion confusion (Hu et al. 2024; Stureborg
  et al. 2024), minimal pairs (BLiMP 2020; McCoy et al. 2019), logical-reasoning evaluation
  (PrOntoQA 2023; LogicBench 2024), SummEval in the main text.

## Status (2026-12-25)
R0 done (E1-E6). R1 done except the optional topic-level cluster sensitivity. R2 done: glossary
(App. B, Table 4), terminology (increasing / invariance pairs, judgment, US spelling, small caps
for type names in prose), Truth -> Truth-aware, Wilson intervals for degenerate 0/100 rows,
Table 3 logic names, Fig. 3 palette (validated), Fig. 7 and Fig. 10 captions, references
(venues, edition, arXiv notes dropped), Merlin name withheld, admission-margin signed-sum check
(App. B.4.2). Not done: Fig. 1 larger fonts and the Fig. 2 ORDER caption note (each would push
the main text past 8 pages). Main 39 pp (appendix +1), supplement 29 pp; Limitations at the top
of p9; 0 overfull; lint clean. R3 waits for annotator 3; R4 below awaits approval.

## B. Fixing plan

### Phase R0: errors (no new calls; do first)
1. **E1** Fig. 4b and the per-reader macros from the primary reader set (registered raters plus the
   D8 substitute), so figure, caption and text agree; keep the all-readers counts in the
   supplement table only. (`locobench_study_results.py: per_reader, figure`.)
2. **E2** Carry out the registered consequence: an analysis script computes the families of the
   failed admitted fillers internally (no item-level output) and reruns the headline evaluation
   from saved outputs without them (Fig. 3 measures for every evaluator, Table 2). Report as
   one sentence in §5.5 plus a row block in App. D ("without the families of the four failed
   fillers, joint pass changes by at most X points"); log as D14 in the pre-registration.
   "Flagged in a release update" goes into the release notes (App. B.5).
3. **E3** Table 18 and App. D: state that the pooled H2 uses the ladder-clustered sign-flip
   permutation and the per-type tests use the pair-level exact sign test with Holm; add the
   per-type ladder-cluster intervals (already computed by the analyzer) or drop the promise.
4. **E4** Fix the subset names; move the passage-only sentence to the surface-control paragraph
   (App. C.4.4 local views); fix the duplicate ref; reconcile Table 13's call counts with S10.
5. **E5** Contributions: "on gold graphs any monotone aggregation recovers them; on graphs mined
   by strong extractors LCS and a signed sum do about equally"; "every learned single-response
   evaluator moves on relation-preserving edits"; conclusion likewise.
6. **E6** App. A/B: restate the Lemma as conditional and add to B.4.2 that the gate checks the
   dominance order between adjacent rungs (`slots.compare`), with a verification script that
   re-runs the check on the release and a pass-rate macro (expected 100%), plus a check that
   rungs share x*, priors and non-slot relations (answers G2: labels applied family-wide).
   Restate the Remark's class (functions of coupled graph, x*, priors that strictly rise when a
   support is added or a conflict removed); state the V-shaped asserted-world SIGN profile and
   count the SIGN ladders meeting the symmetry hypotheses; report the smallest step in nats
   (macro); fix Fig. 6's text; "in either direction".

### Phase R1: framing (abstract, intro, §3, §5, conclusion, limitations)
1. **W1** Qualify the construct once in the abstract and intro ("logical coherence in a
   truth-functional sense: how the relations a response states fit the truth of its claims");
   §4.3 adds that SIGN tests relations to falsehoods, which is closer to soundness, and that
   vacuous satisfaction is in scope by construction. **Title: user decision** (options below).
2. **W2/W8** Intro and §5.2: one sentence on the boundary with the companion paper (LCS and the
   miner come from it; the ladders, measures, judge sweep, diagnostics and human study are new),
   and one on the home-field advantages (claims supplied, shared taxonomy, LLM admission, LCS
   margin). App. B.4.2: the margin is LCS-specific; no ladder failed only for it (one plan
   resample did); a signed-sum margin check on the release (no calls) shows whether the admitted
   set depends on the margin metric.
3. **W4** Main text §5.3/5.4: the passage-only result (89.6 vs 52.1) and the token-matched reading
   of Fig. S6 (one-call LCS beats five-call fine ratings at fewer tokens) as findings; add a
   tie-tolerant readout (no-reversal rate and ties-as-half joint pass) for every evaluator from
   saved outputs, in App. C with one main-text clause; Fig. 3 caption marks one-call vs three-call
   judges.
4. **W5** Run-aware uncertainty from saved outputs: for GPT-6, gpt-oss and Muse, the reference and
   equal-call graphs are two independent draws on the full release; report the between-run
   difference next to Table 9 and say that the Fig. 3 intervals condition on one run. Optionally a
   topic-level cluster sensitivity (36 topics).
5. **W6** Human study wording: abstract "in side-by-side comparisons, annotators favor the declared
   order in 85% of judgements on increasing pairs"; §5.5 names alpha 0.48 and the CONFLICT split;
   interpret the CONTROL lean (which wording is "earlier", and what it means for CONTROL as an
   invariance test); App. D adds per-type agreement for CONFLICT (alpha and Gwet's AC1) and the
   registered-raters-only analysis (see Phase R3 for timing).
6. **W3/W7** Limitations already cover these; tighten to one sentence each and add the shelf-life
   point (graph evaluators near ceiling) to "What the measures can show".
7. **W9** Ethics/App. D: **user decision** (below).

### Phase R2: presentation and related work
1. **W10** A short glossary table in App. B (ladder, rung, family, slot, filler, admitted,
   increasing pair, invariance pair, verdict world, asserted world, joint pass, rise, kept,
   separation, fine rating); one term per concept throughout (increasing, invariance, versions =
   rungs only in §4, readers in §5.5 only for the study).
2. §5.4 restructured to three findings with one sentence of setup each (equal calls, rerun noise,
   localization); claim-order and prompt-wording move to the appendix with the max swing stated.
3. Figures: Fig. 3 higher-contrast or hatched colours (regenerate); Fig. 1 larger fonts; Fig. 2
   ORDER row (canonical order first); Fig. 7 legend entry; Fig. 10 caption matches legend.
4. Tables: Wilson intervals for 0/100 rows of Table 9 (`locobench_review_extras.py`); "Truth" ->
   "Truth-aware"; "invariant pairs" -> "invariance pairs"; logic names in Table 3's caption
   (contrariety, contradictoriness, subcontrariety; material conditional).
5. Typesetting: small caps for type names everywhere; sense-name font; "judgment" everywhere (US);
   "relabeled", "neighboring", "colors"; reference venue formats, missing "In", Krippendorff "4th
   edition", drop arXiv IDs on published papers.
6. **W11** Related work: add the missing citations in the compact style of §2 (two sentences);
   formal-epistemology measures as one clause in §3.
7. Page budget: R1 and R2 add about 15 main-text lines; recover them by the §5.4 restructure
   (about 12 lines) and by moving the remaining asserted-world sentences of §4.2 to App. B.2.
   Appendix may grow by about 1 page.

### Phase R3: human study after annotator 3 (merges with Phase 5)
Annotator 3's data makes the registered panel complete, so reader D substitutes only where an
item lacks registered readings. Then: QC and copy the exports; rerun the registered analysis;
regenerate macros and Fig. 4; the registered-raters-only analysis becomes the primary analysis
and the M2/M3 concern (D outvoting A on CONFLICT) is answered directly; simplify the roster
sentence; log D14/D15. If annotator 3 does not arrive in time, report the analysis without D as
a sensitivity check in App. D instead (items with fewer than two registered readings drop out).

### Phase R4 (optional, new model calls): (a) and (c) DONE 2026-12-26, (b) not run
Results: (a) probe: 6/7 open-weight judges saturated (p_max 1.000), only GLM run; weighted
joint pass 16->31 (G-Eval, Holm p 0.001) and 31->37 (truth-aware, n.s.), but kept 0% and lower
separation (tie-breaking by probability noise); post-hoc 0.05-point tie band puts joint below the
sampled readout; gap to LCS / gpt-oss 23-30 points, so the judge conclusion stands. In App. C.4
(tab_logprob), one §5.4 clause. (c) full release (1,072 responses, 180 increasing ladders):
joint pass -3 [-7,+2] GPT-6, -7 [-16,+3] gpt-oss, Holm 0.37; noise -1 / +8; secondary: GPT-6
CONTROL kept -9 [-14,-4]. In App. C.3 and Limitations. Run dirs results/locobench_logprob_20261225,
results/locobench_cuefree_full_20261225; protocol R4_PROTOCOL_20261225.md (amendments logged).

Original plan:

Common rules for every R4 arm: a protocol file is committed before the first call
(`R4_PROTOCOL_<date>.md`: hypotheses, settings, analysis, decision rule, as for the cue-free
check); a probe step runs first and is reported before the full run; `LOCOBENCH_NO_CACHE=1` on
the paid gateway; resumable runs (a key with an ok row is skipped; up to 3 attempts); analysis
reuses `locobench_reference.py` (relative tie rule, the three pairs per ladder, question-cluster
bootstrap); all numbers to a new macro file, no hand-typed numbers. Existing results are not
changed; R4 adds rows and one clause per arm.

**(a) Probability-weighted ratings for the open-weight judges (free gateways; recommended).**
- Goal: answer "G-Eval without probability weighting" and the coarse-output reading of W4: does
  a continuous readout of the same judges close the gap to LCS?
- Judges: the seven open-weight judges of Figure 3 at their Figure-3 settings (gpt-oss,
  DeepSeek-think, GLM-5.3 low, Nemotron-think, Inkling, Muse, Llama 3.3; CB and RITS).
- Prompts: G-Eval (the original G-Eval readout) and truth-aware (the strongest judge prompt).
- Call: one call per response and prompt, sweep prompt verbatim, `logprobs=true`,
  `top_logprobs=20`. Readout: at the token that emits the final bracketed digit (backward scan
  past any reasoning, as the miners do), renormalize over 1..5, score = sum_k k p_k. The sampled
  digit of the same call is kept as an extra run.
- Step 0 probe (42 calls: 3 responses x 2 prompts x 7 judges): logprobs returned at the digit,
  and not saturated (some p_max < 0.99). Known from earlier probes: GLM and DeepSeek pass
  logprobs; Muse's label logprobs saturate (expect it to drop out); gpt-oss, Llama (RITS) and
  Inkling are unverified. Judges that fail the probe are reported as such, not run.
- Full run: at most 7 x 2 x 1,192 = 16,688 calls. Runtime from the sweep's medians (3-17 s for
  G-Eval, 4-65 s for truth-aware), about 12 h at 8 concurrent calls per gateway.
- Analysis: joint pass, rise, kept and separation per judge x prompt; pre-specified contrast:
  weighted one-call vs the sampled three-call mean (paired cluster bootstrap on joint pass, Holm
  over judge x prompt); also weighted vs LCS / GPT-6 and LCS / gpt-oss. Continuous scores rarely
  tie, so kept will fall; separation is the comparison that does not reward ties.
- Paper: a table in App. C (judge design) and a column in Table rv-onecall; one clause in §5.4
  "Equal calls and tokens"; the "without the probability weighting" caveat in App. C.1 (`appendix_protocol.tex`) then points to it.
  If a weighted judge comes within 10 points of LCS / gpt-oss on joint pass, the abstract and
  conclusion sentence on judges is revised; otherwise the conclusions stand as written.

**(b) Three-call means for GPT-6 Luna and Haiku 5.5 (paid; not recommended).**
- GPT-6 already has saved three-call means (Table rv-onecall: three calls raise joint pass to at
  most 26 against 92 for LCS / GPT-6), which answers the equal-budget question for the frontier
  tier. (b) would add the two other frontier judges.
- Minimal version: truth-aware only, 2 extra calls x 1,192 x 2 models = 4,768 paid calls; all
  three prompts: 14,304. Default reasoning, no cache.
- Conflicts with the standing rule "paid judges run once" (memory and the `--runs 1` guard in
  `run_judge_sweep.py`), so it needs explicit approval and a guard override for these runs only.
- Paper: fills the two "--" rows of Table rv-onecall and the Fig. 3 caption note.

**(c) Cue-free check on the full release (mixed: gpt-oss free, GPT-6 paid; optional).**
- The 48-family check (238 responses) gave joint-pass changes of -4 for both miners with
  intervals [-15, +6] and [-21, +12]; the full release shrinks the half-width by about
  sqrt(240/48) ~ 2.2x, to about +-5.
- Remaining responses: 1,192 - 238 = 954, five samples each, per model 4,770 calls; GPT-6 4,770
  paid, gpt-oss 4,770 free (9,540 in total). Same prompt, aggregation and analysis as
  `CUEFREE_PROTOCOL_20261225.md`, amended to the full release (180 increasing ladders, 888
  invariance pairs); the noise yardstick becomes the reference vs equal-call draws of the full
  release.
- gpt-oss-only version (free) is possible; the GPT-6 half needs approval as paid calls.
- Paper: replaces the 48-family numbers in App. C.3, the §5.3 clause and Limitations.

**Order if approved:** (a) probe -> report -> (a) full run; (c) gpt-oss in parallel (free); paid
arms (b), (c)-GPT-6 only after explicit approval. All can finish before Jan 4.

### Not planned (new data or annotation; handled in framing and limitations)
Natural-response validation set; cue-balanced CONFLICT subset; single-response human ratings;
self-extracted claims for LCS; a second generator or genre; LCS on committee-rejected fillers
(they form no ladders).

## C. Decisions needed from the user
1. **Title:** keep, or qualify, e.g. "LoCoBench: Coherence Ladders for Evaluating Truth-Functional
   Logical Coherence in Long-Form Responses".
2. **Annotator reporting (W9):** keep "just annotators", or add a non-identifying statement in App.
   D (informed consent; no personal data collected; ethics review status; annotators not involved
   in building the benchmark; volunteer arrangement). Needs the facts (was consent collected? was
   there an ethics review or exemption?).
3. **Anonymized pre-registration link** (e.g. an anonymized OSF or repository snapshot) for
   reviewers, or keep "withheld".
4. **"Merlin library" name** next to the Marinescu et al. citation: keep or drop the name.
5. **Phase R4** (new calls): none, or which of (a)-(c).
