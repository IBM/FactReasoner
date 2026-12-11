# LoCoBench revision audit — 2026-12-09

Implemented the authorized [revision plan](REVISION_PLAN.md). The main paper and attached appendix
were revised together; the human study remains unfinished, with explicit placeholders and no
reported findings. No new model calls, benchmark generation, data/label changes or study analyses
were performed. The work is uncommitted.

## Language, structure and presentation

- Rewrote the abstract and condensed the introduction, related work, results and conclusion.
  Corrected the reversed abstract claim about single-response judges: their maximum joint pass
  in the sweep is 41%.
- Stated precisely what the ladders hold fixed and what can change: claim identities, labels and
  unedited text are controlled; length, markers and SIGN stance/factual precision can move.
- Replaced universal or causal interpretations with statements supported by the reported
  experiments. Two reasoning-setting comparisons do not show that reasoning is universally
  necessary; intervals including zero do not establish no cue effect; length associations do
  not demonstrate improved extraction.
- Separated the reference configurations from the judge sweep, including inputs, run counts,
  aggregation, reasoning settings, available-output denominators and uncertainty.
- Reorganized the appendix into A–F, following concepts/ladders, construction, release/protocol,
  reference results, pending human validation and verbatim prompts. Added a clear page boundary
  after references and kept tables near their supporting methods and analyses.
- Kept f009 as the complete worked reconstruction. The other three primary types retain their
  claims, used fillers and scores, omitting duplicate templates, reconstructed responses and
  unused spare fillers. CONTROL remains illustrated alongside the primary types.
- Replaced the full-page main results plot with a compact plot of the original reference
  configurations; retained the full sweep and numerical tables in Appendix D. Standardized the
  lexical baselines as RC/entity proxies rather than implementations of published DiscoScore.
- Updated the README and saved `reference_results.json` alongside the manuscript for figure
  regeneration. Updated artifact generators so the presentation changes survive regeneration.

## Technical corrections

**Score and guarantee.** Appendix A defines the full-support product prior, finite positive
relation penalties, factor product, normalization, band midpoints and exhaustive inference.
Lambda is a log probability ratio; W is the log odds ratio (weight of evidence, in nats); LCS is
sigmoid(W). At fixed claims, world, prior and unchanged relation weights, adding a satisfied
relation or removing a violated relation strictly raises the score. The appendix supplies the
normalizer argument directly. It distinguishes this guarantee from extraction quality, rankings
of incomparable graphs and numerical ties.

**Worlds and scope.** The construct evaluates material relation satisfaction; it does not prove
premise relevance, inference validity or global satisfiability. The asserted-world convention
uses factuality labels and fixed relations for entertained/retracted claims. SIGN can change the
asserted world; the seven already-retracted cases preserve its increasing order. Claim indices
refer to the family plan, including after paragraph permutation.

**Separation.** Appendix C defines the statistic on signed Increase differences and absolute
Invariance differences, with its relative tie rule, equality credit and pairwise net votes.
Positive rescaling preserves it. Translation can affect the relative tie decisions; nonlinear
monotone transformations can reverse difference rankings. It is not a scale-free ranking of
response scores. The appendix gives a concrete counterexample.

**Provenance and empirical scope.** Documented generator/committee judgments, deterministic
repairs and manual interventions, including seven alternative-pair decisions. Similar agreement
rates do not rule out shared-vendor bias. The world-verifiable subset concerns edited claims;
other claims in its responses can remain stipulated. Gold success is a construction/scoring
check, and strong results on these synthetic ladders do not establish general coherence accuracy.

## Main claims and attached evidence

| Main-paper claim | Direct appendix support | Source/check and scope |
|---|---|---|
| 240 families, 476 ladders, 1,192 responses, 36 topics | C.1–C.3; release, topic and sense tables | `numbers_lb.tex`, `stats.json`; all 203 release macros reproduced |
| Five ladder designs isolate declared gold-graph edits | A.2–A.3: factor model, proof and four worked families | All 476 ladders checked for fixed claims/labels, graph edits, scores and declared order |
| Increasing gold ladders clear the 0.05-nat margin | A.2 proof; B plan gate; D gold-LCS figure | Independent exhaustive enumeration; minimum observed adjacent step 0.0692939966 nats |
| Verdict and asserted readings differ on ordinary SIGN ladders | A.2 and f003 two-world figure | Generated example; seven retracted exceptions confirmed in saved release |
| Committee gates, retries, corrections and label provenance | B; F verbatim prompts | Release statistics and saved construction records; not human validation |
| Separation, joint pass, ties and question-cluster intervals | C.4 | Exact formulas, missing-output rules, 2,000 bootstrap resamples over 230 question clusters |
| Single-response sweep joint pass is at most 41% | D.3 and sweep tables | Same saved calls and aggregation as the retained sweep results |
| Truth-aware GPT-6 pairwise joint pass is 86% | D.1 configuration table and aggregate/per-type results | One call per presentation order; both responses and supplied truth values |
| GPT-6-mined LCS has 92% joint pass but keeps 52% of invariances | D.1 and D.4 | Supplied claims, mined relations and verdict world; all 16 Increase misses categorized |
| Shortcuts succeed and cue associations limit interpretation | D.1 lexicons, D.2 cue analysis | Post-hoc design and observational nature explicitly stated |
| World-verifiable edited-claim subset stays close to overall results | D.6 and per-type table | 163 increasing ladders / 489 pairs; other claims may be stipulated |
| Human validation is unfinished | E | Protocol and reserved reporting fields only; no findings asserted |

## Numerical verification and the one coverage update

Offline regeneration used the existing release and saved evaluator records. Generated files were
first written to `/private/tmp/locobench-revision-checks` and compared with the manuscript.

- **203/203 release macros match.** Release counts, labels and `stats.json` were not changed.
- **32/32 verbatim prompts match** their exports. Prompt text was not edited.
- **23 generated example/table files match** the accepted generator outputs. The four worked
  families' displayed claim texts and factuality labels match the released items.
- Of **2,380 reference macros, 2,356 are unchanged and 24 changed**. All 24 changes follow from
  the additional Llama graph miner's saved coverage expanding from the draft's 48-family
  snapshot to all 240 families, including the corresponding matched-coverage and descriptive
  macros. No calls were made to obtain this expanded coverage.
- The reference generator's assertions pass, including matching per-type decisions for shared
  companion-paper configurations, 540 Increase / 888 Invariance pairs, gold success, graph-order
  miss categories and the reported sweep/cue summaries.

The updated additional-miner comparison is:

| Llama graph miner | Previous draft | Revised appendix |
|---|---:|---:|
| Families | 48 | 240 |
| Increase pairs | 108 | 540 |
| Invariance pairs | 181 | 888 |
| Increase rise | 72% | 71% |
| Increase fall | 28% | 29% |
| Joint ladder pass | 39% | 42% |
| Separation | 50 | 48 |

The main reference arms and abstract/headline results are unchanged. The internal `Subset`
macro names are retained for compatibility; captions now describe the actual coverage.

Independent verification additionally checked:

- All **1,192 responses at both worlds**, enumerating every assignment independently of the
  production scorer. Recomputed Lambda and LCS agree with stored family values at their
  four-decimal precision; every recorded relation sign agrees with its coupling and world.
- Every ladder's fixed claim identities/labels, invariant graph equality and improving graph
  edits. Every increasing adjacent step exceeds the admission margin and raises LCS.
- **480 exact rational-arithmetic cases** of the elementary-edit normalizer identity and its
  Lambda/LCS direction, across all five couplings, nonuniform and flat priors, backgrounds and
  several positive weights. Also checked the nonlinear-transform and translation/tie examples.

## Build and visual checks

Built with `latexmk -pdf -interaction=nonstopmode -halt-on-error` in
`/private/tmp/locobench-revision-build`, then copied the verified PDF to `main.pdf`.

| Layout | Before | After |
|---|---:|---:|
| Main-body conclusion | Page 11, review line 767 | **Page 8, review line 555** |
| Complete PDF | 46 pages | **43 pages** |
| Appendix begins | Page 14 | Page 13, on a fresh page |

The final build has no unresolved citations/references, duplicate labels, overfull boxes or
LaTeX warnings. Reviewed rendered title/main pages, the compact results figure, proof layout,
worked examples, methods/results tables, full sweep and pending-study sections. The full sweep
is dense; its values are also supplied in the accompanying tables. `git diff --check` passes.
No main-body font-size reduction was used to meet the page target.

## Preserved scope and remaining limits

All **163 protected study files** match their pre-revision hashes. Study assignments, annotations,
materials and analysis were not modified or analyzed. Main/appendix status wording now says
“unfinished; results pending,” without inferring that annotation has not begun. Final participant,
exclusion, agreement, estimate, deviation and ethics/consent reporting remains explicitly pending.

No coherence-paper edits were made by this revision. A concurrent change to its `main.tex` and
build outputs was detected during the final hash comparison and left in place; its earlier
uncommitted revisions were not reverted.

The benchmark's substantive limits remain visible: material couplings do not measure relevance;
surface cues accompany intended edits; labels/admissions rely on a model committee plus the
reported interventions; supplied claims do not test claim extraction; and synthetic controlled
ladders do not estimate natural-error prevalence or establish general evaluator accuracy.

## Subsequent ARR review fixes — 2026-12-09

The later P0/P1 implementation is recorded in [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md),
including new offline diagnostics and preserved original numerical results. This earlier audit
remains the record of the structural revision; the current PDF and appendix incorporate both.
