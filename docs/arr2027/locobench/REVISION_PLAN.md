# LoCoBench paper revision plan — 2026-12-09

**Status: implemented on 2026-12-09.** See [REVISION_AUDIT.md](REVISION_AUDIT.md) for the changes,
claim-to-evidence map and completed checks. The findings and baseline below record the original
planning pass. This plan was based on the main paper, attached
appendix, included tables/examples, and a fresh PDF build. Historical `REVIEW.md`, `FIXES.md`,
and `FIXES2.md` describe earlier versions and are not evidence that the current draft is correct.

The task is to improve language and presentation, check technical correctness, align the appendix
with the main paper, establish direct support for retained claims, and remove repetition.
The human study is **unfinished**: its main-text and appendix sections are placeholders, its
absence is not a weakness to fix in this pass, and no claim may rely on its future results.

Scope: revise the manuscript and necessary artifact generators; verify results from existing
records where needed. Do not generate new benchmark data, make new model calls, change the
benchmark's labels or admission rules, or modify/analyze human-study materials. Preserve the
completed coherence-paper revisions. A discovered data-level problem should be documented with
its affected claims before any change to the shared dataset.

## 1. Establish the claim map and source of each result

Use `main.tex` and its actual inputs as the manuscript inventory. Exclude obsolete uncompiled
tables from the evidence map. For every substantive claim in the abstract, introduction,
construction, usage protocol, results and conclusion, record:

| Claim | Exact scope | Attached support | Numerical source | Disposition |
|---|---|---|---|---|
| Wording and label | Graph/text; world; model/configuration; pair/ladder; population | Definition, argument, method, table or example | Macro, generator and stored record | Keep, correct, qualify, consolidate or remove |

Distinguish design definitions, mathematical guarantees, model-validation outcomes, observed
benchmark performance, and interpretations. Gold-graph success is an admission/implementation
check; mined-graph success is a result on these synthetic texts. Neither establishes general
performance on natural responses.

The reference evaluation has two overlapping sets of judge results: the companion's reference
configurations and a wider sweep with different run counts and aggregation. Make their identities
explicit before comparing numbers or shortening the presentation.

## 2. Correct technical definitions and overbroad interpretations

These are concrete findings from the planning read, not a substitute for the complete audit:

| Location | Finding | Planned action |
|---|---|---|
| Abstract, `main.tex:34–44` | “comprises of,” “hafl,” and “none order less than half” are incorrect. The last phrase reverses the reported result: the sweep's single-response joint-pass range is 0–41%. | Rewrite the abstract around the benchmark design and accurately scoped pair- and ladder-level results. |
| Section 3.1, scoring paragraph | The displayed Lambda and LCS are followed by “the weight of evidence, in nats.” Lambda is a log probability ratio; LCS is a bounded transform of a log odds ratio. “Any priors” also omits support conditions. | Define Lambda, weight of evidence W, and LCS separately. State fixed claims/world/prior, full support, and positive finite relation penalties for strict increases. |
| Sections 3–4 and current Appendix G | The band-to-factor mapping and inference settings are not sufficiently explicit for a standalone account. | Specify band ranges, representative probability p, the conversion w = -log(1-p), normalization, and exact inference. Separate gold weights from mined confidence/strength aggregation. Verify these against existing artifacts during implementation. |
| Section 5, separation metric | “Rank-based” and “compares scores on any scale” can suggest invariance to arbitrary monotone score transforms. Separation ranks score **differences**, so that invariance does not follow. | Give a precise formula using the signed Increase difference and absolute Invariance difference, including tie and sampling rules. State its actual invariances and limits. |
| Introduction and current Appendix A | “Differ in argument and only in argument” conflicts with the disclosed changes in length, markers, added wording and SIGN stance/factual precision. | State precisely what is held fixed: claim identities/labels and unedited template text. Identify the intended relation edit and its accompanying surface changes. |
| Section 6 and current Appendix G, cue analysis | “Changes no judge's rise rate” follows only from intervals including zero; “no pairwise judge responds” overstates that finding. The claim that length “helps extraction” gives an observational association a causal interpretation. | Report estimated differences and uncertainty. Use “no resolved association in this analysis,” where appropriate; retain the inability to separate cues from CONFLICT edits. |
| Introduction, Section 6 and conclusion | “Reasoning is needed” generalizes beyond the two models with on/off comparisons. “Upper reference” can imply a performance ceiling. | Describe the observed reasoning-setting comparisons and the different information available to pairwise judges. Treat the strongest pairwise judge as a useful comparison, without an upper-bound claim. |
| Introduction, Section 6, current Appendix G and limitations | “Misses only where extraction fails” blurs the theorem, finite-tolerance decisions, and scoring on incomparable graphs. Provided claims do not make mined performance a mathematical upper bound. | Separate guaranteed ordering from observed miss categories. Explain that extraction can leave graphs incomparable, where the scoring function still determines the result. Retain numerical-tie qualifications. Identical graphs suffice for equal scores; they are not necessary. |
| Sections 4 and 7 versus current Appendix E | “Every label is model-made” omits the appendix's seven manually decided alternative pairs and manual checks/repairs. | Give accurate label provenance: generator labels, committee readings, deterministic processing, and documented human interventions. Do not equate those interventions with the pending validation study. |
| Section 4 and current Appendix E | Similar per-rater agreement rates do not establish absence of shared-vendor bias or leniency. | Report the measured rates and limit the interpretation to that comparison. |
| Section 6, current Appendix G, figures and tables | RC and entity scores are called DiscoScore implementations despite using local content-word approximations. | Match the corrected coherence-paper terminology: RC/entity proxies, with their exact definitions and limits. Update generating scripts and figure labels together. |
| Main study section, current Appendix H, ethics and README | “Not yet run”/“has not been run” conflicts with the appendix saying the fifth annotator joined after others had started. The ethics timeline also asserts a particular sequence. | Use “unfinished; results pending” consistently. Preserve only supported protocol/status statements and leave unverified completion details as placeholders. |

For separation, a simple analytic check illustrates the issue: an Increase from 0 to 1 has
change 1, larger than an Invariance pair's change from 2 to 2.5 (0.5). Squaring all nonnegative
scores preserves their order but reverses the comparison of changes (1 versus 2.25). The ideal
metric is invariant to a common positive affine change of units; its implementation's tie rules
must be checked separately. This calls for a precise interpretation, not automatically a new
metric or a new experiment.

Include enough reasoning in the attached appendix to support the gold-order claim independently
of access to the companion paper: define the factor model and give the short edit-normalizer
argument for an added satisfied/violated relation. Cite the companion for the general theory
without copying its full proof collection. Check that “whatever its weights” presupposes
consistent weights on unchanged relations and the stated monotonicity conditions.

Keep truth labels, stance, assertion, mention, denial, retraction and entertained alternatives
distinct. The asserted-world convention can use verdicts and fixed relations; it should not be
described as wholly independent of factuality. Material satisfaction is not inference validity,
premise relevance, or global satisfiability. Scope the taxonomy's claims about other coherence
measures accordingly.

## 3. Verify empirical claims and make the appendix sufficient

Audit `numbers_lb.tex`, `numbers_ref.tex`, the included reference tables and figure inputs
against their generators and saved records. Regenerate to temporary directories first and compare;
do not overwrite existing numbers merely to check them.

Check the following together:

- **Release counts:** families, ladders, shared rungs, distinct responses, unique versus repeated
  relation counts, worlds/stances, domains, stipulated claims and duplicate questions.
- **Construction:** planned versus final corrected graphs; first readings versus all retry
  attempts; per-filler versus per-template denominators; replacement families; thresholds;
  manual interventions; and the final admission checks after repairs. Separate prompt targets
  from enforced bounds and observed exceptions.
- **Evaluation rules:** rise/fall/tie, exact versus thresholded invariance, separation, joint
  ladder pass, pairwise net votes, absent answers, family/question clustering and paired intervals.
  Define the relative-tie formula, including the zero case, rather than just naming a tolerance.
- **Configurations:** one/five-run frontier/reference results, three-run open-weight sweep
  results, probability-weighted versus plain ratings, reasoning settings, full versus subset
  miners, and what each system sees. Add one configuration table and use distinct row labels
  wherever the same model name refers to different procedures.
- **Claims and populations:** the 540 Increase pairs, 888 Invariance pairs, 180 increasing
  ladders, shortcut-open subset, and world-verifiable edited-slot subset. Do not describe the
  last subset as responses containing no stipulated claims.
- **Statistical interpretation:** distinguish descriptive ranges, uncertainty, paired evidence,
  post-hoc analyses and controlled setting comparisons. A confidence interval containing zero
  does not establish no effect or equivalence; subgroup associations do not establish causality.
- **Cross-paper consistency:** shared point estimates and definitions should agree when the
  data and configurations match. Explain differences in run aggregation or resampling rather
  than promising that every similarly named row has identical numbers.

Reference settings, the complete marker lexicons, aggregation rules and numerical conventions
needed to assess the main claims must be present in this paper's appendix. A generic citation to
the companion is insufficient for those details. Keep the shortcut comparisons and strong
pairwise results visible in the main text even while reducing the full sweep's footprint.

## 4. Reorder the appendix to follow the paper

Retain stable labels where their meaning survives; update all references and generated captions
after moving material. Prefer a small number of thematic source files to one long historical file.

| Proposed appendix | Main-paper counterpart | Contents and consolidation |
|---|---|---|
| **A. Concepts and Coherence Ladders** | Sections 2–3 | Compact construct comparison; claims, worlds and stances; factor/score definition and sufficient monotonicity argument; five ladder designs and worked examples. Combine current B and F. |
| **B. Construction and Validation** | Section 4 | Gates, thresholds, retries, selectivity, corrections and label provenance, committee agreement and one rejection/repair example. Reorganize current E in pipeline order. |
| **C. Release and Evaluation Protocol** | Section 5 | Datasheet, composition/statistics, schema/indexing, intended use, score definitions, uncertainty and missing-output rules. Combine current A, C and D with the common protocol now buried in G. |
| **D. Reference Evaluation** | Section 6 | System/configuration table; main and per-type results; shortcuts and cue analysis; stipulated-truth subset; judge sweep and reasoning comparisons; graph-order/error analysis. Give subsections in the same order as the main account. |
| **E. Human Validation — Pending** | Section 7 | Matching unfinished-study notice, concise protocol/design, planned analyses and reserved reporting fields. Preserve the design without implying completed validation. |
| **F. Verbatim Prompts** | Methods across Sections 4 and 6 | Generation, committee and reference-evaluation prompts in their execution order, with links from the relevant methods. Preserve prompt text and provenance. |

The current full-family examples repeat claims, a template, fillers and a reconstructed response.
Keep one full reconstruction as the canonical example; use compact edited-slot/world/graph views
for the remaining families where they establish the same point. Preserve at least one clear example
of every ladder type, including CONTROL and the retracted-falsehood exception to SIGN.
Do not remove the methods or examples needed to understand a retained claim merely to reduce pages.

## 5. Reduce repetition and improve the main presentation

- Give the introduction one account of the construct, the missing diagnostic contrasts, the
  ladder design and the principal findings. Remove repeated definitions from the contribution list.
- Use Sections 3–5 for canonical definitions and procedures; give only short reminders in the
  results. Put complete instructions, model settings and numerical breakdowns in the appendix.
- Condense Section 6 around a few supported findings: gold sanity check; shortcut exposure;
  single-response versus pairwise judges; and extraction/invariance tradeoffs. Replace long
  sequences of model-specific ranges with selective numbers and precise table references.
- Replace the full-page main results plot with a compact comparison that preserves the important
  tradeoffs and clearly identifies inputs/configurations. Retain the complete sweep in Appendix D;
  do not select rows solely to favor a conclusion. Consider leading with separation and joint
  pass if they remain the declared headline metrics, while keeping rise and invariance visible.
- Remove duplicated release statistics, pipeline descriptions, cue interpretations and result
  ranges. Use the conclusion to state the benchmark's supported use and remaining scope, without
  replaying the entire results section.
- Make captions define populations, units, reading world, uncertainty, ties and post-hoc status
  where needed. Ensure table text and figure labels remain readable at their final size.
- Standardize “claim,” “relation,” “family,” “ladder,” “rung,” “pair,” “single-response judge,”
  “pairwise judge,” and the five ladder names. Avoid shifting between pair success and full-ladder
  success in adjacent sentences without saying which is measured.
- Update README's stale claims that reference results are placeholders and its old appendix
  letters/build instructions. Preserve historical review/fix files as historical records.

The README names an eight-page main-body target, while `FIXES2.md` records that the target was
previously deferred. The current main body ends on page 11. Aim to recover the eight-page target
through consolidation and moving exhaustive comparisons to the appendix; report the actual
result explicitly. Do not shrink fonts or remove essential qualifications to force the target.

## 6. Keep the pending study consistent

Section 7 and Appendix E should both say that the study is unfinished and reports no findings.
Describe design choices as protocol, planned sample sizes as planned, and future analyses as
future work under the protocol. Do not infer that annotation has not begun or that it is complete.

Resolve the wording conflict about the fifth annotator without examining annotations or changing
assignments. Preserve documented protocol amendments if relevant, but keep operational history
out of the main paragraph. Use explicit placeholders for final participant counts, exclusions,
agreement, estimates, intervals, deviations and ethics/consent reporting that is not yet verified.
Do not invent approvals or chronology. No result, recommendation or summary claim should depend
on a human outcome that is not available.

## 7. Execution order and completion checks

1. Freeze the baseline and build the claim-to-evidence map and result/configuration inventory.
2. Resolve technical definitions, unsupported interpretations and numerical/provenance issues.
3. Reorganize the appendix and consolidate definitions, methods, examples and tables.
4. Edit main text and appendix together; simplify the figures and correct generated labels.
5. Verify saved-data results, regenerate affected artifacts, rebuild and inspect the PDF.
6. Read the abstract/conclusion against their final supporting evidence; deliver the sources,
   PDF and a revision audit with remaining limitations.

Acceptance checks:

- Every retained main claim has direct attached support at the same scope and strength.
- Graph guarantees, observed extraction behavior, cue associations and study hypotheses are
  clearly distinguished. Core notation and assumptions match the corrected coherence paper.
- Matching configurations have matching counts/results; changes to generated output survive
  regeneration. No new model calls or study analysis occur.
- The appendix follows the main argument, with one canonical home for each substantial method,
  definition and analysis. References, examples and captions point to their new locations.
- The human placeholders agree in status and assert no completed findings.
- No unresolved references/citations, duplicate labels, overfull material or unreadable tables.
  Check the rendered main pages, figure transitions, appendix navigation and study placeholders.
- Record final page counts, the main-body endpoint, numerical checks and any remaining issues;
  run `git diff --check`. Preserve unrelated workspace changes and leave the work uncommitted.

## Baseline from this planning pass

Built with `latexmk -pdf -interaction=nonstopmode` into
`/private/tmp/locobench-plan-baseline-20261209`.

- **46 pages** including the appendix; the conclusion ends on **page 11**, review line **767**.
- The full reference-results figure occupies page 9; the appendix begins on page 14, and the
  verbatim prompt section begins on page 31.
- Zero unresolved references/citations or duplicate labels. One **1.01 pt overfull box** in
  `figures/ladders.tex` and two harmless `h`-to-`ht` placement warnings.
- Inspected representative rendered main and appendix pages. The main results figure is dense;
  the baseline is a compilation/layout reference, not numerical or annotation verification.

At the planning stage, only this plan was added. The manuscript, its generators, existing PDF and
study files were not changed during planning. The subsequent authorized implementation is recorded
in the revision audit.
