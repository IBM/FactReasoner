# Coherence paper revision plan — 2026-12-09

**Status: implemented on 2026-12-09.** See [REVISION_AUDIT.md](REVISION_AUDIT.md) for the
claim-to-evidence map, mathematical corrections, verification and remaining limitations.

This document preserves the original plan, which covered language, presentation, mathematical
correctness, proof completeness, and consistency between the main paper, attached appendix,
and separate supplement. Its initial findings below predate implementation; the audit records
the final disposition.

The human study is unfinished. Its main-text and appendix material must remain explicitly
provisional; pending results are not evidence for any claim or recommendation. The revision
does not depend on completing the study.

## 1. Establish the current sources and claim map

Use `main.tex` and `supplement.tex` to identify the material actually compiled. Treat
`APPENDIX_PLAN.md` and `REVIEW.md` as historical records: the former predates the current
appendix/supplement split, and past checks do not establish the correctness of the current text.

Create a claim-to-evidence table with one row for each substantive claim in the abstract,
introduction, framework, evaluation, conclusion, and limitations:

| Main claim and location | Assumptions and scope | Appendix proof or evidence | Source of numbers | Action |
|---|---|---|---|---|
| Exact wording and label | Claim set, world, priors, graph, population, score | Precise theorem, proof, table, or analysis | Macro, generating script, stored results | Retain, qualify, correct, move, or remove |

Track mathematical results separately from modeling choices, observed results, interpretations,
and hypotheses awaiting human judgments. Every appendix subsection must support a claim,
explain a limitation, or provide necessary reproducibility details. Optional exploration belongs
in the supplement with a clear purpose and link.

## 2. Audit the theory and proofs before polishing the prose

Read every theorem, proposition, lemma, and proof in the compiled documents. Record its
quantifiers, assumptions, dependencies, conclusion, and any missing argument. Verify:

- Worlds and priors: verdict, asserted, and all-true worlds; fixed versus changing claim sets;
  product priors with full support; distinctions between uncertain verdicts and informative priors.
- Couplings and factors: direction, forbidden assignments, negation, dropped constant factors,
  empty graphs, zero weights, parallel relations, and limits as weights approach one.
- The edit identity and every elementary edit in the monotonicity theorem, including strictness
  and its transfer from Lambda to LCS.
- The coherence order, comparability and converse results, presentation invariance, and the
  distinction between the original multiset order and any order defined after merging factors.
- The necessity and readout-world results, including their restriction to the stated readout
  and factor class. Do not imply that the requirements uniquely determine LCS.
- The decomposition and KL identities, component factorization, variant properties, bounds,
  additivity, negation invariance, repeated support, and contested-premise assumptions.
- The exact map between Lambda and LCS. Distinguish properties of Lambda from those of its
  nonlinear transform; distinguish logistic weight of evidence from logistic Lambda.
- Soft-verdict formulas, confident-prior limits, and first-order expansions. Justify the KL
  first-order cancellation explicitly and identify exactly which soft score each experiment uses.

Use analytic derivations as the basis for correctness. Supplement them with exact enumeration
of small graphs and targeted counterexamples. Reuse `scripts/arr_variants.py`,
`scripts/arr_coherence_eval.py`, and the LCS checks where relevant, inspecting their coverage
first. Run checks into temporary outputs; do not overwrite published macros merely to audit them.
Add focused checks only for mathematical gaps or corrected behavior. Randomized verification
does not replace a proof.

### Concrete starting points from the initial inspection

| Location | Finding or question to resolve |
|---|---|
| `appendix_variants.tex`, `prop:clause`(i) | Strict positive/negative contributions and the cost-to-gain ratio require positive weight; the admitted domain includes zero. State the zero case and qualify the ratio. |
| `appendix_props.tex`, “Deciding comparability” | Merging parallel factors preserves R2 scores but changes the representation used by the defined multiset order. Define the merged order separately and prove the relevant transfer, or retain the original order consistently. |
| `sec_framework.tex`, final variants paragraph; `appendix_variants.tex`, `lem:contested` | The main claim about contested premises omits the lemma's isolated-conclusion and violation-event conditions. Keep the claim within the proved scope, including the refutation-discount discussion. |
| `sec_external.tex`, contradiction paragraph | Sentence insertion changes the claim set and re-mining may change multiple relations. The edit identity supplies intuition, not a direct guarantee for these paired experiments. |
| `appendix_variants.tex`, `tab:which` and soft-score recommendations | The reported soft “LCS” uses `sigma(E_rho Lambda)`. Separate this surrogate from an expectation of the defined LCS and qualify recommendations accordingly. |
| `appendix_framework.tex`, asserted world | An entertained claim “keeps its verdict,” while the construction is called evidence-free. Resolve that qualification consistently with the main-text footnote. |
| `sec_eval.tex` and `sec_external.tex` | The evaluation overview lists four natural-text datasets, while the main results also discuss Webis argument quality. Align the inventory and the primary/secondary status of these analyses. |
| `sec_intro.tex` | Fix visible copy errors such as “gnores,” then audit broad claims about what factuality metrics can establish. |

These entries establish priorities; they are not an exhaustive list or a verdict that the central
theorem fails. When a claim is too broad, prefer an accurate qualification over an unnecessary
new theorem or experiment.

## 3. Check empirical support and synchronize interpretations

For each headline number, trace the macro to its generating script and stored results. Confirm
the numerator, denominator, population, miner, graph source, committed world, priors, score,
tie rule, resolution threshold, confidence interval, and unit of resampling. Distinguish exact
increases, increases beyond a threshold, and half-credit results.

For LoCoBench, keep the gold-graph admission guarantee separate from extraction performance.
Check declared edits, comparable and incomparable pairs, SIGN steps, baselines, judges,
equivalence margins, direct comparisons, verdict errors, and the limits of the synthetic design.

For natural text, distinguish all/found/missed/control contradiction populations; fixed-graph
order invariance from re-mining effects; discourse ratings from logical coherence; and essay or
argument correlations from incremental validity. Keep exploratory and pre-specified analyses
identified. Verify partial correlations, reweighting, clustering, multiplicity adjustments, and
claims about equivalence or “no measurable benefit.” A nonsignificant difference alone does not
establish equivalence.

Align the abstract, introduction, results, captions, recommendations, conclusion, and limitations.
Keep the recommendation for clause evidence versus LCS conditional on the properties and
evidence actually established. No conclusion should rely on future human-study outcomes.

## 4. Restructure the appendix to follow the main paper

Use the following reader-facing structure. Existing source files can remain modular; section
organization should follow the argument rather than historical file boundaries.

| Proposed appendix section | Main-paper counterpart | Contents |
|---|---|---|
| **A. Framework: details and proofs** | Section 2, in subsection order | A.1 Claims and committed worlds; A.2 couplings, senses, signs and the Voyager example; A.3 relation estimation assumptions; A.4 MRF and weight-of-evidence interpretation; A.5 order, score, edit identity, monotonicity, converse, necessity and further properties; A.6 variants, decomposition, priors and soft verdicts. |
| **B. Experimental methods** | Section 3 common setup | Full miner settings, weights, judges, baseline definitions, and shared statistical conventions. Dataset-specific departures stay with their results. |
| **C. LoCoBench** | Section 3.1 | Data and admission; setup; gold graphs; mined graphs; variants and baselines; supporting robustness, verdict-error and non-sequitur analyses. Match the main text's presentation order. |
| **D. Natural text** | Section 3.2 | Contradictions; discourse coherence; paragraph reordering; essay and argument quality, in the main text's order. Place verdict-world and miner-recovery analyses with the claims or limitations they support. |
| **E. Human study — pending** | Section 3.3 | A concise, explicitly provisional counterpart containing verified protocol details and reserved results fields, with no asserted findings. |

Within A, place proofs directly after appendix-only statements and in clearly labeled proof
subsections for main-text statements. Keep each proof in one canonical location, in dependency
order. Replace the current scattered proofs and duplicated derivations with precise links.
Retain existing labels where their meanings survive; update every affected reference when they do not.

Keep essential assumptions, complete proofs of main claims, necessary methods, and decisive
results in the attached appendix. The separate supplement should contain optional worked
examples, full prompts, exhaustive secondary tables, and verification output. Organize it in the
same sequence. Bring support currently available only there into the appendix when a main claim
requires it; removing repetition must not remove a needed argument.

## 5. Edit language and presentation after the content is stable

Give each paragraph one purpose: definition, result, interpretation, or limitation. Shorten
repeated explanations of worlds, monotonicity, KL decomposition, saturation, priors, and the
variant recommendation. Keep one complete explanation and use brief reminders with specific
references elsewhere.

Standardize terminology and notation, especially R1/R2, relation weights, clause evidence,
Lambda versus LCS, polarity/world names, graph comparability, and evidence versus probability.
Avoid describing material implication as proof of relevance or causal validity. Scope terms
such as “every,” “only,” “regardless,” and “by construction” to the exact result.

Make tables and figures readable without reconstructing settings from distant sections. Define
abbreviations, units, uncertainty, and populations in captions; keep shared conventions in one
place. Check float placement, font size, column widths, and the main text's pagination. Preserve
the current main-text length as the starting constraint and report any necessary growth.

## 6. Handle the unfinished human study consistently

The compiled main text has an explicit `results pending` marker. The current attached appendix
has no dedicated human-study section; locate any intended placeholder material and supply the
minimal matching section in the proposed structure.

Consult `HUMAN_STUDY.md` and the current study materials only to confirm protocol descriptions;
that document includes historical revisions, so do not treat every design in it as current.
Do not alter the study, regenerate assignments, analyze annotations, or insert simulated results
as part of this editorial revision.

Use wording consistent with an unfinished study throughout the main text, appendix, supplement,
recommendations, limitations, and ethics statement. Do not infer that annotation has not begun.
Distinguish planned sample sizes from completed participation, and verified procedures from
unconfirmed approval or consent details. The statement “This paper collects no new human data”
must accurately distinguish the completed existing-data evaluations from the unfinished study.

## 7. Execution order, deliverables, and acceptance checks

1. Build the claim map and mathematical statement inventory; finish the correctness audit.
2. Resolve mathematical issues and empirical overclaims, updating all dependent wording.
3. Reorganize the appendix and supplement; consolidate repeated content and proof locations.
4. Edit the main paper and appendix together for language, notation, captions, and navigation.
5. Run targeted mathematical and numerical checks, rebuild both documents, and inspect the PDFs.
6. Read the abstract and main claims against their final appendix support once more. Record any
   unresolved issue with its consequence rather than treating it as verified.

Deliver the revised sources and PDFs, a concise issue log, and the completed claim-to-evidence
map. Explain material mathematical corrections separately from presentation changes. Update
generating scripts and macros together only if a verified numerical correction requires it.

Completion requires: every retained main claim has support at its stated strength; proofs have
explicit sufficient assumptions and no unresolved gaps; the appendix follows the main-paper
order; each substantial derivation has one home; reported settings and numbers agree; the human
study remains visibly pending; references and citations resolve; and both PDFs are readable.

### Baseline build from this planning pass

`build.sh /private/tmp/coherence-plan-baseline-20261209` produced `main.pdf` (56 pages,
including appendix) and `supplement.pdf` (21 pages). Both latexmk runs completed, with zero
undefined references, undefined citations, or duplicate LaTeX labels. This is a compilation
baseline, not proof or visual verification.

The main PDF has one reported 12.19 pt overfull box in the LoCoBench appendix. The supplement
reports duplicate natbib citations for `amgoud2016`, `baroni2019`, and `cayrol2005`. The build
wrapper exits with status 1 after successful compilation because its page-count extraction
expects an unwrapped log line. Include these existing presentation/build issues in the revision.
