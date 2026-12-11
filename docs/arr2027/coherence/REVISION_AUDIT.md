# Coherence revision audit — 2026-12-09

This records the **first revision pass**. The subsequent ARR-review fixes, new offline analyses
and current PDF counts are recorded in [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md).

Implemented the authorized [revision plan](REVISION_PLAN.md) across the main paper, attached
appendix and separate supplement. The central edit identity and monotonicity theorem remain
valid under their stated assumptions. Several stronger interpretations needed correction;
the material changes and their support are recorded below.

The human study is unfinished. Section 3.3 and Appendix E are explicit placeholders. No study
materials, assignments or annotations were changed or analyzed, and no study findings support
the manuscript's claims or recommendations.

## Structure and presentation

| Attached appendix | Main-paper counterpart | Canonical contents |
|---|---|---|
| A. Framework: Details and Proofs | Section 2, in subsection order | Worlds; couplings and signs; estimation assumptions; MRF; order, score and proofs; variants and proofs. |
| B. Experimental Methods | Section 3 common setup | Miners, weights, worlds, judges and baseline definitions. |
| C. LoCoBench: Data and Full Results | Section 3.1 | Data and decision rule, results, gold graphs, mined graphs, variants, baselines, verdict errors, priors and non-sequitur control. |
| D. Natural Text in Detail | Section 3.2 | Contradictions, discourse ratings, reordering, essay quality, argument quality, then verdict-world and miner checks supporting the limitations. |
| E. Human Study: Pending | Section 3.3 | Intended design and explicitly unfilled reporting fields. |

Proofs now follow their dependencies and sit beside appendix-only statements. The main
decomposition has one proof in `appendix_decomposition.tex`. Main-text edit and monotonicity
proofs remain together in A.5.2. Attribution supporting the Voyager figure and the interpretation
of confidence times strength are in the attached appendix. The supplement retains optional
examples, prompts and secondary analyses, with duplicated derivations and the repeated natural-text
overview removed. Old commented-out prose was removed from the main sections.

## Mathematical statement inventory

Unless a row says otherwise, the domain is a fixed finite claim set and committed world,
full-support product priors, nontrivial retained couplings and weights in `[0,1)`.

| Statement / stable label | Proof location | Audit result and scope |
|---|---|---|
| Edit identity, Lemma 1 (`lem:edit`) | A.5.2, `appendix_proofs.tex` | Normalizer ratio is `1-pq`; `0<q<1` follows from positivity. Signs are weak at zero weight and strict at positive weight. |
| Monotonicity, Theorem 1 (`thm:mono`) | A.5.2 | Removing the edited factor first makes `q` independent of its changing weight. Derivatives prove all four edits; parallel copies remain in the background graph. The LCS map transfers the ordering. |
| Decomposition, Proposition 1 (`prop:decomp`) | A.6.2, `appendix_decomposition.tex` | Single-relation normalizers, component factorization, sequential interaction and the prior-expectation KL identity are derived explicitly. Product priors are needed for component factorization. |
| LCS–Lambda map, Proposition 2 (`prop:lcs-lambda`) | A.5.1, `appendix_props.tex` | Algebra, derivative, inverse and limiting statements checked at fixed prior mass of the committed world. This is a ranking equivalence, not an equivalence of score increments. |
| Sign-definiteness, Theorem 2 (`thm:necessity`) | A.5.3 | Sufficiency uses a convex combination. Necessity concentrates the pair marginal on a chosen cell using singleton-violation couplings. Applies to the log-ratio readout and positive tables; weight-change condition is stated as sufficient only. |
| Readout world, Proposition 3 (`prop:unique`) | A.5.3 | For `n>=2`, an available singleton-violation coupling penalizes any alternative world while satisfying the committed world. This does not establish that the chosen verdicts are correct. |
| Converse, Proposition 4 (`prop:converse`) | A.5.4 | Requires comparable graphs; zero-weight-only changes have equal scores. |
| No scalar score reflects the order, Proposition 5 (`prop:noreflect`) | A.5.4 | Construction now selects supports on disjoint pairs for any committed world, for `n>=4`. |
| Further properties, Proposition 6 (`prop:props`) | A.5.5 | Neutrality, signs, additivity of Lambda, negation invariance, bounds and repeated-support gains proved locally. Diminishing increments are stated for Lambda; LCS need not have them. |
| Clause evidence, Proposition 7 (`prop:clause`) | A.6.3 | Positive-weight strictness and cost/gain ratio qualified. Unboundedness over graphs requires `n>=2`. R2 follows from its distributional expression. The arbitrary-table functional sums relation factors, with prior factors canceled. |
| Independent evidence, Proposition 8 (`prop:indep`) | A.6.4 | Closed forms, derivatives, convexity and ratio limits checked. The gain/cost ratio applies at positive weight. Equivalent entailment/equivalence encodings witness failure of R2. |
| Signed sum, Proposition 9 (`prop:ssum`) | A.6.5 | R1 and normalization hold; R2 fails for both satisfying and violating worlds. |
| Nesting, Proposition 10 (`prop:nesting`) | A.6.6 | First-order KL cancellation now follows from the expansion of the partition function. Nonnegativity alone at a boundary was not a sufficient proof. |
| Contested premise, Lemma 2 (`lem:contested`) | A.6.6 | Conclusion is otherwise unconnected; the added relation avoids it and has its violation event on the stated side of the premise. Gain is measured in Lambda. Proof and counterexample show why the assumptions matter. |
| Soft verdicts, Proposition 11 (`prop:soft`) | A.6.7 | Expectations follow by linearity for Lambda and the additive scores. The experimental soft surrogate is distinguished from expected LCS and from logistic expected weight of evidence. |
| Restricted-coupling LCS ceiling (`prop:lcs-bounds`) | S2, `supp_theory.tex` | Requires flat priors, `n>=2`, no CNC/EXC, and a nonzero committed world. The distinct all-false world supplies the bound. |

### Material corrections

1. **Lambda and LCS increments.** A monotone transform preserves rankings but need not preserve
   diminishing increments. A.5.5 now gives an exact counterexample: with two fair claims,
   committed world `(1,1)`, CON and CNC weights `0.99`, and zero, one or two EQV copies of
   weight `0.5`, LCS is `1/68`, `3/104`, `1/18`. Its second increment is larger while Lambda's
   increments diminish. Recommendations and the comparison table distinguish the two scales.
2. **Contested premises.** With a connected conclusion, a falling premise marginal can coexist
   with a rising inference-violation probability. A.6.6 gives a three-claim counterexample:
   EQV(b,c) at `0.9`, followed by CON(a,c) at `0.9`, lowers `P(a=1)` from `1/2` to `11/31`
   while raising `P(a=1,b=0)` from `1/4` to `101/341`. Main-text claims retain the isolated-
   conclusion scope and point to the lemma.
3. **Multiset order and merging.** Merging parallel factors preserves R2 scores but does not
   decide the original multiset order. A.5.4 treats comparison after merging as a separate
   sufficient certificate for R2 scores. The coordinate check applies directly to the evaluated
   graphs, which have no parallel relations.
4. **Soft-score identification.** The experiment labeled soft LCS computes
   `sigma(E_rho[Lambda])`. It does not compute `E_rho[LCS]` or `sigma(E_rho[W])`. Captions,
   recommendations and the soft-verdict discussion now state this explicitly.
5. **Boundary cases.** Zero-weight terms are neutral; a nonempty graph can have zero KL
   divergence; LCS under confident priors may have a path-dependent limit or no limit; a
   hard-constraint boundary with zero partition function has no general continuous extension.
   The claim about the all-false world and the signed-sum tangent were also qualified.
6. **Statistical interpretation.** Pair-level McNemar tests on shared ladders/documents are
   diagnostic because pairs are dependent. Family/document grouping is distinguished from
   those tests. Variant equivalence is explicitly about half-credit success with a specified
   margin, not equality of exact-rise rates or proof that two scores are interchangeable generally.
7. **Empirical scope.** Sentence insertion changes the claim set and is outside the fixed-claim
   theorem. Miner recall limits direct detection opportunities, not every possible score fall.
   Lack of an established verdict-world benefit does not establish equivalence. Partial
   correlations are not causal evidence. A fitted Bradley–Terry reference is not a universal
   accuracy ceiling; its generating script and table label now agree.

## Main claim-to-evidence map

The entries describe the final claims at their retained strength. Labels remain usable even
when pagination changes. The macro/source column identifies provenance, not independent
validation of annotations or new model inference.

| Main claim / location | Scope | Attached support | Numerical provenance / action |
|---|---|---|---|
| Claim-level verdict aggregation cannot distinguish the Voyager responses (abstract, introduction) | Same claims and stance; different drawn relations | A.1–A.2, `app:voyager`; A.5.5 attribution | `numbers.tex`, `numbers_variants.tex`; worked example and scorer checked. |
| Fixed relations are invariant to text reordering (introduction, Section 2) | Claims, world, priors and factors unchanged | A.4–A.5; C.4 gold invariances | Distinguish this mathematical fact from re-mining variability. |
| LCS strictly rises under nonzero improving edits (abstract, contribution 1, Section 2.5, conclusion) | Fixed claims/world, full-support product prior, weights below one | A.5.1–A.5.2 | Analytic proof plus enumerated checks; no guarantee for changed claims or incomparable graphs. |
| Arbitrary graph structure is allowed (abstract, introduction) | No acyclicity assumption; exact normalization | A.5.2; A.6.1 computation | General exact computation remains #P-hard; approximation is not an exact guarantee. |
| Confidence times strength defines the factor weight (Section 2.3) | Modeling/estimation choice, not calibrated probability evidence | A.3, B.1–B.3 | Product interpretation moved into attached appendix; settings and prompts distinguished. |
| LCS is logistic weight of evidence (Section 2.5) | Hypothesis is the committed world versus all other worlds | A.5, `app:woe`, `app:lcs-lambda` | Distinguish weight of evidence from Lambda's log probability ratio. |
| Converse on comparable graphs; no unrestricted converse (Section 2.5, limitations) | Fixed claims/world/prior; original multiset order | A.5.4 | Corrected merging discussion and arbitrary-world construction. |
| Three linear-time monotone alternatives (Section 2.6, conclusion) | Clause, independent evidence and signed sum | A.6.2–A.6.6 | Decomposition and R1 proofs; only clause evidence among the three meets R2. |
| Bounded support and context-dependent gains distinguish Lambda (Section 2.6) | Diminishing copies in Lambda; contested-premise lemma's conditions | A.5.5, A.6.6; C.6.2 constructed edits | Corrected overbroad LCS/contested-premise interpretation; human preference is pending. |
| Clause evidence is a tractable default (Section 2.6, conclusion) | Recommendation from R1/R2, cost and observed benchmark performance | A.6.8, C.6 | Not presented as a human-validated optimum. |
| LoCoBench edits argument structure over fixed claims (Section 3.1) | Synthetic templates, committee labels, admitted ladders | C.1–C.2 | `numbers_slot3.tex`, `numbers_apploco.tex`; admissions are part of benchmark construction. |
| Gold LCS satisfies every declared increase/invariance (Section 3.1) | Gold graphs admitted under the order | C.3–C.4 | 540/540 increases, 888/888 invariances; implementation check, not measured annotation accuracy. Four increases are below the resolution threshold. |
| GPT-6 mined LCS rises on 97% (abstract, contribution 2, Section 3.1) | 524/540 increases; exact-rise rule, relative tolerance | C.2–C.5 | `numbers_slot3.tex`; `arr_slot3_eval.py`, `results/arr2027_slot3_test/eval_open.json`. |
| Weaker miners leave more comparisons outside the theorem (Section 3.1) | Comparable, reversed, equal and incomparable extracted graphs | C.5, `fig:dominance` | Main four miners' pair records and headline summaries agree. Equal scores alone do not imply equal graphs. |
| Simpler scores perform within a few points on GPT-6 graphs (abstract, Section 3.1) | Exact-rise rates reported separately from half-credit equivalence within ±3 points | C.6, `tab:signed`, `tab:equiv` | `numbers_slot3.tex`, `numbers_review7.tex`; strongest-miner scope explicit. |
| Single-response judges reach at most 55%, text baselines 59% (abstract, contribution 2) | Evaluated configurations on these synthetic increases | B.4–B.5, C.7 | `numbers_fairjudge.tex`, `numbers_slot3.tex`; pairwise judge is a separate comparison. |
| Pairwise judge is stronger than individual ratings (Section 3.1) | Shown both responses and verdicts, queried in both orders | B.4, C.7 | `numbers_fairjudge.tex`, paired comparison macros; additional information and cost stated. |
| Detected added contradictions usually lower LCS (abstract, Section 3.2) | All-true world; populations split into found/missed/control; insertion changes claims | D.1, `tab:ext-contradoc`, `tab:ext-chatprotect` | `numbers_ext.tex`, `numbers_appext.tex`, `numbers_review7.tex`; ContraDoc found: 88/97 falls beyond tau; ChatProtect: all 182 found pairs. |
| LCS is not a proxy for SummEval discourse ratings (Section 3.2) | These ratings measure organization; many graphs are empty | D.2 | `numbers_ext.tex`; restatement ablation and nonempty population reported. Low correlation alone is not positive validation. |
| Reordering effect is small relative to re-mining for LCS (abstract, Section 3.2) | Matched stochastic runs; fixed claims; specified text/section permutations | D.3 | `numbers_ext.tex`, `numbers_appext.tex`; judge comparison retained, earlier failed tests disclosed. |
| Essay-quality association survives length adjustment but mostly tracks support count (Section 3.2, conclusion) | One ASAP prompt, 120 essays, correlational analysis | D.4 | `asap_numbers.tex`, `numbers_appext.tex`, `numbers_review7.tex`; residual, paired comparison and reweighting distinguished. |
| Argument-quality association does not survive matched-length comparison (Section 3.2) | Exploratory Webis analysis, distinct verdict convention | D.5.1 | `numbers_argq.tex`, `tab_argq_webis.tex`; `arg_paper.py`, stored argument evaluations. |
| Human preferences for the score remain untested (Section 3.3, conclusion) | Unfinished new study; existing public labels answer different questions | E | Explicit pending design/reporting fields; no completed participation or results asserted. |
| Synthetic benchmark and labels limit generalization (limitations) | Single generator/committee; shared vendors; explicit markers; no human gold validation | C.1, C.5 | Additional vendors provide evidence within this benchmark, not an upper bound or natural-text accuracy guarantee. |
| Errors in verdicts can change relation signs (limitations) | Injected errors and a verifier, distinguished from gold labels | A.1, C.8–C.9 | Flip, verifier and prior macros; `arr_appendix_loco.py` reproduces supporting appendix numbers. |
| Material couplings do not establish relevance or detect all fallacies (limitations) | Binary truth-functional relations; explicit non-sequiturs and Touché comparisons | C.10, D.5.2 | Non-sequitur and argument macros; limitations retained rather than repaired by an unsupported theorem. |
| Natural-text verdict-world analysis does not establish a benefit (limitations) | ContraDoc, ChatProtect subset and ExpertQA | D.6 | `numbers_ext.tex`, `numbers_appext.tex`, `numbers_review7.tex`; failed test and label/stance mismatch explained. |
| Miner semantics limit natural contradiction interpretation (limitations) | Refutation used for juxtaposed incompatibilities despite prompt definition | D.6–D.7, B | `numbers_review7.tex`; reported as a limitation of extraction/taxonomy alignment. |
| Completed evaluations and pending human work are distinct (ethics) | Existing data for completed evaluations; unfinished new study | E, D dataset descriptions | No new consent, ethics-approval, recruitment or completion claims added. |

## Verification performed

### Analytic and enumerated checks

- Read the compiled theoretical statements and proofs, including the supplementary ceiling,
  alternative readouts, confident-prior discussion and soft-score interpretation. Corrected
  statement scope and dependencies as above.
- Added `scripts/arr_theory_audit.py`: seven focused small-graph checks with rational
  probabilities, independent of the production scorer. They cover zero weights, factor merging,
  increasing LCS increments, a connected conclusion, a nonempty neutral graph, the soft-score
  distinction and an unlinked claim. All seven pass. Logarithmic comparisons use floating-point
  logs of rational ratios; stated probability/LCS counterexamples are checked exactly.
- Re-ran `arr_variants.py`: 3,000 random-graph identity checks (maximum residual
  `5.33e-15`), 6,866 all-true-world and 6,974 arbitrary-world improving edits with zero failures,
  2,000 R2 splits, 3,000 contested-premise cases and 800 soft-expectation cases. Its 179
  generated macros match the manuscript.
- Re-ran `arr_coherence_eval.theory()`: 2,000 sequences / 6,866 improving steps and 6,974
  arbitrary-world steps without a monotonicity failure; 746/746 necessity constructions and
  2,000 ternary-scope steps passed. These randomized checks supplement the proofs; they do not
  replace them. The two scripts share some checks/seeds, so their counts are not independent replications.

### Numerical provenance checks

Temporary outputs were compared with the committed macro values. No numerical macro file was
overwritten. The following **7,156 macros matched exactly**, plus all three argument-result tables:

| File | Macros | Check performed |
|---|---:|---|
| `numbers_variants.tex` | 179 | Recomputed mathematical examples/checks with `arr_variants.py`. |
| `numbers_apploco.tex` | 126 | Re-ran `arr_appendix_loco.py` over stored data/graphs/results. |
| `numbers_appext.tex` | 779 | Re-ran `arr_appendix_ext.py` over stored natural-text evaluations. |
| `numbers_review7.tex` | 190 | Re-ran the offline analyses in `arr_review7.py`. |
| `numbers_fairjudge.tex` | 110 | Re-evaluated stored judge outputs with `run_fair_judges.py eval`. |
| `numbers_slot3.tex` | 4,054 | Regenerated with `arr_slot3_eval.write_macros` from `eval_open.json`; also recounted the main arms' stored pair records. |
| `numbers_argq.tex` | 433 | Regenerated macros and three tables with `arg_paper.py` from stored evaluations. |
| `numbers_ext.tex` | 899 | Regenerated with `ext_eval.py macros` from `results/ext/eval.json`. |
| `asap_numbers.tex` | 386 | Regenerated with `asap_lcs.write_macros` from the stored tag-120 evaluation and verdicts. |

The older `results/arr2027_slot3_test/eval.json` contains fewer/earlier secondary miner results;
it does not reproduce the expanded macro file. `eval_open.json` reproduces all 4,054 entries.
This provenance distinction was resolved without changing reported numbers.

These checks reproduce arithmetic and formatting from existing data, graphs, judgments or
cached scores. They are not new mining/judging runs or independent verification of every
upstream extraction/annotation. Other robustness macro files were traced through the source
and their supporting discussion; this audit does not claim to regenerate every historical
experiment. No external model calls or human-study analysis were needed.

### Build and layout

- `bash docs/arr2027/coherence/build.sh /private/tmp/coherence-revision-build` succeeds for both
  documents. Final sizes: **55 pages** for `main.pdf` including the attached appendix and
  **20 pages** for `supplement.pdf`, versus 56 and 21 in the baseline.
- The main text still ends on page 9, at review line 626 (baseline approximately 625).
- Zero unresolved references, undefined citations, duplicate labels, overfull boxes or font
  substitution warnings. One harmless TeX placement warning changes an `h` float to `ht`.
- Inspected the rendered main pages, proof transitions, variant comparison table, benchmark
  and natural-text tables, pending-study section and supplement opening/navigation.
- `git diff --check` passes. Build-wrapper page-count parsing handles wrapped TeX log lines;
  unresolved references or duplicate labels now cause a nonzero exit. Supplement label import
  excludes citations to avoid duplicate natbib entries.

The regenerated PDFs are delivered beside their sources. No commit was made. The outstanding
human study and the empirical/modeling limitations listed in the manuscript remain outstanding;
the revision does not supply evidence for them.
