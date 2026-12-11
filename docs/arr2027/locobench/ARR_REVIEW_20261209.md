# ARR-style review of LoCoBench — 2026-12-09

**Scope.** This review is based on the current 43-page `main.pdf`, its main text, attached
appendix, included tables/examples and verbatim prompts. I did not consult implementation code,
raw evaluation records, annotations, previous reviews or revision audits. Numerical results below
are reported results, not independently reproduced experiments. The human study is pending by
agreement; its incompleteness is not counted as a weakness or a reason to lower the recommendation.

## Summary and overall assessment

LoCoBench supplies 240 families, 476 three-rung ladders and 1,192 synthetic long-form responses.
Its five edit types hold selected claim identities and factuality labels fixed while changing
relations, paragraph order or wording. It combines model-based construction checks with explicit
gold-graph guarantees and evaluates lexical shortcuts, judges and relation-mining pipelines.

**Overall recommendation: borderline in its current form, with a credible path to a positive
Findings-level assessment as a narrowly scoped diagnostic resource.** The core mathematics is
correct and the construction is clearly explained. The largest remaining issues concern what the
reported evaluation measures: semantic invariance versus sampling variability, explicit equality
versus cancellation of pairwise judgments, and relation sensitivity versus cues and prompt design.
These concerns do not show that the reported numbers were computed incorrectly. They limit the
conclusions that can be drawn from them.

| Dimension | Assessment |
|---|---|
| Presentation | Good main-paper organization; the appendix is useful but dense and unevenly laid out |
| Theory/proof correctness | The elementary-edit proof is correct; one minor strictness qualification is missing in the main text |
| Evaluation soundness | Strong descriptive coverage and appropriate clustering, but important measurement and comparison confounds remain |
| Contribution | Useful controlled diagnostic design; limited evidence for identifying general logical-coherence ability |
| Confidence | High on the proof and issues visible in the reported protocols; moderate on empirical consequences without the underlying outputs |

## Strengths

1. **A clear and useful diagnostic unit.** Families, slots, rungs and declared orders make the
   intended comparison much more interpretable than an undifferentiated coherence score.
   Template splicing controls unedited text, while ORDER and CONTROL separately test two forms
   of stability (§§3–5; Figures 1–3).
2. **A self-contained mathematical foundation.** Appendix A.2 supplies the factor model,
   normalization, weight mapping and the short proof needed for the gold orders. The reader need
   not accept the companion paper's theorem on trust. The distinction between material
   satisfaction, relevance and inference validity is explicit.
3. **Unusually candid reporting of artifacts and provenance.** The paper reports strong surface
   shortcuts, model-derived labels, manual interventions, stipulated truth, shared vendors,
   paragraph back-references and imperfect extraction. It does not treat gold-LCS success as
   independent validation of LCS (§§3.4, 4, 6; Limitations; Appendices B and D).
4. **A substantial reference evaluation.** The ten-model sweep, truth-aware and text-only
   protocols, pairwise comparisons, multiple miners, per-type results and cue analyses expose
   real differences between operational evaluators. Strong pairwise results are reported openly.
5. **Several statistical choices are appropriate.** Question-cluster resampling retains the
   dependence between related families and a ladder's three comparisons. Paired comparisons,
   explicit missing-output rules and cautions about post-hoc subsets are valuable (Appendix C.4).
6. **The appendix largely supports the main narrative.** Its order follows the main paper, the
   worked examples illustrate the five types, and the evaluation prompts are provided verbatim.
   Main and appendix consistently identify the human study as unfinished.

## Theory and proof assessment

The central argument in Appendix A.2 is correct. Let the current distribution be `P_R`, the
new relation's violation event be `E`, its penalty parameter be `0 < p < 1`, and
`q = P_R(E)`. Full support and a nonempty proper violation event imply `0 < q < 1`.
For the added factor `psi = 1 - p 1_E`,

\[
Z_{R+r}=Z_R\,\mathbb E_{P_R}[\psi]=Z_R(1-pq),\qquad
\Delta\Lambda=\log\psi(x^*)-\log(1-pq).
\]

If the relation is satisfied at the fixed world, the change is `-log(1-pq) > 0`.
If it is violated, `1-p < 1-pq`, so the change is negative. Removing a violated
relation reverses that comparison. At fixed prior mass `u = pi(x*)`, both the log odds
ratio and its sigmoid increase strictly with `P_R(x*) = u exp(Lambda)`. This establishes
the claimed LCS direction. Identical graphs with the same world and prior have identical scores.

The assumptions matter and are substantially stated: fixed claims/world/prior, unchanged
background weights, finite positive penalties and no hard zeros. The proof does not establish
textual fidelity, validity of the compile map as a model of human coherence, rankings of
incomparable graphs, or score orders when the committed world changes. The appendix correctly
separates these issues and handles the SIGN exception.

**Minor formal correction:** §3.4, p. 4, lines 259–262 says that *every monotone score* orders the
rungs as declared, where the declared order is strict. A constant score is weakly monotone but
cannot pass an increasing ladder. Write “every score strictly increasing under these elementary
improvements,” or distinguish weak and strict orders. This does not invalidate the LCS proof.

The separation formula and its stated scaling limitations in Appendix C.4 are also correct.
They define an operational statistic; they do not establish that score increments have equivalent
meaning across all evaluator families.

## Weaknesses

### W1. The benchmark does not yet isolate relation sensitivity from surface cues — high priority

The reported effects are large: length rises on 91% of CHAIN pairs; short markers rise on 98%
of CONFLICT pairs; the post-hoc composite reaches 84% Increase rise and 63% joint pass (§6,
p. 7). Its poor CONTROL performance prevents treating it as a complete solution, but the results
show that success on improving ladders alone is not specific to relation understanding.

The within-type analysis is a useful diagnostic, not a control that resolves this concern:
Appendix D.2 explicitly reports no cue overlap on CONFLICT. SIGN also changes stance/factual
precision on the refuting step. The 83 shortcut-open pairs are selected after observing two
particular heuristics and contain 73 SIGN pairs; they cannot establish general shortcut resistance.

The paper already acknowledges these limits and states the boundary between recovering declared
edits and establishing general coherence accuracy. That boundary limits what a high pass rate
demonstrates; disclosure alone does not supply a control that isolates relation understanding.
Most interventions are local links embedded in long responses; this does not establish a test of
long-range reasoning. This is a limitation of diagnostic specificity, not an error in the proof.

### W2. Invariance combines textual stability, sampling noise and vote cancellation — high priority

For scalar scores, the `1e-10` relative tolerance is essentially an equality test. Averaged
probability-weighted ratings and independently mined graphs can vary on *identical text*, whereas
coarse integer ratings can tie on materially different texts. The paper reports the resulting
operational stability, but no same-text test–retest control separates those sources. Appendix C.4's
single-run-SD sensitivity is explicitly permissive; the stated 86% invariance of random averaged
ratings illustrates why it is not a calibrated substitute.

For pairwise judges there is a separate problem: opposite preferences under the two presentation
orders cancel to zero and count as kept invariance (Appendix C.4, p. 25). A judge that always
selects the response displayed on the left would obtain 100% kept invariance through cancellation,
without ever answering “equal.” Its poor Increase results would expose the overall failure, but
this counterexample shows why **net tie is not evidence of recognized equivalence**.

Thus the reported 91% pairwise versus 52% mined-LCS invariance should not be read as a comparison
of two estimates of the same semantic-equality event. The missing evidence is the decomposition
into explicit equality, order-dependent preferences and stochastic score variation; it is not
proof that either particular percentage is inflated by a known amount.

### W3. Prompt targets and score resolution complicate the judge comparison — high priority

Appendix F's G-Eval prompt asks about organization and sentence-to-sentence flow. The direct
text-only prompt asks how well the response hangs together as an argument and whether it
contradicts itself. The truth-aware prompt instead supplies the benchmark's specific material
relation rubric and labeled claims. Some disagreement, especially on ORDER or non-sequiturs,
can therefore be appropriate under the requested rubric.

Consequently, text-only versus truth-aware comparisons change **rubric and inputs together**;
they do not isolate the benefit of factuality labels. The paper's narrower comparisons remain
useful, but aggregate statements about single-response judges need that qualification close by.
This does not explain away the failures of truth-aware single-response ratings: that protocol
already supplies an aligned rubric and remains an informative comparison.

Resolution and budget also matter. GPT-6's single-run direct rating ties on 64% of Increase pairs
(p. 7). A one-bin 1–5 score can express a weak ordering while failing a strict ladder test.
Reference and sweep results use one, three or five runs and both integer and probability-weighted
aggregation (Table 7). These differences are disclosed, but the headline strict-pass comparison
still needs tie-aware diagnostics and a common-configuration comparison where possible.

The 50% “coin flip” line in Figure 4 is not a universal null for these protocols. As illustrative
nulls, independent uniform 1–5 scores rise on 40% of pairs, while two independent fair binary
pairwise votes yield a positive net vote on 25% when cancellations count as ties. These are
protocol consequences, not claims about the models' actual randomness.

### W4. The evaluation does not separate mining from the choice of graph score — medium/high priority

Section 3.4 itself notes that a signed support/conflict count satisfies the gold orders. Yet
Tables 8–9 compare miners scored by LCS without showing simple scores on the *same mined graphs*.
The graph-order diagnostic explains when the theorem applies, but 144/540 GPT-6 graph pairs and
412/540 gpt-oss graph pairs are incomparable (Appendix D.4), where the scoring choice matters.

A signed count and a weighted signed count would provide cheap, informative controls. They
would show whether the benchmark distinguishes graph scoring rules or mainly tests relation
recovery under the selected construct. The LCS-specific 0.05-nat admission margin is also a
selection condition that should remain visible when interpreting LCS performance.

This is not a claim that elementary-edit benchmarks are invalid because multiple monotone
scores pass, nor a demand that a dataset paper prove LCS superior. It is a request to make the
reference evaluation independent enough to support its diagnostic interpretation.

### W5. Separation is not a uniform measure across response scores and pairwise votes — medium priority

Appendix C.4 correctly acknowledges that nonlinear score transformations can change separation.
That issue matters empirically: bounded LCS differences, coarse rating differences and net votes
in `{-2,-1,0,1,2}` have different resolution and saturation properties. Pairwise preferences do
not supply response-score differences; net-vote separation is a related but different statistic.

Separation should therefore be interpreted within its score/protocol convention, alongside the
component rates. Rankings based on it need sensitivity checks, particularly LCS versus its
Lambda/W readings and integer versus weighted ratings. An invariance tolerance selected after
seeing favorable test outcomes would not solve this problem.

Joint pass also has different structural properties: for scalar scores, two adjacent strict
rises imply the third; independently elicited pairwise preferences must additionally be
transitively consistent. This is not an error, but it should be stated when comparing the two.

### W6. Some robustness and uncertainty reporting is incomplete — medium priority

- **The world subset is compared with an overlapping population.** The 489 world-verifiable
  edited-claim pairs are 90.6% of the 540 Increase pairs (Appendix D.6). Ignoring small differences
  in missingness, `r_all = (489 r_world + 51 r_other)/540`. A two-point subset-versus-overall
  gap can correspond to about a 21-point difference between the disjoint groups. The reported
  comparison is valid descriptively, but supplies limited evidence of robustness to stipulated
  edits. Show the complementary group and uncertainty directly.
- **Coverage is promised but not tabulated.** Appendix C.4 says sweep coverage is reported with
  the tables. Tables 11–12 show rates without per-row pair/ladder denominators. The aggregate
  63 unanswered calls may have little effect, but does not establish each row's denominator.
- **Cue intervals are exploratory and numerous.** Table 10 highlights intervals excluding zero
  across many systems and contrasts. The text uses “significantly” without an explicit
  multiplicity convention. State whether these are unadjusted exploratory intervals or provide
  an appropriate family-level adjustment; correlated models are not independent replications.
- **Question bootstrap uncertainty conditions on the realized model outputs.** It does not
  include the variation from rerunning a stochastic evaluator. That distinction matters for
  the claimed stability comparison.

### W7. Several presentation and reproducibility details still need tightening — medium/low priority

The main story is clear, but exact methods/results are harder to retrieve than necessary:

- Figure 9's many rows are difficult to read at normal page scale. Tables 11–12 omit joint pass,
  despite it being a headline statistic, leaving exact per-model values largely in the figure.
- Figure 4 repeatedly labels rows “1–5 rating, GPT-6” or “pairwise judge, GPT-6,” distinguished by
  a small truth-label symbol. Explicit “text” and “truth-aware” labels would be easier to scan.
- Page 27 has a nearly empty right column, while Table 8 is small in the left column. The float
  arrangement can use the available space more effectively.
- Table 10's sweep-summary header points to Figure 4, which contains the reference set; it should
  point to the complete sweep in Figure 9.
- Both marker lexicons were designed after reading the fillers (Appendix D.1), while the dagger
  visually distinguishes only the fuller variant. The terminology should make both statuses clear.
- “Provider defaults,” the unqualified `nli-deberta-v3-base` name, candidate-pair heuristics and
  unspecified tie-breaking among modal graph labels are not enough to reproduce every setting
  from the manuscript alone. A compact methods supplement should give exact identifiers,
  dates/revisions, effective settings and deterministic conventions, or state what was not logged.

## What I would want clarified in a response

1. How much pairwise kept invariance is explicit equality in both orders, and how much is
   cancellation of opposed preferences?
2. Which single-response conclusions remain under a common material-coherence rubric, common
   available inputs and comparable aggregation, with tie coverage reported separately?
3. How do signed counts and weighted signed counts perform on the same mined graphs as LCS?
4. What are the rates and intervals for the 51 complementary Increase pairs, compared directly
   with the 489 world-verifiable edited-claim pairs?

## Recommendation rationale

The mathematics does not require a new theory or a wholesale proof rewrite. The paper is a
promising diagnostic benchmark with unusually transparent limitations. My hesitation concerns
measurement and attribution of its empirical findings, rather than the pending study.
Fixing the pairwise-equality interpretation, supplying the inexpensive matched-graph and
reporting analyses, and narrowing the remaining claims would materially improve the submission.
A new controlled benchmark slice would strengthen a broader claim of shortcut-resistant
coherence evaluation, but is not a prerequisite for an honestly scoped diagnostic-resource paper.
