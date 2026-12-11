# LoCoBench ARR review response and implementation audit — 2026-12-09

Implemented P0 and the available P1 analyses from
[ARR_FIXING_PLAN_20261209.md](ARR_FIXING_PLAN_20261209.md). No new model calls, benchmark
instances, labels, admission rules or human-study analyses were introduced. P2 remains a
separate experimental extension. The study is pending and is not treated as a weakness.

## Response to the seven concerns

| Concern | Manuscript change and evidence | Remaining limit |
|---|---|---|
| W1: surface confounds | §3.4 narrows the diagnostic contract. §6 and Appendix D.10 separate adjacent steps. The expanded composite rises on 1/60 SIGN derivation removals but 53/60 refutation/denial steps; only the latter changes stance. D.2 specifies the pooled cue estimator, overlap, bootstrap and exploratory unadjusted intervals. | CONFLICT has no cue overlap. The shortcut-open subset is post-hoc. Counterbalanced fillers/decoys and broader-context controls require P2; wording does not supply those controls. |
| W2: equality, noise and cancellation | Appendix C.4 defines observed stability and net ties. D.6 reports resolution, aggregation and individual same-text repeat diagnostics; D.7 decomposes both presentation orders and detects strict cycles. Truth-aware GPT-6 has 808 explicit equalities among 888 invariances and zero cancellation. Text-only GPT-6 has 639 explicit equalities and five cancellations among 886 answered pairs. | Individual ratings do not provide independent repeats of their aggregate. No second independent five-sample graph aggregate is available. Opposed preferences alone do not identify position bias. |
| W3: rubric, information and resolution | Configuration table distinguishes discourse, generic argument and material-relation rubrics. §6 explicitly identifies the aligned truth-aware rater and the confounded text/truth-aware comparison. D.6 uses the first numbered 1/3/5 calls and separates probability weighting at a fixed five-call budget. | Rubric and input effects are not causally isolated. Finer ratings and matched-rubric/input calls belong to P2. |
| W4: extraction versus scoring | §6 and D.8 compare LCS, signed count and weighted signed count on identical gold and five mined graph arms. Full/per-type endpoints, incomparable pairs, paired rise differences and deterministically selected disagreements are reported. | The result does not uniquely favor LCS: weighted count on GPT-6 graphs reaches 98.15% rise and 95% joint pass versus 97.04% and 92.22% for LCS. Its paired rise advantage is 1.11 points [0.00, 2.70]; the ranking varies across miners. |
| W5: separation/readout sensitivity | C.4 distinguishes scalar differences from net votes, explains transitivity and removes the common rise/chance reference. D.9 compares Lambda, W and LCS plus pooled/equal-type summaries. No pair decision changes across the three readouts. | Separation is scale-dependent: gpt-oss pair-miner separation changes from 54.77 on LCS to 61.18 on Lambda. No test-selected equivalence threshold is used. |
| W6: population, coverage and uncertainty | D.11 compares disjoint edited-claim groups: 489 pairs/163 ladders/159 clusters versus 51/17/16. It reports raw and equal-type differences, all sweep configurations, coverage exceptions and conservative missing-outcome bounds. C.4 states that question-bootstrap intervals condition on saved outputs. | The complementary group is small (only three SIGN ladders). Empty bootstrap subgroup/type cells are omitted; empirical degenerate intervals are not claims of certainty. Other claims can be stipulated in either group. |
| W7: theory, methods and presentation | §3.4 now requires **strictly increasing** scores; Appendix A.2 states the elementary-edit proposition with fixed world/prior/weights, full support and finite positive penalties. The main figure separates single-response and pairwise blocks. The appendix has wider reference tables, joint-pass sweep columns, separate readable sweep figures, corrected cue references, exact known model IDs, candidate selection and modal tie-breaking. | Exact call dates, immutable provider revisions, numeric provider defaults and the NLI revision were not consistently recorded; the manuscript says so. The theorem does not order changed-world or incomparable-graph cases. |

## Evidence and reproducibility

The definitions were fixed in [ARR_ANALYSIS_SPEC.md](ARR_ANALYSIS_SPEC.md) before computing the
follow-up summaries. [review_followup.json](review_followup.json) contains counts, intervals,
per-type and per-step results, graph disagreements, configuration coverage and SHA-256 hashes of
the inputs. [appendix_diagnostics.tex](appendix_diagnostics.tex) integrates the findings within
Appendix D. Model metadata are in [appendix_model_details.tex](appendix_model_details.tex).

The original numerical macros, endpoint estimates, intervals, paired differences, graph-order
counts, shortcut-open population and noise sensitivities were checked against the frozen
pre-revision artifacts and are unchanged. Only the original partial-coverage **label** macro
changed. The new analyses preserve the relative `1e-10` tie rule and original net-vote endpoints.

Selected additional findings:

- GPT-6 direct-rating first-1/3/5 rise is 30.4/42.8/47.0%; invariance kept is 74.9/54.3/46.5%.
- GPT-6 truth-aware single-call same-text equality is 65.6% [63.0, 68.3]. This is not a
  three-call-mean reliability estimate.
- The reference truth-aware rater rises on 57.7% of world-verifiable edits versus 31.4% of the
  other edits: difference 26.3 points [9.0, 42.4], or 25.9 [11.2, 41.0] with equal-type adjustment.
- Truth-aware pairwise GPT-6 has corresponding rates 93.3% versus 92.2%: 1.1 points
  [-8.1, 16.4], or -2.2 [-8.6, 6.5] after adjustment.

The offline generator reconstructs the original pairwise decisions from individual order
answers, verifies all answer partitions, reproduces the reference integer-rating decisions,
checks all gold scorers pass, and checks monotone graph readouts never reverse resolved orders.
A missing numbered rating call is excluded from a first-k aggregate rather than replaced by a
later successful call. The original reference generator's consistency assertions also passed.

Commands are in [README.md](README.md). The Python sources compile, `git diff --check` passes,
and the LaTeX build has no undefined references, duplicate labels, oversized floats or overfull
boxes. The conclusion remains on page 8 at the original 11-point main-text size. The rendered
main figure, sweep figures and diagnostic tables were inspected.

All 313 pre-revision protected files across the study directory, benchmark data and coherence
paper match their saved hashes. The pending-human appendix, verbatim prompt exports and
release-statistics artifacts are also unchanged. Earlier unrelated workspace edits were
preserved; no commit or external publication was made.
