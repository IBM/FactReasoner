# Review-driven revision — 2026-12-09

Implemented the fixing plan following the ARR-style review. This follows the initial
[revision audit](REVISION_AUDIT.md); the locations and build counts below describe the
current draft. The review used the main paper and attached appendix. Implementation also
used saved experimental records and the scoring implementation to verify the new analyses.

The unfinished human study remains an explicit placeholder in Section 3.3 and Appendix E.
It was not counted as a review weakness, and no study materials or annotations were changed
or analyzed. No model calls were made for this revision.

## Disposition of the review findings

| Finding | Change and supporting location | Remaining boundary |
|---|---|---|
| Appendix statements overextended the theory. | Removed the redundant property table and made Table 4 canonical. C.6.2 identifies gains as Lambda, separates final-score rankings from increments across backgrounds, and states that its premise-doubt construction does not guarantee the isolated conclusion required by Lemma 2. C.6.4 imposes that condition on the refutation-discount interpretation. Main and appendix now distinguish identical graphs as sufficient for equal scores, without claiming necessity. | The constructed diagnostics are observed outcomes where their selection rules do not establish theorem assumptions. Diminishing increments and the premise lemma remain Lambda results. |
| The construct could be mistaken for inference validity or global consistency. | Abstract, introduction, Section 3.2, conclusion and limitations consistently describe agreement of drawn material relations with a committed truth assignment. A.5 explains why equal complementary penalties cancel under a relative-evidence score. Section 3.2 brings the miner's broader contradiction semantics into the main account. | Premise relevance, inference validity and global satisfiability require separate diagnostics. Natural contradiction results remain qualified incompatibility stress tests. |
| Evidence for LCS over simpler alternatives was weak. | Reframed the contribution around the coherence order and score family. Section 2.6, conclusion and A.6.8 recommend clause evidence as the practical default. New Table 5 distinguishes clause evidence, Lambda and LCS by purpose and cost. | The completed evaluations do not establish a general accuracy benefit from graph interaction. A bounded weight-of-evidence reading is a modeling choice. |
| Conditional results concealed pipeline failures and instability. | Section 3.2 and new Table 23 show detection, overall score response, found/missed subsets and controls together. The main text and D.3 distinguish the small additional order effect from substantial re-mining variability. | Extraction recall and repeatability are not improved by editorial changes. The text now reports their consequences directly. |
| Baseline framing understated the strongest judge and overstated discourse implementations. | Abstract and Section 3.1 report the pairwise judge's 93% increase rate and 91% invariance alongside LCS's 97% and 52%. Figures and tables label RC, LC and entity scores as local proxies; B.5 explicitly says these do not evaluate the published DiscoScore implementation. | The revision chooses the plan's narrower-label alternative; it does not add an official DiscoScore run. Pairwise preferences and reusable response scores have different uses and call budgets. |
| Score choice, sensitivity and practical cost were insufficiently documented. | Added Table 5, B.6 scoring/call-cost measurements, and C.6.5 uniform log-weight sensitivity. Saved report, generated tables and macros have a permanent offline generator. | Weight rescaling is a sensitivity check, not calibration. Local sparse-graph timings do not establish dense-graph scalability or controlled API cost/latency. |

## New analyses from saved graphs

`scripts/arr_review_followup.py` uses the 1,192 test responses and the saved gold plus four
main miner arms. It fixes claims, verdicts, priors and graph topology, and scales each relation's
log penalty by beta in {0.5, 1, 1.5}. Sensitivity scores are enumerated in log space to avoid
precision loss when a transformed weight approaches one. The beta=1 values agree with exact
variable elimination within 1e-10, and every baseline increase/invariance pair decision agrees
with the stored evaluation for both LCS and clause evidence.

| Graph source | LCS increase success at beta=0.5 | beta=1 | beta=1.5 |
|---|---:|---:|---:|
| Gold | 100.0% | 100.0% | 100.0% |
| Graph, GPT-6 | 97.8% | 97.0% | 96.9% |
| Graph, gpt-oss | 83.9% | 83.5% | 84.3% |
| Pair, gpt-oss | 82.4% | 82.6% | 81.5% |
| Pair, Llama | 77.2% | 76.3% | 75.0% |

Uniform scaling leaves clause-evidence rankings unchanged, as its linear formula predicts.
Table 15 also reports changed rise/tie/fall decisions because aggregate rates can hide
offsetting changes. These descriptive checks were not used to choose weights.

Local timings use three calls per graph, retaining each graph's median. Across arms, median
LCS scoring time is 0.056–0.067 ms; median clause scoring is approximately 0.001 ms. The maximum
induced width is four, so these are measurements on small sparse graphs. Table 6 reports
median and 95th-percentile times. B.6 separately reports call budgets (5N graph-mining calls
versus 2M pairwise-judge calls) and descriptive token/elapsed statistics from saved mining
records. The latter include the evaluation wrapper and different backend runs; they are not
a controlled judge latency or monetary comparison.

Reproduce the analysis, with machine-dependent timings written to a new directory:

```sh
.venv/bin/python scripts/arr_review_followup.py --out /private/tmp/coherence-followup-rerun
```

Recreate the published tables and macros from the saved report, without re-timing:

```sh
.venv/bin/python scripts/arr_review_followup.py \
  --render-report docs/arr2027/coherence/review_followup.json \
  --out /private/tmp/coherence-followup-render
```

The report records input hashes, software/platform information and timing settings. Existing
experimental result files and numerical macro files were not changed; the new artifacts are
`review_followup.json`, `numbers_followup.tex`, `tab_weight_sensitivity.tex`, and
`tab_scoring_cost.tex`. The two ladder figures were regenerated with corrected baseline labels
from the same stored evaluation.

## Verification and delivered state

- All seven focused exact small-graph theory checks pass. The larger first-pass verification
  remains documented in the earlier audit; it was not represented as a new independent run.
- New baseline pair decisions and enumeration/variable-elimination agreement were checked
  before producing the sensitivity report. Generated tables/macros reproduce the saved report.
- Both PDFs build successfully: **57 pages** for the main paper with attached appendix and
  **20 pages** for the supplement. The main body still ends on page 9, now at review line 635
  (626 before this pass). The two additional total pages accommodate the new appendix material
  and resulting float placement.
- No undefined references, undefined citations, duplicate labels, overfull boxes or font
  substitution warnings. The existing harmless `h`-to-`ht` float warning remains.
- Inspected the rendered abstract, main results, conclusion, decision/cost/sensitivity/pipeline
  tables, appendix transitions and human-study placeholder. The rebuilt supplement also resolves
  its references to the main document.
- `git diff --check` passes. Sources and PDFs are delivered in the paper directory; no commit
  was made.

The revision resolves incorrect scope and presentation, adds the feasible offline evidence,
and narrows claims where the available experiments cannot establish more. It does not claim
to repair extraction quality, calibrate weights, validate inference relevance, or supply the
pending human results.
