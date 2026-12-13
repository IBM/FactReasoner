# ContraDoc repair experiment: verdict

**Keep v2's verifier as the default. Candidate expansion improves coverage but
produces only small detection gains; replacing verification with the literal
inventory and fidelity-check pipeline substantially reduces target recovery.**
The repaired representation fixes concrete normalization defects without solving
the harder event, discourse and permission-scope decisions. The evidence does
not support promoting either repaired-verifier arm as a recall improvement.

The approved four-arm experiment processed all 870 planned documents. The primary
comparison below uses the 824 documents available in every arm: 244 replacements,
168 insertions and 412 clean controls. Positive hits must touch the annotated
edit; clean alarms are any accepted finding. These are benchmark detection
measures, not independently adjudicated semantic recall or precision.

| Arm | Replacement hits /244 | Insertion hits /168 | Clean alarms /412 |
|---|---:|---:|---:|
| Frozen v2 | 53 (21.7%) | 135 (80.4%) | 69 (16.7%) |
| Repaired verification | 37 (15.2%) | 109 (64.9%) | 52 (12.6%) |
| Expanded proposals + v2 verification | 55 (22.5%) | 136 (81.0%) | 70 (17.0%) |
| Both repairs | 37 (15.2%) | 111 (66.1%) | 64 (15.5%) |

Counts combine strict and contextual incompatibility. The
[comparison plot](repair_comparison.pdf) separates these categories; full strict
counts and paired intervals are in [the tables](README.md) and
[machine-readable metrics](comparison.json). Pragmatic tensions and reported
disagreements remain excluded from conflict factors.

![Raw detection comparison](repair_comparison.png)

## What the ablation establishes

Repaired verification loses 18 replacement hits and gains two, a net change of
**−6.6 percentage points** (95% source-cluster bootstrap interval
**[−10.5, −3.1]**). It loses 26 insertion hits without adding any:
**−15.5 points [−21.9, −9.1]**. This is not solely an effect on ambiguous
replacement edits; it also damages the insertion sensitivity check. On clean
controls it removes 29 alarms and adds 12, a net **−4.1 points [−7.0, −1.0]**.
The lower alarm rate is useful, but comes with a substantial loss of detection.

Proposal expansion preserves all old candidate decisions by design. It adds two
raw replacement hits (**+0.8 points [0.0, +2.0]**), one insertion hit
(**+0.6 points [0.0, +1.9]**), and one clean alarm
(**+0.2 points [0.0, +0.7]**). Thus its lack of losses is partly structural,
not evidence of improved verification. Both repairs together recover no more
replacement targets than repaired verification alone and only two more insertion
targets. Their clean-alarm change from v2 is **−1.2 points [−4.4, +2.2]**.

For replacements, the expanded candidate pool grows from **611 to 1,380 pairs**.
Documents with a candidate touching the target rise from **180 to 199 /244**;
among 169 reference-evaluable documents, coverage of both annotated endpoints
rises from **87 to 107**. Accepted reference-localized findings rise only from
**25 to 29** with v2 verification and fall to **17** with repaired verification.
This supports a retrieval improvement, with limited conversion into accepted
contradictions. Annotation overlap is a localization proxy, not proof that the
selected predicates express the intended contradiction.

## Raw detection and graph mapping differ

| Arm | Mapped replacement hits /244 | Mapped insertion hits /168 | Mapped clean alarms /412 |
|---|---:|---:|---:|
| Frozen v2 | 46 | 128 | 42 |
| Repaired verification | 31 | 105 | 34 |
| Expanded proposals + v2 verification | 47 | 130 | 44 |
| Both repairs | 31 | 108 | 38 |

Proposal expansion adds **one mapped replacement and two mapped insertion
documents**. Their mechanisms are different:

- **Central Area Command, `cd-3503017495_3-b`:** v2 already detects expansion
  versus disbandment in the August 1941 reorganisation. A narrower proposed pair
  fits the existing nodes and passes the bridge. The old span crosses an
  abbreviation-induced sentence break at “No.” This is the extra mapped
  replacement hit, not either of the two new raw replacement hits.
- **Walmart, `cd-3489825766_5-b`:** v2 already detects the veto/support edit raw,
  but its endpoint crosses a break at “Gov.” New corporate-opposition versus
  CEO-support pairs map under explicit actor/event alignment assumptions. This
  supplies one mapped insertion gain without a new raw detection.
- **Roster allowance, `cd-3499318677_6-b`:** a blanket 21-player allowance
  conflicts with a 19-player rule allowing 21 in two exceptional cases. This is
  the new raw insertion hit and also maps successfully. The repaired verifier
  reconciles permission exceptions as if they merely described actual use,
  leaving a permission-versus-realization error.

The two new raw replacement hits are less convincing semantic improvements:
“not a real disruption” versus missing chemotherapy depends on evaluative and
attribution scope; “triangle” versus Earth “in the middle” assumes collinearity.
Neither maps. The geometry pair lies within one original node. Better mapping
also propagates two existing raw clean alarms: attributed plea-deal accounts and
the timing of a highway expansion. Mappability does not validate a verdict.

These results **do not establish an improvement to Figure 3a**. The experiment
does not rescore the before/after insertion pairs, and additional conflict edges
alone do not determine LCS changes. ChatProtect was not rerun in this study.

## What improved, and what still fails

The new inventory preserves the anomalous “opposition for gay rights” wording
in the Walmart replacement and retains “Liz thanks them” in the sandwich story.
Both were concrete fidelity problems in the earlier audit. Neither fix creates
a new accepted target finding. In Liz's case the frozen pair still compares
two sandwich episodes, so preserving the omitted predicate does not select the
intended comparison.

The proposer retrieves the saprobic-fungus/living-plants clauses, but both
verifiers reconcile them. The appositional relation may describe one feeding
process rather than two nutrient sources; that scope decision remains unresolved.
The pair would also remain within one graph node.

Other saved decisions still excuse contextual conflicts by positing unmentioned
event sequences or coauthorship, while new control alarms treat an apparent
illness and its later correction as simultaneous facts, or ignore explicit
exceptions to a generalization. Literal predicate preservation alone therefore
does not resolve discourse commitment. The quote “We are not asking for anything.
We are just asking for our families to stay with us” illustrates the opposite
error: a rhetorical clarification becomes a strict contradiction.

There were **4,017 unique repaired candidate verifications**, excluding bridges,
and **70 semantic re-extraction attempts**. The internal checker reported zero
persistent fidelity failures. This is a statement about that checker's output,
not a guarantee of correctness. A separate same-model review covered 337 changed
positive/new-control documents: 328 successful audits covering 759 pairs, plus
nine failed audits with manual assistant follow-up. It still flags material
errors and unsupported judgments. Reviews did not change detection results;
they are exploratory, correlated model/assistant assessments, not independent
human precision estimates. See [review protocol](REVIEW_PROTOCOL.md) and
[case notes](qualitative_review.json).

## Recommended next development steps

1. **Retain the v2 acceptance path.** Keep the repaired verifier available for
   diagnostics rather than replacing the default. Preserve literal inventories
   as evidence, but test a fidelity-only check separately from a wholesale change
   in semantic decision procedure.
2. **Keep candidate expansion optional.** Its broader clause coverage is useful,
   but the small gains do not yet justify calling it a materially better detector.
   Evaluate gains and newly introduced control alarms on new source families
   before promotion; this was not a cost-matched search comparison.
3. **Target scope decisions directly.** Build explicit regression cases for
   permission versus actual use, a correction versus an enduring assertion,
   general rules with stated exceptions, and same-event alignment versus invented
   sequences. Retain separate strict/contextual decisions and do not turn
   narrative tension into logical factors.
4. **Repair sentence boundaries as a separate intervention.** Breaks at “No.”
   and “Gov.” lose otherwise detectable contradictions. A future mapping study
   should freeze detector findings and compare mapping/bridge behavior before
   any LCS evaluation. Internal-clause contradictions additionally require an
   explicit representation decision; silently creating self-edges is unsuitable.

No additional detector experiment or Figure 3a rerun was launched to implement
these follow-up recommendations.

## Availability, reproducibility and cost

The arms were frozen before dispatch using the same `azure/gpt-6-sol` model.
Proposal and verification prompts receive no gold labels, edits or reference
annotations. Separate fidelity-check calls use the same model, not an independent
model. Original v2 prompts and saved decisions remain unchanged. See
[the approved protocol](PLAN.md).

| Population | Planned / v2 | Verification available | Proposal available | Both available | Common |
|---|---:|---:|---:|---:|---:|
| Replacement | 260 | 259 | 247 | 245 | 244 |
| Insertion | 176 | 176 | 168 | 169 | 168 |
| Clean | 434 | 434 | 414 | 413 | 412 |

There are 46 failed stages in 46 documents: 38 proposal stages, four new-pair
repaired verifications, three new-pair v2 verifications and one fixed-pair
repaired verification. Twenty-five failures are provider-filtered responses;
21 are exhausted output-grounding checks. Unavailable arms are not counted as
negative findings. Per-arm counts and worst-case full-population bounds are in
`comparison.json`; they are not substituted for the paired comparison. For
example, even counting the single unavailable verification replacement as a hit
gives at most **41/260**, below v2's **56/260**. Proposal replacement recovery has
a much wider missing-data bound of **55–68/260**.

Paired 95% percentile intervals use 2,000 source-family bootstrap replicates,
seed 20261218, with 162 replacement, 95 insertion and 404 control clusters.
These intervals are descriptive for this corpus and account for source grouping,
not prompt selection or model variability. The corpus and 17 reviewed examples
informed development, so this is not an untouched held-out evaluation.

The primary run made **11,726 API attempts**, with **32,142,244 reported tokens**
(22,325,902 input; 9,816,342 output). One connection interruption was resumed
unchanged from caches; **76 unreturned attempts have unknown provider-side
usage**. Secondary review, including the initial review revision and retries,
adds 437 returned completions and **1,792,203 reported tokens**. Total recorded
input plus output is **33,934,447 tokens**. Reasoning tokens are included in
completion usage and are not added again. No aggregate API or token cap applied.

The 107 targeted tests passed before launch. Final offline validation passed
all 5,929 stage fingerprints, 11,508 cached prompt payload checks, replay of
11,461 successful cached calls, sentence projections/edge witnesses, and final
review coverage. The full validation record, including failures and usage, is
[validation.json](validation.json).
