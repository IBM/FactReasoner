# Consolidated natural-text contradiction study

The recommended framing is **“From detected incompatibility to score
sensitivity.”** The existing experiments support one study with a shared
cross-dataset comparison and a subsequent ContraDoc diagnostic ablation. Their
chronology, populations and interventions should remain explicit; they were not
one jointly preregistered factorial experiment.

The central finding is that dedicated incompatibility detection supplies many
constraints missed by general relation mining, substantially improving the
pipeline's sensitivity to inserted contradictions. ContraDoc replacements expose
the remaining difficulty: selecting the intended predicates and resolving their
commitment, event and scope. Broader search and more faithful normalized claims
help particular stages without reliably solving those decisions.

## Shared question and measurements

Ask: **How much does the score's sensitivity to contradictory text depend on
the extraction and representation of incompatibilities?**

Follow the same sequence on both datasets: candidate selection, verification,
mapping to graph nodes, then paired score change. ChatProtect supplies the target
pair with prefix context; ContraDoc requires blind search through a document.
This difference is part of the task design and prevents interpreting the
cross-dataset gap as a controlled effect of document length alone.

Report target recovery separately from any-document alarms. A ContraDoc finding
must touch the annotated edit; reaching an exactly located reference is an
additional localization diagnostic. Neither overlap measure independently
validates the semantic judgment. Report strict and contextual findings
separately. Keep incompatibility provenance distinct from the taxonomy's drawn
Refutation relation.

## Main comparison: frozen graphs plus a dedicated detector

Use the completed original / + strict / + combined graph comparison as the main
experiment. Sentence nodes, priors, supports and existing factors are held fixed
within each saved graph. New edges have the declared weight 0.72 and no duplicate
conflict factors. Both insertion members are scored. The same available pairs
appear in every arm.

| Positive population | Original LCS falls | + strict | + combined | Combined gain, 95% cluster interval |
|---|---:|---:|---:|---:|
| ChatProtect, 716 pairs | 215 (30.0%) | 352 (49.2%) | 504 (70.4%) | +40.4 pp [34.8, 45.7] |
| ContraDoc insertions, 176 pairs | 120 (68.2%) | 130 (73.9%) | 143 (81.3%) | +13.1 pp [7.6, 19.4] |

A fall means change below −0.01 in the all-true world. The mapped target-found
group grows from 182 to 492 ChatProtect pairs and from 96 to 143 ContraDoc
insertion pairs. V2 alone maps 484 and 133 respectively; the augmented graph
retains old detections too. Its union coverage cannot decrease by construction.
Among found cases, ChatProtect still falls on all pairs and ContraDoc on roughly
89–91%. The useful headline is the improvement over **all** positive pairs.

The gain persists when the old-claim background is fixed: falls increase from
183 to 493 on ChatProtect and from 87 to 130 on ContraDoc. The direction also
persists at added-edge weights 0.5, 0.72 and 0.9, although the ContraDoc magnitude
depends on weight. These are robustness analyses of the same saved outputs.

Controls belong alongside the positive results:

- ChatProtect's consistent additions have one target detector alarm in 113
  cases. Their LCS falls increase from 5 to 6; an alarm and a score fall are
  different outcomes.
- ContraDoc's clean-document graph alarms increase from 53/434 to 90/434 under
  combined augmentation (12.2% to 20.7%). These documents provide alarm controls,
  not paired consistent-insertion controls. Control alarms follow benchmark
  labels; semantic false-positive rates require independent adjudication.
- Swapping the old conflict layer for v2 while retaining supports gives 45/434
  clean alarms, 499/716 ChatProtect falls and 136/176 ContraDoc falls. Keep this
  as a secondary analysis: it changes old factors and weights as well as
  extraction, and the apparent alarm reduction versus the original is uncertain.

## Diagnostic follow-up: why ContraDoc replacements remain hard

Keep replacements as a distinct stratum. In the main run, v2 has raw target
findings on 56/260 replacements and mapped findings on 49/260, compared with
141/176 and 133/176 insertions. Replacements were not rescored as insertion pairs.

The initial rejection funnel needed semantic scrutiny: a candidate touching the
edited sentence can still omit the relevant opposing claim. It cannot establish
that every rejected target was a verification error. The approved repair study
therefore separated candidate expansion from literal-inventory/fidelity
verification in four arms.

| Repair arm | Raw replacement hits /244 | Raw insertion hits /168 | Raw clean alarms /412 |
|---|---:|---:|---:|
| Frozen v2 | 53 | 135 | 69 |
| Repaired verification | 37 | 109 | 52 |
| Expanded proposals + v2 verification | 55 | 136 | 70 |
| Both repairs | 37 | 111 | 64 |

These are the repair study's common available cases, not the denominators of
the main experiment. All counts combine strict and contextual judgments. The
study processed 870 documents, with 824 available in every arm; missing arms
remain unavailable rather than negative.

Expanded proposals improve replacement reference coverage from 87 to 107 of
169 reference-evaluable cases, but add only two raw replacement hits. Repaired
verification fixes concrete polarity and predicate omissions while losing 16
replacement hits and 26 insertion hits on net. Thus fidelity checking and
contradiction recognition are separable capabilities. The new verifier should
remain diagnostic, and the proposal expansion optional.

After mapping, proposal expansion adds one replacement and two insertion
documents. Some gains come from fitting spans into existing sentence nodes;
abbreviation breaks at “No.” and “Gov.” are concrete defects. Other remaining
errors concern invented event sequences, reported disagreement, narrative
corrections, explicit exceptions and permission versus actual use. Some
benchmark-positive replacements also admit compatible or pragmatic readings.
Independent evidence review is needed to distinguish detector errors from
differences in the intended construct.

## Recommended paper presentation

Use one natural-text contradiction narrative rather than a sequence of version
comparisons. Refer to v2 in reproducibility details; label the scientific
interventions “dedicated detection,” “expanded proposals” and “fidelity-checked
verification.” Keep the original-miner results visible as the baseline.

The main figure should emphasize all-pair score sensitivity for ChatProtect and
ContraDoc insertions, show strict and combined policies, and place the relevant
controls alongside them. Retain found/missed stratification as an explanatory
readout. The appendix should contain the detection-to-mapping funnel, the
four-arm repair plot, fixed-background/weight checks, availability, and a small
set of grounded failure cases. Revise the current appendix's claim that
replacement interpretation alone is the dominant problem to reflect the mixed
retrieval, fidelity, scope and representation evidence.

Suggested synthesis paragraph:

> Dedicated incompatibility detection increases the fraction of contradictory
> insertions that lower LCS from 30.0% to 70.4% on ChatProtect and from 68.2% to
> 81.3% on ContraDoc. Strict-only detection also improves sensitivity; contextual
> judgments yield larger gains while introducing additional control alarms,
> particularly in ContraDoc. A subsequent ContraDoc ablation improves candidate
> coverage and literal claim preservation, but yields little additional recovery
> from search and substantial losses from the revised verifier. Together these
> results identify semantic extraction and graph representation as important
> limits on end-to-end contradiction sensitivity. They motivate separate
> evaluation of finding a candidate, validating its incompatibility and measuring
> the score's response.

This evidence concerns the pipeline. Adding conflicts is expected to penalize
an all-true graph, and simpler conflict-sensitive scores also benefit from the
new extraction. These results do not establish a unique advantage of LCS over
those scores, validate every contextual factor, or test the fixed-claim
monotonicity theorem through sentence insertion.

## Immediate recommendation and evidence limits

Consolidate the completed results now; another API sweep is unnecessary for this
story. Use the frozen v2 cross-dataset comparison as the main evidence and the
ContraDoc repairs as a clearly subsequent diagnostic experiment. Do not promote
the repaired verifier or extrapolate its results to ChatProtect, where it was
not tested. Do not substitute the repair counts into Figure 3a: those arms have
not had their insertion pairs rescored.

For a later confirmation study, freeze the extraction and acceptance rules,
separate source families/topics from development, and obtain independent
judgments of target incompatibility and new control alarms. Test sentence
boundaries and specific scope mechanisms separately before another end-to-end
run. The current study is exploratory, includes development examples, uses
cached five-sample baselines without matched mining costs, and has same-model
or assistant evidence audits rather than independent human precision estimates.

Evidence sources:

- [Cross-dataset result and interpretation](../../../results/incompatibility_v2_figure3a_20261212/INTERPRETATION.md)
- [Robustness and companion scores](../../../results/incompatibility_v2_figure3a_20261212/COMPANION.md)
- [Replacement audit](../../../results/contradoc_replacement_audit_20261212/README.md)
- [Completed repair ablation](../../../results/contradoc_repairs_20261212/INTERPRETATION.md)
- [Current appendix](appendix_incompatibility.tex)
