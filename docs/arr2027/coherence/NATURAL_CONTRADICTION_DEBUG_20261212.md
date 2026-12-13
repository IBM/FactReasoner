The strongest next step is a dedicated, evidence-grounded incompatibility detector, evaluated separately from the paper's extractor of drawn relations. A first diagnostic pilot improves annotated-contradiction recovery on both datasets. The main problems are the extraction task, sentence granularity, consensus filtering, and the breadth of the dataset labels; the cached graph parser and consensus implementation reproduce correctly.

This note follows the main paper, its framework/mining/natural-text appendices and supplementary paired ContraDoc analysis. It also checks the original [ContraDoc paper](https://aclanthology.org/2024.naacl-long.362/) and the [ChatProtect release](https://github.com/eth-sri/ChatProtect). The existing paper, data exports, mined graphs, and published numbers have not been changed.

The framework scores agreement between a graph's truth-functional constraints and a committed world. Its monotonicity theorem fixes the claims, world and background graph. Both natural-text insertion experiments change the claims and independently re-mine the background. Their end-to-end score changes therefore mix detection, new supporting relations, background extraction changes, and LCS's dependence on the claim-set prior. The paper already acknowledges this. Clause evidence or Lambda avoids the unlinked-claim effect, but neither can recover a missing contradiction.

**What the saved outputs establish.** The audit checked 3,442 relevant graphs and their 17,210 prompt-matched samples, covering both miners, all ChatProtect pairs, and ContraDoc positives and clean documents. Every sample finishes normally, and reconstructing consensus from the saved responses reproduces every saved graph's endpoints and couplings. No missing-sample or vote-reconstruction discrepancy explains the low recall. This verifies the extraction records; it is not an independent revalidation of all scoring mathematics.

| GPT-6 detection | Original consensus | Any sample proposes a conflict |
|---|---:|---:|
| ChatProtect annotated pair, positive | 182/717 (25.4%) | 339/717 (47.3%) |
| ChatProtect annotated pair, control | 0/113 | 0/113 |
| ContraDoc edited sentence, positive | 113/449 (25.2%) | 148/449 (33.0%) |
| ContraDoc clean document, any conflict | 54/442 (12.2%) | 82/442 (18.6%) |

These thresholds are retrospective diagnostics, not calibrated operating points. Zero observed control errors does not establish zero population error. The comparison also uses different detection units across datasets: a specified pair on ChatProtect, an edge incident to the edited sentence on ContraDoc, and any edge on clean ContraDoc documents.

The 535 missed ChatProtect positives split into 157 with one or two contradiction votes and 378 with none. All 157 weak-vote cases are discarded by majority filtering. This makes their union useful as a candidate pool for a separate verifier. For ContraDoc, the recall/false-alarm tradeoff is much less attractive. The weaker gpt-oss miner finds 15/717 ChatProtect positives and 31/449 ContraDoc positives; accepting any sample gives 90/717 and 80/449, alongside 1/113 and 129/442 control flags.

**The prompt asks a different question from the datasets.** `PROMPT_GRAPH_V2` requests only relations the response itself draws and defines Refutation as an asserted incompatibility. Merely juxtaposing two incompatible descriptions does not meet that definition. The successful natural-text extractions already depart from the specified semantics by labeling such pairs Refutation. Consequently, requiring that prompt to achieve high contradiction recall is partly asking it to violate its instructions. A new incompatibility edge should carry its own provenance and should not silently become evidence of an explicitly drawn refutation, especially at the verdict world.

**ContraDoc needs finer spans and a broader label analysis.** GPT-6 finds 97/178 insertions but only 16/271 replacements. By scope, the nonexclusive counts are 66/156 global, 45/220 local and 2/74 intra; one document has both global and intra labels. The old evaluator treats that mixed scope as a separate string category, accounting for the paper's 155 global and 73 intra denominators.

An internal contradiction cannot be represented by an edge between two distinct sentence nodes. However, the intra category is not a clean measure of this structural limitation. ContraDoc Table 1 explicitly includes factual contradictions requiring external knowledge, causal mismatches, and emotional/attitudinal inconsistencies. Examples such as supporting a law while warning about its consequences are compatible under some readings. Splitting sentences cannot by itself convert every such annotation into a truth-functional contradiction.

The raw release also contains `ref sentences` on 377 positives. The current adapter discards this field. Exact whitespace-normalized matching locates at least one reference on 359 documents. On this subset, the paper's incident-edge criterion counts 106 detections; requiring an edge to a mapped reference counts 104. In 39 cases all mapped reference atoms are the edited atom itself, directly exposing the sentence-node limitation. Reference matching is an endpoint check, not proof that an extracted incompatibility is semantically valid; the remaining references need span adjudication rather than an optimistic fuzzy match.

**There are concrete ChatProtect data issues.** The 957 raw pairs become 830 distinct `(prefix, s, s')` triples; duplicate contradiction labels agree. But:

- Four raw demonstration rows contain exactly `demo`, `demo`, `demo`, with label `strong`. Deduplication leaves one bogus positive, `cp-c_c_glm0.00-3416-d1`. Excluding it would leave 716 positives and 113 controls.
- Keeping the first duplicate loses the recorded false-side label for the pair retained as `cp-c_c_glm0.00-3353`. Later verifiable copies, IDs 15733 and 15734, both record `nonfactual="1"`. Metadata should be merged across duplicates with conflicts explicitly checked.
- Some genuine-looking rows merit label review. `cp-c_c_glm0.25-3471` contrasts an ancient trade route that “ran through the area” with one that “runs through it”; these are not necessarily contradictory. `cp-c_c_glm0.00-3254` repeats that two teams received semifinal byes. These are annotation concerns, not grounds to automatically relabel the entire missed subset.

**The new pilot.** A frozen, seeded manifest contains 80 items: 48 ChatProtect pairs (12 each from controls, baseline-found positives, weak-vote misses, and zero-vote misses) and 32 ContraDoc documents (four positives per available edit/scope stratum, plus 12 clean documents). It deliberately over-represents diagnostic strata. Its pooled rates are not estimates of full-dataset performance.

The pilot uses the configured `gpt-6-sol` model, one successful completion per task, and requires exact quoted witnesses. The blind document task receives only the response text: no gold evidence, labels, reference sentences, or annotation-informed sentence boundaries. ChatProtect also gets a pair task with prefix context. A separate ContraDoc oracle task reveals the edited sentence to distinguish search difficulty from interpretation difficulty. It is not a deployable detection result.

| Diagnostic sample | Saved graph miner | Blind document detector | Focused detector |
|---|---:|---:|---:|
| ChatProtect positives | 12/36 | 28/36 | 28/36, supplied pair |
| ChatProtect controls | 0/12 | 1/12 on target pair | 1/12 on target pair |
| ContraDoc positives | 5/20 | 11/20 | 11/20, gold-target oracle |
| ContraDoc clean documents | 3/12 | 0/12 | Not run |

All 148 jobs completed, with no ungrounded quoted findings. The calls used 110,285 input tokens and 33,465 completion tokens, including 24,859 reasoning tokens. Quotation grounding verifies source provenance, not the validity of the claimed contradiction.

On ChatProtect, both new tasks recover all 12 baseline-found examples and all 12 weak-vote misses, plus 4/12 zero-vote misses. Their target decisions coincide in this sample: explicitly supplying the pair adds no observed benefit over the dedicated document prompt on these short inputs. The false alarm, `cp-c_c_glm0.75-3808`, is informative: both sentences share “32 matches,” but say the winners advance to “the round of 16” versus “the second round.” The detector's objection concerns arithmetic within a shared claim, which does not establish a contradiction between the two versions. A witness verifier should explicitly check that the disagreement crosses the two claims.

ContraDoc document recovery by stratum is 3/4 Insert-global, 3/4 Insert-local, 3/4 Replace-global, 1/4 Replace-intra, and 1/4 Replace-local. The oracle gains one intra example but loses one local insertion, leaving the same total. Blind document detection flags 15/20 positive documents for some conflict, but only 11/20 findings touch the annotated evidence. Reporting 15/20 as annotated contradiction recall would overstate the result.

Two recovered misses illustrate the improvement: the Victoria Aces finishing first at 17–7 versus second at 15–9 (`cd-3499318677_3-b`), and Felix the cat being found shortly after arrival versus still missing a week later (`cd-3489738270_2-b`). Both get no saved target contradiction edge but yield grounded witnesses under the new task.

The pilot is exploratory, uses small dependent samples, and compares fresh calls against historical cached baselines. It changes prompt semantics, input representation, output format and sample count together; model service drift is another possible confound. It supports a larger controlled comparison, not a claim that a prompt change alone caused a particular improvement.

**Recommended next experiment.** Preserve the drawn-relation miner for the paper's original construct and add an independently evaluated incompatibility detector:

1. Build a versioned data revision excluding the demo, merging duplicate verdict metadata and retaining ContraDoc reference spans. Preserve source IDs, original labels and a label-review ledger.
2. For ChatProtect, start with direct pair-and-context detection and exact witnesses. Compare it contemporaneously with the original graph prompt, and with union-of-five candidates followed by an independent pair verifier. Tune on separate topics and retain all held-out negative controls.
3. For ContraDoc, search the entire document for incompatible spans, including within a sentence. If cost requires retrieval, combine same-entity/attribute candidates with nearby clauses and document-wide retrieval; a short window alone misses global contradictions. Measure candidate recall separately from verifier accuracy. Use annotated evidence only in a separately labeled oracle.
4. Separate strict incompatibility, contextual/pragmatic inconsistency and external-knowledge errors. Broad benchmark agreement is useful, but these categories cannot all be inserted into a truth-functional graph under the same interpretation.
5. Evaluate detection before aggregation: annotated-pair/reference recovery, document false alarms, source/topic-clustered intervals, and independent review of disputed positives and negatives. For score effects, hold the common background graph fixed and add only relations involving the new claim; report this beside complete re-mining. Use Lambda/clause evidence for changing-claim comparisons and keep verdict-world refutation claims separate.

Reproduction is in [the diagnostic script](../../../scripts/ext_contradiction_debug.py). Run `audit`, then `prepare`, then `run --workers 8`, then `summarize`. `audit`, `prepare` and `summarize` are local; `run` uses the configured model API and resumes by prompt/model hash. The frozen manifest and summaries are in [the results directory](../../../results/ext_contradiction_debug_20261212/). Item-level audit rows, prompts and raw completions are retained locally and ignored by Git. Eight focused tests check label leakage, witness grounding, localization, within-sentence witnesses, and mixed-scope parsing.
