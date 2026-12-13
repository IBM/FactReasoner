# Evidence-grounded incompatibility detector

`fact_reasoner.lcs.IncompatibilityDetector` searches for claims that cannot jointly
hold in context, including conflicting clauses within one sentence. It complements
the miner of author-drawn discourse relations. Its accepted findings are labeled
`Incompatibility`, with separate provenance; they are not evidence that the author
explicitly drew a `Refutation` relation.

The detector proposes two exact, non-overlapping source quotes, then sends each
candidate to a fresh verification call without the proposer's reasoning. The
verifier resolves the claims in context and assigns a verdict:

| Label | Exported as a logical factor? |
|---|---|
| `logical_incompatibility` | Yes |
| `pragmatic_tension` | No |
| `external_knowledge` | No |
| `compatible` | No |
| `uncertain` | No |
| `contextual_incompatibility` (v2/v3) | Only with explicit `include_contextual=True` |
| `reported_disagreement` (v3) | No, including in the conditional graph |

Every finding, including rejected candidates, retains its quotes, character
offsets, resolved propositions and explanation. Exact grounding checks that the
quotes occur in the input; it does not prove the model's interpretation is correct.
Proposal and verification use separate calls to the same supplied client, so their
errors can remain correlated.

## Usage

Supply a client with `async complete(prompt)` returning `text`, `finish_reason`
and optional `usage`. The existing `locoeval.graph_miner.ChatClient` implements
this interface. The caller owns credentials and client lifetime. Prefer the async
interface when reusing an async HTTP client across multiple documents.

```python
from fact_reasoner.lcs import IncompatibilityDetector

detector = IncompatibilityDetector(
    client,
    model_key="provider/endpoint/model/generation-settings",  # no credentials
    cache_dir="results/my_incompatibility_run/calls",
    samples=1,
)
result = await detector.adetect(document)
pair_result = await detector.adetect_pair(first_claim, second_claim, context=prefix)
print(result.to_json())
conflict_graph = result.to_mining_result(weight=0.72)
```

`model_key` must change when the endpoint, model or generation settings change.
The cache also hashes the complete prompt, stage, detector version and proposal
sample index. Disable provider response caching when requesting multiple samples;
the evaluation script does this for the configured gateway. Multiple samples are
unioned before verification, rather than filtered by majority vote.

In pair mode, one quote must come from each target claim. Context only resolves
references and cannot supply an endpoint. Offsets refer to
`first_claim + "\n\n" + second_claim`. In document mode, offsets refer to the raw
document. The source is never silently truncated. Invalid quotes, malformed or
truncated completions and exhausted retries raise `IncompatibilityError`; they
are never converted into a negative detection. Empty valid candidate lists are
negative detections, with no verifier calls.

`detector.detect(document)` is a synchronous entry point for callers outside an
event loop. For optional pipeline integration, pass
`incompatibility_detector=detector` to `CoherencePipeline`. The findings appear at
`CoherenceResult.incompatibility` and in its JSON. Existing drawn-relation scores
retain their original meaning. `run_from_mining` cannot run the detector because
it has no raw text.

## Graph and score interpretation

`to_mining_result()` creates a separate conflict-only graph over the verifier's
resolved propositions, with flat priors and a declared all-true committed world.
Separate clauses become separate nodes even when their quotes share a sentence.
Identical proposition pairs contribute one factor; all witnesses remain in the
detection result. Each relation records `origin="detected_incompatibility"`, the
source spans, source hash, model, detector version and verifier explanation.

The default 0.72 factor weight is fixed and uncalibrated. It is not a measured
probability that a finding is correct. The exported `MiningResult` includes the
repository's conventional Markov network for API compatibility. The ARR paper's
sign-definite Lambda and clause-evidence readouts must use their corresponding
scorers; the conventional factor table is a different parameterization.

For the paper's additive clause evidence, use the existing implementation:

```python
from fact_reasoner.lcs.variants import clause_evidence

relations = [(r.source_id, r.target_id, r.level1_type, r.probability)
             for r in conflict_graph.relations]
world = {aid: 1 for aid in conflict_graph.atoms}
evidence = clause_evidence(relations, world)
```

At flat priors this is `0.75 * log(1 - weight)` per verified conflict. Empty graphs
have zero clause evidence. This isolates the detected conflict contribution; it
does not establish a total coherence score or justify a verdict-world refutation
credit. Merging these propositions into another graph requires explicit alignment
and duplicate-factor handling.

## Evaluation

### Experimental v3 scope resolution

Set `variant="v3"` to resolve scope before verification. The document proposer is
unchanged from v2; use `samples=2` for both search focuses. Each candidate takes
two independent model calls: a resolver constructs two grounded scope frames,
then a verifier checks those frames against the original text and judges the
conflict. When the verifier finds a material frame error, one resolver repair call
revisits the source using that feedback, followed by independent verification of
the revised frame. A still-invalid frame produces `uncertain`. The complete initial
frame and failed verification remain in `scope_history`; repair never changes the
candidate endpoints. Normal candidates use two calls; repaired ones use four.

Frames retain the event/attribute, speaker and commitment mode, situational time,
and numeric measure, population, period and aggregation. Supporting quotes must
occur verbatim in the text/context, and each frame needs a witness within its
candidate span. Explicit event identity is distinguished from inferred identity;
the latter remains contextual. Separate state times can reconcile different
values, whereas two dates asserted for one departure remain competing attributes.

Reported content is not automatically an author commitment. Conflicting accounts
remain visible through `result.reported_disagreements`, without entering either
graph. Assertions about whether an utterance occurred can still conflict.
Explicit corrections, retractions and different beliefs are compatible when
their scope is verified.

For supported quantities, code compares intervals using exact rational arithmetic,
including open bounds, unit/rate conversions, and subset-minimum versus
whole-maximum constraints. Overlapping ranges, such as “up to 600” and “100”, do
not establish a numeric conflict. A total for one spell does not silently become
a lifetime total. Unsupported units, approximations without defensible bounds,
and unresolved domains remain model-dependent; the arithmetic is conditional on
the extracted frames being faithful.

Every finding's `interpretation` records `scope`, `numeric_check`, `scope_valid`,
`model_verdict`, `verification_assumptions`, and `policy_gates`. The verifier can
record additional exclusivity or alignment assumptions; a conflict depending on
any such assumption stays contextual. This is an auditable interpretation, not a
formal proof of natural-language meaning. V1 remains the default.

The [v3 evaluation](../../../results/incompatibility_v3_20261212/README.md) compares
fixed candidates on development passages and newly selected items. Synthetic
checks are development regressions, not held-out benchmark evidence.

### Experimental v2 interpretation and search

Set `variant="v2"` to use the event/scope verifier. It requires exact alignment
anchors and records whether a conflict depends on an inferred event identity or
exclusivity assumption. `result.incompatibilities` still contains only strict
logical findings; `result.contextual_incompatibilities` exposes the conditional
findings separately. Grounded anchors do not establish that the interpretation is
semantically correct.

For a supplied pair, v2 verifies the pair directly, with no proposal gate. For a
document, `samples=2` performs two complementary searches: repeated entities/events
and local/within-sentence constraints. Further samples repeat those search focuses
with fresh sample slots. The verifier remains independent of proposal reasoning.

```python
detector = IncompatibilityDetector(client, model_key=model_key,
                                   variant="v2", samples=2, cache_dir=cache_dir)
result = await detector.adetect(document)
strict_graph = result.to_mining_result()
# Conditional graph: the caller accepts the recorded alignment assumptions.
conditional_graph = result.to_mining_result(include_contextual=True)
```

`averify_candidates(text, candidates, context=...)` can consume a blind miner's
grounded proposals. It validates offsets and overlap before verification. This
supports a fixed-candidate ablation without rerunning proposal search. When
`pair_ranges` are supplied, endpoints must cross the two target ranges.

V1 remains the default. V2 is an experimental interpretation policy and its
strict-only and combined detection rates must be reported separately. It is not
a drop-in proof that every additional benchmark detection is a logical conflict.
The [v2 experiment directory](../../../results/incompatibility_v2_20261212/)
contains retrospective ablations and frozen new-item comparisons.

### Original v1 comparison

Run the frozen ContraDoc/ChatProtect comparison with:

```sh
.venv/bin/python scripts/run_incompatibility.py prepare
.venv/bin/python -u scripts/run_incompatibility.py run --workers 16
.venv/bin/python scripts/run_incompatibility.py report
```

Only `run` calls the model API. `prepare` retains original labels and source IDs,
removes ChatProtect demonstration rows, merges duplicate factuality metadata and
preserves ContraDoc reference spans. It writes corrected inputs separately from
the paper's data. The model receives only raw text or the unlabeled target pair
and context; gold evidence and labels are used by selection/evaluation only.

The comparison reports proposal coverage, verified annotated-target recovery,
document flags, and a separate reference-endpoint check. An unrelated document
conflict does not count as recovery of the annotated edit. Span matching requires
at least half the shorter span to overlap; this is a localization proxy, not a
semantic adjudication. Reference evaluation uses only exact whitespace-normalized
matches, with trailing sentence punctuation ignored.

The evaluation includes the historical five-sample graph baseline and a fresh
one-sample original graph prompt. The latter uses the same model service during
this run. This controls service timing but does not isolate a single design
change: the detector changes task semantics, representation, prompts and number
of calls. Broader benchmark labels can also disagree with strict logical
incompatibility, especially on ContraDoc.

Results and the frozen manifest are in
[`results/incompatibility_v1_20261212`](../../../results/incompatibility_v1_20261212/).
Raw dataset copies, calls and item records are kept locally and ignored by Git.
