# Proposed experiment: v2 incompatibilities and Figure 3a

**Status: approved by the user on 12 December 2026; implementation and execution authorized.**
**Completed:** [results and verdict](../../../results/incompatibility_v2_figure3a_20261212/INTERPRETATION.md).
The protocol below was shown before approval. Preflight reproduced every historical
Figure 3a count and mapped all 2,727 graph members without changing their claims.
Legacy punctuation spacing is handled when locating source spans; source text is
never rewritten. **Authorization update:** the user subsequently removed the
API-call and token budget caps ("you dont have to use a token cap or an API cap").
Continue to completion with usage metering. The original estimates and proposed
caps below are retained as protocol history, not an authorization limit. The
4,096-token limit on each completion and concurrency 12 remain model settings.

## Question and interpretation

Does adding v2's verified incompatibilities to the paper's saved graphs increase
annotated-contradiction recovery and the frequency of LCS decreases after a
contradicting sentence is added, and what control-alarm cost accompanies that gain?

Separate three measurements: raw detector recovery, recovery after mapping onto
the original sentence nodes, and the resulting score changes. More edges alone
do not establish better semantic accuracy. An augmentation arm cannot lose an old
detection, so its recall increase must be read alongside detector-only results,
new control alarms and an audit of the added edges.

This is a full-corpus follow-up after development on parts of these datasets,
not a fresh held-out confirmation. Mark previously used versus newly processed
items and report both, without claiming unseen ChatProtect topics.

## 1. Population and data freeze

Use the corrected, versioned inputs already prepared for the detector:

| Population | Size | Use |
|---|---:|---|
| ChatProtect contradictory pairs | 716 | Detection and before/after score changes |
| ChatProtect consistent pairs | 113 | Detection specificity and score-change controls |
| ContraDoc inserted contradictions | 178 | Detection and Figure 3a before/after score changes |
| ContraDoc replacement contradictions | 271 | Detection only; no synthetic insertion comparison |
| ContraDoc clean documents | 442 | Document-level detection/score-level checks; no fabricated insertion pairs |

The paper's ChatProtect count was 717 positives; exclude the identified `demo`
pair and recompute the original baseline on the same 716 real positives. First
reproduce the historical 717-positive figure as an implementation check, then
report the corrected comparison with the changed denominator explained.

ContraDoc uses all 449 positive and 442 clean documents, plus the 178 saved
pre-insertion documents. These 1,069 document memberships contain **1,003 unique
exact texts**, which can share detector calls. Preserve the original before/after
texts, sentence atoms, occurrence indices, family IDs and gold reference spans.
Reuse results by exact text/prompt/model identity, then evaluate each membership
against its own annotation; never copy another membership's gold-dependent metrics.

Freeze a manifest and hashes before execution. Gold labels/evidence are used for
evaluation and construction of the existing insertion pairs, never to direct
ContraDoc proposal search. The later projection stage uses the paper's existing
atom boundaries, including its original segmentation conventions, without marking
which atom is the annotated contradiction.

## 2. Detection protocol and reuse

Use the existing, unchanged **v2** prompts, configured `gpt-6-sol` model, 4,096-token
completion limit and existing exact-grounding validation. No v3 scope resolver.
The current v2 prompt fingerprint is
`8264ae8de89e77b26c7a41d4dad69cd1f4b1633859936a86bca4b229483cb9b1`.

- **ChatProtect:** direct verification of the supplied first/second claim, with
  the prefix as reference context, exactly as in the v2 experiments. This proposes
  an edge only after the second claim exists. Both original graph members are
  scored; the first member receives no new target-pair edge. This is a supplied-pair
  benchmark, not a claim to mine every possible prefix conflict. Freeze all other
  prefix/background relations in each saved graph.
- **ContraDoc:** two complementary blind document searches, union candidates, then
  independently verify each candidate. Apply the same method to both insertion
  members, all replacements and all clean documents. At most 12 proposals per
  search, hence 24 distinct candidates per document before deduplication.
- Preserve every verdict and its exact witnesses. Strict and contextual results
  are separate; contextual assumptions must remain explicit.
- Reuse matching successful v2 calls from the three completed full-v2 runs. Do not
  reuse fixed-v1-candidate ablations as if they were full v2 search results.
- Preserve prior content-filter refusals as unavailable rather than repeatedly
  submitting the same rejected call. Transport/schema retries are bounded and
  separately logged; no error becomes a negative detection.

No new calls to the original graph miner are planned: saved five-sample graphs
provide the fixed background. This isolates the intervention on those graphs;
it is not an equal-cost or contemporaneous head-to-head comparison of two miners.

## 3. Map spans to the original graph without changing its claims

The primary graph comparison keeps the paper's original sentence nodes and priors.
It does **not** append the detector's rephrased propositions as new independent
nodes, which could duplicate content and change LCS through the claim count.

For each accepted finding:

1. Locate its two exact source spans in the existing atom spans, with occurrence
   identity retained. Require each endpoint to map unambiguously into one atom,
   and the two atoms to be distinct.
2. If verification already used these complete endpoint atoms in the same context,
   reuse it. Otherwise, independently re-verify the **complete two atom texts**
   using v2 and the original source context, without the clause proposer's verdict
   or rationale. This checks that incompatibility survives projection from a
   clause onto a sentence. Group identical document/atom pairs before this call.
3. Require both the span and whole-atom checks to accept the conflict. Export a
   strict edge only when both are strict. If either is conditional, export only
   in the contextual arm and retain all necessary assumptions. A rejected bridge
   cannot silently become a logical edge.
4. Keep same-atom, cross-atom-span, ambiguous and failed mappings in the detection
   ledger, but exclude them from the sentence-graph comparison. Report this
   representational loss explicitly. No self-loop or automatic claim splitting.

This projection check can reduce the apparent recall gain. The report will show
raw v2 recovery and graph-integrable recovery separately.

## 4. Graph arms, duplicate handling and weights

| Arm | Graph |
|---|---|
| Original | Saved graph, unchanged |
| Original + v2 strict | Original graph plus eligible strict incompatibilities |
| Original + v2 combined | Original graph plus eligible strict and contextual incompatibilities |

All original support relations, directions, weights, atoms and priors remain
unchanged in these primary arms. New edges have type `Incompatibility`, coupling
`contradiction`, and distinct detector provenance; they are not presented as
author-drawn `Refutation` relations. Only the all-true world is evaluated.

Deduplicate new edges by unordered atom pair. Keep every witness and assumption in
provenance, but add only one factor. If the original graph already has a
contradiction or exclusion on that pair, retain its existing factor(s) and add no
duplicate detector factor or confidence increment. An existing support on the
same pair is not a duplicate conflict and remains unchanged.

Use the previously declared fixed, uncalibrated weight **0.72** for new factors.
Offline sensitivity runs use 0.5 and 0.9; do not select the headline weight based
on results. A strict witness permits inclusion in the strict arm even if another
witness for the same pair is contextual; provenance records this distinction.

Two secondary, zero-extra-call arms replace the original contradiction/exclusion
factors with the eligible v2 strict or combined factors while retaining the
original non-conflict relations. These test whether v2 can improve the conflict
layer itself, rather than merely increasing a union of detections. Their weight
and removal effects must be distinguished from the primary augmentation result.

## 5. Scoring and paired analyses

Use the paper's **sign-definite penalty-only scorer** in `exteval.exact` and the
existing `ext_eval` readouts, not the conventional Markov-network parameterization
attached to the detector's exported `MiningResult`.

- Main readout: LCS at the all-true world, flat priors, `tau=0.01`; exact ties at
  `1e-9`. For each before/after pair and arm report falls, ties and rises, mean and
  median change, and the number crossing the threshold.
- Companion readouts: Lambda and clause evidence, plus the existing independent
  evidence and signed-sum controls. These help distinguish conflict penalties
  from LCS's dependence on the number of claims.
- Compute scores for both members. On ContraDoc the detector can change the
  pre-insertion graph as well, so an insertion's delta need not become more
  negative merely because each augmented document has a lower absolute score.
- Primary comparison retains the two independently mined historical backgrounds.
  Also report a fixed-background insertion ablation: carry each arm's pre-insertion
  graph into the enlarged atom set and add only that arm's post-insertion relations
  incident to the inserted claim. Remove post-insertion changes among old atoms
  from this ablation. Keep it separate from the main Figure 3a result.
- Run a no-op graph round trip and a fixed-universe, conflict-only addition check
  as implementation tests. The latter tests the sign guarantee; it is not an
  empirical success criterion for the full pipeline.
- Record exact-inference complexity and use the existing induced-width limit 22.
  If a graph exceeds it, mark its exact LCS/Lambda unavailable rather than pruning
  edges or silently substituting an approximation. Clause evidence remains
  available. Report paired coverage and missing-outcome bounds.

## 6. Evaluation and criteria fixed before launch

**Detection:** annotated-target recovery, proposal coverage, mapped-edge recovery,
reference-endpoint recovery where exactly evaluable, document alarms, and the
transitions original-only / v2-only / both / neither. Show ContraDoc Insert versus
Replace and scope strata. Separate the detector's own findings from the union's
found/missed status. Recovery remains a span-localization proxy, not proof of a
semantically correct contradiction.

**Main score outcome:** change in the proportion of **all positive insertion
pairs** whose LCS falls by more than 0.01. Conditional found/missed bars are
secondary. On ChatProtect report the corresponding proportion of consistent
controls whose scores fall; separately report their detector alarm rate. They
are different quantities. ContraDoc's 442 clean documents supply document-alarm
controls, not consistent-sentence insertion controls.

Report paired differences and 95% cluster-bootstrap intervals with 2,000 resamples,
fixed seed 20261216, clustering by source document for ContraDoc and topic for
ChatProtect. Report cluster counts and complete-case denominators, plus explicit
unavailable items and bounds. No tuning after inspecting outcomes, no optional
stopping for favorable results, and no automatic relabeling of disputed examples.

Call an outcome an improvement in score sensitivity only if the all-positive
fall rate increases; report any control deterioration alongside it. Claim a clear
paired increase only if its interval excludes zero. Do not call a sensitivity gain
an unqualified overall improvement when alarms also rise. A nearly all-blue
“found” bar alone is not evidence of improvement.

Prepare an exploratory evidence audit of all newly introduced control flags and
50 seeded newly recovered positives (or all if fewer), including their assumptions
and projection decisions. This is a review ledger, not independent human ground
truth or permission to change the benchmark labels.

## 7. Figure and deliverables

Create a **new Figure 3a comparison**, leaving the current paper and its macros
untouched. Show the three primary arms with:

- All contradictory insertion pairs.
- Contradiction found, with both count and recovery percentage.
- Contradiction missed.
- ChatProtect consistent-sentence controls.

Keep falls / within-tau / rises colors consistent with the existing figure. Show
strict and contextual policies explicitly, alongside raw detection and projection
coverage. Replacement arms, weight sensitivity and fixed-background ablations go
in companion tables/figures. Save standalone PDF/PNG figures, machine-readable
counts, paired transitions, exact provenance, a validation report and a concise
interpretation of the tradeoffs in a new experiment directory:
`results/incompatibility_v2_figure3a_20261212/`.

Before model calls, implement and test the pairing, projection, deduplication,
cache guards and scorer wiring locally. Reproduce the saved figure's historical
counts, then freeze the corrected manifests and the complete runner configuration.

## 8. Estimated new calls and proposed budget

The read-only [inventory](../../../results/incompatibility_v2_figure3a_plan_20261212/inventory.json)
found 267 reusable ChatProtect pair results and 290 reusable unique ContraDoc text
results from matching full-v2 runs. Subject to exact prompt/input checks:

- **562 ChatProtect pairs** still need a result.
- **713 unique ContraDoc texts** still need a result, including unresolved prior
  failures. Successful partial calls can also be reused; filtered calls remain
  unavailable rather than receiving repeated attempts.
- Cached ContraDoc runs average 2.13 unique candidates per document. Two proposal
  calls plus that average imply roughly **3,500 new core calls**, before projection
  checks and bounded retries. This is an estimate, not a guaranteed rate on the
  remaining documents.
- Allow approximately **3,500–5,000 total new calls** and **8–12 million input plus
  output tokens**, using observed v2 usage as a guide. Whole-atom projection checks
  are the main remaining uncertainty. Reasoning tokens are already included in
  completion tokens. No monetary estimate is supplied without service pricing.
- Proposed execution cap: **6,000 API attempts or 15 million new input/output
  tokens**, whichever is reached first, with concurrency 12. Check remaining
  allowance before dispatch, conservatively reserve the configured completion
  limit and a prompt-token allowance for in-flight calls, and persist progress on
  stop. Cached usage does not count against the new-call budget. If the remaining
  work cannot fit, report it rather than launching additional calls.
- All score variants, graph arms and figure rendering reuse the same detector
  outputs and add no model calls. No original-miner rerun, judge run or v3 run is
  included in this budget.

**Launch gate satisfied:** the user's “go ahead” authorizes implementation, offline
validation, and the defined v2 run. The subsequent instruction removes aggregate
call/token caps without changing the scientific protocol.
