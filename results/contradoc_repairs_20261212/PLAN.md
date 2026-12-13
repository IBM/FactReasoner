# ContraDoc repair ablation — frozen before launch

Authorization: the user approved the recommendations in the replacement audit.
The experiment implements that report's four arms on its 870 complete cases:
260 replacements, 176 insertions, 434 clean controls. No aggregate API or token
cap applies, following the user's earlier instruction.

| Arm | Candidate pool | Verification |
|---|---|---|
| v2 | Frozen v2 | Saved v2 decisions |
| verification | Exactly frozen v2 | Literal inventory + independent fidelity/semantic audit |
| proposal | Frozen v2 union one blind repair pass | Saved v2 for old pairs; frozen v2 verifier for new pairs |
| both | Same union as proposal | Same repaired verification as verification, plus repaired verification of new pairs |

New proposal calls receive only document text and existing candidate spans. They
inventory salient predicates, search compound sentences and compare action/role
counterclaims. They receive no verdicts, gold edits, references or labels. Up to
12 new pairs are requested per document; exact duplicates are merged. This is a
candidate-expansion intervention, not a cost-matched replacement of v2 search.

Repaired verification first inventories every substantive predicate in each span,
with literal witnesses and operators, then chooses a cross-target comparison.
An independent call checks fidelity and decides compatibility. It must explain
and ground scope distinctions, and distinguish ordinary compatibility from an
invented event, role or time change. Normalized claims are fixed by the resolver;
the verifier cannot silently replace them. Failed fidelity triggers at most one
semantic re-extraction and independent recheck; persistent failure is uncertain.
Grounding does not by itself prove semantic fidelity.

The model remains azure/gpt-6-sol with provider-default sampling. Frozen v2 calls
retain their 4096-token per-response setting. The more structured repair calls
allow 8192 output tokens per response; this is not an aggregate spending cap.
Concurrency is 24 calls. Exact cached calls are reused with model, prompt and
stage fingerprint checks. Every dispatched attempt, token usage and failure is
recorded. No aggregate stopping budget is introduced. At most three attempts are
allowed for malformed/failed calls; provider-filtered responses are retained and
not resubmitted. Missing arms stay missing, never negative.

The original sentence mapping rules are retained. Both spans must map to distinct
nodes; otherwise the finding remains detection-only. Whole-sentence bridging uses
the corresponding arm's verifier and exact cache reuse. No pragmatic tensions or
reported disagreements enter conflict graphs. Strict and contextual policies are
reported separately. This study does not rescore before/after insertion pairs and
does not claim a Figure 3a change from replacement detections.

Primary measurements are raw target recovery on replacements, reference-localized
recovery where evaluable, new and lost hits versus v2, and document alarms on clean
controls. Insertions are a sensitivity regression check. Also report proposal
coverage, within-node findings, mapping/bridge losses, fidelity repairs, verdict
changes and usage. Primary four-arm rates use a common available population;
per-arm availability and full-population bounds remain visible. Paired intervals
use 2000 source-family bootstrap replicates, seed 20261218.

Review changed positive candidate verdicts, newly accepted positive pairs and new
control alarms against exact source spans and full context. Reviews are exploratory
assistant judgments, not independent human precision estimates. The corpus and
17 reviewed examples informed development, so this is not an untouched held-out
test. Source code, model settings and input hashes are frozen in run_config.json
before API dispatch; new outcomes will not be used to tune these prompts in place.

Reproduction:

```sh
.venv/bin/python scripts/contradoc_repair_experiment.py prepare
.venv/bin/python -u scripts/run_incompatibility.py run --repair-study --workers 24 --out results/contradoc_repairs_20261212
```
