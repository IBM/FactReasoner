# Deeper contradiction-mining experiment — 12 December 2026

**The useful improvement is contextual event interpretation, not a larger candidate
pool.** V2 recovers more labeled contradictions when its contextual findings are
included, especially on ChatProtect. Strict-only detection decreases, and ContraDoc
adds control flags. V2 therefore remains experimental; v1 is still the default.

## What changed

The new verifier records event/attribute alignment, exact source anchors,
reconciliation type and the assumptions needed for a contextual contradiction.
It distinguishes an ordinary compatible reading from a reconciliation that adds
an unmentioned event, time change or shared role. It preserves explicit logical
conflicts separately from `contextual_incompatibility`.

For ChatProtect, the target pair is known, so v2 verifies every pair directly.
For ContraDoc, two complementary searches examine repeated entities/events and
local/within-sentence constraints. The verifier sees source text and proposed spans,
without proposal reasoning or gold annotations. `averify_candidates` also supports
re-verifying the saved v1 candidates to isolate the interpretation change.

The implementation is in
[`incompatibility.py`](../../src/fact_reasoner/lcs/incompatibility.py) and
[`incompatibility_prompts.py`](../../src/fact_reasoner/lcs/incompatibility_prompts.py).
Use `variant="v2", samples=2` for this experimental configuration. Strict graph
export remains the default. Conditional graph export requires
`include_contextual=True` and retains the alignment assumptions in provenance.
This is a model judgment, not a formal proof of the claimed contradiction.

## New-item comparison

Before v2 calls, a seeded manifest fixed 60 previously unrun ChatProtect pairs
(40 positive, 20 control) and 100 ContraDoc documents (50 positive, 50 clean).
ContraDoc excludes every previous pilot/evaluation source group and texts with
five-word-shingle Jaccard similarity at least 0.6 to previously used texts.
ChatProtect has no untouched topics left: these are new pairs on previously seen
topics, **not** a topic-held-out test. Prompts were not changed after inspecting
confirmation predictions.

V1 and a fresh original graph baseline were run on all 160 new items. V2 completed
159; one ContraDoc positive received a provider `content_filter` status and remains
unavailable. The comparisons below use the same completed items. V2 reuses the
fresh graph baseline records; it does not draw another graph-baseline sample.

| Detection unit | Fresh graph miner | Detector v1 | V2 strict only | V2 logical + contextual |
|---|---:|---:|---:|---:|
| ChatProtect positive pair | 15/40 | 23/40 (57.5%) | 17/40 | **28/40 (70.0%)** |
| ChatProtect control pair | 0/20 | 0/20 | 0/20 | **0/20** |
| ContraDoc annotated edit | 12/49 | 18/49 (36.7%) | 10/49 | **21/49 (42.9%)** |
| ContraDoc clean document | 10/50 | 6/50 (12.0%) | 6/50 | **8/50 (16.0%)** |

ChatProtect gains five labeled positives and loses none compared with v1.
ContraDoc gains four and loses one, with two additional control flags. All the
new positive recoveries depend on contextual interpretation. Some previously
accepted v1 findings also move into the explicit contextual category; the decrease
in strict-only counts therefore combines a changed interpretation policy with
model decision differences.

The combined recall gains over v1 are +12.5 percentage points for ChatProtect
and +6.1 points for ContraDoc. Approximate 95% paired cluster-bootstrap intervals
(2,000 replicates) are **0.0 to +26.2 points** and **−2.0 to +14.9 points**.
The small samples do not establish a general improvement. Positive groups number
14 topics for ChatProtect and 47 sources for ContraDoc. Zero observed ChatProtect
control flags is not evidence of zero population error.

V2 flags some conflict in 29/49 positive ContraDoc documents, but only 21/49 findings
touch the annotated edit. It joins the edit to an exactly mapped reference in
13/37 evaluable documents. Reporting 29/49 as annotated-contradiction recovery
would overstate performance. The unavailable positive leaves full planned-sample
combined recovery between 21/50 and 22/50; no outcome is imputed to it.

## What the ablation establishes

The previous v1 evaluation is now development material: it was used to identify
failure modes. On the 273 items completed by all three retrospective arms:

| Detection unit | V1 | V2 verifier, old candidates | Full V2 |
|---|---:|---:|---:|
| ChatProtect positive | 58/126 | 74/126 | 74/126 |
| ChatProtect control | 0/30 | 0/30 | 0/30 |
| ContraDoc positive | 23/58 | 27/58 | 27/58 |
| ContraDoc clean document | 4/59 | 7/59 | 8/59 |

Both v2 columns include logical and contextual findings. The full search increases
ContraDoc candidate coverage from 41/58 to 48/58 positives, but leaves final
recovery at 27/58 and adds a control flag. Direct pair verification has 100%
candidate coverage by construction; this is not a learned retrieval result.
Its aggregate accepted-positive count matches the fixed-candidate arm here.
Separate stochastic verification calls and changed span boundaries mean this is
not a deterministic attribution of every individual decision, but the additional
search produces no net positive-detection gain in this comparison.

This is evidence against spending more on broad candidate expansion as the next
step. It does not establish that retrieval is solved or that extra samples can
never help.

## Concrete failure modes

These are selected exploratory reviews, not independent human adjudication.
Original dataset labels and measured control flags are unchanged.

- **Invented event separation:** v1 treated Buck being happy and unhappy as different
  times, without a source-supported time distinction (`cd-3488771855_1-b`). V2
  preserves both claims and marks the same-period reading as an explicit assumption.
  Similarly, it records a second PhD or second return journey as an added premise
  instead of silently treating that premise as established.
- **New-pair recovery:** lighting installed in 2014 versus 2018
  (`cp-c_c_glm0.75-3857-d1`) is flagged under a same-upgrade assumption. Two dates
  for political career entry are treated similarly (`cp-c_c_glm0.75-3922-d1`).
  These are useful conflict candidates, but the second statement can sometimes
  allow another event; the assumptions must remain visible.
- **Role and plan interpretation:** the new ContraDoc gains include engineering
  versus special education as a planned major (`cd-3489738250_7-b`), different
  writer-director credits (`cd-3503017459_1-b`), a character assuming a death then
  believing the person alive, and a plan to save someone culminating in entombing
  them. Shared credit, changing plans, and changes of mind are logically possible.
  V2 calls these contextual conflicts rather than claiming unconditional negations.
- **Attribution remains a real bug:** `cdn-wiki_train_29438-orig` explicitly reports
  conflicting sports statistics from different sources. V2 calls the counts a
  strict incompatibility, although the two attributed reports can both be true.
  Detecting a disagreement between sources is different from showing that the
  author is simultaneously committed to both underlying counts.
- **Subtotal scope remains a real bug:** new control flag
  `cdn-wiki_train_29157-orig` combines one chart week with a later two-week return
  to number one. The verifier reads the later interval's “total” as a career-wide
  total. The second added flag, `cdn-wiki_train_29190-orig`, contrasts firing and
  resignation accounts, including a legend. Some may be competing accounts in
  the source rather than unacknowledged author commitments.
- **Legitimate compatibility remains:** professions can coexist, studying a subject
  does not fix the degree subject, and a romantic partner may be a spouse. An
  upper bound of 600 million particles per second is not mathematically contradicted
  by a rate of 100. Several benchmark positives rely on stronger pragmatic readings
  or outside knowledge. Forcing all of them into binary logical factors would
  change the construct being evaluated.

## Recommendation

Keep the dedicated incompatibility branch and expose both strict and contextual
findings. For ChatProtect-style pairs, direct verification with explicit event
alignment is a useful experimental operating point. Keep conditional findings out
of the default logical graph. For ContraDoc, retain v1 as the default until the
precision tradeoff is addressed; the two-search expansion is not justified by
this ablation.

The next substantive change should normalize **speaker commitment, event identity,
time scope and quantifier/subtotal scope before comparing values**. In particular,
distinguish an attributed disagreement from two author commitments, and attach
totals to the events or intervals they quantify. Calibration and independent label
review should precede promoting that change. Further tuning must use development
material; the new confirmation sample is now observed.

## Reproduction and validation

The four manifests and run configurations are frozen. `comparison.json` contains
paired counts and intervals; each run's `summary.json` includes its complete and
unavailable items, counts and token usage. `validation.json` records audits of
source hashes, quoted spans, alignment anchors, recomputed metrics and strict
graph contributions. Raw input links, item records and model calls are local and
ignored by Git. All original paper artifacts and v1 experimental results remain
intact.

There were four provider-filtered jobs across the new experiments: one in the
fixed-candidate revisit, two in the full revisit and one in confirmation v2.
They are unavailable, not negatives. No filtered completion was accepted. The
initial v1 unavailable item is also retained in its original manifest and excluded
from the revisit selection.

The confirmation v1 detector used 295 returned completions and 441,541 total
prompt/completion tokens. V2 used 471 completions and 1,051,032 tokens, including
the filtered job and parse retries. The fresh graph comparison adds 160 calls.
The extra cost is another reason to avoid treating larger candidate pools as the
default solution. Token counts are not billed prices; reasoning tokens are already
included in completion tokens.

The 62 focused and pipeline tests passed, including v1 compatibility, v2 cache
separation, exact alignment anchors, direct pair verification, assumption gates,
conditional graph opt-in and fixed-candidate verification. Lint passed.

```sh
.venv/bin/python scripts/prepare_incompatibility_v2.py

.venv/bin/python -u scripts/run_incompatibility.py run --variant v2 \
  --out results/incompatibility_v2_20261212/revisit_fixed_candidates \
  --candidate-source results/incompatibility_v1_20261212 \
  --compare-out results/incompatibility_v1_20261212 --workers 8

.venv/bin/python -u scripts/run_incompatibility.py run --variant v2 --samples 2 \
  --out results/incompatibility_v2_20261212/revisit_v2 \
  --compare-out results/incompatibility_v1_20261212 --workers 8

.venv/bin/python -u scripts/run_incompatibility.py run \
  --out results/incompatibility_v2_20261212/confirmation_v1 --workers 8

.venv/bin/python -u scripts/run_incompatibility.py run --variant v2 --samples 2 \
  --out results/incompatibility_v2_20261212/confirmation_v2 \
  --compare-out results/incompatibility_v2_20261212/confirmation_v1 --workers 12

.venv/bin/python scripts/analyze_incompatibility_v2.py
```

`run` uses the configured model API and resumes successful records. An explicit
rerun attempts failed items again, so preserve the reported artifacts when doing
further research. Use new output directories for changed prompts or settings.
