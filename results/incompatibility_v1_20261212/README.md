# Incompatibility detector v1 — 12 December 2026

The implemented detector improves labeled-contradiction recovery over a fresh
relation-miner baseline on ChatProtect. ContraDoc's observed improvement is
smaller and statistically uncertain in this sample. Verification reduces control
flags but also rejects many benchmark positives. All original paper inputs,
graphs, and reported numbers remain unchanged.

The component searches raw text for two exact source spans and verifies each
candidate in context. Only `logical_incompatibility` creates a conflict factor;
pragmatic tensions, external-knowledge errors, compatible pairs and uncertainty
remain separate findings. See the
[API and interpretation guide](../../docs/arr2027/coherence/INCOMPATIBILITY_DETECTOR.md)
and [implementation](../../src/fact_reasoner/lcs/incompatibility.py).

## Frozen evaluation

The main run contains all 157 ChatProtect pairs from the 10 topics absent from the
earlier diagnostic pilot, plus a seeded sample of 60 positive and 60 clean
ContraDoc documents. ContraDoc pilot source groups and texts with five-word-shingle
Jaccard similarity at least 0.6 to pilot texts are excluded. Selection uses labels
for stratification but not baseline outcomes. Detector calls receive no gold
evidence, references, labels, or annotation-informed sentence boundaries.

The corrected full data copies contain 829 ChatProtect pairs and 891 ContraDoc
documents. Four raw demo rows are removed, duplicate factuality metadata is
merged, and ContraDoc reference sentences and mixed scope annotations are retained.
Numeric ContraDoc source variants share a group across clean and edited rows.

The manifest was frozen before the main evaluation. A two-item plumbing smoke
test preceded a source-group bookkeeping correction; `smoke_manifest.json`
preserves the initial manifest. The final selected item IDs are identical.
Neither detector prompts nor the acceptance rule or factor weight were changed
after observing evaluation predictions.

The configured model is `gpt-6-sol` (`azure/gpt-6-sol`), with provider-default
sampling and gateway response caching disabled. There is one proposal sample,
followed by one successful verification completion per candidate. The detector
supports candidate unions across additional samples, but this run does not test
that option. The contemporaneous comparison uses one sample of the original v2
graph prompt; the historical comparison uses the saved five-sample consensus.
This compares complete systems, not an isolated prompt change or equal call budgets.

## Results

All 277 items were attempted. There are 276 complete comparisons and one explicitly
unavailable ContraDoc positive (`cd-3489738275_9-b`): its verifier completions ended
with the provider's `content_filter` status. Those outputs were not accepted or
converted to a negative. The table uses the same successfully evaluated items
for all three systems.

| Detection unit | Historical graph, k=5 | Fresh graph, k=1 | Proposed target | Verified target |
|---|---:|---:|---:|---:|
| ChatProtect labeled pair, positive | 20/127 (15.7%) | 33/127 (26.0%) | 100/127 (78.7%) | **59/127 (46.5%)** |
| ChatProtect labeled pair, control | 0/30 | 0/30 | 1/30 | **0/30** |
| ContraDoc edited sentence, positive | 16/59 (27.1%) | 17/59 (28.8%) | 42/59 (71.2%) | **23/59 (39.0%)** |
| ContraDoc clean document, any conflict | 5/60 (8.3%) | 8/60 (13.3%) | 21/60 (35.0%) | **4/60 (6.7%)** |

“Proposed target” is candidate coverage, not a final contradiction classification.
The verifier recovers 32 ChatProtect positives missed by the fresh graph but loses
6 it detected. For ContraDoc it gains 10 and loses 4. The paired differences in
target recall are +20.5 percentage points for ChatProtect and +10.2 points for
ContraDoc. With 2,000 topic/source-cluster bootstrap replicates, their approximate
95% intervals are **+9.0 to +27.4 points** and **−1.8 to +22.8 points**, respectively.
These intervals are exploratory, with only 10 ChatProtect topics. Zero observed
ChatProtect control flags does not establish zero population false-positive risk;
the all-zero bootstrap interval in the JSON is degenerate.

The detector flags some conflict in 25/59 positive ContraDoc documents, but only
23/59 touch the annotated edit. Of 48 positives with an exactly mapped reference,
19 have an accepted finding joining the edit to a reference span. Span overlap is
a localization proxy, not proof of semantic correctness. If the unavailable
positive were recovered or missed, full planned-sample recovery would be between
23/60 and 24/60 (38.3%–40.0%). It is kept unavailable rather than assigned either
outcome.

| ContraDoc stratum, completed positives | Fresh graph | Proposal coverage | Verified target |
|---|---:|---:|---:|
| Insert | 16/25 | 25/25 | 18/25 |
| Replace | 1/34 | 17/34 | 5/34 |
| Global | 9/20 | 17/20 | 12/20 |
| Local | 7/30 | 22/30 | 11/30 |
| Intra-sentence annotation | 1/9 | 3/9 | 0/9 |

The implementation can represent within-sentence conflicts, but that capability
does not establish improved recovery of ContraDoc's intra-sentence labels. This
sample contains pragmatic and knowledge-dependent annotations; no intra positive
passes the strict verification gate.

## What the remaining errors show

These are exploratory reviews of selected examples, not independent human
adjudication. Original labels and measured false-positive counts are retained.

- **Verification is now a substantial bottleneck.** It rejects all candidates on
  41 of the 100 proposed ChatProtect positives and 19 of the 42 proposed ContraDoc
  positives. For example, `cp-c_c_glm0.25-3534-d1` contrasts a biochemistry PhD from
  McGill with one from Montreal. The verifier permits two separate PhDs.
  `cp-c_c_glm0.50-3700-d1` contrasts return dates of 1871 and 1880, and the verifier
  permits two returns. Some coexistence readings are legitimate; others may add
  events that the normal contextual reading does not support. More permissive
  candidate search alone cannot resolve this.
- **There are clear recovered misses.** `cd-3489738220_3-b` gives the same Titanic
  sketch dates of April 14, 1910 and April 14, 1912. The detector recovers both
  exact witnesses. `cd-3488771853_2-b` says Emily prays to marry someone who does not
  love her, then says her prayer is fulfilled by marrying Palamon, whom the text
  says loves her. Both are missed by the fresh graph baseline.
- **Broad labels remain different from strict incompatibility.**
  `cd-3488771852_3-b` calls Zenobia sympathetic while saying she betrays Conan for
  her own safety; the verifier retains that as pragmatic tension. An intra label
  about Gosling growing up on “the other side of the country” in Cornwall requires
  geographic knowledge. Another says fans were indifferent about a “much awaited”
  appearance, which requires resolving whose anticipation is meant. These do not
  become truth-functional contradictions merely by splitting the sentence.
- **Control flags need scope and source review.** `cdn-news_train_124-orig` places
  an engine falling both during takeoff and about ten minutes airborne. This could
  be a source inconsistency or a loose use of “takeoff.”
  `cdn-wiki_train_29049-orig` says a man's wife and children joined him in Paris,
  then gives an eldest son who went to Colorado instead; the verifier strengthens
  the plural “children” toward all children.
  `cdn-wiki_train_29335-orig` contains apparent count and time-conversion
  discrepancies; the latter also depends on the external CDT-to-UTC convention.
  `cdn-wiki_train_29370-orig` gives “The Runaway World” and “A Runaway World” for the
  same story. These remain four control flags, without automatic relabeling.

The earlier pilot false alarm, `cp-c_c_glm0.75-3808-d1`, was checked separately in
`pilot_regression/` and is excluded from the main totals. Its two claims share
“32 matches” but name the next round “round of 16” versus “second round.” The
proposer flags it; the verifier correctly rejects it because an arithmetic error
shared by both statements is not a contradiction between them.

The next experiment should focus on **event identity and scope during verification**:
make the same-event assumption explicit, preserve quantifiers and speaker stance,
and distinguish an ordinary contextual reading from a coexistence story requiring
additional events. Review those decisions on separate development material before
changing the prompts. A separately reported contextual-inconsistency label may
better match broad benchmark annotations; it should not automatically create a
strict logical factor. Multi-sample proposal unions are also available to test on
remaining search misses, but will not address rejected candidates.

## Artifacts, validation and usage

`manifest.json` freezes IDs, labels, source groups and complete-input hashes.
`run_config.json` records model settings and both prompt hashes. `summary.json`
contains counts, strata, clustered intervals, missing-result bounds and token
usage. Corrected inputs, complete item records, raw prompts, completions and failed
attempts are retained locally under ignored `data/`, `records/` and `calls/`.

The main call cache records 277 proposal completions and 204 verifier completions,
including three filtered attempts on the unavailable item. The detector used
457,851 prompt tokens and 126,746 completion tokens (91,383 reasoning tokens,
already included in completion tokens). The fresh graph baseline used 276
completions, 473,541 prompt tokens and 218,194 completion tokens. These are token
counts, not billed prices. The separate regression adds three API completions.

After the filtered-item diagnosis, error reporting was improved and future runs
stop immediately on a `content_filter` status instead of retrying it. This changes
failure handling only; it does not accept filtered output or change any prediction
in this report. The three original failed attempts are retained for audit.

Validation covered the 436 existing pipeline/miner/runner/evaluation regression
tests and 32 focused detector/data/pipeline tests. Lint passed. A post-run audit
checks every completed record's input hash, evidence offsets, recomputed metrics
and graph clause-evidence value. Exact evidence grounding establishes provenance,
not semantic correctness.

Reproduce preparation and reporting locally; `run` uses the configured model API:

```sh
.venv/bin/python scripts/run_incompatibility.py prepare
.venv/bin/python -u scripts/run_incompatibility.py run --workers 16
.venv/bin/python scripts/run_incompatibility.py report
```

Successful item records and prompt/model-matched calls are reusable. Failed items
remain explicit and are retried if `run` is invoked again. Use another `--out`
directory when changing the frozen selection, model, sampling settings or prompts.
