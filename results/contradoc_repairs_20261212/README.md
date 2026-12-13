# ContraDoc repair comparison

Status: run finished.

See the [final interpretation and recommendations](INTERPRETATION.md) for the
verdict, mapped gains, qualitative evidence, limitations and validation.

Counts use the same available documents in all four arms within each table.
Positive hits touch the annotated edit; clean hits are document alarms.

Strict and contextual findings are kept separate. These are detection results, not LCS changes.

## Raw detections

| Population | Common n | Arm | Strict | Combined | New / lost combined vs v2 | Difference, 95% clustered interval |
|---|---:|---|---:|---:|---:|---|
| Replace | 244 | v2 | 20 | 53 | 0 / 0 | +0.0 pp [+0.0, +0.0] |
| Replace | 244 | verification | 15 | 37 | 2 / 18 | -6.6 pp [-10.5, -3.1] |
| Replace | 244 | proposal | 25 | 55 | 2 / 0 | +0.8 pp [+0.0, +2.0] |
| Replace | 244 | both | 16 | 37 | 2 / 18 | -6.6 pp [-10.5, -3.1] |
| Insert | 168 | v2 | 103 | 135 | 0 / 0 | +0.0 pp [+0.0, +0.0] |
| Insert | 168 | verification | 93 | 109 | 0 / 26 | -15.5 pp [-21.9, -9.1] |
| Insert | 168 | proposal | 105 | 136 | 1 / 0 | +0.6 pp [+0.0, +1.9] |
| Insert | 168 | both | 93 | 111 | 0 / 24 | -14.3 pp [-20.5, -8.3] |
| Clean | 412 | v2 | 35 | 69 | 0 / 0 | +0.0 pp [+0.0, +0.0] |
| Clean | 412 | verification | 23 | 52 | 12 / 29 | -4.1 pp [-7.0, -1.0] |
| Clean | 412 | proposal | 37 | 70 | 1 / 0 | +0.2 pp [+0.0, +0.7] |
| Clean | 412 | both | 29 | 64 | 22 / 27 | -1.2 pp [-4.4, +2.2] |

## Mapped detections

| Population | Common n | Arm | Strict | Combined | New / lost combined vs v2 | Difference, 95% clustered interval |
|---|---:|---|---:|---:|---:|---|
| Replace | 244 | v2 | 15 | 46 | 0 / 0 | +0.0 pp [+0.0, +0.0] |
| Replace | 244 | verification | 12 | 31 | 2 / 17 | -6.1 pp [-9.7, -2.9] |
| Replace | 244 | proposal | 19 | 47 | 1 / 0 | +0.4 pp [+0.0, +1.3] |
| Replace | 244 | both | 12 | 31 | 2 / 17 | -6.1 pp [-9.7, -2.9] |
| Insert | 168 | v2 | 99 | 128 | 0 / 0 | +0.0 pp [+0.0, +0.0] |
| Insert | 168 | verification | 88 | 105 | 1 / 24 | -13.7 pp [-20.1, -7.3] |
| Insert | 168 | proposal | 101 | 130 | 2 / 0 | +1.2 pp [+0.0, +2.9] |
| Insert | 168 | both | 88 | 108 | 2 / 22 | -11.9 pp [-18.4, -5.7] |
| Clean | 412 | v2 | 23 | 42 | 0 / 0 | +0.0 pp [+0.0, +0.0] |
| Clean | 412 | verification | 16 | 34 | 12 / 20 | -1.9 pp [-4.6, +0.7] |
| Clean | 412 | proposal | 25 | 44 | 2 / 0 | +0.5 pp [+0.0, +1.2] |
| Clean | 412 | both | 18 | 38 | 15 / 19 | -1.0 pp [-3.7, +1.7] |

## Availability and provenance

Planned: 870. Raw availability by population:

```json
{
  "Replace": {
    "v2": 260,
    "verification": 259,
    "proposal": 247,
    "both": 245
  },
  "Insert": {
    "v2": 176,
    "verification": 176,
    "proposal": 168,
    "both": 169
  },
  "Clean": {
    "v2": 434,
    "verification": 434,
    "proposal": 414,
    "both": 413
  }
}
```

Evidence review ledger: 337 documents, including 32 newly alerted controls.
The ledger is not an independent semantic adjudication. Full source text and all decisions are retained.

See [protocol](PLAN.md), [metrics](comparison.json), [item results](analysis_items.json), and [review ledger](evidence_review.json).

Fidelity checks: {"unique_repaired_verifications": 4017, "semantic_repairs": 70, "persistent_fidelity_failures": 0}.

Usage: {"attempts": 11726, "returned": 11650, "errors": {"APIConnectionError": 75}, "prompt_tokens": 22325902, "completion_tokens": 9816342, "reasoning_tokens": 5572014, "inflight": {}, "no_aggregate_caps": true}.
