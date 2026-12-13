# Figure 3a: v2 incompatibility augmentation

Full-corpus follow-up using the approved protocol, unchanged v2 prompts and saved GPT-6 five-sample graphs. The user subsequently removed call/token caps; usage remains metered. Original paper files are unchanged.

[Verdict and interpretation](INTERPRETATION.md) · [Comparison figure (PDF)](figure3a_comparison.pdf) · [PNG](figure3a_comparison.png) · [Companion tables](COMPANION.md) · [Evidence audit](EVIDENCE_AUDIT.md)

## Paired score sensitivity

Counts below use the same available pairs across all graph arms. A fall means ΔLCS < −0.01, at the all-true world with flat priors. Controls are consistent ChatProtect sentence additions.

| Population | Paired n | Original falls | + strict falls | + combined falls | Combined difference, 95% clustered interval |
|---|---:|---:|---:|---:|---|
| contradoc positive | 176 | 120 | 130 | 143 | +13.1 pp [+7.6, +19.4] |
| chatprotect positive | 716 | 215 | 352 | 504 | +40.4 pp [+34.8, +45.7] |
| chatprotect control | 113 | 5 | 6 | 6 | +0.9 pp [+0.0, +3.2] |

## Detection and projection

Raw results are v2 span findings. Projected results require an accepted full-sentence check; augmentation retains the original graph's findings too. The table uses matched complete detection/projection items.

| Population | Complete / planned | Original | Raw combined | Projected combined | Augmented combined |
|---|---:|---:|---:|---:|---:|
| chatprotect positive all | 716/716 | 182 | 484 | 484 | 492 |
| chatprotect control all | 113/113 | 0 | 1 | 1 | 1 |
| contradoc positive all | 436/449 | 112 | 197 | 182 | 199 |
| contradoc positive Insert | 176/178 | 96 | 141 | 133 | 143 |
| contradoc positive Replace | 260/271 | 16 | 56 | 49 | 56 |
| contradoc control all | 434/442 | 53 | 74 | 45 | 90 |

## What the comparison means

The primary intervention preserves the paper's sentence nodes, priors, supports and existing conflict weights. New factors have fixed uncalibrated weight 0.72 and separate incompatibility provenance. A pair already connected by contradiction/exclusion gets no duplicate factor. Contextual factors depend on their recorded assumptions.

Augmentation cannot lose an original detected edge. Its union recall is therefore not a standalone measure of detector quality. Inspect detector-only recovery, new control alarms, and replacement arms alongside the paired score change. ContraDoc's pre-insertion document is also augmented, so stronger penalties in both members need not produce a more negative paired difference.

The figure reports per-arm available populations; the table above reports the shared paired population. All failed/filter-blocked calls and exact-inference failures are unavailable, not negative outcomes. Missing-outcome bounds, complete sample sizes, exact ties and changes in Lambda/clause evidence are in comparison.json.

ChatProtect excludes the bogus demonstration pair: 716 positives and 113 controls. ContraDoc contributes 178 insertion pairs to the figure; the 271 replacements are detection-only cases, and the 442 clean documents are document-alarm controls. These full datasets include prior development examples and are not a new held-out test.

## Offline sensitivity and reproducibility

`comparison.json` reports fixed-background ablations, replacement of old conflict factors, weights 0.5/0.72/0.9, prior-use and edit/scope strata, target/reference localization, and source/topic-clustered intervals (2,000 draws, seed 20261216). The historical Figure 3a counts were reproduced exactly before launch in `baseline_validation.json`.

`manifest.json` and `run_config.json` freeze inputs and detection code. `paired_scores.json` and `detection_items.json` record item transitions. `evidence_audit.json` contains all new control flags and a seeded sample of 50 newly recovered positives (or all if fewer), including quoted witnesses and assumptions; this is exploratory review material, not independent human labels.

New API attempts: **3564**. Reported input+output tokens: **7,842,752**. Unknown/interrupted usage retains a conservative reservation in the metering ledger. Cached responses do not count as new calls.

```sh
.venv/bin/python scripts/figure3a_analysis.py baseline
.venv/bin/python scripts/figure3a_analysis.py score
.venv/bin/python scripts/figure3a_analysis.py report
.venv/bin/python scripts/figure3a_analysis.py validate
```

These four commands are offline. The model run is `scripts/run_incompatibility.py run --figure3a --variant v2 --workers 12` with this directory supplied as `--out`. Calls, raw inputs, projection ledgers and individual scored graphs remain local; summaries and figures are separate from the paper's existing artifacts.
