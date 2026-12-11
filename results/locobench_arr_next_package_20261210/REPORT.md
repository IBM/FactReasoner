# LoCoBench E4–E6 and X1: completed experiment package

Collection status: **complete**. All 45,000 planned evaluator keys completed on 10 December 2026 at 21:52 UTC (Dublin time). The first analysis completed at 21:52:27; final offline verification and reporting followed on 11 December. No new model calls were needed for verification.

## What the results establish

The LCS advantage over direct ratings persists on the full release with fresh samples, five calls per method and truth-aware integer 0–100 ratings. The advantage concerns the complete graph-extraction/scoring procedure. A simpler signed sum on the same graphs remains competitive with LCS. Exact score stability is still weak, particularly for gpt-oss.

Localizing the supplied text improves ordering descriptively, especially for ratings. These are oracle views that retain the full claim list; they do not show that a deployed evaluator can locate the relevant passages itself. The surface and distance construction arms remain feasibility-limited: no complete matched or distance units were admitted, and only nine decoy pairs were admitted.

## Collection and admission

| Component | Complete population | Successful evaluator calls |
|---|---|---:|
| E6 full release | 1,192 responses, 240 families | 35,760 |
| E5a two local text views | 288 texts, 48 families; full views reuse E6 | 8,640 |
| E4b decoys | 18 texts, 9 pairs | 540 |
| E4b independent repeat | 2 texts, 1 admitted family | 60 |
| **Total** | **Three models; 7,500 graphs and 7,500 ratings per model** | **45,000** |

All 4,500 five-call model/item/repeat groups have both complete graph and rating aggregates. There are no missing fixed-index samples. Failed attempts remain in the call log and resource accounting. Missing-outcome worst/best bounds therefore coincide with observed full-release rates.

| Construction arm | Admitted / planned families | Interpretation |
|---|---:|---|
| E4a matched six-cell ladders | 0 / 48 | No surface-matched ordering estimate |
| E4b stance-preserving decoys | 9 / 48 | Small, selected diagnostic population |
| E5b near/far six-cell units | 0 / 24 | No distance-effect estimate |
| E5a local-view alignment | 48 / 48 | All selected families eligible |

All nine decoy pairs came from the assigned GPT-6.1 generator: two CHAIN, four CONFLICT and three SIGN. No score-driven replacement or post-result gate relaxation was performed. The admitted pilot examples are development diagnostics, not test evidence. Detailed attempt-level attrition is retained in `analysis.json`.

## E6: stronger single-response baseline

Joint pass means that all three responses in an improving family receive the intended strict ordering. Each method uses five fresh calls per response, on 180 improving families (175 distinct questions). Brackets are pointwise 95% question-cluster bootstrap intervals. Differences are in percentage points.

| Model | LCS joint pass (%) | Rating joint pass (%) | LCS minus rating (points) | Signed sum joint pass (%) |
|---|---:|---:|---:|---:|
| GPT-6 | 91.1 [86.7, 95.0] | 62.2 [55.1, 69.3] | +28.9 [+21.1, +36.8] | 92.2 [88.0, 95.8] |
| gpt-oss | 68.9 [62.0, 75.4] | 41.7 [34.7, 48.6] | +27.2 [+17.6, +36.7] | 71.7 [65.1, 78.2] |
| Muse | 90.6 [86.1, 94.7] | 55.0 [47.8, 62.2] | +35.6 [+27.1, +43.9] | 88.9 [84.2, 93.2] |

Paired question-cluster sign-flip tests use the same family-balanced differences, with Holm correction across the nine E6 model/endpoint comparisons (joint pass, ORDER kept and CONTROL kept). All three joint-pass differences remain positive under that correction; exact adjusted values are in `analysis.json`. This does not establish an advantage unique to the LCS formula.

Exact kept is the family-balanced proportion of within-ladder score pairs equal under the fixed relative `1e-10` rule. ORDER has 60 families (58 questions); CONTROL has 236 families (227 questions). These are distinct endpoints from correct ordering.

| Model | ORDER: LCS / rating (%) | CONTROL: LCS / rating (%) |
|---|---:|---:|
| GPT-6 | 54.4 / 3.3 | 52.7 / 2.4 |
| gpt-oss | 3.9 / 1.1 | 3.8 / 2.5 |
| Muse | 28.9 / 8.9 | 37.1 / 4.1 |

High ordering accuracy does not imply exact invariance. Small changes also count as failures under this strict tie rule; this table does not measure their practical magnitude. See [the full-release figure](full_release_comparison.pdf) for intervals.

## E5a: what surrounding prose contributes

Each contrast uses the same 48 complete families. Full views keep released formatting; local views use canonical whitespace. Both methods receive the same question and full claim list, with truth labels supplied to the rating prompt. Negative values below mean that localizing the text improves joint pass.

| Model | Full minus passages: LCS | Full minus passages: rating | Full minus windows: LCS | Full minus windows: rating |
|---|---:|---:|---:|---:|
| GPT-6 | -6.2 [-12.5, +0.0] | -37.5 [-50.0, -25.0] | -2.1 [-8.3, +4.2] | -27.1 [-39.6, -14.6] |
| gpt-oss | -16.7 [-27.1, -6.2] | -27.1 [-39.6, -14.6] | -14.6 [-29.2, +0.0] | -22.9 [-33.3, -12.5] |
| Muse | -12.5 [-18.8, -6.2] | -20.8 [-35.4, -6.2] | -12.5 [-18.8, -6.2] | -10.4 [-22.9, +4.2] |

All 48 families lose words in both local views, so the prespecified nontrivial-view subgroup equals the full panel. Intervals preserve the selected type/domain cells. None of the six primary LCS full-versus-local comparisons passes Holm correction at 0.05. Rating comparisons are descriptive secondary results. Similar rates do not establish equivalence; the supplied claims and oracle passage selection limit any conclusion about context. See [the context figure](context_controls.pdf).

## E4b: admitted decoys

| Model | LCS correct ordering | Rating correct ordering |
|---|---:|---:|
| GPT-6 | 8/9 | 8/9 |
| gpt-oss | 8/9 | 7/9 |
| Muse | 9/9 | 8/9 |

These nine pairs show that some accepted examples can be ordered after preserving stance and the selected surface counts. They cannot establish broad cue robustness or generalization across generators. Only one admitted family belongs to the prespecified repeat panel, so its two-text repeat is an individual diagnostic, not a stable noise estimate. Intervals in [the surface figure](surface_controls.pdf) condition on the observed admitted type/domain cells; tiny cells can give degenerate bootstrap intervals, which are not certainty about population performance. There is no estimate for E4a or E5b.

## Sampling budgets and resources

The first 1, 3 and 5 calls form nested prefixes on the same complete families. Each prefix recomputes graph voting with its own denominator. These are descriptive budget curves, not three independent replications.

| Model | LCS joint pass: 1 / 3 / 5 calls (%) | Rating joint pass: 1 / 3 / 5 calls (%) | Five-call graph / rating tokens (millions) |
|---|---:|---:|---:|
| GPT-6 | 90.0 / 89.4 / 91.1 | 48.3 / 58.3 / 62.2 | 14.46 / 9.49 |
| gpt-oss | 56.1 / 61.7 / 68.9 | 25.6 / 37.8 / 41.7 | 22.16 / 12.76 |
| Muse | 82.8 / 88.9 / 90.6 | 38.3 / 51.1 / 55.0 | 19.37 / 15.05 |

The whole package accounts for **123,158,319 tokens** and **$172.13 gateway dollars**, including construction, validation, probes, failed attempts and conservative allowances where usage is unavailable. CB/RITS prices are unknown, not zero; this is not a total-price quote. No reservations remain in flight, and neither technical ceiling was reached.

Equal call counts do not equalize tokens, price or reasoning effort. The graph procedure uses more accounted tokens in all three models. Requested minimum effort does not mean zero observed reasoning tokens. [Resource curves](resource_curves.pdf) show measured prefixes with pointwise intervals; input/output and reported reasoning-token coverage are retained separately in `analysis.json`.

## X1: inexpensive extraction analysis

X1 covers 11,865 retained saved graphs, keeping historical full-release, E1–E3 fresh core and extension populations separate. It excludes 56 historical records with recorded errors or incomplete sampling. Recomputed LCS matches the trusted reference to at most 8.33e-16. Historical edited/background exact recovery is 99.7%/98.0% for GPT-6, 96.8%/90.0% for gpt-oss, and 63.4%/57.9% for Llama 3.3.

These are agreements with published model-derived annotations, not human accuracy. Unassessed pairs are not false positives. Oracle repairs retain unassessed predictions and jointly change assessed structure and weights, so rescues and new failures are diagnostic rather than causal error attribution. See [the X1 report](extraction/REPORT.md), records, examples and intervals.

## Verification and remaining scope

Final checks compare exact planned and successful request keys, fixed sample indices, prompt hashes, aggregate coverage, score calculations, family denominators, resource totals and protected-file hashes. The final verification record is `final_verification.json`. The offline correction on 11 December restores the prespecified type/domain stratification for E4/E5 intervals and aligns formal tests with the reported family-balanced estimand. Original automatic analysis is retained in `analysis_before_final_verification_20261211/`; raw calls, admission, prompts and frozen construction files are unchanged.

The strongest supported addition is the full-release fine-rating comparison. Exact invariance remains weak, and broad surface/generator/distance robustness remains unresolved. The main paper and appendix have not yet incorporated this package. The human study remains pending, and its placeholders and materials are unchanged.
