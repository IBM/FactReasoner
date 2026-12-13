# Appendix consolidation audit — 13 December 2026

The appendix was reviewed against the active main paper. Retained material provides a proof, a reproducibility detail, a control or robustness check, or evidence for a stated limitation. Supporting a claim includes documenting where it fails; negative findings were retained.

| Appendix material | Main-paper claim or purpose |
| --- | --- |
| A: worlds, taxonomy, proofs and variants | Section 2's definitions, monotonicity, presentation invariance, decomposition and scope of the guarantees. |
| B: miners, judges, baselines and cost | Reproducing Section 3's comparisons and assessing the practical clause-evidence recommendation. |
| C.1–C.5: LoCoBench and extraction | Figure 2, gold-graph implementation checks, polarity and extraction/weighting limitations; expanded Figures 4–5. |
| C.6–C.7: variants and judges | No established benefit from interaction; the increase/invariance tradeoff and matched comparison protocols. |
| C.8–C.10: verdict errors, priors and non-sequiturs | The verdict-error and inferential-validity limitations. |
| D.1–D.2: ContraDoc and ChatProtect | Figure 3a's distinction between detection and aggregation; added detection improves sensitivity at a cost in alarms. |
| D.3–D.4: SummEval and reordering | Figure 3b–c: discourse coherence is a different construct, and extraction introduces order effects and re-mining noise. |
| D.5–D.6: essays, Webis and Touché | Figure 3d's support-density association, its second-genre check and the failure to detect fallacies. |
| D.7: supplied verdicts and ExpertQA | Verdicts change what scores track, without establishing better factual-error detection or coherence accuracy. |
| E: pending human study | The main paper's disclosure that no completed human logical-coherence validation is available. |

Consolidations made:

- Kept world definitions in A.1 and the complete Voyager example in A.2.1; removed their duplicate walkthrough.
- Removed prose that restated proved properties. Preserved the statements, proofs, counterexamples and limits of the guarantees.
- Kept score-choice guidance in A.6.8 and empirical comparisons in C; replaced repeated numerical recommendations with cross-references.
- Centralized miner settings in B and admission dependencies in C.1. Shortened repeated vendor and score-result lists already shown in figures and tables.
- Removed unused pairwise-miner fallback methods and peripheral SummEval rating dimensions from the active appendix.
- Shortened superseded order-design history and the ContraDoc repair ablation; retained failed-test disclosures, the negative repair outcome and missing-output handling.
- Removed repeated verdict-world previews and the duplicated essay limitations list; retained the caveats alongside the corresponding methods and results.

The Webis “What it shows” paragraph and ExpertQA “Scope of the conclusion” paragraph remain verbatim. Figures 4–5, Tables 12–13 and 16, all three incompatibility policies, graph examples, controls and mathematical content are preserved. Captions retain enough context to be read independently.

Removed peripheral passages are preserved in [the editorial archive](archive/appendix_deduplication_20261213/removed_passages.md). Saved results, numerical macros and plot assets are unchanged. See [validation](appendix_consolidation_validation.json) for the build, preservation checks and final pagination.
