# Webis-ArgQuality-20, held-out tag `w4`: predictions (written 2026-12-07, before mining)

Plan: `.claude/plans/ext-webis-touche.md` (check W). The pilot is `wpilot`: topic 5, 70 arguments,
692 logical-quality pairs, GPT-6 miner. Frozen settings from the pilot:
- atomizer `gpt-6-sol` with `ARG_RULE` (scripts/arg_lcs.py), the topic as a context line;
- committee verify prompt version `2ddf4db4` (the one allowed revision: generalizations stated as
  fact are factual);
- miners `graph_gpt6` (primary) and `graph_deepseek`;
- baselines: controls, discourse, `judge:gpt-6-sol:geval` and the `webislogic` judge.

Sample: whole topics 4, 6, 18 and 20 (seeded draw excluding topic 5), 230 arguments. Every argument
is kept; the arguments with at least 3 claims are a robustness subset.

Pilot reference (GPT-6, n=70): pair accuracy, words 0.667, LCS (asserted world) 0.637, ceiling
0.698. Length-matched pairs: LCS 0.545 (n=144). Partial ρ of LCS given words: +0.20 [0.00, 0.37].
The verdict world was below the asserted world (0.559).

Predictions, for the primary miner (GPT-6); DeepSeek is reported alongside:
- **W1.** Asserted-world LCS pair accuracy against the logical-quality preferences is above 0.5
  (the CI excludes 0.5), overall and in length-matched pairs (|log(wA/wB)| < 0.2).
- **W2.** The within-topic partial Spearman of asserted-world LCS with the logical BT score given
  words is above 0 (the CI excludes 0).
- **W3.** The verdict world is at least as good as the asserted world. This is weak: it failed on
  the pilot and on ASAP's held-out run. Expected to fail.
- **W4 (secondary).** LCS's partial correlation is higher with logical than with rhetorical
  quality (the CI of the difference excludes 0).

Reported regardless of outcome: every scorer's pair accuracy (all pairs and length-matched), the
conditional-logit slope of LCS given Δlog words, the BT-score ceiling, and the subset with at
least 3 claims.
