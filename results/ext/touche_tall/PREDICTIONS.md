# Touché 2026 fallacies, held-out tag `tall`: predictions (written 2026-12-07, before mining)

Plan: `.claude/plans/ext-webis-touche.md` (check T). The pilot is `tpilot`: 80 train comments, 5
per (type, label) cell, GPT-6 miner. The pilot comments are excluded here; `tall` is the other 1,091
comments (train and test), with each fallacy type's negatives being comments that resemble it.

Frozen settings from the pilot:
- atomizer `gpt-6-sol` with `ARG_RULE` (scripts/arg_lcs.py), the thread title as a context line;
- committee verify prompt version `2ddf4db4`. This is the one revision allowed by the go/no-go
  rule: before it, 1 of 5 pilot hasty-generalization comments had a claim labelled false (below
  30%); after it, 2 of 5 (3 of 5 with the `struct` input);
- miners `graph_gpt6` (primary) and `graph_deepseek`;
- input `text_raw`, primary; `argument_base` as the secondary input (`touche-talls`);
- baselines: controls, discourse, `judge:gpt-6-sol:geval`, factual precision, and the zero-shot
  `fallacy` judge as an upper reference.

Predictions (unchanged from the plan). AUC = P(a matched negative scores above a fallacious comment),
stratified by type, so 0.5 means no separation:
- **T1.** Hasty generalization, verdict world: AUC > 0.5 (the CI excludes 0.5).
- **T2.** Relevance group (authority, population, natural, tradition, worse problems), verdict world:
  the AUC CI includes 0.5.
- **T3.** Asserted world: the AUC CI includes 0.5 for every group.
- **T4.** False dilemma and slippery slope: verdict-world AUC reported descriptively, no direction.
- **T5.** Where T1 holds, the LCS AUC is at least the factual-precision AUC.

What the pilot suggests (written before mining, so the outcome can be read against it):
- **The T1 mechanism looks absent.** Mined relations on hasty-generalization comments average 1.0,
  and no pilot comment of that type has a violated support (a true premise supporting a false
  claim). The generalization is often implicit.
- **T2 may fail through claim truth rather than relations.** Fallacious relevance comments had more
  false claims than their negatives: precision AUC 0.70 against LCS verdict 0.57 (n = 25 + 25).
- Both point to the reading the plan calls a scope result: LCS adds nothing beyond claim truth on
  fallacies. Whatever the outcome, the paper reports `lcs_verdict − precision` with its CI for
  every group.
