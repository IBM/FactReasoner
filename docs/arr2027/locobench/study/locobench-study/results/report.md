# LoCoBench human validation study: results

Excluded annotators: none; attention-check failures {1: 0, 2: 1, 3: 0, 4: 0, 5: 1}.
Items dropped with fewer than 2 valid readings (prereg 7): {'task1': 0, 'task2': 0}.
Readings of annotator 5 substituted for missing registered readings (D8): {'task1': 0, 'task2': 0}.

**H1** admitted fillers read as intended: 69/70 = 99% [92, 100]; one-sided exact test against 80%: p = 3e-06 (PASS)

| role/kind | read as intended |
|---|---|
| conflict_tt/conflict | 7/7 |
| conflict_tt/none | 7/7 |
| chain_link/support | 7/7 |
| chain_link/none | 7/7 |
| sign_tf/conflict | 7/7 |
| sign_tf/none | 7/7 |
| sign_tf/support | 6/7 |
| control/para1 | 7/7 |
| control/para2 | 7/7 |
| control/para3 | 7/7 |

**H2** declared increases (agree / tie / disagree, one-sided sign test):

| ladder | n | agree | tie | disagree | agree rate | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| all | 72 | 71 | 1 | 0 | 99% [93, 100] | 4.2e-22 | 4.2e-22 |
| CONFLICT | 24 | 23 | 1 | 0 | 96% [80, 99] | 1.2e-07 | 1.8e-07 |
| CHAIN | 24 | 24 | 0 | 0 | 100% [86, 100] | 6e-08 | 1.8e-07 |
| SIGN | 24 | 24 | 0 | 0 | 100% [86, 100] | 6e-08 | 1.8e-07 |

Ladder-clustered (D4): 24 ladders, permutation p = 0.0001; agreement over all pairs 99% [96, 100] (ties = non-agreement); H2 PASS.

**H3** CONTROL pairs judged equal by a majority: 100% [95, 100] of 72; side preference among non-equal judgements: later rung 2, earlier 7 (two-sided p = 0.18).

**H4** committee vs human verdict on 100 fillers: agreement 78% [69, 85], kappa 0.35; people pass 99% [92, 100] of admitted fillers and fail 30% [17, 48] of rejected ones (reweighted to the population of committee readings: 99% and 36%).

Reliability: Krippendorff alpha, link 0.72 (coupling level 0.83); preference (ordinal) 0.37.

Minutes per annotator and task: {'1/task1': 139.7, '1/task2': 221.5, '2/task1': 71.6, '2/task2': 659.9, '3/task1': 0.0, '3/task2': 0.0, '4/task1': 1026.2, '4/task2': 177.5, '5/task1': 175.5, '5/task2': 94.0}

**All raters** (D8, secondary: annotator 5 as a fourth rater where assigned): H1 69/70 (PASS); H2 agree 71/72, permutation p = 0.0001 (PASS); H3 99% [93, 100] (PASS); H4 kappa 0.32; alpha link 0.77, preference 0.48.

**Secondary**: metric direction vs human majority on non-tied increase pairs:

| metric | agree |
|---|---|
| control_claim_count | 0/71 |
| control_length | 36/71 |
| control_markers | 36/71 |
| control_markers_full | 42/71 |
| control_precision | 16/71 |
| discourse_entity_graph | 0/71 |
| discourse_lc | 38/71 |
| discourse_rc | 36/71 |
| gold:lambda | 71/71 |
| graph_gpt6:lambda | 69/71 |
| graph_gptoss:lambda | 58/71 |
| graph_llama:lambda | 5/9 |
| judge_direct@gpt-6-sol | 38/71 |
| judge_direct@gpt-oss-120b | 45/71 |
| judge_geval@gpt-6-sol | 32/71 |
| judge_geval@gpt-oss-120b | 53/71 |
| nli_contradiction | 0/71 |
| pair_gptoss:lambda | 64/71 |
| pair_llama:lambda | 54/71 |
| roscoe_sc | 0/71 |
| roscoe_sc_mean | 0/71 |
