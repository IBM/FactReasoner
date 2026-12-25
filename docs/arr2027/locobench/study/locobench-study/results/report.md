# LoCoBench human validation study: results

Excluded annotators: none; attention-check failures {1: 0, 2: 1, 4: 0, 5: 1}.
Items dropped with fewer than 2 valid readings (prereg 7): {'task1': 0, 'task2': 0}.
Readings of annotator 5 substituted for missing registered readings (D8): {'task1': 56, 'task2': 84}.

**H1** admitted fillers read as intended: 66/70 = 94% [86, 98]; one-sided exact test against 80%: p = 0.00076 (PASS)

| role/kind | read as intended |
|---|---|
| conflict_tt/conflict | 7/7 |
| conflict_tt/none | 7/7 |
| chain_link/support | 6/7 |
| chain_link/none | 7/7 |
| sign_tf/conflict | 6/7 |
| sign_tf/none | 6/7 |
| sign_tf/support | 6/7 |
| control/para1 | 7/7 |
| control/para2 | 7/7 |
| control/para3 | 7/7 |

**H2** declared increases (agree / tie / disagree, one-sided sign test):

| ladder | n | agree | tie | disagree | agree rate | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| all | 72 | 69 | 3 | 0 | 96% [88, 99] | 1.7e-21 | 1.7e-21 |
| CONFLICT | 24 | 21 | 3 | 0 | 88% [69, 96] | 4.8e-07 | 4.8e-07 |
| CHAIN | 24 | 24 | 0 | 0 | 100% [86, 100] | 6e-08 | 1.8e-07 |
| SIGN | 24 | 24 | 0 | 0 | 100% [86, 100] | 6e-08 | 1.8e-07 |

Ladder-clustered (D4): 24 ladders, permutation p = 0.0001; agreement over all pairs 96% [88, 100] (ties = non-agreement); H2 PASS.

**H3** CONTROL pairs judged equal by a majority: 97% [90, 99] of 72; side preference among non-equal judgements: later rung 2, earlier 15 (two-sided p = 0.0023).

**H4** committee vs human verdict on 100 fillers: agreement 73% [64, 81], kappa 0.22; people pass 94% [86, 98] of admitted fillers and fail 23% [12, 41] of rejected ones (reweighted to the population of committee readings: 97% and 28%).

Reliability: Krippendorff alpha, link 0.71 (coupling level 0.83); preference (ordinal) 0.48.

Minutes per annotator and task: {'1/task1': 139.7, '1/task2': 221.5, '2/task1': 71.6, '2/task2': 659.9, '4/task1': 1026.2, '4/task2': 177.5, '5/task1': 175.5, '5/task2': 94.0}

**All raters** (D8, secondary: annotator 5 as a fourth rater where assigned): H1 66/70 (PASS); H2 agree 69/72, permutation p = 0.0001 (PASS); H3 97% [90, 99] (PASS); H4 kappa 0.22; alpha link 0.72, preference 0.50.

**Secondary**: metric direction vs human majority on non-tied increase pairs:

| metric | agree |
|---|---|
| control_claim_count | 0/69 |
| control_length | 36/69 |
| control_markers | 34/69 |
| control_markers_full | 40/69 |
| control_precision | 16/69 |
| discourse_entity_graph | 0/69 |
| discourse_lc | 36/69 |
| discourse_rc | 34/69 |
| gold:lambda | 69/69 |
| graph_gpt6:lambda | 67/69 |
| graph_gptoss:lambda | 56/69 |
| graph_llama:lambda | 5/9 |
| judge_direct@gpt-6-sol | 36/69 |
| judge_direct@gpt-oss-120b | 43/69 |
| judge_geval@gpt-6-sol | 30/69 |
| judge_geval@gpt-oss-120b | 51/69 |
| nli_contradiction | 0/69 |
| pair_gptoss:lambda | 62/69 |
| pair_llama:lambda | 52/69 |
| roscoe_sc | 0/69 |
| roscoe_sc_mean | 0/69 |
