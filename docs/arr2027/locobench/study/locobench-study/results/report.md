# LoCoBench human validation study: results

Excluded annotators: none; attention-check failures {1: 0, 4: 0, 5: 1}.
Items dropped with fewer than 2 valid readings (prereg 7): {'task1': 13, 'task2': 18}.
Readings of annotator 5 substituted for missing registered readings (D8): {'task1': 75, 'task2': 108}.

**H1** admitted fillers read as intended: 55/61 = 90% [80, 95]; one-sided exact test against 80%: p = 0.027 (PASS)

| role/kind | read as intended |
|---|---|
| conflict_tt/conflict | 6/6 |
| conflict_tt/none | 6/6 |
| chain_link/support | 5/6 |
| chain_link/none | 6/6 |
| sign_tf/conflict | 6/6 |
| sign_tf/none | 4/7 |
| sign_tf/support | 5/6 |
| control/para1 | 5/6 |
| control/para2 | 7/7 |
| control/para3 | 5/5 |

**H2** declared increases (agree / tie / disagree, one-sided sign test):

| ladder | n | agree | tie | disagree | agree rate | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| all | 63 | 60 | 3 | 0 | 95% [87, 98] | 8.7e-19 | 8.7e-19 |
| CONFLICT | 21 | 18 | 3 | 0 | 86% [65, 95] | 3.8e-06 | 3.8e-06 |
| CHAIN | 21 | 21 | 0 | 0 | 100% [85, 100] | 4.8e-07 | 1.4e-06 |
| SIGN | 21 | 21 | 0 | 0 | 100% [85, 100] | 4.8e-07 | 1.4e-06 |

Ladder-clustered (D4): 21 ladders, permutation p = 0.0001; agreement over all pairs 95% [86, 100] (ties = non-agreement); H2 PASS.

**H3** CONTROL pairs judged equal by a majority: 86% [75, 92] of 63; side preference among non-equal judgements: later rung 2, earlier 15 (two-sided p = 0.0023).

**H4** committee vs human verdict on 87 fillers: agreement 71% [61, 80], kappa 0.20; people pass 90% [80, 95] of admitted fillers and fail 27% [14, 46] of rejected ones (reweighted to the population of committee readings: 92% and 32%).

Reliability: Krippendorff alpha, link 0.66 (coupling level 0.81); preference (ordinal) 0.48.

Minutes per annotator and task: {'1/task1': 139.7, '1/task2': 221.5, '4/task1': 1026.2, '4/task2': 177.5, '5/task1': 175.5, '5/task2': 94.0}

**All raters** (D8, secondary: annotator 5 as a fourth rater where assigned): H1 55/61 (PASS); H2 agree 60/63, permutation p = 0.0001 (PASS); H3 86% [75, 92] (PASS); H4 kappa 0.20; alpha link 0.66, preference 0.48.

**Secondary**: metric direction vs human majority on non-tied increase pairs:

| metric | agree |
|---|---|
| control_claim_count | 0/60 |
| control_length | 30/60 |
| control_markers | 29/60 |
| control_markers_full | 34/60 |
| control_precision | 14/60 |
| discourse_entity_graph | 0/60 |
| discourse_lc | 31/60 |
| discourse_rc | 30/60 |
| gold:lambda | 60/60 |
| graph_gpt6:lambda | 58/60 |
| graph_gptoss:lambda | 49/60 |
| graph_llama:lambda | 5/9 |
| judge_direct@gpt-6-sol | 31/60 |
| judge_direct@gpt-oss-120b | 37/60 |
| judge_geval@gpt-6-sol | 27/60 |
| judge_geval@gpt-oss-120b | 46/60 |
| nli_contradiction | 0/60 |
| pair_gptoss:lambda | 54/60 |
| pair_llama:lambda | 44/60 |
| roscoe_sc | 0/60 |
| roscoe_sc_mean | 0/60 |
