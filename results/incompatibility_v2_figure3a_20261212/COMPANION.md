# Companion analyses

All comparisons use the frozen detector outputs. These analyses add no API calls. Strict accepts logical incompatibilities; combined also accepts explicitly conditional ones.

## Detector-only recovery and control alarms

The matched denominator includes successful detection and projection. Raw findings can be lost when both clauses belong to one sentence, a span crosses sentences, or full-sentence verification rejects the conflict. Positive counts are target-localization proxies; control counts are document/pair alarms, not measured semantic error rates.

| Population | Matched n | Original | Raw strict | Raw combined | Mapped strict | Mapped combined |
|---|---:|---:|---:|---:|---:|---:|
| chatprotect:positive:all | 716 | 182/716 (25.4%) | 289/716 (40.4%) | 484/716 (67.6%) | 289/716 (40.4%) | 484/716 (67.6%) |
| chatprotect:positive:previously_used | 233 | 51/233 (21.9%) | 84/233 (36.1%) | 154/233 (66.1%) | 84/233 (36.1%) | 154/233 (66.1%) |
| chatprotect:positive:newly_processed | 483 | 131/483 (27.1%) | 205/483 (42.4%) | 330/483 (68.3%) | 205/483 (42.4%) | 330/483 (68.3%) |
| chatprotect:control:all | 113 | 0/113 (0.0%) | 1/113 (0.9%) | 1/113 (0.9%) | 1/113 (0.9%) | 1/113 (0.9%) |
| chatprotect:control:previously_used | 82 | 0/82 (0.0%) | 1/82 (1.2%) | 1/82 (1.2%) | 1/82 (1.2%) | 1/82 (1.2%) |
| chatprotect:control:newly_processed | 31 | 0/31 (0.0%) | 0/31 (0.0%) | 0/31 (0.0%) | 0/31 (0.0%) | 0/31 (0.0%) |
| contradoc:positive:all | 436 | 112/436 (25.7%) | 131/436 (30.0%) | 197/436 (45.2%) | 121/436 (27.8%) | 182/436 (41.7%) |
| contradoc:positive:previously_used | 163 | 40/163 (24.5%) | 42/163 (25.8%) | 74/163 (45.4%) | 41/163 (25.2%) | 70/163 (42.9%) |
| contradoc:positive:newly_processed | 273 | 72/273 (26.4%) | 89/273 (32.6%) | 123/273 (45.1%) | 80/273 (29.3%) | 112/273 (41.0%) |
| contradoc:positive:Insert | 176 | 96/176 (54.5%) | 109/176 (61.9%) | 141/176 (80.1%) | 104/176 (59.1%) | 133/176 (75.6%) |
| contradoc:positive:Replace | 260 | 16/260 (6.2%) | 22/260 (8.5%) | 56/260 (21.5%) | 17/260 (6.5%) | 49/260 (18.8%) |
| contradoc:control:all | 434 | 53/434 (12.2%) | 36/434 (8.3%) | 74/434 (17.1%) | 23/434 (5.3%) | 45/434 (10.4%) |
| contradoc:control:previously_used | 158 | 22/158 (13.9%) | 14/158 (8.9%) | 26/158 (16.5%) | 8/158 (5.1%) | 15/158 (9.5%) |
| contradoc:control:newly_processed | 276 | 31/276 (11.2%) | 22/276 (8.0%) | 48/276 (17.4%) | 15/276 (5.4%) | 30/276 (10.9%) |

### Mapping outcomes

These are finding counts on evaluated after/clean members, not counts of unique documents; the same exact text may have multiple annotation memberships.

| Outcome | Findings |
|---|---:|
| accepted | 889 |
| bridge_rejected | 20 |
| same_atom | 18 |
| unmapped_or_cross_atom | 89 |

## Paired changes, all arms

All rows use the common available pairs across the five arms for the specified population/design/weight. Intervals at the declared main weight 0.72 resample source documents or topics, not individual pairs. Replacement removes original conflict factors, including their old weights, and retains support factors.

| Design | Population | Weight | Arm | n | Clusters | Falls | Ties | Rises | Difference from original, 95% interval |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| independent_background | chatprotect positive | 0.72 | original | 716 | 30 | 215 | 413 | 88 | +0.0 pp [+0.0, +0.0] |
| independent_background | chatprotect positive | 0.72 | augment_strict | 716 | 30 | 352 | 284 | 80 | +19.1 pp [+12.9, +25.2] |
| independent_background | chatprotect positive | 0.72 | augment_combined | 716 | 30 | 504 | 157 | 55 | +40.4 pp [+34.8, +45.7] |
| independent_background | chatprotect positive | 0.72 | replace_strict | 716 | 30 | 325 | 309 | 82 | +15.4 pp [+8.4, +21.9] |
| independent_background | chatprotect positive | 0.72 | replace_combined | 716 | 30 | 499 | 162 | 55 | +39.7 pp [+33.9, +45.1] |
| independent_background | chatprotect control | 0.72 | original | 113 | 27 | 5 | 38 | 70 | +0.0 pp [+0.0, +0.0] |
| independent_background | chatprotect control | 0.72 | augment_strict | 113 | 27 | 6 | 38 | 69 | +0.9 pp [+0.0, +3.2] |
| independent_background | chatprotect control | 0.72 | augment_combined | 113 | 27 | 6 | 38 | 69 | +0.9 pp [+0.0, +3.2] |
| independent_background | chatprotect control | 0.72 | replace_strict | 113 | 27 | 6 | 38 | 69 | +0.9 pp [+0.0, +3.2] |
| independent_background | chatprotect control | 0.72 | replace_combined | 113 | 27 | 6 | 38 | 69 | +0.9 pp [+0.0, +3.2] |
| independent_background | contradoc positive | 0.72 | original | 176 | 101 | 120 | 33 | 23 | +0.0 pp [+0.0, +0.0] |
| independent_background | contradoc positive | 0.72 | augment_strict | 176 | 101 | 130 | 28 | 18 | +5.7 pp [+2.2, +9.9] |
| independent_background | contradoc positive | 0.72 | augment_combined | 176 | 101 | 143 | 22 | 11 | +13.1 pp [+7.6, +19.4] |
| independent_background | contradoc positive | 0.72 | replace_strict | 176 | 101 | 117 | 41 | 18 | -1.7 pp [-8.2, +5.2] |
| independent_background | contradoc positive | 0.72 | replace_combined | 176 | 101 | 136 | 28 | 12 | +9.1 pp [+1.2, +17.2] |
| fixed_background | chatprotect positive | 0.72 | original | 716 | 30 | 183 | 452 | 81 | +0.0 pp [+0.0, +0.0] |
| fixed_background | chatprotect positive | 0.72 | augment_strict | 716 | 30 | 326 | 315 | 75 | +20.0 pp [+13.8, +26.1] |
| fixed_background | chatprotect positive | 0.72 | augment_combined | 716 | 30 | 493 | 171 | 52 | +43.3 pp [+38.1, +48.6] |
| fixed_background | chatprotect positive | 0.72 | replace_strict | 716 | 30 | 290 | 349 | 77 | +14.9 pp [+8.4, +21.1] |
| fixed_background | chatprotect positive | 0.72 | replace_combined | 716 | 30 | 485 | 179 | 52 | +42.2 pp [+36.9, +47.7] |
| fixed_background | chatprotect control | 0.72 | original | 113 | 27 | 0 | 41 | 72 | +0.0 pp [+0.0, +0.0] |
| fixed_background | chatprotect control | 0.72 | augment_strict | 113 | 27 | 1 | 41 | 71 | +0.9 pp [+0.0, +3.2] |
| fixed_background | chatprotect control | 0.72 | augment_combined | 113 | 27 | 1 | 41 | 71 | +0.9 pp [+0.0, +3.2] |
| fixed_background | chatprotect control | 0.72 | replace_strict | 113 | 27 | 1 | 41 | 71 | +0.9 pp [+0.0, +3.2] |
| fixed_background | chatprotect control | 0.72 | replace_combined | 113 | 27 | 1 | 41 | 71 | +0.9 pp [+0.0, +3.2] |
| fixed_background | contradoc positive | 0.72 | original | 176 | 101 | 87 | 88 | 1 | +0.0 pp [+0.0, +0.0] |
| fixed_background | contradoc positive | 0.72 | augment_strict | 176 | 101 | 112 | 63 | 1 | +14.2 pp [+8.9, +19.7] |
| fixed_background | contradoc positive | 0.72 | augment_combined | 176 | 101 | 130 | 45 | 1 | +24.4 pp [+17.6, +31.5] |
| fixed_background | contradoc positive | 0.72 | replace_strict | 176 | 101 | 90 | 84 | 2 | +1.7 pp [-6.5, +9.8] |
| fixed_background | contradoc positive | 0.72 | replace_combined | 176 | 101 | 118 | 56 | 2 | +17.6 pp [+9.0, +26.2] |
| independent_background | chatprotect positive | 0.5 | original | 716 | — | 215 | 413 | 88 | unavailable |
| independent_background | chatprotect positive | 0.5 | augment_strict | 716 | — | 352 | 284 | 80 | unavailable |
| independent_background | chatprotect positive | 0.5 | augment_combined | 716 | — | 501 | 159 | 56 | unavailable |
| independent_background | chatprotect positive | 0.5 | replace_strict | 716 | — | 325 | 309 | 82 | unavailable |
| independent_background | chatprotect positive | 0.5 | replace_combined | 716 | — | 496 | 164 | 56 | unavailable |
| independent_background | chatprotect control | 0.5 | original | 113 | — | 5 | 38 | 70 | unavailable |
| independent_background | chatprotect control | 0.5 | augment_strict | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | chatprotect control | 0.5 | augment_combined | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | chatprotect control | 0.5 | replace_strict | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | chatprotect control | 0.5 | replace_combined | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | contradoc positive | 0.5 | original | 176 | — | 120 | 33 | 23 | unavailable |
| independent_background | contradoc positive | 0.5 | augment_strict | 176 | — | 129 | 29 | 18 | unavailable |
| independent_background | contradoc positive | 0.5 | augment_combined | 176 | — | 136 | 25 | 15 | unavailable |
| independent_background | contradoc positive | 0.5 | replace_strict | 176 | — | 109 | 49 | 18 | unavailable |
| independent_background | contradoc positive | 0.5 | replace_combined | 176 | — | 123 | 38 | 15 | unavailable |
| fixed_background | chatprotect positive | 0.5 | original | 716 | — | 183 | 452 | 81 | unavailable |
| fixed_background | chatprotect positive | 0.5 | augment_strict | 716 | — | 326 | 315 | 75 | unavailable |
| fixed_background | chatprotect positive | 0.5 | augment_combined | 716 | — | 490 | 173 | 53 | unavailable |
| fixed_background | chatprotect positive | 0.5 | replace_strict | 716 | — | 290 | 349 | 77 | unavailable |
| fixed_background | chatprotect positive | 0.5 | replace_combined | 716 | — | 482 | 181 | 53 | unavailable |
| fixed_background | chatprotect control | 0.5 | original | 113 | — | 0 | 41 | 72 | unavailable |
| fixed_background | chatprotect control | 0.5 | augment_strict | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | chatprotect control | 0.5 | augment_combined | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | chatprotect control | 0.5 | replace_strict | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | chatprotect control | 0.5 | replace_combined | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | contradoc positive | 0.5 | original | 176 | — | 87 | 88 | 1 | unavailable |
| fixed_background | contradoc positive | 0.5 | augment_strict | 176 | — | 108 | 67 | 1 | unavailable |
| fixed_background | contradoc positive | 0.5 | augment_combined | 176 | — | 125 | 50 | 1 | unavailable |
| fixed_background | contradoc positive | 0.5 | replace_strict | 176 | — | 78 | 96 | 2 | unavailable |
| fixed_background | contradoc positive | 0.5 | replace_combined | 176 | — | 107 | 67 | 2 | unavailable |
| independent_background | chatprotect positive | 0.9 | original | 716 | — | 215 | 413 | 88 | unavailable |
| independent_background | chatprotect positive | 0.9 | augment_strict | 716 | — | 352 | 284 | 80 | unavailable |
| independent_background | chatprotect positive | 0.9 | augment_combined | 716 | — | 504 | 157 | 55 | unavailable |
| independent_background | chatprotect positive | 0.9 | replace_strict | 716 | — | 325 | 309 | 82 | unavailable |
| independent_background | chatprotect positive | 0.9 | replace_combined | 716 | — | 499 | 162 | 55 | unavailable |
| independent_background | chatprotect control | 0.9 | original | 113 | — | 5 | 38 | 70 | unavailable |
| independent_background | chatprotect control | 0.9 | augment_strict | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | chatprotect control | 0.9 | augment_combined | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | chatprotect control | 0.9 | replace_strict | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | chatprotect control | 0.9 | replace_combined | 113 | — | 6 | 38 | 69 | unavailable |
| independent_background | contradoc positive | 0.9 | original | 176 | — | 120 | 33 | 23 | unavailable |
| independent_background | contradoc positive | 0.9 | augment_strict | 176 | — | 133 | 24 | 19 | unavailable |
| independent_background | contradoc positive | 0.9 | augment_combined | 176 | — | 150 | 15 | 11 | unavailable |
| independent_background | contradoc positive | 0.9 | replace_strict | 176 | — | 125 | 33 | 18 | unavailable |
| independent_background | contradoc positive | 0.9 | replace_combined | 176 | — | 148 | 17 | 11 | unavailable |
| fixed_background | chatprotect positive | 0.9 | original | 716 | — | 183 | 452 | 81 | unavailable |
| fixed_background | chatprotect positive | 0.9 | augment_strict | 716 | — | 326 | 315 | 75 | unavailable |
| fixed_background | chatprotect positive | 0.9 | augment_combined | 716 | — | 493 | 171 | 52 | unavailable |
| fixed_background | chatprotect positive | 0.9 | replace_strict | 716 | — | 290 | 349 | 77 | unavailable |
| fixed_background | chatprotect positive | 0.9 | replace_combined | 716 | — | 485 | 179 | 52 | unavailable |
| fixed_background | chatprotect control | 0.9 | original | 113 | — | 0 | 41 | 72 | unavailable |
| fixed_background | chatprotect control | 0.9 | augment_strict | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | chatprotect control | 0.9 | augment_combined | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | chatprotect control | 0.9 | replace_strict | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | chatprotect control | 0.9 | replace_combined | 113 | — | 1 | 41 | 71 | unavailable |
| fixed_background | contradoc positive | 0.9 | original | 176 | — | 87 | 88 | 1 | unavailable |
| fixed_background | contradoc positive | 0.9 | augment_strict | 176 | — | 113 | 62 | 1 | unavailable |
| fixed_background | contradoc positive | 0.9 | augment_combined | 176 | — | 130 | 45 | 1 | unavailable |
| fixed_background | contradoc positive | 0.9 | replace_strict | 176 | — | 95 | 79 | 2 | unavailable |
| fixed_background | contradoc positive | 0.9 | replace_combined | 176 | — | 124 | 50 | 2 | unavailable |

## Companion readouts at weight 0.72

Fall/tie/rise counts below use each score's own scale with a 0.01 threshold and its available cases. Lambda and clause evidence are invariant to adding an unlinked claim; LCS can change with claim count.

| Population | Arm | Readout | n | Falls | Ties | Rises | Mean change | Median change |
|---|---|---|---:|---:|---:|---:|---:|---:|
| contradoc positive | original | lcs | 178 | 121 | 34 | 23 | -0.1795 | -0.0420 |
| contradoc positive | original | lambda | 178 | 138 | 6 | 34 | -1.4116 | -1.2189 |
| contradoc positive | original | clause | 178 | 141 | 5 | 32 | -1.6289 | -1.6775 |
| contradoc positive | original | indep | 178 | 141 | 5 | 32 | -1.4248 | -1.2113 |
| contradoc positive | original | signed | 178 | 136 | 6 | 36 | -1.3454 | -1.2045 |
| contradoc positive | augment_strict | lcs | 176 | 130 | 28 | 18 | -0.2211 | -0.1226 |
| contradoc positive | augment_strict | lambda | 176 | 145 | 3 | 28 | -1.6781 | -1.5965 |
| contradoc positive | augment_strict | clause | 176 | 145 | 3 | 28 | -1.8603 | -1.8741 |
| contradoc positive | augment_strict | indep | 176 | 145 | 3 | 28 | -1.6831 | -1.6525 |
| contradoc positive | augment_strict | signed | 176 | 139 | 3 | 34 | -1.5180 | -1.3865 |
| contradoc positive | augment_combined | lcs | 176 | 143 | 22 | 11 | -0.2427 | -0.1560 |
| contradoc positive | augment_combined | lambda | 176 | 158 | 2 | 16 | -1.8112 | -1.6828 |
| contradoc positive | augment_combined | clause | 176 | 151 | 2 | 23 | -1.9742 | -1.8741 |
| contradoc positive | augment_combined | indep | 176 | 155 | 3 | 18 | -1.8113 | -1.7148 |
| contradoc positive | augment_combined | signed | 176 | 145 | 2 | 29 | -1.6039 | -1.4400 |
| contradoc positive | replace_strict | lcs | 176 | 117 | 41 | 18 | -0.1299 | -0.0470 |
| contradoc positive | replace_strict | lambda | 176 | 139 | 5 | 32 | -1.0569 | -1.0745 |
| contradoc positive | replace_strict | clause | 176 | 136 | 4 | 36 | -1.3657 | -1.2438 |
| contradoc positive | replace_strict | indep | 176 | 139 | 5 | 32 | -1.0721 | -1.0869 |
| contradoc positive | replace_strict | signed | 176 | 135 | 4 | 37 | -1.3526 | -1.1520 |
| contradoc positive | replace_combined | lcs | 176 | 136 | 28 | 12 | -0.1630 | -0.0945 |
| contradoc positive | replace_combined | lambda | 176 | 155 | 3 | 18 | -1.2771 | -1.1928 |
| contradoc positive | replace_combined | clause | 176 | 145 | 3 | 28 | -1.5556 | -1.4107 |
| contradoc positive | replace_combined | indep | 176 | 153 | 4 | 19 | -1.2858 | -1.1925 |
| contradoc positive | replace_combined | signed | 176 | 142 | 3 | 31 | -1.4957 | -1.2955 |
| chatprotect positive | original | lcs | 716 | 215 | 413 | 88 | -0.0711 | 0.0000 |
| chatprotect positive | original | lambda | 716 | 216 | 399 | 101 | -0.3458 | 0.0000 |
| chatprotect positive | original | clause | 716 | 220 | 400 | 96 | -0.2742 | 0.0000 |
| chatprotect positive | original | indep | 716 | 217 | 398 | 101 | -0.3428 | 0.0000 |
| chatprotect positive | original | signed | 716 | 216 | 399 | 101 | -0.1501 | 0.0000 |
| chatprotect positive | augment_strict | lcs | 716 | 352 | 284 | 80 | -0.1229 | -0.0009 |
| chatprotect positive | augment_strict | lambda | 716 | 353 | 272 | 91 | -0.5609 | 0.0000 |
| chatprotect positive | augment_strict | clause | 716 | 356 | 272 | 88 | -0.4649 | -0.0032 |
| chatprotect positive | augment_strict | indep | 716 | 354 | 271 | 91 | -0.5574 | 0.0000 |
| chatprotect positive | augment_strict | signed | 716 | 349 | 273 | 94 | -0.2939 | 0.0000 |
| chatprotect positive | augment_combined | lcs | 716 | 504 | 157 | 55 | -0.1828 | -0.2494 |
| chatprotect positive | augment_combined | lambda | 716 | 504 | 152 | 60 | -0.8124 | -1.0745 |
| chatprotect positive | augment_combined | clause | 716 | 502 | 153 | 61 | -0.6876 | -0.9547 |
| chatprotect positive | augment_combined | indep | 716 | 504 | 152 | 60 | -0.8080 | -1.0745 |
| chatprotect positive | augment_combined | signed | 716 | 484 | 158 | 74 | -0.4618 | -0.7200 |
| chatprotect positive | replace_strict | lcs | 716 | 325 | 309 | 82 | -0.0981 | -0.0000 |
| chatprotect positive | replace_strict | lambda | 716 | 327 | 296 | 93 | -0.4112 | 0.0000 |
| chatprotect positive | replace_strict | clause | 716 | 329 | 296 | 91 | -0.3429 | 0.0000 |
| chatprotect positive | replace_strict | indep | 716 | 327 | 295 | 94 | -0.4080 | 0.0000 |
| chatprotect positive | replace_strict | signed | 716 | 322 | 296 | 98 | -0.2478 | 0.0000 |
| chatprotect positive | replace_combined | lcs | 716 | 499 | 162 | 55 | -0.1680 | -0.2494 |
| chatprotect positive | replace_combined | lambda | 716 | 499 | 157 | 60 | -0.7048 | -1.0745 |
| chatprotect positive | replace_combined | clause | 716 | 496 | 158 | 62 | -0.6030 | -0.9547 |
| chatprotect positive | replace_combined | indep | 716 | 499 | 157 | 60 | -0.7006 | -1.0745 |
| chatprotect positive | replace_combined | signed | 716 | 478 | 162 | 76 | -0.4438 | -0.7200 |
| chatprotect control | original | lcs | 113 | 5 | 38 | 70 | 0.0648 | 0.0588 |
| chatprotect control | original | lambda | 113 | 5 | 37 | 71 | 0.2494 | 0.2193 |
| chatprotect control | original | clause | 113 | 6 | 38 | 69 | 0.4385 | 0.3182 |
| chatprotect control | original | indep | 113 | 3 | 37 | 73 | 0.2563 | 0.2433 |
| chatprotect control | original | signed | 113 | 7 | 39 | 67 | 0.4272 | 0.5760 |
| chatprotect control | augment_strict | lcs | 113 | 6 | 38 | 69 | 0.0626 | 0.0588 |
| chatprotect control | augment_strict | lambda | 113 | 6 | 37 | 70 | 0.2404 | 0.2193 |
| chatprotect control | augment_strict | clause | 113 | 6 | 38 | 69 | 0.4301 | 0.3182 |
| chatprotect control | augment_strict | indep | 113 | 4 | 37 | 72 | 0.2468 | 0.2433 |
| chatprotect control | augment_strict | signed | 113 | 7 | 39 | 67 | 0.4209 | 0.5760 |
| chatprotect control | augment_combined | lcs | 113 | 6 | 38 | 69 | 0.0626 | 0.0588 |
| chatprotect control | augment_combined | lambda | 113 | 6 | 37 | 70 | 0.2404 | 0.2193 |
| chatprotect control | augment_combined | clause | 113 | 6 | 38 | 69 | 0.4301 | 0.3182 |
| chatprotect control | augment_combined | indep | 113 | 4 | 37 | 72 | 0.2468 | 0.2433 |
| chatprotect control | augment_combined | signed | 113 | 7 | 39 | 67 | 0.4209 | 0.5760 |
| chatprotect control | replace_strict | lcs | 113 | 6 | 38 | 69 | 0.0626 | 0.0588 |
| chatprotect control | replace_strict | lambda | 113 | 6 | 37 | 70 | 0.2404 | 0.2193 |
| chatprotect control | replace_strict | clause | 113 | 6 | 38 | 69 | 0.4301 | 0.3182 |
| chatprotect control | replace_strict | indep | 113 | 4 | 37 | 72 | 0.2468 | 0.2433 |
| chatprotect control | replace_strict | signed | 113 | 7 | 39 | 67 | 0.4209 | 0.5760 |
| chatprotect control | replace_combined | lcs | 113 | 6 | 38 | 69 | 0.0626 | 0.0588 |
| chatprotect control | replace_combined | lambda | 113 | 6 | 37 | 70 | 0.2404 | 0.2193 |
| chatprotect control | replace_combined | clause | 113 | 6 | 38 | 69 | 0.4301 | 0.3182 |
| chatprotect control | replace_combined | indep | 113 | 4 | 37 | 72 | 0.2468 | 0.2433 |
| chatprotect control | replace_combined | signed | 113 | 7 | 39 | 67 | 0.4209 | 0.5760 |

## Coverage and missing-outcome bounds

Bounds count every unavailable positive/control pair once as a possible non-fall or fall. They describe missing outcomes and are not confidence intervals.

| Population | Arm | Available / planned | Full-population fall-rate bounds |
|---|---|---:|---|
| contradoc positive | original | 178/178 | 68.0%–68.0% |
| contradoc positive | augment_strict | 176/178 | 73.0%–74.2% |
| contradoc positive | augment_combined | 176/178 | 80.3%–81.5% |
| contradoc positive | replace_strict | 176/178 | 65.7%–66.9% |
| contradoc positive | replace_combined | 176/178 | 76.4%–77.5% |
| chatprotect positive | original | 716/716 | 30.0%–30.0% |
| chatprotect positive | augment_strict | 716/716 | 49.2%–49.2% |
| chatprotect positive | augment_combined | 716/716 | 70.4%–70.4% |
| chatprotect positive | replace_strict | 716/716 | 45.4%–45.4% |
| chatprotect positive | replace_combined | 716/716 | 69.7%–69.7% |
| chatprotect control | original | 113/113 | 4.4%–4.4% |
| chatprotect control | augment_strict | 113/113 | 5.3%–5.3% |
| chatprotect control | augment_combined | 113/113 | 5.3%–5.3% |
| chatprotect control | replace_strict | 113/113 | 5.3%–5.3% |
| chatprotect control | replace_combined | 113/113 | 5.3%–5.3% |

## ContraDoc clean-document score levels

These documents are not insertion controls. The table reports absolute score levels and changes on the common available clean documents; any added accepted conflict lowers an individual graph's score.

| Arm | Common n | Mean LCS | Median LCS | Mean change from original | Documents lower by >0.01 |
|---|---:|---:|---:|---:|---:|
| original | 434 | 0.8190 | 0.8769 | +0.0000 | 0 |
| augment_strict | 434 | 0.8122 | 0.8742 | -0.0069 | 17 |
| augment_combined | 434 | 0.8029 | 0.8665 | -0.0161 | 39 |
| replace_strict | 434 | 0.8546 | 0.8872 | +0.0355 | 17 |
| replace_combined | 434 | 0.8446 | 0.8844 | +0.0256 | 35 |

[Main report](README.md) · [Full numeric results](comparison.json)
