# Cue-free graph-miner check: results

Protocol: docs/arr2027/locobench/CUEFREE_PROTOCOL_20261225.md

Coverage (responses with five valid samples): {"cuefree": {"gpt6": 238, "gptoss": 238}, "e6": {"gpt6": 238, "gptoss": 238}, "ref": {"gpt6": 238, "gptoss": 238}}

## gpt6
### cue_effect
- joint: a 89.6, b 93.8, diff -4.2 [-14.6, +6.2], p 0.6872, Holm 1.0000 (48 ladders, 48 questions)
- rise: a 96.5, b 97.9, diff -1.4 [-4.9, +2.1], p 0.6872 (48 ladders, 48 questions)
- control_kept: a 44.7, b 49.6, diff -5.0 [-17.0, +6.4], p 0.4902 (47 ladders, 47 questions)
- rise_CONFLICT: a 97.9, b 100.0, diff -2.1 [-6.2, +0.0], p 1.0000 (16 ladders, 16 questions)
- rise_CHAIN: a 91.7, b 95.8, diff -4.2 [-12.5, +4.2], p 0.6241 (16 ladders, 16 questions)
- rise_SIGN: a 100.0, b 97.9, diff +2.1 [+0.0, +6.2], p 1.0000 (16 ladders, 16 questions)
### noise
- joint: a 93.8, b 93.8, diff +0.0 [-8.3, +8.3], p 1.0000 (48 ladders, 48 questions)
- rise: a 97.9, b 97.9, diff +0.0 [-2.8, +2.8], p 1.0000 (48 ladders, 48 questions)
- control_kept: a 49.6, b 53.2, diff -3.5 [-15.6, +8.5], p 0.6473 (47 ladders, 47 questions)
- rise_CONFLICT: a 100.0, b 100.0, diff +0.0 [+0.0, +0.0], p 1.0000 (16 ladders, 16 questions)
- rise_CHAIN: a 95.8, b 97.9, diff -2.1 [-8.3, +4.2], p 1.0000 (16 ladders, 16 questions)
- rise_SIGN: a 97.9, b 95.8, diff +2.1 [+0.0, +6.2], p 1.0000 (16 ladders, 16 questions)
### cuefree_vs_ref
- joint: a 89.6, b 93.8, diff -4.2 [-14.6, +8.3], p 0.7253 (48 ladders, 48 questions)
- rise: a 96.5, b 97.9, diff -1.4 [-4.9, +2.8], p 0.7253 (48 ladders, 48 questions)
- control_kept: a 44.7, b 53.2, diff -8.5 [-23.4, +6.4], p 0.3176 (47 ladders, 47 questions)
- rise_CONFLICT: a 97.9, b 100.0, diff -2.1 [-6.2, +0.0], p 1.0000 (16 ladders, 16 questions)
- rise_CHAIN: a 91.7, b 97.9, diff -6.2 [-14.6, +2.1], p 0.3721 (16 ladders, 16 questions)
- rise_SIGN: a 100.0, b 95.8, diff +4.2 [+0.0, +10.4], p 0.5072 (16 ladders, 16 questions)

## gptoss
### cue_effect
- joint: a 66.7, b 70.8, diff -4.2 [-20.8, +12.5], p 0.8069, Holm 1.0000 (48 ladders, 48 questions)
- rise: a 86.8, b 88.9, diff -2.1 [-9.7, +6.2], p 0.7290 (48 ladders, 48 questions)
- control_kept: a 5.7, b 5.7, diff +0.0 [-2.1, +2.1], p 1.0000 (47 ladders, 47 questions)
- rise_CONFLICT: a 95.8, b 93.8, diff +2.1 [-4.2, +8.3], p 1.0000 (16 ladders, 16 questions)
- rise_CHAIN: a 83.3, b 85.4, diff -2.1 [-20.8, +14.6], p 1.0000 (16 ladders, 16 questions)
- rise_SIGN: a 81.2, b 87.5, diff -6.2 [-18.8, +8.3], p 0.5619 (16 ladders, 16 questions)
### noise
- joint: a 70.8, b 56.2, diff +14.6 [+0.0, +29.2], p 0.1228 (48 ladders, 48 questions)
- rise: a 88.9, b 82.6, diff +6.2 [-0.7, +13.2], p 0.1194 (48 ladders, 48 questions)
- control_kept: a 5.7, b 5.7, diff +0.0 [-5.0, +5.7], p 1.0000 (47 ladders, 47 questions)
- rise_CONFLICT: a 93.8, b 93.8, diff +0.0 [-8.3, +8.3], p 1.0000 (16 ladders, 16 questions)
- rise_CHAIN: a 85.4, b 79.2, diff +6.2 [-6.2, +18.8], p 0.5569 (16 ladders, 16 questions)
- rise_SIGN: a 87.5, b 75.0, diff +12.5 [+0.0, +25.0], p 0.1524 (16 ladders, 16 questions)
### cuefree_vs_ref
- joint: a 66.7, b 56.2, diff +10.4 [-6.2, +27.1], p 0.3259 (48 ladders, 48 questions)
- rise: a 86.8, b 82.6, diff +4.2 [-2.1, +10.4], p 0.2607 (48 ladders, 48 questions)
- control_kept: a 5.7, b 5.7, diff +0.0 [-5.0, +5.7], p 1.0000 (47 ladders, 47 questions)
- rise_CONFLICT: a 95.8, b 93.8, diff +2.1 [-6.2, +10.4], p 1.0000 (16 ladders, 16 questions)
- rise_CHAIN: a 83.3, b 79.2, diff +4.2 [-6.2, +14.6], p 0.6923 (16 ladders, 16 questions)
- rise_SIGN: a 81.2, b 75.0, diff +6.2 [-6.2, +18.8], p 0.5078 (16 ladders, 16 questions)

