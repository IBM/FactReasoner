# Cue-free graph-miner check: results (full release, R4c)

Protocol: docs/arr2027/locobench/R4_PROTOCOL_20261225.md

Coverage (responses with five valid samples): {"cuefree": {"gpt6": 1072, "gptoss": 1072}, "e6": {"gpt6": 1072, "gptoss": 1072}, "ref": {"gpt6": 1072, "gptoss": 1072}}

## gpt6
### cue_effect
- joint: a 88.3, b 91.1, diff -2.8 [-7.3, +1.7], p 0.3346, Holm 0.3734 (180 ladders, 175 questions)
- rise: a 96.1, b 97.0, diff -0.9 [-2.4, +0.6], p 0.3346 (180 ladders, 175 questions)
- control_kept: a 43.6, b 52.7, diff -9.0 [-14.3, -3.9], p 0.0012 (236 ladders, 227 questions)
- rise_CONFLICT: a 99.4, b 100.0, diff -0.6 [-1.7, +0.0], p 1.0000 (60 ladders, 60 questions)
- rise_CHAIN: a 94.4, b 97.2, diff -2.8 [-6.1, +0.0], p 0.1791 (60 ladders, 60 questions)
- rise_SIGN: a 94.4, b 93.9, diff +0.6 [-2.2, +3.3], p 1.0000 (60 ladders, 60 questions)
### noise
- joint: a 91.1, b 92.2, diff -1.1 [-4.9, +2.8], p 0.7767 (180 ladders, 175 questions)
- rise: a 97.0, b 97.0, diff +0.0 [-1.3, +1.5], p 1.0000 (180 ladders, 175 questions)
- control_kept: a 52.7, b 52.3, diff +0.4 [-3.9, +4.9], p 0.8987 (236 ladders, 227 questions)
- rise_CONFLICT: a 100.0, b 100.0, diff +0.0 [+0.0, +0.0], p 1.0000 (60 ladders, 60 questions)
- rise_CHAIN: a 97.2, b 96.7, diff +0.6 [-2.8, +3.9], p 1.0000 (60 ladders, 60 questions)
- rise_SIGN: a 93.9, b 94.4, diff -0.6 [-3.3, +2.2], p 1.0000 (60 ladders, 60 questions)
### cuefree_vs_ref
- joint: a 88.3, b 92.2, diff -3.9 [-8.9, +1.1], p 0.1929 (180 ladders, 175 questions)
- rise: a 96.1, b 97.0, diff -0.9 [-2.7, +0.9], p 0.4350 (180 ladders, 175 questions)
- control_kept: a 43.6, b 52.3, diff -8.6 [-14.2, -3.1], p 0.0038 (236 ladders, 227 questions)
- rise_CONFLICT: a 99.4, b 100.0, diff -0.6 [-1.7, +0.0], p 1.0000 (60 ladders, 60 questions)
- rise_CHAIN: a 94.4, b 96.7, diff -2.2 [-6.1, +1.7], p 0.4405 (60 ladders, 60 questions)
- rise_SIGN: a 94.4, b 94.4, diff +0.0 [-3.3, +3.3], p 1.0000 (60 ladders, 60 questions)

## gptoss
### cue_effect
- joint: a 62.2, b 68.9, diff -6.7 [-15.8, +2.7], p 0.1867, Holm 0.3734 (180 ladders, 175 questions)
- rise: a 84.3, b 87.4, diff -3.1 [-7.3, +1.0], p 0.1617 (180 ladders, 175 questions)
- control_kept: a 4.5, b 3.8, diff +0.7 [-1.1, +2.3], p 0.5155 (236 ladders, 227 questions)
- rise_CONFLICT: a 92.2, b 95.0, diff -2.8 [-7.8, +1.7], p 0.3906 (60 ladders, 60 questions)
- rise_CHAIN: a 77.2, b 80.6, diff -3.3 [-12.8, +6.1], p 0.5748 (60 ladders, 60 questions)
- rise_SIGN: a 83.3, b 86.7, diff -3.3 [-9.4, +2.8], p 0.3834 (60 ladders, 60 questions)
### noise
- joint: a 68.9, b 60.6, diff +8.3 [+0.0, +16.4], p 0.0623 (180 ladders, 175 questions)
- rise: a 87.4, b 83.5, diff +3.9 [+0.4, +7.4], p 0.0402 (180 ladders, 175 questions)
- control_kept: a 3.8, b 4.9, diff -1.1 [-3.3, +1.0], p 0.3670 (236 ladders, 227 questions)
- rise_CONFLICT: a 95.0, b 94.4, diff +0.6 [-3.3, +4.4], p 1.0000 (60 ladders, 60 questions)
- rise_CHAIN: a 80.6, b 74.4, diff +6.1 [-1.7, +14.4], p 0.1811 (60 ladders, 60 questions)
- rise_SIGN: a 86.7, b 81.7, diff +5.0 [-0.6, +11.1], p 0.1500 (60 ladders, 60 questions)
### cuefree_vs_ref
- joint: a 62.2, b 60.6, diff +1.7 [-6.8, +10.4], p 0.8025 (180 ladders, 175 questions)
- rise: a 84.3, b 83.5, diff +0.7 [-3.0, +4.6], p 0.7798 (180 ladders, 175 questions)
- control_kept: a 4.5, b 4.9, diff -0.4 [-2.6, +1.6], p 0.7857 (236 ladders, 227 questions)
- rise_CONFLICT: a 92.2, b 94.4, diff -2.2 [-6.7, +2.2], p 0.4590 (60 ladders, 60 questions)
- rise_CHAIN: a 77.2, b 74.4, diff +2.8 [-5.6, +11.1], p 0.6034 (60 ladders, 60 questions)
- rise_SIGN: a 83.3, b 81.7, diff +1.7 [-5.0, +8.3], p 0.7398 (60 ladders, 60 questions)

