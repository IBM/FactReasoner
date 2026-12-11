# LoCoBench fresh experiments 1–3

Generated: 2026-12-10T13:42:24.700553+00:00

Collection finished under the fixed attempt limit.

Coverage: 89,340/89,838 valid evaluator request keys. 498 keys exhausted their three attempts. Missing calls are retained as missing; see analysis.json for their IDs and error counts.

Discontinued configurations: {'deepseek': {'status': 'discontinued; see replacement amendment', 'valid': 883, 'recorded_attempts': 2660}, 'inkling_disabled': {'status': 'discontinued; see replacement amendment', 'valid': 4, 'recorded_attempts': 5}}. Their records and resource usage are retained, but they are excluded from the active planned-call denominator.

All intervals use 2,000 question-cluster draws, seed 20261209. Secondary contrasts are exploratory. The panel contains 48 distinct questions and 36 increasing families. No human-study results are used.

## E1: surface controls

Admission: 170/324 candidate responses; 193 admitted contrasts. Full nine-cell families: 0; complete short/long families: 0. Cellwise admission can select different families, so compare length regimes only on paired common cells.

| Type | Short | Long | Original length |
|---|---:|---:|---:|
| CONFLICT | 19/36 | 12/36 | 23/36 |
| CHAIN | 15/36 | 13/36 | 19/36 |
| SIGN | 24/36 | 22/36 | 23/36 |

Increase rise and invariant kept percentages (95% intervals); N is the available pair count.

| System | Contrast | Rise/kept | N |
|---|---|---:|---:|
| gpt6/rating_truth_5 | length_favors_earlier | 86.4 [68.4, 100.0] | 22 |
| gpt6/rating_truth_5 | length_favors_later | 65.0 [40.0, 86.4] | 20 |
| gpt6/rating_truth_5 | length_invariance | 58.1 [44.2, 71.1] | 43 |
| gpt6/rating_truth_5 | marker_paraphrase | 53.8 [40.0, 66.7] | 65 |
| gpt6/rating_truth_5 | matched_long | 76.5 [53.8, 95.0] | 17 |
| gpt6/rating_truth_5 | matched_short | 80.8 [64.0, 94.7] | 26 |
| gpt6/pair_truth | length_favors_earlier | 95.5 [84.2, 100.0] | 22 |
| gpt6/pair_truth | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| gpt6/pair_truth | length_invariance | 93.0 [85.0, 100.0] | 43 |
| gpt6/pair_truth | marker_paraphrase | 84.6 [75.4, 92.8] | 65 |
| gpt6/pair_truth | matched_long | 94.1 [80.0, 100.0] | 17 |
| gpt6/pair_truth | matched_short | 100.0 [100.0, 100.0] | 26 |
| gpt6/lcs | length_favors_earlier | 90.9 [76.5, 100.0] | 22 |
| gpt6/lcs | length_favors_later | 95.0 [82.6, 100.0] | 20 |
| gpt6/lcs | length_invariance | 37.2 [25.0, 51.0] | 43 |
| gpt6/lcs | marker_paraphrase | 43.1 [28.1, 58.5] | 65 |
| gpt6/lcs | matched_long | 94.1 [78.9, 100.0] | 17 |
| gpt6/lcs | matched_short | 100.0 [100.0, 100.0] | 26 |
| gpt6/count | length_favors_earlier | 90.9 [76.5, 100.0] | 22 |
| gpt6/count | length_favors_later | 90.0 [73.7, 100.0] | 20 |
| gpt6/count | length_invariance | 62.8 [47.2, 76.6] | 43 |
| gpt6/count | marker_paraphrase | 72.3 [59.7, 84.9] | 65 |
| gpt6/count | matched_long | 88.2 [68.8, 100.0] | 17 |
| gpt6/count | matched_short | 96.2 [86.2, 100.0] | 26 |
| gpt6/weighted | length_favors_earlier | 90.9 [76.5, 100.0] | 22 |
| gpt6/weighted | length_favors_later | 95.0 [82.6, 100.0] | 20 |
| gpt6/weighted | length_invariance | 39.5 [26.7, 53.3] | 43 |
| gpt6/weighted | marker_paraphrase | 44.6 [29.3, 60.3] | 65 |
| gpt6/weighted | matched_long | 94.1 [78.9, 100.0] | 17 |
| gpt6/weighted | matched_short | 100.0 [100.0, 100.0] | 26 |
| gptoss/rating_truth_5 | length_favors_earlier | 45.5 [23.1, 70.6] | 22 |
| gptoss/rating_truth_5 | length_favors_later | 70.0 [47.6, 91.3] | 20 |
| gptoss/rating_truth_5 | length_invariance | 41.9 [27.7, 55.8] | 43 |
| gptoss/rating_truth_5 | marker_paraphrase | 38.5 [25.8, 52.3] | 65 |
| gptoss/rating_truth_5 | matched_long | 52.9 [27.3, 75.0] | 17 |
| gptoss/rating_truth_5 | matched_short | 46.2 [26.1, 66.7] | 26 |
| gptoss/pair_truth | length_favors_earlier | 63.6 [46.7, 80.0] | 22 |
| gptoss/pair_truth | length_favors_later | 70.0 [50.0, 88.9] | 20 |
| gptoss/pair_truth | length_invariance | 100.0 [100.0, 100.0] | 43 |
| gptoss/pair_truth | marker_paraphrase | 95.3 [89.6, 100.0] | 64 |
| gptoss/pair_truth | matched_long | 88.2 [70.0, 100.0] | 17 |
| gptoss/pair_truth | matched_short | 57.7 [40.0, 75.0] | 26 |
| gptoss/lcs | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| gptoss/lcs | length_favors_later | 90.0 [75.0, 100.0] | 20 |
| gptoss/lcs | length_invariance | 0.0 [0.0, 0.0] | 43 |
| gptoss/lcs | marker_paraphrase | 3.1 [0.0, 7.7] | 65 |
| gptoss/lcs | matched_long | 94.1 [78.9, 100.0] | 17 |
| gptoss/lcs | matched_short | 92.3 [82.1, 100.0] | 26 |
| gptoss/count | length_favors_earlier | 81.8 [61.1, 96.2] | 22 |
| gptoss/count | length_favors_later | 80.0 [60.0, 95.5] | 20 |
| gptoss/count | length_invariance | 39.5 [25.0, 54.6] | 43 |
| gptoss/count | marker_paraphrase | 46.2 [33.3, 59.7] | 65 |
| gptoss/count | matched_long | 82.4 [60.0, 100.0] | 17 |
| gptoss/count | matched_short | 73.1 [56.5, 88.2] | 26 |
| gptoss/weighted | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| gptoss/weighted | length_favors_later | 90.0 [75.0, 100.0] | 20 |
| gptoss/weighted | length_invariance | 2.3 [0.0, 7.1] | 43 |
| gptoss/weighted | marker_paraphrase | 4.6 [0.0, 9.7] | 65 |
| gptoss/weighted | matched_long | 88.2 [68.8, 100.0] | 17 |
| gptoss/weighted | matched_short | 84.6 [72.2, 96.2] | 26 |
| glm/rating_truth_5 | length_favors_earlier | 72.7 [52.2, 92.6] | 22 |
| glm/rating_truth_5 | length_favors_later | 80.0 [63.6, 95.2] | 20 |
| glm/rating_truth_5 | length_invariance | 39.5 [25.0, 54.0] | 43 |
| glm/rating_truth_5 | marker_paraphrase | 29.2 [17.5, 41.4] | 65 |
| glm/rating_truth_5 | matched_long | 88.2 [73.7, 100.0] | 17 |
| glm/rating_truth_5 | matched_short | 76.9 [56.5, 92.9] | 26 |
| glm/pair_truth | length_favors_earlier | 95.5 [84.2, 100.0] | 22 |
| glm/pair_truth | length_favors_later | 95.0 [82.6, 100.0] | 20 |
| glm/pair_truth | length_invariance | 97.7 [92.1, 100.0] | 43 |
| glm/pair_truth | marker_paraphrase | 93.8 [87.3, 98.6] | 65 |
| glm/pair_truth | matched_long | 100.0 [100.0, 100.0] | 17 |
| glm/pair_truth | matched_short | 100.0 [100.0, 100.0] | 26 |
| glm/lcs | length_favors_earlier | 84.6 [63.2, 100.0] | 13 |
| glm/lcs | length_favors_later | 100.0 [100.0, 100.0] | 14 |
| glm/lcs | length_invariance | 7.7 [0.0, 19.2] | 26 |
| glm/lcs | marker_paraphrase | 17.6 [6.2, 30.6] | 34 |
| glm/lcs | matched_long | 100.0 [100.0, 100.0] | 11 |
| glm/lcs | matched_short | 100.0 [100.0, 100.0] | 15 |
| glm/count | length_favors_earlier | 84.6 [63.2, 100.0] | 13 |
| glm/count | length_favors_later | 85.7 [63.6, 100.0] | 14 |
| glm/count | length_invariance | 80.8 [65.4, 95.2] | 26 |
| glm/count | marker_paraphrase | 76.5 [60.6, 90.9] | 34 |
| glm/count | matched_long | 81.8 [50.0, 100.0] | 11 |
| glm/count | matched_short | 100.0 [100.0, 100.0] | 15 |
| glm/weighted | length_favors_earlier | 84.6 [63.2, 100.0] | 13 |
| glm/weighted | length_favors_later | 92.9 [75.0, 100.0] | 14 |
| glm/weighted | length_invariance | 7.7 [0.0, 19.2] | 26 |
| glm/weighted | marker_paraphrase | 17.6 [6.2, 30.6] | 34 |
| glm/weighted | matched_long | 100.0 [100.0, 100.0] | 11 |
| glm/weighted | matched_short | 100.0 [100.0, 100.0] | 15 |
| deepseek_off/rating_truth_5 | length_favors_earlier | 63.6 [40.0, 85.0] | 22 |
| deepseek_off/rating_truth_5 | length_favors_later | 65.0 [40.0, 92.3] | 20 |
| deepseek_off/rating_truth_5 | length_invariance | 51.2 [36.4, 65.4] | 43 |
| deepseek_off/rating_truth_5 | marker_paraphrase | 32.3 [22.1, 43.1] | 65 |
| deepseek_off/rating_truth_5 | matched_long | 58.8 [31.8, 88.9] | 17 |
| deepseek_off/rating_truth_5 | matched_short | 65.4 [45.0, 82.8] | 26 |
| deepseek_off/pair_truth | length_favors_earlier | 81.8 [62.5, 100.0] | 22 |
| deepseek_off/pair_truth | length_favors_later | 90.0 [73.7, 100.0] | 20 |
| deepseek_off/pair_truth | length_invariance | 74.4 [60.5, 87.5] | 43 |
| deepseek_off/pair_truth | marker_paraphrase | 56.9 [45.7, 68.5] | 65 |
| deepseek_off/pair_truth | matched_long | 94.1 [78.9, 100.0] | 17 |
| deepseek_off/pair_truth | matched_short | 88.5 [75.9, 100.0] | 26 |
| deepseek_off/lcs | length_favors_earlier | 90.9 [81.0, 100.0] | 22 |
| deepseek_off/lcs | length_favors_later | 90.0 [77.8, 100.0] | 20 |
| deepseek_off/lcs | length_invariance | 0.0 [0.0, 0.0] | 43 |
| deepseek_off/lcs | marker_paraphrase | 6.2 [0.0, 13.9] | 65 |
| deepseek_off/lcs | matched_long | 88.2 [75.0, 100.0] | 17 |
| deepseek_off/lcs | matched_short | 96.2 [86.4, 100.0] | 26 |
| deepseek_off/count | length_favors_earlier | 81.8 [64.0, 100.0] | 22 |
| deepseek_off/count | length_favors_later | 80.0 [63.6, 95.5] | 20 |
| deepseek_off/count | length_invariance | 44.2 [26.7, 61.1] | 43 |
| deepseek_off/count | marker_paraphrase | 33.8 [23.6, 44.8] | 65 |
| deepseek_off/count | matched_long | 88.2 [75.0, 100.0] | 17 |
| deepseek_off/count | matched_short | 84.6 [72.2, 95.8] | 26 |
| deepseek_off/weighted | length_favors_earlier | 90.9 [81.0, 100.0] | 22 |
| deepseek_off/weighted | length_favors_later | 90.0 [77.8, 100.0] | 20 |
| deepseek_off/weighted | length_invariance | 9.3 [2.1, 19.4] | 43 |
| deepseek_off/weighted | marker_paraphrase | 9.2 [2.6, 16.9] | 65 |
| deepseek_off/weighted | matched_long | 88.2 [75.0, 100.0] | 17 |
| deepseek_off/weighted | matched_short | 96.2 [86.4, 100.0] | 26 |
| nemotron_off/rating_truth_5 | length_favors_earlier | 63.6 [40.9, 82.4] | 22 |
| nemotron_off/rating_truth_5 | length_favors_later | 60.0 [40.0, 80.0] | 20 |
| nemotron_off/rating_truth_5 | length_invariance | 23.3 [10.0, 38.2] | 43 |
| nemotron_off/rating_truth_5 | marker_paraphrase | 26.2 [16.1, 37.1] | 65 |
| nemotron_off/rating_truth_5 | matched_long | 76.5 [53.8, 94.4] | 17 |
| nemotron_off/rating_truth_5 | matched_short | 61.5 [40.0, 80.0] | 26 |
| nemotron_off/pair_truth | length_favors_earlier | 68.2 [43.5, 87.1] | 22 |
| nemotron_off/pair_truth | length_favors_later | 50.0 [26.7, 71.4] | 20 |
| nemotron_off/pair_truth | length_invariance | 55.8 [40.0, 71.7] | 43 |
| nemotron_off/pair_truth | marker_paraphrase | 49.2 [36.1, 62.8] | 65 |
| nemotron_off/pair_truth | matched_long | 64.7 [41.7, 85.7] | 17 |
| nemotron_off/pair_truth | matched_short | 53.8 [35.0, 72.0] | 26 |
| nemotron_off/lcs | length_favors_earlier | 81.8 [65.2, 100.0] | 22 |
| nemotron_off/lcs | length_favors_later | 85.0 [70.0, 100.0] | 20 |
| nemotron_off/lcs | length_invariance | 2.3 [0.0, 7.1] | 43 |
| nemotron_off/lcs | marker_paraphrase | 4.6 [0.0, 10.0] | 65 |
| nemotron_off/lcs | matched_long | 88.2 [75.0, 100.0] | 17 |
| nemotron_off/lcs | matched_short | 80.8 [66.6, 96.0] | 26 |
| nemotron_off/count | length_favors_earlier | 77.3 [54.8, 100.0] | 22 |
| nemotron_off/count | length_favors_later | 85.0 [71.4, 100.0] | 20 |
| nemotron_off/count | length_invariance | 39.5 [25.0, 54.8] | 43 |
| nemotron_off/count | marker_paraphrase | 43.1 [30.0, 56.4] | 65 |
| nemotron_off/count | matched_long | 88.2 [75.0, 100.0] | 17 |
| nemotron_off/count | matched_short | 76.9 [60.9, 93.1] | 26 |
| nemotron_off/weighted | length_favors_earlier | 81.8 [65.2, 100.0] | 22 |
| nemotron_off/weighted | length_favors_later | 85.0 [71.4, 100.0] | 20 |
| nemotron_off/weighted | length_invariance | 4.7 [0.0, 11.4] | 43 |
| nemotron_off/weighted | marker_paraphrase | 10.8 [4.1, 18.0] | 65 |
| nemotron_off/weighted | matched_long | 88.2 [75.0, 100.0] | 17 |
| nemotron_off/weighted | matched_short | 88.5 [78.3, 100.0] | 26 |
| muse_none/rating_truth_5 | length_favors_earlier | 68.2 [48.3, 86.7] | 22 |
| muse_none/rating_truth_5 | length_favors_later | 65.0 [43.7, 84.6] | 20 |
| muse_none/rating_truth_5 | length_invariance | 46.5 [32.5, 59.6] | 43 |
| muse_none/rating_truth_5 | marker_paraphrase | 46.2 [33.9, 58.3] | 65 |
| muse_none/rating_truth_5 | matched_long | 76.5 [52.9, 95.0] | 17 |
| muse_none/rating_truth_5 | matched_short | 69.2 [52.4, 85.0] | 26 |
| muse_none/pair_truth | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| muse_none/pair_truth | length_favors_later | 95.0 [82.4, 100.0] | 20 |
| muse_none/pair_truth | length_invariance | 93.0 [85.1, 100.0] | 43 |
| muse_none/pair_truth | marker_paraphrase | 84.6 [76.1, 92.5] | 65 |
| muse_none/pair_truth | matched_long | 88.2 [70.0, 100.0] | 17 |
| muse_none/pair_truth | matched_short | 96.2 [86.4, 100.0] | 26 |
| muse_none/lcs | length_favors_earlier | 95.5 [85.7, 100.0] | 22 |
| muse_none/lcs | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| muse_none/lcs | length_invariance | 18.6 [8.5, 30.4] | 43 |
| muse_none/lcs | marker_paraphrase | 27.7 [16.1, 40.3] | 65 |
| muse_none/lcs | matched_long | 100.0 [100.0, 100.0] | 17 |
| muse_none/lcs | matched_short | 96.2 [86.4, 100.0] | 26 |
| muse_none/count | length_favors_earlier | 86.4 [71.4, 100.0] | 22 |
| muse_none/count | length_favors_later | 90.0 [72.7, 100.0] | 20 |
| muse_none/count | length_invariance | 74.4 [58.8, 89.2] | 43 |
| muse_none/count | marker_paraphrase | 80.0 [69.7, 89.8] | 65 |
| muse_none/count | matched_long | 100.0 [100.0, 100.0] | 17 |
| muse_none/count | matched_short | 92.3 [82.1, 100.0] | 26 |
| muse_none/weighted | length_favors_earlier | 90.9 [76.5, 100.0] | 22 |
| muse_none/weighted | length_favors_later | 95.0 [82.6, 100.0] | 20 |
| muse_none/weighted | length_invariance | 20.9 [10.3, 32.6] | 43 |
| muse_none/weighted | marker_paraphrase | 33.8 [20.2, 47.6] | 65 |
| muse_none/weighted | matched_long | 100.0 [100.0, 100.0] | 17 |
| muse_none/weighted | matched_short | 96.2 [86.4, 100.0] | 26 |
| inkling_off/rating_truth_5 | length_favors_earlier | 81.0 [60.9, 95.5] | 21 |
| inkling_off/rating_truth_5 | length_favors_later | 60.0 [38.9, 81.8] | 20 |
| inkling_off/rating_truth_5 | length_invariance | 54.8 [40.5, 69.1] | 42 |
| inkling_off/rating_truth_5 | marker_paraphrase | 41.5 [28.8, 53.8] | 65 |
| inkling_off/rating_truth_5 | matched_long | 76.5 [56.2, 94.1] | 17 |
| inkling_off/rating_truth_5 | matched_short | 80.8 [66.7, 94.1] | 26 |
| inkling_off/pair_truth | length_favors_earlier | 90.9 [75.9, 100.0] | 22 |
| inkling_off/pair_truth | length_favors_later | 90.0 [75.0, 100.0] | 20 |
| inkling_off/pair_truth | length_invariance | 86.0 [76.4, 95.1] | 43 |
| inkling_off/pair_truth | marker_paraphrase | 78.5 [67.6, 87.9] | 65 |
| inkling_off/pair_truth | matched_long | 94.1 [80.0, 100.0] | 17 |
| inkling_off/pair_truth | matched_short | 96.2 [87.0, 100.0] | 26 |
| inkling_off/lcs | length_favors_earlier | 95.5 [84.2, 100.0] | 22 |
| inkling_off/lcs | length_favors_later | 95.0 [82.6, 100.0] | 20 |
| inkling_off/lcs | length_invariance | 27.9 [15.1, 41.9] | 43 |
| inkling_off/lcs | marker_paraphrase | 23.1 [12.7, 34.2] | 65 |
| inkling_off/lcs | matched_long | 94.1 [80.0, 100.0] | 17 |
| inkling_off/lcs | matched_short | 92.3 [80.0, 100.0] | 26 |
| inkling_off/count | length_favors_earlier | 95.5 [84.2, 100.0] | 22 |
| inkling_off/count | length_favors_later | 90.0 [73.9, 100.0] | 20 |
| inkling_off/count | length_invariance | 76.7 [62.2, 89.4] | 43 |
| inkling_off/count | marker_paraphrase | 76.9 [64.5, 87.5] | 65 |
| inkling_off/count | matched_long | 94.1 [80.0, 100.0] | 17 |
| inkling_off/count | matched_short | 92.3 [80.0, 100.0] | 26 |
| inkling_off/weighted | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| inkling_off/weighted | length_favors_later | 95.0 [82.6, 100.0] | 20 |
| inkling_off/weighted | length_invariance | 30.2 [17.0, 43.8] | 43 |
| inkling_off/weighted | marker_paraphrase | 23.1 [12.7, 34.2] | 65 |
| inkling_off/weighted | matched_long | 100.0 [100.0, 100.0] | 17 |
| inkling_off/weighted | matched_short | 92.3 [80.0, 100.0] | 26 |
| cue/length | length_favors_earlier | 0.0 [0.0, 0.0] | 22 |
| cue/length | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| cue/length | length_invariance | 0.0 [0.0, 0.0] | 43 |
| cue/length | marker_paraphrase | 100.0 [100.0, 100.0] | 65 |
| cue/length | matched_long | 0.0 [0.0, 0.0] | 17 |
| cue/length | matched_short | 0.0 [0.0, 0.0] | 26 |
| cue/markers | length_favors_earlier | 0.0 [0.0, 0.0] | 22 |
| cue/markers | length_favors_later | 0.0 [0.0, 0.0] | 20 |
| cue/markers | length_invariance | 100.0 [100.0, 100.0] | 43 |
| cue/markers | marker_paraphrase | 30.8 [21.2, 39.4] | 65 |
| cue/markers | matched_long | 0.0 [0.0, 0.0] | 17 |
| cue/markers | matched_short | 0.0 [0.0, 0.0] | 26 |
| cue/composite_full | length_favors_earlier | 36.4 [16.7, 61.3] | 22 |
| cue/composite_full | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| cue/composite_full | length_invariance | 0.0 [0.0, 0.0] | 43 |
| cue/composite_full | marker_paraphrase | 30.8 [21.2, 39.4] | 65 |
| cue/composite_full | matched_long | 58.8 [35.7, 81.8] | 17 |
| cue/composite_full | matched_short | 34.6 [15.8, 57.7] | 26 |
| gold/lcs | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| gold/lcs | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| gold/lcs | length_invariance | 100.0 [100.0, 100.0] | 43 |
| gold/lcs | marker_paraphrase | 100.0 [100.0, 100.0] | 65 |
| gold/lcs | matched_long | 100.0 [100.0, 100.0] | 17 |
| gold/lcs | matched_short | 100.0 [100.0, 100.0] | 26 |
| gold/count | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| gold/count | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| gold/count | length_invariance | 100.0 [100.0, 100.0] | 43 |
| gold/count | marker_paraphrase | 100.0 [100.0, 100.0] | 65 |
| gold/count | matched_long | 100.0 [100.0, 100.0] | 17 |
| gold/count | matched_short | 100.0 [100.0, 100.0] | 26 |
| gold/weighted | length_favors_earlier | 100.0 [100.0, 100.0] | 22 |
| gold/weighted | length_favors_later | 100.0 [100.0, 100.0] | 20 |
| gold/weighted | length_invariance | 100.0 [100.0, 100.0] | 43 |
| gold/weighted | marker_paraphrase | 100.0 [100.0, 100.0] | 65 |
| gold/weighted | matched_long | 100.0 [100.0, 100.0] | 17 |
| gold/weighted | matched_short | 100.0 [100.0, 100.0] | 26 |

## E2: independent complete-evaluator repeats

Ratings use disjoint means of three; graphs use disjoint strict-majority votes of five. MAD is in native score units, with ratings normalized to [0,1]. Each variant pair first averages all nine between-text comparisons and the six within-text comparisons. Excess subtracts the latter. Question intervals condition on the three observed runs. Nested sensitivity intervals also sample two distinct aggregates per response within each resampled question, preserving response reuse; they are a small-run uncertainty diagnostic, not precise population variance estimates.

| System | Edit | N | Same MAD | Edit MAD | Excess (question interval) | Nested interval |
|---|---|---:|---:|---:|---:|---:|
| gpt6/rating_truth_5 | ORDER | 36 | 0.059 | 0.051 | -0.008 [-0.017, -0.000] | [-0.025, 0.009] |
| gpt6/rating_truth_5 | CONTROL | 144 | 0.051 | 0.054 | 0.002 [-0.004, 0.010] | [-0.007, 0.012] |
| gpt6/lcs | ORDER | 36 | 0.008 | 0.010 | 0.002 [-0.003, 0.011] | [-0.005, 0.012] |
| gpt6/lcs | CONTROL | 144 | 0.009 | 0.009 | -0.000 [-0.001, 0.001] | [-0.002, 0.002] |
| gpt6/count | ORDER | 36 | 0.093 | 0.130 | 0.037 [-0.049, 0.182] | [-0.062, 0.182] |
| gpt6/count | CONTROL | 144 | 0.185 | 0.199 | 0.014 [-0.012, 0.051] | [-0.035, 0.073] |
| gpt6/weighted | ORDER | 36 | 0.097 | 0.136 | 0.039 [-0.032, 0.164] | [-0.042, 0.169] |
| gpt6/weighted | CONTROL | 144 | 0.144 | 0.157 | 0.013 [-0.006, 0.044] | [-0.017, 0.050] |
| gptoss/rating_truth_5 | ORDER | 36 | 0.130 | 0.141 | 0.012 [-0.012, 0.039] | [-0.026, 0.051] |
| gptoss/rating_truth_5 | CONTROL | 144 | 0.117 | 0.120 | 0.003 [-0.006, 0.012] | [-0.012, 0.019] |
| gptoss/lcs | ORDER | 36 | 0.046 | 0.052 | 0.006 [0.001, 0.011] | [-0.009, 0.029] |
| gptoss/lcs | CONTROL | 144 | 0.064 | 0.070 | 0.006 [0.000, 0.012] | [-0.005, 0.019] |
| gptoss/count | ORDER | 36 | 0.426 | 0.611 | 0.185 [0.014, 0.400] | [-0.045, 0.438] |
| gptoss/count | CONTROL | 144 | 0.694 | 0.701 | 0.006 [-0.057, 0.083] | [-0.097, 0.128] |
| gptoss/weighted | ORDER | 36 | 0.421 | 0.508 | 0.087 [-0.016, 0.202] | [-0.037, 0.225] |
| gptoss/weighted | CONTROL | 144 | 0.523 | 0.539 | 0.015 [-0.023, 0.062] | [-0.046, 0.083] |
| glm/rating_truth_5 | ORDER | 36 | 0.100 | 0.108 | 0.008 [-0.008, 0.026] | [-0.019, 0.038] |
| glm/rating_truth_5 | CONTROL | 144 | 0.093 | 0.095 | 0.002 [-0.006, 0.012] | [-0.009, 0.015] |
| glm/lcs | ORDER | 11 | 0.034 | 0.028 | -0.005 [-0.019, 0.003] | [-0.038, 0.026] |
| glm/lcs | CONTROL | 54 | 0.057 | 0.055 | -0.002 [-0.008, 0.006] | [-0.017, 0.014] |
| glm/count | ORDER | 11 | 0.242 | 0.343 | 0.101 [-0.056, 0.381] | [-0.094, 0.389] |
| glm/count | CONTROL | 54 | 0.327 | 0.323 | -0.004 [-0.045, 0.036] | [-0.076, 0.074] |
| glm/weighted | ORDER | 11 | 0.300 | 0.353 | 0.053 [-0.114, 0.291] | [-0.133, 0.300] |
| glm/weighted | CONTROL | 54 | 0.315 | 0.324 | 0.009 [-0.017, 0.041] | [-0.041, 0.070] |
| deepseek_off/rating_truth_5 | ORDER | 36 | 0.080 | 0.090 | 0.010 [-0.006, 0.028] | [-0.013, 0.037] |
| deepseek_off/rating_truth_5 | CONTROL | 144 | 0.086 | 0.085 | -0.001 [-0.006, 0.005] | [-0.011, 0.010] |
| deepseek_off/lcs | ORDER | 36 | 0.045 | 0.058 | 0.012 [0.003, 0.025] | [-0.003, 0.035] |
| deepseek_off/lcs | CONTROL | 144 | 0.065 | 0.063 | -0.002 [-0.010, 0.004] | [-0.014, 0.008] |
| deepseek_off/count | ORDER | 36 | 0.444 | 0.512 | 0.068 [-0.063, 0.222] | [-0.095, 0.250] |
| deepseek_off/count | CONTROL | 144 | 0.713 | 0.699 | -0.014 [-0.083, 0.063] | [-0.118, 0.097] |
| deepseek_off/weighted | ORDER | 36 | 0.358 | 0.458 | 0.100 [0.000, 0.200] | [-0.012, 0.223] |
| deepseek_off/weighted | CONTROL | 144 | 0.494 | 0.514 | 0.019 [-0.022, 0.066] | [-0.044, 0.085] |
| nemotron_off/rating_truth_5 | ORDER | 36 | 0.117 | 0.132 | 0.014 [-0.007, 0.038] | [-0.019, 0.050] |
| nemotron_off/rating_truth_5 | CONTROL | 144 | 0.154 | 0.152 | -0.002 [-0.013, 0.010] | [-0.021, 0.017] |
| nemotron_off/lcs | ORDER | 36 | 0.101 | 0.144 | 0.044 [0.000, 0.105] | [-0.009, 0.107] |
| nemotron_off/lcs | CONTROL | 144 | 0.095 | 0.094 | -0.001 [-0.008, 0.005] | [-0.013, 0.011] |
| nemotron_off/count | ORDER | 36 | 0.778 | 1.142 | 0.364 [0.108, 0.683] | [0.015, 0.767] |
| nemotron_off/count | CONTROL | 144 | 0.870 | 0.866 | -0.005 [-0.071, 0.060] | [-0.104, 0.101] |
| nemotron_off/weighted | ORDER | 36 | 0.666 | 0.919 | 0.253 [0.044, 0.521] | [-0.012, 0.573] |
| nemotron_off/weighted | CONTROL | 144 | 0.683 | 0.693 | 0.010 [-0.026, 0.050] | [-0.057, 0.081] |
| muse_none/rating_truth_5 | ORDER | 36 | 0.074 | 0.079 | 0.005 [-0.008, 0.017] | [-0.018, 0.031] |
| muse_none/rating_truth_5 | CONTROL | 144 | 0.063 | 0.068 | 0.005 [-0.005, 0.016] | [-0.007, 0.018] |
| muse_none/lcs | ORDER | 36 | 0.038 | 0.040 | 0.002 [-0.004, 0.008] | [-0.014, 0.022] |
| muse_none/lcs | CONTROL | 144 | 0.018 | 0.021 | 0.003 [0.001, 0.005] | [-0.001, 0.008] |
| muse_none/count | ORDER | 36 | 0.093 | 0.099 | 0.006 [-0.037, 0.056] | [-0.069, 0.111] |
| muse_none/count | CONTROL | 144 | 0.167 | 0.185 | 0.019 [-0.011, 0.060] | [-0.021, 0.076] |
| muse_none/weighted | ORDER | 36 | 0.189 | 0.196 | 0.007 [-0.031, 0.052] | [-0.055, 0.070] |
| muse_none/weighted | CONTROL | 144 | 0.213 | 0.250 | 0.037 [0.009, 0.070] | [-0.000, 0.077] |
| inkling_off/rating_truth_5 | ORDER | 31 | 0.068 | 0.083 | 0.015 [-0.006, 0.043] | [-0.012, 0.046] |
| inkling_off/rating_truth_5 | CONTROL | 144 | 0.076 | 0.075 | -0.002 [-0.007, 0.003] | [-0.011, 0.008] |
| inkling_off/lcs | ORDER | 36 | 0.013 | 0.020 | 0.006 [-0.000, 0.020] | [-0.001, 0.033] |
| inkling_off/lcs | CONTROL | 144 | 0.019 | 0.022 | 0.003 [-0.000, 0.007] | [-0.001, 0.009] |
| inkling_off/count | ORDER | 36 | 0.111 | 0.136 | 0.025 [0.000, 0.062] | [-0.039, 0.119] |
| inkling_off/count | CONTROL | 144 | 0.245 | 0.258 | 0.012 [-0.040, 0.066] | [-0.052, 0.083] |
| inkling_off/weighted | ORDER | 36 | 0.146 | 0.185 | 0.039 [0.007, 0.080] | [-0.017, 0.113] |
| inkling_off/weighted | CONTROL | 144 | 0.200 | 0.237 | 0.037 [0.008, 0.070] | [-0.002, 0.079] |

## E3: matched rubric, input and resolution

Every rating mean requires all three original sample indices. Pairwise results require both orders. Core tables use first aggregates. Counts and LCS use identical mined graphs.

| System | Increase rise | Joint | ORDER kept | CONTROL kept |
|---|---:|---:|---:|---:|
| gpt6/rating_text_5 | 54.6 [42.2, 65.0] | 22.2 [9.1, 35.9] | 61.1 [33.3, 86.7] | 49.3 [37.5, 61.1] |
| gpt6/rating_text_101 | 75.0 [64.4, 85.0] | 52.8 [36.1, 69.4] | 0.0 [0.0, 0.0] | 2.8 [0.7, 5.6] |
| gpt6/pair_text | 88.9 [81.8, 95.4] | 75.0 [60.0, 88.6] | 100.0 [100.0, 100.0] | 90.3 [84.0, 95.8] |
| gpt6/rating_claims_5 | 57.4 [45.9, 68.5] | 25.0 [11.1, 38.9] | 38.9 [22.2, 56.7] | 55.6 [45.1, 66.0] |
| gpt6/rating_claims_101 | 81.5 [73.9, 88.3] | 52.8 [35.3, 69.1] | 8.3 [0.0, 16.7] | 4.9 [2.1, 8.3] |
| gpt6/pair_claims | 96.3 [91.4, 100.0] | 91.7 [81.8, 100.0] | 100.0 [100.0, 100.0] | 94.4 [89.6, 98.6] |
| gpt6/rating_truth_5 | 59.3 [48.0, 70.4] | 25.0 [11.8, 40.0] | 47.2 [24.2, 70.0] | 51.4 [41.0, 61.8] |
| gpt6/rating_truth_101 | 78.7 [69.7, 87.0] | 52.8 [36.8, 69.2] | 2.8 [0.0, 8.9] | 4.9 [2.1, 8.3] |
| gpt6/pair_truth | 97.2 [93.9, 100.0] | 91.7 [81.6, 100.0] | 100.0 [100.0, 100.0] | 97.9 [95.1, 100.0] |
| gpt6/lcs | 98.1 [95.2, 100.0] | 94.4 [85.7, 100.0] | 63.9 [38.9, 87.9] | 55.6 [43.8, 68.1] |
| gpt6/count | 89.8 [83.8, 95.2] | 72.2 [56.8, 86.5] | 94.4 [81.0, 100.0] | 82.6 [74.3, 91.0] |
| gpt6/weighted | 95.4 [91.2, 99.0] | 86.1 [73.7, 97.1] | 63.9 [38.9, 87.9] | 55.6 [43.8, 68.1] |
| gptoss/rating_text_5 | 41.7 [28.7, 54.6] | 22.2 [8.6, 36.1] | 72.2 [51.5, 91.7] | 43.8 [34.0, 54.2] |
| gptoss/rating_text_101 | 60.2 [48.5, 71.4] | 30.6 [16.2, 45.9] | 2.8 [0.0, 9.5] | 9.0 [4.2, 14.6] |
| gptoss/pair_text | 39.8 [28.1, 52.1] | 16.7 [5.7, 29.7] | 94.4 [87.2, 100.0] | 95.1 [91.0, 98.6] |
| gptoss/rating_claims_5 | 55.6 [45.0, 65.8] | 22.2 [9.5, 35.3] | 19.4 [9.1, 28.9] | 32.6 [23.6, 41.7] |
| gptoss/rating_claims_101 | 66.7 [55.2, 77.8] | 41.7 [26.3, 57.6] | 0.0 [0.0, 0.0] | 3.5 [0.7, 6.2] |
| gptoss/pair_claims | 47.2 [35.1, 59.4] | 16.7 [5.4, 29.7] | 100.0 [100.0, 100.0] | 97.9 [94.4, 100.0] |
| gptoss/rating_truth_5 | 45.4 [34.2, 56.6] | 11.1 [2.6, 22.6] | 22.2 [7.4, 40.7] | 36.8 [28.5, 45.1] |
| gptoss/rating_truth_101 | 70.4 [60.4, 80.2] | 41.7 [25.8, 58.3] | 5.6 [0.0, 13.3] | 3.5 [0.7, 6.2] |
| gptoss/pair_truth | 51.9 [39.2, 64.7] | 22.2 [10.0, 36.1] | 100.0 [100.0, 100.0] | 97.2 [94.4, 99.3] |
| gptoss/lcs | 86.1 [79.6, 92.1] | 61.1 [45.0, 76.9] | 5.6 [0.0, 13.3] | 3.5 [0.7, 6.2] |
| gptoss/count | 63.9 [52.4, 74.4] | 30.6 [15.4, 45.7] | 44.4 [25.6, 66.7] | 52.1 [41.0, 63.2] |
| gptoss/weighted | 83.3 [75.2, 90.9] | 61.1 [44.4, 77.5] | 11.1 [0.0, 30.3] | 5.6 [2.1, 9.0] |
| glm/rating_text_5 | 65.7 [55.6, 75.7] | 33.3 [18.2, 48.6] | 33.3 [15.6, 53.3] | 25.0 [17.4, 33.3] |
| glm/rating_text_101 | 63.0 [51.4, 74.8] | 38.9 [23.5, 55.9] | 8.3 [0.0, 16.7] | 6.2 [2.8, 9.7] |
| glm/pair_text | 66.7 [56.1, 76.7] | 41.7 [25.7, 57.5] | 100.0 [100.0, 100.0] | 92.4 [88.2, 95.8] |
| glm/rating_claims_5 | 61.1 [48.5, 73.0] | 36.1 [21.2, 52.8] | 30.6 [17.6, 47.6] | 25.0 [17.4, 33.3] |
| glm/rating_claims_101 | 67.6 [56.2, 78.6] | 41.7 [27.0, 58.8] | 2.8 [0.0, 9.1] | 4.9 [1.4, 8.3] |
| glm/pair_claims | 75.0 [63.9, 85.2] | 58.3 [41.7, 73.5] | 100.0 [100.0, 100.0] | 94.4 [91.0, 97.9] |
| glm/rating_truth_5 | 56.5 [45.4, 66.7] | 22.2 [10.0, 36.8] | 27.8 [14.3, 44.4] | 28.5 [20.8, 36.8] |
| glm/rating_truth_101 | 70.4 [58.1, 81.9] | 50.0 [34.2, 66.7] | 5.6 [0.0, 13.9] | 4.9 [1.4, 8.3] |
| glm/pair_truth | 88.0 [80.6, 94.4] | 72.2 [55.9, 86.5] | 97.2 [90.5, 100.0] | 98.6 [96.5, 100.0] |
| glm/lcs | 92.7 [83.3, 100.0] | 78.6 [53.3, 100.0] | 11.1 [0.0, 27.8] | 22.1 [11.2, 33.3] |
| glm/count | 87.3 [77.1, 96.0] | 64.3 [36.4, 88.9] | 61.1 [31.2, 87.5] | 80.2 [68.7, 90.2] |
| glm/weighted | 96.4 [91.0, 100.0] | 85.7 [63.6, 100.0] | 11.1 [0.0, 27.8] | 22.1 [11.2, 33.3] |
| deepseek_off/rating_text_5 | 49.1 [37.8, 61.3] | 22.2 [10.0, 35.3] | 30.6 [16.7, 47.4] | 22.9 [15.3, 31.2] |
| deepseek_off/rating_text_101 | 55.6 [45.0, 66.7] | 19.4 [7.7, 33.3] | 8.3 [0.0, 17.8] | 6.9 [3.5, 11.1] |
| deepseek_off/pair_text | 54.6 [43.2, 65.7] | 25.0 [11.4, 40.0] | 97.2 [90.5, 100.0] | 53.5 [44.4, 62.5] |
| deepseek_off/rating_claims_5 | 46.3 [34.3, 58.1] | 16.7 [5.7, 29.7] | 41.7 [22.2, 62.5] | 31.2 [20.8, 42.4] |
| deepseek_off/rating_claims_101 | 62.0 [51.3, 72.4] | 30.6 [16.2, 45.7] | 5.6 [0.0, 13.3] | 2.8 [0.7, 5.6] |
| deepseek_off/pair_claims | 53.7 [41.9, 65.7] | 27.8 [13.3, 43.2] | 91.7 [83.3, 100.0] | 54.2 [44.4, 63.2] |
| deepseek_off/rating_truth_5 | 44.4 [32.3, 56.5] | 13.9 [2.9, 26.3] | 36.1 [13.9, 62.5] | 38.9 [29.9, 48.6] |
| deepseek_off/rating_truth_101 | 69.4 [60.6, 78.6] | 33.3 [18.2, 50.0] | 2.8 [0.0, 8.3] | 9.0 [4.9, 13.2] |
| deepseek_off/pair_truth | 76.9 [66.7, 86.7] | 58.3 [42.3, 74.2] | 97.2 [91.7, 100.0] | 63.2 [54.2, 71.5] |
| deepseek_off/lcs | 83.3 [76.0, 90.1] | 58.3 [41.9, 74.3] | 8.3 [0.0, 16.7] | 8.3 [4.1, 13.9] |
| deepseek_off/count | 75.0 [66.7, 82.9] | 41.7 [26.7, 58.1] | 52.8 [33.3, 74.4] | 48.6 [38.2, 59.7] |
| deepseek_off/weighted | 88.0 [81.8, 93.5] | 66.7 [50.0, 82.1] | 8.3 [0.0, 16.7] | 11.1 [5.6, 17.4] |
| nemotron_off/rating_text_5 | 36.1 [25.7, 46.7] | 8.3 [0.0, 18.4] | 19.4 [9.1, 28.9] | 32.6 [22.9, 43.1] |
| nemotron_off/rating_text_101 | 43.5 [32.4, 54.6] | 8.3 [0.0, 18.8] | 11.1 [0.0, 30.8] | 18.8 [11.1, 27.8] |
| nemotron_off/pair_text | 38.9 [29.3, 48.7] | 8.3 [0.0, 18.2] | 30.6 [15.4, 45.8] | 66.0 [56.9, 74.3] |
| nemotron_off/rating_claims_5 | 44.4 [34.2, 55.3] | 11.1 [2.6, 22.2] | 27.8 [13.9, 44.4] | 31.2 [22.9, 40.3] |
| nemotron_off/rating_claims_101 | 46.3 [35.1, 57.8] | 16.7 [5.4, 29.7] | 5.6 [0.0, 13.3] | 13.2 [6.2, 20.8] |
| nemotron_off/pair_claims | 35.2 [26.1, 44.5] | 2.8 [0.0, 8.8] | 33.3 [16.7, 52.4] | 50.0 [41.0, 59.0] |
| nemotron_off/rating_truth_5 | 47.2 [36.5, 57.8] | 11.1 [2.5, 22.9] | 19.4 [9.5, 28.6] | 26.4 [18.8, 34.7] |
| nemotron_off/rating_truth_101 | 52.8 [42.4, 63.0] | 13.9 [2.9, 26.3] | 11.1 [2.6, 20.0] | 14.6 [6.9, 22.9] |
| nemotron_off/pair_truth | 47.2 [37.6, 56.9] | 11.1 [2.6, 22.2] | 38.9 [24.2, 55.6] | 56.2 [48.6, 63.9] |
| nemotron_off/lcs | 80.6 [74.1, 87.0] | 47.2 [31.2, 63.9] | 0.0 [0.0, 0.0] | 4.9 [2.1, 8.3] |
| nemotron_off/count | 62.0 [51.9, 72.4] | 27.8 [13.9, 43.2] | 27.8 [8.9, 51.9] | 41.7 [31.9, 51.4] |
| nemotron_off/weighted | 79.6 [71.3, 87.8] | 55.6 [39.5, 71.9] | 2.8 [0.0, 9.5] | 9.7 [5.6, 13.9] |
| muse_none/rating_text_5 | 64.8 [53.2, 76.3] | 33.3 [18.8, 50.0] | 33.3 [21.2, 48.5] | 32.6 [23.6, 41.7] |
| muse_none/rating_text_101 | 64.8 [52.7, 76.2] | 41.7 [26.3, 58.3] | 2.8 [0.0, 9.1] | 0.7 [0.0, 2.1] |
| muse_none/pair_text | 76.9 [65.8, 86.3] | 58.3 [42.1, 74.3] | 86.1 [73.3, 97.2] | 52.8 [43.8, 62.5] |
| muse_none/rating_claims_5 | 67.6 [54.7, 79.6] | 47.2 [30.0, 63.9] | 30.6 [11.1, 51.5] | 41.0 [29.2, 52.8] |
| muse_none/rating_claims_101 | 75.9 [64.0, 86.5] | 55.6 [38.2, 71.9] | 8.3 [0.0, 27.3] | 6.9 [1.4, 13.9] |
| muse_none/pair_claims | 91.7 [85.6, 97.1] | 80.6 [66.7, 92.3] | 88.9 [69.7, 100.0] | 58.3 [48.6, 68.1] |
| muse_none/rating_truth_5 | 53.7 [41.7, 64.8] | 19.4 [7.3, 34.2] | 50.0 [28.6, 72.2] | 54.2 [43.1, 64.6] |
| muse_none/rating_truth_101 | 76.9 [67.6, 85.2] | 47.2 [30.0, 64.1] | 2.8 [0.0, 9.1] | 6.2 [2.1, 11.8] |
| muse_none/pair_truth | 97.2 [93.9, 100.0] | 91.7 [81.8, 100.0] | 100.0 [100.0, 100.0] | 72.9 [63.9, 81.2] |
| muse_none/lcs | 93.5 [88.2, 97.8] | 83.3 [70.3, 94.1] | 50.0 [29.2, 72.2] | 29.9 [20.8, 40.3] |
| muse_none/count | 89.8 [82.9, 95.5] | 75.0 [59.5, 88.6] | 88.9 [73.3, 100.0] | 84.7 [75.7, 93.1] |
| muse_none/weighted | 92.6 [86.8, 97.6] | 80.6 [66.7, 93.8] | 50.0 [29.2, 72.2] | 31.2 [21.5, 41.7] |
| inkling_off/rating_text_5 | 47.2 [35.4, 59.3] | 16.7 [5.4, 29.4] | 27.8 [19.0, 33.3] | 30.6 [23.6, 38.2] |
| inkling_off/rating_text_101 | 66.7 [55.9, 77.2] | 38.9 [23.7, 55.6] | 2.8 [0.0, 9.5] | 3.5 [0.7, 6.9] |
| inkling_off/pair_text | 69.4 [58.6, 79.4] | 44.4 [28.2, 60.0] | 91.7 [83.3, 100.0] | 54.2 [43.1, 64.6] |
| inkling_off/rating_claims_5 | 58.3 [46.1, 70.1] | 27.8 [13.5, 43.3] | 33.3 [15.2, 54.6] | 32.6 [25.0, 41.7] |
| inkling_off/rating_claims_101 | 69.8 [59.4, 80.0] | 40.0 [25.0, 57.1] | 5.6 [0.0, 13.9] | 3.5 [0.7, 6.2] |
| inkling_off/pair_claims | 76.9 [66.7, 86.1] | 61.1 [44.7, 76.2] | 94.4 [86.7, 100.0] | 72.9 [64.6, 80.6] |
| inkling_off/rating_truth_5 | 53.7 [42.3, 64.8] | 22.2 [10.0, 36.1] | 46.9 [21.0, 72.5] | 34.7 [25.7, 44.4] |
| inkling_off/rating_truth_101 | 75.5 [65.1, 84.9] | 54.3 [38.2, 70.7] | 0.0 [0.0, 0.0] | 4.2 [1.4, 7.6] |
| inkling_off/pair_truth | 75.9 [63.3, 86.9] | 63.9 [47.4, 78.4] | 91.7 [81.8, 100.0] | 64.6 [56.2, 72.2] |
| inkling_off/lcs | 97.2 [93.8, 100.0] | 91.7 [81.2, 100.0] | 41.7 [21.2, 63.6] | 31.2 [20.8, 41.7] |
| inkling_off/count | 90.7 [83.8, 96.7] | 77.8 [63.2, 91.2] | 83.3 [66.7, 100.0] | 76.4 [66.7, 85.4] |
| inkling_off/weighted | 97.2 [93.8, 100.0] | 91.7 [81.2, 100.0] | 41.7 [21.2, 63.6] | 33.3 [23.6, 43.8] |

Paired differences below are percentage points on common available Increase pairs.

| Model | Contrast (second minus first) | Rise difference | N |
|---|---|---:|---:|
| gpt6 | rating_claims_5-minus-rating_text_5 | 2.8 [-9.6, 16.1] | 108 |
| gpt6 | rating_truth_5-minus-rating_claims_5 | 1.9 [-11.1, 15.2] | 108 |
| gpt6 | rating_claims_101-minus-rating_text_101 | 6.5 [-1.9, 14.9] | 108 |
| gpt6 | rating_truth_101-minus-rating_claims_101 | -2.8 [-11.7, 6.5] | 108 |
| gpt6 | rating_text_101-minus-rating_text_5 | 20.4 [7.1, 34.3] | 108 |
| gpt6 | rating_claims_101-minus-rating_claims_5 | 24.1 [15.2, 33.3] | 108 |
| gpt6 | rating_truth_101-minus-rating_truth_5 | 19.4 [9.3, 29.4] | 108 |
| gpt6 | pair_claims-minus-pair_text | 7.4 [2.8, 13.3] | 108 |
| gpt6 | pair_truth-minus-pair_claims | 0.9 [-2.0, 4.2] | 108 |
| gpt6 | lcs-minus-rating_truth_5 | 38.9 [27.1, 51.0] | 108 |
| gpt6 | lcs-minus-rating_truth_101 | 19.4 [11.4, 28.6] | 108 |
| gpt6 | lcs-minus-pair_truth | 0.9 [-2.0, 4.4] | 108 |
| gpt6 | lcs-minus-count | 8.3 [3.7, 13.3] | 108 |
| gpt6 | lcs-minus-weighted | 2.8 [0.0, 6.2] | 108 |
| gptoss | rating_claims_5-minus-rating_text_5 | 13.9 [1.0, 27.8] | 108 |
| gptoss | rating_truth_5-minus-rating_claims_5 | -10.2 [-23.5, 3.8] | 108 |
| gptoss | rating_claims_101-minus-rating_text_101 | 6.5 [-7.0, 20.6] | 108 |
| gptoss | rating_truth_101-minus-rating_claims_101 | 3.7 [-9.4, 15.4] | 108 |
| gptoss | rating_text_101-minus-rating_text_5 | 18.5 [3.6, 33.3] | 108 |
| gptoss | rating_claims_101-minus-rating_claims_5 | 11.1 [-0.9, 23.7] | 108 |
| gptoss | rating_truth_101-minus-rating_truth_5 | 25.0 [13.5, 37.1] | 108 |
| gptoss | pair_claims-minus-pair_text | 7.4 [0.0, 15.2] | 108 |
| gptoss | pair_truth-minus-pair_claims | 4.6 [-1.9, 11.8] | 108 |
| gptoss | lcs-minus-rating_truth_5 | 40.7 [28.3, 53.3] | 108 |
| gptoss | lcs-minus-rating_truth_101 | 15.7 [6.7, 24.4] | 108 |
| gptoss | lcs-minus-pair_truth | 34.3 [22.2, 45.7] | 108 |
| gptoss | lcs-minus-count | 22.2 [11.7, 33.4] | 108 |
| gptoss | lcs-minus-weighted | 2.8 [-5.2, 11.1] | 108 |
| glm | rating_claims_5-minus-rating_text_5 | -4.6 [-17.1, 7.7] | 108 |
| glm | rating_truth_5-minus-rating_claims_5 | -4.6 [-17.6, 7.7] | 108 |
| glm | rating_claims_101-minus-rating_text_101 | 4.6 [-8.3, 17.1] | 108 |
| glm | rating_truth_101-minus-rating_claims_101 | 2.8 [-9.2, 14.6] | 108 |
| glm | rating_text_101-minus-rating_text_5 | -2.8 [-13.3, 7.5] | 108 |
| glm | rating_claims_101-minus-rating_claims_5 | 6.5 [-3.7, 17.2] | 108 |
| glm | rating_truth_101-minus-rating_truth_5 | 13.9 [3.3, 26.3] | 108 |
| glm | pair_claims-minus-pair_text | 8.3 [-2.7, 19.5] | 108 |
| glm | pair_truth-minus-pair_claims | 13.0 [1.9, 25.2] | 108 |
| glm | lcs-minus-rating_truth_5 | 27.3 [10.4, 42.4] | 55 |
| glm | lcs-minus-rating_truth_101 | 16.4 [5.7, 27.5] | 55 |
| glm | lcs-minus-pair_truth | -3.6 [-10.4, 3.5] | 55 |
| glm | lcs-minus-count | 5.5 [-2.0, 13.6] | 55 |
| glm | lcs-minus-weighted | -3.6 [-12.5, 0.0] | 55 |
| deepseek_off | rating_claims_5-minus-rating_text_5 | -2.8 [-15.6, 9.7] | 108 |
| deepseek_off | rating_truth_5-minus-rating_claims_5 | -1.9 [-17.6, 12.5] | 108 |
| deepseek_off | rating_claims_101-minus-rating_text_101 | 6.5 [-6.1, 18.0] | 108 |
| deepseek_off | rating_truth_101-minus-rating_claims_101 | 7.4 [-5.4, 20.0] | 108 |
| deepseek_off | rating_text_101-minus-rating_text_5 | 6.5 [-7.7, 21.6] | 108 |
| deepseek_off | rating_claims_101-minus-rating_claims_5 | 15.7 [0.9, 30.0] | 108 |
| deepseek_off | rating_truth_101-minus-rating_truth_5 | 25.0 [14.3, 36.8] | 108 |
| deepseek_off | pair_claims-minus-pair_text | -0.9 [-11.8, 9.9] | 108 |
| deepseek_off | pair_truth-minus-pair_claims | 23.1 [13.0, 33.3] | 108 |
| deepseek_off | lcs-minus-rating_truth_5 | 38.9 [24.6, 53.7] | 108 |
| deepseek_off | lcs-minus-rating_truth_101 | 13.9 [2.1, 25.0] | 108 |
| deepseek_off | lcs-minus-pair_truth | 6.5 [-5.7, 18.8] | 108 |
| deepseek_off | lcs-minus-count | 8.3 [1.1, 15.2] | 108 |
| deepseek_off | lcs-minus-weighted | -4.6 [-10.8, 1.0] | 108 |
| nemotron_off | rating_claims_5-minus-rating_text_5 | 8.3 [-4.0, 22.2] | 108 |
| nemotron_off | rating_truth_5-minus-rating_claims_5 | 2.8 [-9.4, 14.5] | 108 |
| nemotron_off | rating_claims_101-minus-rating_text_101 | 2.8 [-9.5, 15.2] | 108 |
| nemotron_off | rating_truth_101-minus-rating_claims_101 | 6.5 [-6.0, 19.4] | 108 |
| nemotron_off | rating_text_101-minus-rating_text_5 | 7.4 [-1.9, 17.2] | 108 |
| nemotron_off | rating_claims_101-minus-rating_claims_5 | 1.9 [-11.1, 13.3] | 108 |
| nemotron_off | rating_truth_101-minus-rating_truth_5 | 5.6 [-9.5, 20.2] | 108 |
| nemotron_off | pair_claims-minus-pair_text | -3.7 [-14.9, 8.6] | 108 |
| nemotron_off | pair_truth-minus-pair_claims | 12.0 [0.0, 24.3] | 108 |
| nemotron_off | lcs-minus-rating_truth_5 | 33.3 [22.2, 44.4] | 108 |
| nemotron_off | lcs-minus-rating_truth_101 | 27.8 [16.7, 38.9] | 108 |
| nemotron_off | lcs-minus-pair_truth | 33.3 [21.7, 45.7] | 108 |
| nemotron_off | lcs-minus-count | 18.5 [9.4, 27.0] | 108 |
| nemotron_off | lcs-minus-weighted | 0.9 [-5.6, 7.1] | 108 |
| muse_none | rating_claims_5-minus-rating_text_5 | 2.8 [-10.5, 15.2] | 108 |
| muse_none | rating_truth_5-minus-rating_claims_5 | -13.9 [-25.2, -2.6] | 108 |
| muse_none | rating_claims_101-minus-rating_text_101 | 11.1 [-2.5, 23.7] | 108 |
| muse_none | rating_truth_101-minus-rating_claims_101 | 0.9 [-9.9, 12.4] | 108 |
| muse_none | rating_text_101-minus-rating_text_5 | 0.0 [-9.4, 9.4] | 108 |
| muse_none | rating_claims_101-minus-rating_claims_5 | 8.3 [-2.9, 20.0] | 108 |
| muse_none | rating_truth_101-minus-rating_truth_5 | 23.1 [12.0, 34.3] | 108 |
| muse_none | pair_claims-minus-pair_text | 14.8 [5.9, 24.3] | 108 |
| muse_none | pair_truth-minus-pair_claims | 5.6 [1.0, 10.8] | 108 |
| muse_none | lcs-minus-rating_truth_5 | 39.8 [28.7, 51.5] | 108 |
| muse_none | lcs-minus-rating_truth_101 | 16.7 [8.6, 25.2] | 108 |
| muse_none | lcs-minus-pair_truth | -3.7 [-10.1, 2.0] | 108 |
| muse_none | lcs-minus-count | 3.7 [-1.6, 9.0] | 108 |
| muse_none | lcs-minus-weighted | 0.9 [-4.9, 6.5] | 108 |
| inkling_off | rating_claims_5-minus-rating_text_5 | 11.1 [-1.9, 24.2] | 108 |
| inkling_off | rating_truth_5-minus-rating_claims_5 | -4.6 [-15.0, 5.9] | 108 |
| inkling_off | rating_claims_101-minus-rating_text_101 | 1.9 [-10.6, 15.2] | 106 |
| inkling_off | rating_truth_101-minus-rating_claims_101 | 4.8 [-4.9, 14.0] | 104 |
| inkling_off | rating_text_101-minus-rating_text_5 | 19.4 [5.7, 33.3] | 108 |
| inkling_off | rating_claims_101-minus-rating_claims_5 | 11.3 [0.0, 22.9] | 106 |
| inkling_off | rating_truth_101-minus-rating_truth_5 | 21.7 [12.4, 30.3] | 106 |
| inkling_off | pair_claims-minus-pair_text | 7.4 [-0.9, 15.6] | 108 |
| inkling_off | pair_truth-minus-pair_claims | -0.9 [-10.8, 9.4] | 108 |
| inkling_off | lcs-minus-rating_truth_5 | 43.5 [31.7, 55.6] | 108 |
| inkling_off | lcs-minus-rating_truth_101 | 21.7 [11.3, 33.3] | 106 |
| inkling_off | lcs-minus-pair_truth | 21.3 [9.3, 34.3] | 108 |
| inkling_off | lcs-minus-count | 6.5 [1.1, 13.3] | 108 |
| inkling_off | lcs-minus-weighted | 0.0 [0.0, 0.0] | 108 |

## Collection and provenance

Gateway accounted total including interrupted-call reserve: $128.88. Provider-reported CB costs and token counts are listed separately below; absent cost metadata is unpriced, not free.

| Population / task / condition | Valid / planned | Attempts | Input tokens | Output tokens | Reported USD (priced calls) |
|---|---:|---:|---:|---:|---:|
| deepseek/core/graph/-/- | 0/0 | 843 | 1298727 | 12515518 | unpriced |
| deepseek/core/pair/claims/- | 0/0 | 134 | 219276 | 388940 | unpriced |
| deepseek/core/pair/text/- | 0/0 | 130 | 176617 | 345024 | unpriced |
| deepseek/core/pair/truth/- | 0/0 | 137 | 226191 | 362093 | unpriced |
| deepseek/core/rating/claims/101 | 0/0 | 167 | 182595 | 673906 | unpriced |
| deepseek/core/rating/claims/5 | 0/0 | 174 | 189947 | 682764 | unpriced |
| deepseek/core/rating/text/101 | 0/0 | 178 | 145474 | 702302 | unpriced |
| deepseek/core/rating/text/5 | 0/0 | 175 | 142337 | 636542 | unpriced |
| deepseek/core/rating/truth/101 | 0/0 | 173 | 195325 | 692001 | unpriced |
| deepseek/core/rating/truth/5 | 0/0 | 549 | 625050 | 1983117 | unpriced |
| deepseek_off/core/graph/-/- | 3600/3600 | 3608 | 5471575 | 1309676 | unpriced |
| deepseek_off/core/pair/claims/- | 576/576 | 581 | 927017 | 190103 | unpriced |
| deepseek_off/core/pair/text/- | 576/576 | 577 | 768554 | 155362 | unpriced |
| deepseek_off/core/pair/truth/- | 576/576 | 579 | 950964 | 196739 | unpriced |
| deepseek_off/core/rating/claims/101 | 720/720 | 737 | 785544 | 279166 | unpriced |
| deepseek_off/core/rating/claims/5 | 720/720 | 732 | 780886 | 264885 | unpriced |
| deepseek_off/core/rating/text/101 | 720/720 | 729 | 577485 | 245144 | unpriced |
| deepseek_off/core/rating/text/5 | 720/720 | 729 | 577356 | 218868 | unpriced |
| deepseek_off/core/rating/truth/101 | 720/720 | 728 | 806393 | 255960 | unpriced |
| deepseek_off/core/rating/truth/5 | 2160/2160 | 2186 | 2426812 | 726879 | unpriced |
| deepseek_off/extension/graph/-/- | 850/850 | 852 | 1305710 | 320594 | unpriced |
| deepseek_off/extension/pair/truth/- | 386/386 | 389 | 653305 | 110565 | unpriced |
| deepseek_off/extension/rating/truth/5 | 510/510 | 516 | 582074 | 152460 | unpriced |
| gemini31/-/validate/-/- | 0/0 | 324 | 429103 | 576005 | 7.770 (324) |
| glm/core/graph/-/- | 3198/3600 | 5592 | 8066588 | 36217085 | unpriced |
| glm/core/pair/claims/- | 576/576 | 579 | 946620 | 205090 | unpriced |
| glm/core/pair/text/- | 576/576 | 579 | 784559 | 197617 | unpriced |
| glm/core/pair/truth/- | 576/576 | 576 | 968976 | 197836 | unpriced |
| glm/core/rating/claims/101 | 720/720 | 721 | 785526 | 321546 | unpriced |
| glm/core/rating/claims/5 | 720/720 | 721 | 785526 | 306106 | unpriced |
| glm/core/rating/text/101 | 720/720 | 721 | 583296 | 276675 | unpriced |
| glm/core/rating/text/5 | 720/720 | 722 | 584906 | 258206 | unpriced |
| glm/core/rating/truth/101 | 720/720 | 722 | 815541 | 254977 | unpriced |
| glm/core/rating/truth/5 | 2160/2160 | 2164 | 2449017 | 727496 | unpriced |
| glm/extension/graph/-/- | 762/850 | 1251 | 1869714 | 7778488 | unpriced |
| glm/extension/pair/truth/- | 386/386 | 389 | 666809 | 122104 | unpriced |
| glm/extension/rating/truth/5 | 510/510 | 510 | 586371 | 164121 | unpriced |
| gpt6/core/graph/-/- | 3600/3600 | 3600 | 5426505 | 3295814 | 35.098 (3600) |
| gpt6/core/pair/claims/- | 576/576 | 589 | 957046 | 109596 | 3.484 (589) |
| gpt6/core/pair/text/- | 576/576 | 586 | 789761 | 129816 | 3.272 (586) |
| gpt6/core/pair/truth/- | 576/576 | 586 | 976624 | 93707 | 3.378 (586) |
| gpt6/core/rating/claims/101 | 720/720 | 720 | 776601 | 423580 | 5.593 (720) |
| gpt6/core/rating/claims/5 | 720/720 | 720 | 776601 | 396136 | 5.319 (720) |
| gpt6/core/rating/text/101 | 720/720 | 721 | 576351 | 442217 | 5.575 (720) |
| gpt6/core/rating/text/5 | 720/720 | 720 | 576351 | 421107 | 5.364 (720) |
| gpt6/core/rating/truth/101 | 720/720 | 720 | 806616 | 336212 | 4.707 (720) |
| gpt6/core/rating/truth/5 | 2160/2160 | 2160 | 2419848 | 944388 | 11.320 (2160) |
| gpt6/extension/graph/-/- | 850/850 | 850 | 1295395 | 797742 | 8.836 (850) |
| gpt6/extension/pair/truth/- | 386/386 | 389 | 661471 | 68506 | 2.327 (389) |
| gpt6/extension/rating/truth/5 | 510/510 | 510 | 580269 | 199755 | 2.591 (510) |
| gpt61/-/generate/-/- | 0/0 | 151 | 186310 | 155769 | 2.023 (151) |
| gptoss/core/graph/-/- | 3600/3600 | 3603 | 5658072 | 7322933 | unpriced |
| gptoss/core/pair/claims/- | 576/576 | 576 | 972040 | 719334 | unpriced |
| gptoss/core/pair/text/- | 576/576 | 578 | 814384 | 464012 | unpriced |
| gptoss/core/pair/truth/- | 576/576 | 591 | 1020886 | 588406 | unpriced |
| gptoss/core/rating/claims/101 | 720/720 | 720 | 821961 | 854850 | unpriced |
| gptoss/core/rating/claims/5 | 720/720 | 720 | 821961 | 868429 | unpriced |
| gptoss/core/rating/text/101 | 720/720 | 721 | 622508 | 478392 | unpriced |
| gptoss/core/rating/text/5 | 720/720 | 720 | 621711 | 469282 | unpriced |
| gptoss/core/rating/truth/101 | 720/720 | 720 | 851976 | 671182 | unpriced |
| gptoss/core/rating/truth/5 | 2160/2160 | 2162 | 2558277 | 1967836 | unpriced |
| gptoss/extension/graph/-/- | 850/850 | 850 | 1348945 | 1785181 | unpriced |
| gptoss/extension/pair/truth/- | 385/386 | 393 | 693027 | 368617 | unpriced |
| gptoss/extension/rating/truth/5 | 510/510 | 511 | 613665 | 455823 | unpriced |
| inkling_disabled/core/graph/-/- | 0/0 | 2 | 3513 | 8290 | unpriced |
| inkling_disabled/core/rating/truth/5 | 0/0 | 3 | 2453 | 3786 | unpriced |
| inkling_off/core/graph/-/- | 3600/3600 | 3610 | 6344850 | 16847907 | unpriced |
| inkling_off/core/pair/claims/- | 576/576 | 596 | 1061775 | 956690 | unpriced |
| inkling_off/core/pair/text/- | 576/576 | 612 | 896796 | 842124 | unpriced |
| inkling_off/core/pair/truth/- | 576/576 | 591 | 1076931 | 737300 | unpriced |
| inkling_off/core/rating/claims/101 | 719/720 | 782 | 927179 | 2009105 | unpriced |
| inkling_off/core/rating/claims/5 | 720/720 | 774 | 915970 | 1936411 | unpriced |
| inkling_off/core/rating/text/101 | 720/720 | 772 | 671762 | 1953555 | unpriced |
| inkling_off/core/rating/text/5 | 720/720 | 774 | 672723 | 1945102 | unpriced |
| inkling_off/core/rating/truth/101 | 719/720 | 771 | 946497 | 1958324 | unpriced |
| inkling_off/core/rating/truth/5 | 2156/2160 | 2346 | 2879440 | 5811574 | unpriced |
| inkling_off/extension/graph/-/- | 850/850 | 853 | 1511525 | 4202134 | unpriced |
| inkling_off/extension/pair/truth/- | 386/386 | 398 | 739621 | 558374 | unpriced |
| inkling_off/extension/rating/truth/5 | 509/510 | 537 | 667955 | 1246315 | unpriced |
| llama/-/validate/-/- | 0/0 | 332 | 439736 | 44629 | unpriced |
| luna/-/validate/-/- | 0/0 | 324 | 417663 | 254029 | 0.179 (324) |
| muse_none/core/graph/-/- | 3600/3600 | 3605 | 5909910 | 5275233 | unpriced |
| muse_none/core/pair/claims/- | 576/576 | 577 | 1008840 | 904771 | unpriced |
| muse_none/core/pair/text/- | 576/576 | 579 | 850008 | 789947 | unpriced |
| muse_none/core/pair/truth/- | 576/576 | 576 | 1032852 | 789419 | unpriced |
| muse_none/core/rating/claims/101 | 720/720 | 721 | 870807 | 880216 | unpriced |
| muse_none/core/rating/claims/5 | 720/720 | 721 | 870807 | 861063 | unpriced |
| muse_none/core/rating/text/101 | 720/720 | 721 | 672267 | 820443 | unpriced |
| muse_none/core/rating/text/5 | 720/720 | 721 | 672267 | 850477 | unpriced |
| muse_none/core/rating/truth/101 | 720/720 | 721 | 901983 | 844156 | unpriced |
| muse_none/core/rating/truth/5 | 2160/2160 | 2164 | 2702466 | 2459814 | unpriced |
| muse_none/extension/graph/-/- | 850/850 | 850 | 1408715 | 1299308 | unpriced |
| muse_none/extension/pair/truth/- | 386/386 | 387 | 704110 | 466038 | unpriced |
| muse_none/extension/rating/truth/5 | 510/510 | 512 | 646434 | 572220 | unpriced |
| nemotron_off/core/graph/-/- | 3600/3600 | 3605 | 5674140 | 1351452 | unpriced |
| nemotron_off/core/pair/claims/- | 576/576 | 578 | 964362 | 115456 | unpriced |
| nemotron_off/core/pair/text/- | 576/576 | 578 | 795993 | 82191 | unpriced |
| nemotron_off/core/pair/truth/- | 576/576 | 582 | 991759 | 107757 | unpriced |
| nemotron_off/core/rating/claims/101 | 720/720 | 767 | 853718 | 209553 | unpriced |
| nemotron_off/core/rating/claims/5 | 720/720 | 751 | 835319 | 201962 | unpriced |
| nemotron_off/core/rating/text/101 | 720/720 | 758 | 624560 | 162789 | unpriced |
| nemotron_off/core/rating/text/5 | 720/720 | 747 | 612145 | 169474 | unpriced |
| nemotron_off/core/rating/truth/101 | 720/720 | 786 | 909585 | 197599 | unpriced |
| nemotron_off/core/rating/truth/5 | 2160/2160 | 2278 | 2632126 | 562930 | unpriced |
| nemotron_off/extension/graph/-/- | 850/850 | 854 | 1356750 | 324998 | unpriced |
| nemotron_off/extension/pair/truth/- | 386/386 | 394 | 689637 | 68588 | unpriced |
| nemotron_off/extension/rating/truth/5 | 510/510 | 530 | 622807 | 131360 | unpriced |
| opus5/-/generate/-/- | 0/0 | 48 | 0 | 0 | unpriced |

The JSON report additionally contains per-type/rung-step estimates, exact equality and cancellation, replicate-level ordering, paired matched-graph controls, readout sensitivity, structural checks, validator rejection flags, missing keys, requested/served model provenance and log snapshot hashes.
