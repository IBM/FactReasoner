# X1 extraction analysis

11,865 saved aggregate graphs; maximum saved-score discrepancy 8.33e-16.
0 conflicting pair observations quarantined. Unknown pairs are unassessed, not false positives.

Agreement is with released model-derived annotations. Bootstrap intervals use 5,000 question-cluster draws; repeated outputs are averaged before family-balanced recovery summaries.

| Historical single-response extractor | Edited exact recovery | Background exact recovery |
|---|---:|---:|
| GPT-6 | 99.7% [99.3, 100.0] | 98.0% [97.4, 98.7] |
| gpt-oss | 96.8% [95.6, 97.9] | 90.0% [88.6, 91.4] |
| Llama 3.3 | 63.4% [59.3, 67.1] | 57.9% [55.4, 60.3] |

Oracle changes replace both structure and weights on assessed pairs, retain unassessed factors, and can introduce failures. See analysis.json for paired rescues/new failures and separate historical, fresh-core and extension populations.
The archived closed-world whole-graph F1 remains unchanged. No human-study information is used.
