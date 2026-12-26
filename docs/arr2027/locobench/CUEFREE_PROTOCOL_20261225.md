# Cue-free graph-miner check (Phase 6a), protocol frozen 2026-12-25 before any call

## Question
The generation prompt suggests connectives for each relation sense, and the graph miner's prompt
(`PROMPT_GRAPH_V2`, `src/fact_reasoner/locoeval/graph_miner.py`) lists similar cue phrases in its
sense definitions. Does part of LCS's ordering performance come from this shared cue list?

## Manipulation
`PROMPT_CUEFREE` (in `scripts/locobench_cuefree.py`) is `PROMPT_GRAPH_V2` with every quoted
example phrase removed from the sense definitions ("caused", "led to", "by contrast", "although",
...). Definitions, rules, output schema, menu of senses and coupling map are otherwise unchanged
word for word. Its SHA-256 is recorded in the run directory.

## Population
The 48 families of `docs/arr2027/locobench/next_experiments_selection.json` (selected by hash,
balanced by primary type x domain, before any result): 48 increasing ladders (16 CONFLICT,
16 CHAIN, 16 SIGN) and 47 CONTROL ladders, 238 responses.

## Evaluators and settings
GPT-6 (gateway, provider defaults) and gpt-oss (RITS, temperature 0.7), exactly the settings of
the equal-call run (`results/locobench_arr_next_package_20261210`, E6), max_tokens 16000,
response cache disabled, up to 3 attempts per call. Five samples per response, aggregated by
`locobench_next_common.aggregate` (majority vote, vote share x band midpoint) and scored by
`locobench_next_common.score` (verdict-world LCS), as in E6.

## Comparisons
- **Primary:** joint pass on the 48 increasing ladders, cue-free minus cue-listing, where the
  cue-listing graphs are the E6 five-call aggregates of the same responses (paired by family).
- **Secondary:** rise on increasing pairs (overall and per type); exact kept on CONTROL pairs.
- **Noise yardstick:** the same contrasts between two independent cue-listing draws: E6 minus the
  reference run's graphs (`results/arr2027_slot3_test/arms/graph_{gpt6,gptoss}`), rescored with
  the same `score` function.
- Intervals: 95% question-cluster bootstrap (5,000 draws, seed 20261225), paired.
  Two primary contrasts (one per model), Holm-corrected paired sign-flip permutation p-values.
- Ties: the relative rule of the paper (1e-10).

## Interpretation, fixed in advance
- If cue-free joint pass falls and the interval of the difference excludes zero and the drop
  exceeds the noise yardstick, the shared cue list contributes to LCS's performance on this subset.
- If the difference is within the noise yardstick, the cue list is not shown to matter.
- Either way, the result covers one subset and two extractors; the miner still sees the response,
  whose fillers contain the connectives.

## Not changed
No paper data, release files, study files or earlier run directories are written. Output:
`results/locobench_cuefree_20261225/`.
