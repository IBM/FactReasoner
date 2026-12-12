# LoCoBench completed-experiment checkpoint: 12 December 2026

This checkpoint adds the verified results for claim-list order, independent
complete-evaluator repeats, automatic versus oracle passage selection, and
alternative rating instructions. All 52,320 eligible test keys succeeded.
Collection and analysis verification finished at 00:41 UTC on 12 December.

The semantic-pair, new-question/writer and four-text distance pilots failed their
development admission gates. Their test construction was not run. Successful
evaluator collection does not imply that these controls were obtained.

## Saved in Git

Under `results/locobench_arr_experiments_7_12_20261211/`:

- `analysis.json`, `final_verification.json` and `status.json`;
- `selection.json` and `development_gates.json`;
- `extraction_diagnostics.json`;
- `E10a/analysis.json`, the archived saved-output score-change analysis.

The LoCoBench paper directory includes the revised manuscript and PDF, thematic
figures and tables, numerical presentation data with source hashes, and the
consolidation audit. The earlier checkpoint remains documented in
[EXPERIMENT_CHECKPOINT_20261211.md](EXPERIMENT_CHECKPOINT_20261211.md).

## Remaining local archives

Raw API logs, prompt caches, the large frozen input manifest, detailed pair-change
observations, and construction candidates remain local. Hashes in the analyses
and verification records can refer to these omitted files. Full statistical
reproduction and regeneration of every presentation asset require those archives;
building the PDF uses the committed paper assets alone. Collection commands are
unnecessary for rebuilding the paper and can issue new paid requests.

Both human studies remain pending. Submissions, answer keys and coordinator
audits are excluded from this checkpoint and from the experimental analysis.
