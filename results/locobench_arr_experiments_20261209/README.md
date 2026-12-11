# Fresh LoCoBench ARR experiments 1–3

Read `REPORT.md` for estimates and current collection status, and `analysis.json` for complete
counts, intervals, per-type/step results, missing keys, costs and provenance. These are generated
snapshots; pending requests and exhausted retries are distinct. No human-study data are used.

The base design is frozen in `frozen_config.json` and `panel.json` (48 unique questions,
240 responses, selected without evaluator scores). `infrastructure_amendment.json` records the
denied generator replacement and addition of the requested CB models.
`bounded_reasoning_amendment.json` adds a separate, full-panel DeepSeek reasoning-off setting
after default-reasoning truncation was observed; it never replaces default-setting outputs.
`local_dns_incident.json` records a failed local supplemental launch and its approved restart.
`model_replacement_amendment.json` records the requested DeepSeek-default stop and addition
of Nemotron (reasoning off), Inkling and Muse (minimum requested effort, still reasoning).
Inkling's legacy key `inkling_off` reflects the initially requested setting, not its actual
reasoning behavior. Neutral and fixed-index telemetry checks are retained; the four-call
`inkling_disabled` probe is excluded from active comparisons. Amendment versions are preserved
by content hash in `amendments/` so earlier request metadata remains traceable.

Raw append-only logs:

| Log | Population/configurations |
|---|---|
| `calls.jsonl` | Construction, validation, GPT-6 and gpt-oss core/extension |
| `calls-cb.jsonl` | Stopped DeepSeek-default records; continuing GLM low-effort core/extension |
| `calls-cb-nothink.jsonl` | Supplemental DeepSeek reasoning-off core/extension |
| `calls-cb-nemotron.jsonl` | Nemotron reasoning-off core/extension |
| `calls-cb-inkling.jsonl` | Inkling minimum-effort core/extension (reasoning still present) |
| `calls-cb-muse.jsonl` | Muse minimum-effort core/extension (reasoning still present) |
| `calls-cb-inkling-disabled.jsonl` | Excluded four-call check of stronger disable controls |

All prompt texts are keyed by SHA-256 in `prompts/`. Each request retains identifiers,
timestamps, requested settings, served model, output, finish reason, parsed value, token usage
and returned cost. Failed answers remain present. Missing cost is unpriced, not free.
Local blocked DNS records reached no provider and consume neither usage nor a model-call retry.

The construction and analysis protocol is
`docs/arr2027/locobench/EXPERIMENTS_1_3_PROTOCOL.md`. Admitted/rejected extension data are in
`data/locobench-arr-controls-v1`. No admission decision may change after evaluator scoring.

## Offline analysis

From the repository root:

```sh
.venv/bin/python scripts/locobench_experiments_analysis.py
.venv/bin/python scripts/locobench_experiments_paper.py
.venv/bin/python -m pytest -q tests/test_locobench_experiments.py tests/test_locobench_experiments_analysis.py
```

The analyzer records input-log snapshot hashes and the frozen panel/manifest hashes.
`aggregate_scores.json` contains response scores by configuration, protocol and replicate;
`aggregate_graphs.json` contains the exact compiled graphs. `graph_score_cache.json` is
derived, version-keyed computation caching, not a cache of model responses used as new repeats.

`scripts/locobench_experiments_finish.py` watches the existing append-only logs without making
API calls or controlling collectors. It updates `collection_status.json` every 30 seconds,
refreshes analysis/tables/PDF every ten minutes, and performs a final refresh when all planned
keys are valid or have exhausted their fixed attempt limit. Each refresh runs the 13 focused
tests, checks protected input hashes and LaTeX diagnostics, and requires the full main
conclusion to remain on page 8 before replacing the PDF. `finish.log`, `refresh.log` and
`verification.json` record its work. A refresh failure is recorded explicitly and never
marks collection complete. Use `--once` for a single verified snapshot; avoid simultaneous
artifact refreshes.

## Resume collection

Do not launch a second writer for an active log. Once a process exits, these commands resume
only unresolved keys in its designated log, preserving fixed prompts, indices and settings:

```sh
.venv/bin/python scripts/locobench_experiments.py run-evaluators --models gpt6,gptoss --call-file calls.jsonl --workers 128
.venv/bin/python scripts/locobench_experiments.py run-evaluators --models glm --call-file calls-cb.jsonl --workers 64
.venv/bin/python scripts/locobench_experiments.py run-evaluators --models deepseek_off --call-file calls-cb-nothink.jsonl --workers 64
.venv/bin/python scripts/locobench_experiments.py run-evaluators --models nemotron_off --call-file calls-cb-nemotron.jsonl --workers 64
.venv/bin/python scripts/locobench_experiments.py run-evaluators --models inkling_off --call-file calls-cb-inkling.jsonl --workers 64
.venv/bin/python scripts/locobench_experiments.py run-evaluators --models muse_none --call-file calls-cb-muse.jsonl --workers 64
```

Requests require authorized network access and local environment credentials; never copy
credential values into artifacts. An aggregate requires every designated call to be valid.
Do not shrink its denominator, substitute later samples, or pool DeepSeek effort settings.
`protected_sha256.json` records the original benchmark, pending human-study files and
unrelated coherence manuscript for preservation checks.
