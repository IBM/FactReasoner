Exploratory ContraDoc/ChatProtect debugging results, 12 December 2026.

See [the analysis](../../docs/arr2027/coherence/NATURAL_CONTRADICTION_DEBUG_20261212.md) for interpretation and limitations. These runs leave the paper's original datasets and results intact.

- `audit_summary.json`: historical votes for both miners on 830 ChatProtect pairs and 891 ContraDoc documents.
- `data_audit.json`: demo rows, duplicate verdict loss, and ContraDoc reference endpoint checks.
- `pilot_manifest.json`: frozen 80-item diagnostic selection, with sampling strata and baseline results.
- `pilot_summary.json`: 148 completed GPT-6 tasks; counts by stratum and call usage.
- Local ignored files: `audit_rows.json`, `pilot_results.json`, `pilot_jobs.json`, and `calls/` (content-addressed requests and completions).

Reproduce from the repository root:

```sh
.venv/bin/python scripts/ext_contradiction_debug.py audit
.venv/bin/python scripts/ext_contradiction_debug.py prepare
.venv/bin/python -u scripts/ext_contradiction_debug.py run --workers 8
.venv/bin/python scripts/ext_contradiction_debug.py summarize
.venv/bin/python -m pytest -q tests/test_ext_contradiction_debug.py
```

Only `run` makes API calls. The default endpoint is the existing `gpt-6-sol` inventory entry. The manifest is deliberately stratified by baseline outcome, so pooled pilot counts must not be presented as population accuracy. The `target_oracle` mode reveals ContraDoc's annotated evidence and is only a localization diagnostic.
