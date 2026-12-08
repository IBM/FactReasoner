# Plan: LCS with open-weight miners on the 240-family LoCoBench test split (2026-12-06)

## Goal

Score all 1,192 responses of `data/locobench-slot3-test` with five new mined arms, then evaluate
LCS and its variants on them with the existing evaluation (`scripts/arr_slot3_eval.py`):

| arm | miner | model | endpoint |
|---|---|---|---|
| `graph_glm` | graph-level, K=5, `k5-tv2` | GLM-5.3 (`rits/zai-org/glm-5-3`) | CurveBender (CB) |
| `graph_deepseek` | graph-level, K=5, `k5-tv2` | DeepSeek-V4.1-Flash (`rits/deepseek-ai/DeepSeek-V4.1-Flash-1017`) | CB |
| `graph_llama` | graph-level, K=5, `k5-tv2` | Llama-3.3-70B | RITS (resume: 244 of 1,192 done on the 48-family subset) |
| `pair_glm` | windowed pairwise, w=4, `slot3` | GLM-5.3 | CB |
| `pair_deepseek` | windowed pairwise, w=4, `slot3` | DeepSeek-V4.1-Flash | CB |

Credentials come from `.env`: `CB_BASE_URL` / `CB_AUTH_TOKEN` and `RITS_API_KEY`. No paid gateway calls.

Variants come free from the stored graphs, since `arr_slot3_eval.py` computes every readout per arm:
- LCS at the verdict world (`lambda`) and at the asserted world (`lambda_assert`);
- the mean marginal;
- the signed weight sum and count, deduplicated sum, independent and linear evidence;
- the `_assert` versions of these.

## What the code does today (findings)

- **Graph miner** (`locoeval/graph_miner.py:ChatClient`) supports `rits` and `openai` backends.
  - The `openai` key comes from `spec.api_key` or `OPENAI_API_KEY`, so CB needs its own key source.
  - `MAX_TOKENS = 16000`.
  - RITS sampling uses temperature 0.7; the `openai` backend leaves the provider default.
  - There is no way to send extra request parameters (`reasoning_effort`, `chat_template_kwargs`).
- **Pairwise miner** (`strategy slot3`) goes through `fact_reasoner.backends.build_backend`. NLI is
  read from **token logprobs** of the label (`nli_method logprobs`, `surrogate_logprobs`
  strengths). The existing pair arms made about 30 calls per response (36k–37k calls per arm).
- **Cost of existing arms**, per response, median:
  - `graph_gptoss` 105 s, about 10k completion tokens;
  - `graph_llama` 162 s on the subset (the launcher note says about 8 min on a slow day);
  - `pair_gptoss` 62 s.
- **CB in the judge sweep:**
  - GLM-5.3 at `reasoning_effort=low`: about 5 s and 200–400 tokens per call.
  - DeepSeek with thinking: 10–60 s and 1.1k–7.8k tokens per call; 209 of 3,779 absverd calls hit the 16k cap.
- **Arm registration:** arms are listed in `scripts/run_slot3_test_eval.sh` (launcher),
  `scripts/arr_slot3_eval.py` (`MINED`) and `scripts/locobench_reference.py` (`LCS_ARMS`, figure).

## Phase 0: probes (free, about 30 min)

1. **CB logprobs.** Send one NLI-style call to GLM-5.3, DeepSeek-think and DeepSeek-nothink with
   `logprobs=true, top_logprobs=5`. Check that `choices[0].logprobs.content` exists and covers
   the answer `content`, not the reasoning. If not, look for direct RITS endpoints for these two
   models (the CB ids are `rits/...`), which return logprobs natively.
2. **CB cache.** Send the same graph prompt twice. Check that the samples differ, and that
   `LOCOBENCH_NO_CACHE`'s `no-cache` body is honoured. K=5 needs independent samples.
3. **Graph prompt on 2 responses per model.** Record latency, completion and reasoning tokens,
   `finish_reason`, parse success, and whether `temperature` 0.7 is accepted.
4. **Llama on RITS.** Time one graph call to re-estimate the full run.

Go/no-go:
- A pairwise arm without logprobs (and no RITS fallback) is dropped, not switched to another NLI
  method, so it stays comparable to `pair_gptoss` and `pair_llama`.
- Probes decide `max_tokens` (expect 32k for DeepSeek-think graph calls) and the shard counts.

## Phase 1: code (small, tested on the dev split)

1. **Model inventory.** `ModelSpec` and `load_model_specs` gain two fields:
   - `api_key_env`: the env var name, resolved when the inventory is loaded and never written to records;
   - `params`: extra request body, e.g. `{"reasoning_effort": "low"}`.

   Add `glm-5.3` and `deepseek-v4.1-flash` entries to `configs/rits_models.json` with backend
   `openai`, `base_url` from CB and `api_key_env: CB_AUTH_TOKEN`.
2. **`ChatClient`:** pass `params` as `extra_body`, add a per-spec `max_tokens` override, set
   temperature 0.7 for parity with the RITS graph arms (unless a probe shows the model rejects
   it), and keep the `no-cache` body.
3. **Pairwise backend:** the same `params`/key path through `build_backend`, and confirm that a raw
   CB model id is accepted and logprobs are requested.
4. **Tests:** unit tests for the spec fields (key never serialized), then one dev-split family per new
   arm end to end (`results/arr2027_slot3/`), checking that records parse and LCS is computed.

## Phase 2: runs (CB and RITS, detached, resumable)

- Add the five arms to `run_slot3_test_eval.sh` (`ARMS`/`SHARDS`). Run `graph_llama` on the full
  split, resuming from the subset records and sample cache, with `LOCOBENCH_NO_CACHE=1`.
- Order:
  1. pairwise arms first (many short calls; GLM about 3 h and DeepSeek about 8 h at 16 workers,
     to be re-estimated in Phase 0);
  2. then the graph arms (about 6k long calls each; roughly 1–2 days for GLM and DeepSeek,
     and Llama limited by RITS).
- Do not run CB arms in parallel with other CB-heavy jobs, to avoid rate limits.
- **Completion check per arm:** 1,192 records, 0 failed cells, the `call_error_rate`, the
  `finish_reason=length` rate and the parse-failure rate. Cells that fail are re-run on resume.

## Phase 3: evaluation (offline)

1. Register the arms in `arr_slot3_eval.py` (`MINED`) and run it on the test split.
   - This rewrites `docs/arr2027/coherence/numbers_slot3.tex`. Existing macros must be unchanged;
     diff to verify.
   - Every variant gets rise / kept / tolerant kept / separation / joint, per type, plus the dominance
     split (incomparable / reversed / identical mined graphs).
2. Report:
   - per arm and variant, against the existing four arms;
   - whether the variants' ranking holds across miners;
   - reasoning-model caveats: weights near 0/1 when the label follows long reasoning; DeepSeek
     truncation.
3. Paper use (decide after the numbers):
   - LoCoBench Figure 4 graph-score rows and App. G;
   - the coherence paper's variants tables.

   Both are regenerated by scripts, never by hand.

## Decisions for the user

1. **DeepSeek reasoning:**
   - graph arm: thinking on (default; matches the sweep's Figure 4 config);
   - pairwise arm: thinking on as well, or off (fast; the label's logprob is read directly, as
     with Llama).

   Recommended: on for graph; probe both for pairwise and pick on logprob availability.
2. **GLM:** `reasoning_effort=low`, as in the sweep, since the default exhausts 16k tokens.
3. **Temperature 0.7** for the CB graph arms, for parity with gpt-oss and Llama.
4. **Where the results go:** the LoCoBench paper, the coherence paper, or both.
