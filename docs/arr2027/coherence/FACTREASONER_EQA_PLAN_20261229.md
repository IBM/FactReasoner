# FactReasoner (FR2) verdicts on the unedited ExpertQA answers

Plan, 2026-12-29. Steps 0–3 have run (results in §9). Predictions P5–P8 were fixed before Step 1. This file fixes the configuration, the probe criteria
and the predictions (P5–P8) **before** any FactReasoner call. Results that are not in this file are
reported as exploratory.

## 1. Purpose

The ExpertQA verdict test (paper §4.2 "Verdicts on natural text"; App. C "Template edits with
expert verdicts"; design in `OPTION_B_PLAN.md`, B2) ran end to end with a custom
evidence-aware GPT-6 verifier prompt. That verifier flags only 25.9% of the inserted false
conclusions F, and CS then falls on 19.4% of false and 10.2% of true derivations. This run adds the
paper's own pipeline as a second verifier:

1. **A real pipeline.** §3.1 says verdicts can come from FactReasoner's posteriors thresholded at
   1/2; this makes the natural-text test use one.
2. **Posteriors.** FactReasoner returns a posterior η_i per claim, which allows the first
   natural-text test of soft verdicts. So far that test exists only with simulated posteriors on
   LoCoBench.
3. **A check on the diagnosis.** If the low recall of F is mostly about ExpertQA's labels
   (`scripts/arr_eqa_verifier_diag.py`: the experts left 53 of the 80 missed F unrevised), a
   different verifier should show the same pattern.

The preregistered GPT-6 arm (P1–P4) stays as reported. FR2 is an **additional arm**, never a
replacement.

## 2. Inputs

- **Answers:** the 109 unedited ExpertQA answers of `data/ext/eqa-verdict/items.jsonl`
  (`check == "orig"`), with 881 claims in total (median 8, max 20). Azure's content filter blocked
  one answer for the GPT-6 verifier; FR2 runs on all 109, and the comparison with GPT-6 uses the
  108 both arms share.
- **Atoms:** the claims as given, in `pos` order, so that verdicts align with the mined graphs
  claim by claim. No atomization, revision or decontextualization (`has_atoms=True`,
  `revise_atoms=False`).
- **Query:** the ExpertQA question.
- **Edited answers:** verdicts are read on the unedited answer and applied to its `dfalse`/`dtrue`
  versions, exactly as the GPT-6 arm does. The inserted sentence restates existing claims, so the
  claims are the same and no re-mining is needed. The mined graphs are the existing GPT-6
  graph-level records in `results/ext/eqa-verdict/arms/graph_gpt6`.

## 3. Pipeline configuration (frozen)

| Setting | Value | Why |
|---|---|---|
| Pipeline | `factreasoner`, `pipeline_version="v2"` (FR2) | Context–atom relations only, duplicate contexts removed, contexts not restricted to their own atom (`_FR_VERSIONS["v2"]` in `runner.py`) |
| Retrieval | `service_type="google"` (Serper, `SearchAPI`; key `SERPER_API_KEY` from `.env`) | As requested |
| `top_k` | 3 (repo default) | |
| Query builder, summarizer | off (`use_query_builder=False`, `use_summarizer=False`) | Search on the claim text; no extra LLM calls |
| Passages | **`passage_mode="ranked"`, `passages_per_page=2`** (added to `SourceRetriever`/`FactualityRunner` 2026-12-29). Fetch up to 15 Serper hits in rank order and keep the first 3 valid pages. Read the **whole** page: `<p>` and `<li>` blocks in document order; nav/header/footer/aside/form dropped; PDFs up to 20 pages. Split into 1,000-character chunks with 200 of overlap. Rank the chunks against the claim by granite-embedding-30m-english cosine, **within the page only**. Keep the best 2, overlaps merged, in page order, joined by " [...] "; dot leaders stripped. The NLI premise is `Context.get_text()` = Serper snippet + these passages | Replaces the default `"head"` mode (the first 4,000 characters of `<p>` text), which misses the passage closest to the claim on 12/59 probe pages and all list text (24/59 pages have > 1,000 characters of `<li>`). The repo's old `use_in_memory_vectorstore` path shared one store across pages and queries and is now an alias for ranked mode |
| Search cache | `cache_dir=results/ext/eqa-verdict/fr2/search_cache`. The cache is fuzzy: a cached query is reused for a new one with `token_sort_ratio` ≥ 90 (`search_api.py`) | Reproducible; no repeated Serper calls. Near-identical claims can share results; acceptable, logged |
| Page filter | The retriever's keyword filter no longer rejects pages that mention "chatgpt" or "factscore" (dropped 2026-12-29 at the user's request; `_page_usable`). Hugging Face "dataset viewer" pages are still rejected | That filter rejected ordinary pages, more often once whole pages are read |
| Leakage filter | drop hits from ExpertQA's own distribution: `github.com/chaitanyamalaviya/ExpertQA`, `huggingface.co/datasets/*expertqa*`, arXiv 2309.07852, and any hit whose title or snippet names ExpertQA (`leaks()` in `scripts/arr_eqa_fr2_run.py`) | The labels must not be retrievable. The pages the answers cite stay allowed: they are legitimate evidence |
| NLI method | `nli_method="direct"` (`INSTRUCTION_NLI_DIRECT`: few-shot, no reasoning, label only; probability from the renormalized top-20 label mass) | The "fast" prompt: the label is the first token, so its logprob is a real posterior rather than the ~1.0 of the chain-of-thought prompt |
| NLI pair policy | `nli_mode="all_pairs"` (FAITHFUL) | Keeps FR2's graph exactly. Note: the runner's default `nli_mode="fast"` is the *provenance pair preset*, not the fast prompt, and would change FR2's graph. It is the fallback only if cost forces it (§6) |
| Priors | repo defaults: atom 0.5, context 0.9; `use_priors=False` (the runner's default; frozen in Step 0) | |
| Inference | Merlin MAR, as the repo does | |
| Verdict | x_i = 1 iff P(a_i = 1) > 0.5 (the assessor's "S"); an atom with no non-neutral relation stays at exactly 0.5 and counts as false | Same as the paper's binary convention (UNSURE counts as false); also report the share of atoms at exactly 0.5 |

### NLI model (CurveBender, no reasoning)

| Model | Reasoning off? | Label logprobs (memory, probes of 2026-12-06/07) | Role |
|---|---|---|---|
| **NVIDIA-Nemotron-3-Ultra-550B** | yes: off by default; send `chat_template_kwargs={"enable_thinking": false}` explicitly | informative (−0.01 vs −5.3 on Yes/No), ~1.6 s per call | **primary** |
| DeepSeek-V4.1-Flash-1017 | yes, with `enable_thinking: false` | passed through; saturation on the direct prompt untested | backup, only if Nemotron fails Step 0 |
| GLM-5.3, Muse-Spark-Open, Inkling-2-Small | cannot be fully disabled | saturate (GLM, Muse) | excluded |

Backend: Mellea `OpenAIBackend` (`backend="openai"`, `base_url=$CB_BASE_URL`, key from
`$CB_AUTH_TOKEN`) with `params={"chat_template_kwargs": {"enable_thinking": false}}`
(`experiments/config.py` already supports `params`). CurveBender does not cache identical
requests, so no no-cache flag is needed.

## 4. Steps

**Step 0 — probe (no FR2 run yet; ~60 NLI calls, ~20 Serper calls).**
1. Confirm that Mellea forwards `chat_template_kwargs` and `logprobs/top_logprobs=20` to
   CurveBender, and that the response has zero reasoning tokens. If Mellea drops the field, add
   pass-through of `params` as `extra_body` in `backends.build_backend` (with a unit test) before
   anything else.
2. Run `INSTRUCTION_NLI_DIRECT` on 30 ExpertQA claim–passage pairs: 10 with a likely entailment,
   10 with a likely contradiction, 10 borderline. Draw them with a fixed seed from the Serper results
   of 10 answers that are **not** among the 109 (the same raw file has 2,177 answers).
3. **Pass criteria (fixed now):** ≥ 28/30 outputs parse to a label; zero reasoning tokens; label
   probabilities not saturated, meaning fewer than half of the 30 are ≥ 0.999 *and* their standard
   deviation is ≥ 0.05. If Nemotron fails, run the same probe on DeepSeek-Flash with thinking off;
   if both fail, stop and report back.
4. Record the frozen defaults (page fetch, chunking, `use_priors`) in this file.

**Step 0 result (2026-12-29): PASS, Nemotron-3-Ultra-550B** (`python scripts/arr_eqa_fr2_run.py probe`;
`results/ext/eqa-verdict/fr2/probe/nemotron/`). Strata, seed 20261229, one claim per answer, questions
outside the 109: E (support Complete + Definitely correct; cited evidence), B (support Partial; cited
evidence), C (expert-incorrect; first Serper context), plus S (E claims; first Serper context;
informational).

| Criterion | Result |
|---|---|
| parse ≥ 28/30 | 30/30 |
| reasoning | 0 reasoning tokens, 0 reasoning characters (`chat_template_kwargs.enable_thinking=false` sent) |
| logprobs | requested (`logprobs=True, top_logprobs=20`) and returned on 40/40 |
| p ≥ 0.999 on fewer than half | 1/30 |
| stdev ≥ 0.05 | 0.166 |

Median 6 completion tokens and 2.2 s per call. Labels: E 7 entailment / 3 neutral; B 3 / 1 contradiction /
6 neutral; C 6 entailment / 1 contradiction / 3 neutral; S 4 entailment / 6 neutral. All 20
Serper searches returned 3 contexts with page text; no leakage hits.

Notes from the probe:
- A first attempt returned all-neutral p = 1.0 (the extractor's fallback). The cause was the probe's
  own request-capture wrapper: Mellea filters options against `inspect.signature(Completions.create)`,
  and the bare wrapper hid `logprobs`. Fixed with `functools.wraps`; the library is unaffected.
- **Expert-incorrect claims are mostly *entailed* by the first Serper page (6/10, 1/10
  contradicted).** Many ExpertQA answers come from retrieve-and-read systems, so Serper tends to find
  the same pages the answer was written from. FR2 checks support, not truth, so expect low recall
  of F (P5 is consistent with this). Raw ExpertQA claims carry citation markers ("[2]"). The run uses
  the cleaned atom texts of `items.jsonl` as search queries.

**Passage comparison (2026-12-29, `python scripts/arr_eqa_fr2_run.py compare-passages`).** On the
20 Serper claims of the probe (C and S), with the same cached searches, Nemotron scored each claim
against its 3 contexts in both modes (60 pairs each; the same page in 59 of 60):

| Mode | entailment / contradiction / neutral | claims with a non-neutral context | premise chars (median) |
|---|---|---|---|
| head (first 4,000) | 28 / 1 / 31 | 13/20 | 4,179 |
| **ranked (2 chunks)** | 30 / 1 / 29 | 14/20 | 1,816 |

Six labels changed (4 neutral → entailment, 2 entailment → neutral), and all the ranked passages are on
topic. Ranked mode is adopted: at least as much evidence at 43% of the premise length, so the NLI
calls also get cheaper. Library change: `src/fact_reasoner/core/retriever.py`, `runner.py`, tests in
`tests/test_ranked_passages.py`.

**Step 1 — retrieval.** Serper for the 109 queries and 881 claims (about 990 searches), through the
cache, with the leakage filter. Report: contexts per atom, the share of atoms with no usable
context, and the number of filtered hits.

**Steps 1–2 run together, per answer:** `python scripts/arr_eqa_fr2_run.py run` (resumable; output `results/ext/eqa-verdict/fr2/nemotron/fr2_orig.jsonl`, holding per-claim posteriors, contexts, relations and leaked hits; Merlin `/Users/radu/git/merlin/build_boost192/merlin`). Smoke test on one answer: 12 atoms, 29 contexts, 74 non-neutral relations, 33 s, no fallbacks.

**Step 2 — FR2.** All 109 answers with the frozen configuration. Save per answer: atoms, contexts,
relations with their NLI probabilities, marginals, verdicts. Output:
`results/ext/eqa-verdict/fr2/<model>/`. Upper bound ≈ Σ 3·A² ≈ 24.5k NLI calls (premises of ~1.8k characters) before duplicate
removal. At ~1.6 s per call with 8 in parallel, that is about 1.5 hours.

**Step 3 — analysis (no model calls).** Extend `scripts/arr_optb_eqa_eval.py` with two worlds:
`fr2` (hard verdicts) and `fr2_soft` (x* ~ η, flat priors, expectations as in the supplement's
soft-verdict proposition). Run `scripts/arr_eqa_verifier_diag.py` on the FR2 verdicts too. Write new
macros only (prefix to be chosen, e.g. `fr`), so the existing `rb`/`ev` files stay byte-identical,
and check that they do.

## 5. Predictions (fixed before Step 1)

At τ = 0.01, on the 108 answers both verifiers cover; same pair definitions as P1–P4.

- **P5 (verifier).** FR2's recall of the expert-incorrect claims is below 50%. As with GPT-6, it is
  higher on the F claims the experts revised than on those they left unrevised.
- **P6 (end to end, the analogue of P4).** At FR2's verdicts, CS falls on at least
  (FR2's recall of F) × (the P1 rate, 89.9%) − 10 points of the false derivations.
- **P7 (false alarms).** At FR2's verdicts, CS falls on at most 15% of the true derivations.
  Rationale: with retrieval and no closed-book knowledge, more correct claims stay at 0.5 and count
  as false, so false alarms may exceed GPT-6's 10.2%.
- **P8 (soft verdicts).** Soft verdicts make CS fall on fewer true derivations than hard FR2
  verdicts do, without lowering the false-derivation fall rate by more than 5 points.

Exploratory, with no prediction: agreement of FR2 with GPT-6 and with the experts (accuracy, both
recalls); Spearman correlation of CS at FR2 verdicts with CS at expert verdicts; LCS and clause
evidence at FR2 verdicts and under soft verdicts.

## 6. Risks and fallbacks

- **Saturation despite the direct prompt.** Step 0 decides; no run before it passes.
- **Atoms at exactly 0.5.** If more than 30% of atoms have no non-neutral relation, report that
  share prominently. Many such claims are true, so this inflates false alarms (P7).
- **Cost or time.** If Step 2 would exceed ~40k calls, fall back to `nli_mode="fast"`
  (provenance pairs) and report it as a deviation, with its recall caveat (`nli_config.py`).
- **Leakage.** The filter is fixed above. Any other hit containing an ExpertQA label string is
  logged and dropped.
- **Reproducibility.** Serper results change over time, so the cache and the retrieved contexts are
  saved and become the reference input.
- **Nondeterminism.** One run, logged as such (`nli_config.py` notes 72 vs 66 non-neutral pairs
  across runs of the same input).

## 7. What goes into the paper

- **App. C:** one row per world (FR2 hard, FR2 soft) in the ExpertQA verdict table, plus a short
  paragraph with P5–P8 marked held or failed, labelled as added after P1–P4.
- **§4.2:** at most one clause in "Verdicts on natural text", for example "…and with FactReasoner's
  posteriors, X% and Y%". It must fit the 8-page limit; otherwise App. C only.
- **Limitations and Conclusion:** if P8 holds, revisit the "scoring against verifier posteriors"
  future-work sentence.

## 8. Files

- New: `scripts/arr_eqa_fr2_run.py` (Steps 0–2), the analysis extension in
  `scripts/arr_optb_eqa_eval.py` (Step 3), `results/ext/eqa-verdict/fr2/`.
- Unchanged: the GPT-6 verifier outputs, the mined graphs and the existing `numbers_optb_eqa.tex` /
  `numbers_eqa_verifier.tex`.


## 9. Results (2026-12-29)

**Run (Steps 1–2).** 109/109 answers, no failures, no NLI parse fallbacks, no leakage hits.
881 claim posteriors; 2,470 contexts (88 without page text); 4,793 non-neutral relations (4,599
entailment, 194 contradiction) from about 22.6k NLI pairs; 50 minutes.

**Evaluation (Step 3)** (`python scripts/arr_eqa_fr2_eval.py --macros numbers_eqa_fr2.tex`, prefix `fq`;
`results/ext/eqa-verdict/fr2/nemotron/eval.json`). Common subset: the 108 answers GPT-6 also covers.
τ = 0.01.

| Verdicts | CS falls on false derivations | CS falls on true derivations |
|---|---|---|
| expert | 89.8 | 6.5 |
| GPT-6 verifier | 19.4 | 10.2 |
| **FR2 hard (η > 0.5)** | **22.2** | **11.1** |
| FR2, claims at exactly 0.5 counted true | 9.3 | 5.6 |
| FR2 soft (E_η) | 48.1 | 29.6 |

Verifier, claim level (874 claims): FR2 accuracy 65.3%; recall 32.4% on expert-incorrect claims and
82.4% on correct ones; 80.8% agreement with GPT-6. 17.0% of claims have posterior exactly 0.5 (no
evidence). On the 108 inserted false conclusions F, FR2 flags 35.2% (GPT-6 25.9%), but 24.1 points of
that are F at exactly 0.5: no evidence counts as false. Spearman of CS at FR2 verdicts against CS at
expert verdicts on the unedited answers: +0.33 (soft +0.35).

| Prediction | Result | |
|---|---|---|
| P5a recall of expert-incorrect claims < 50% | 32.4% | held |
| P5b F flagged more often when revised | 46.5% revised vs 27.7% unrevised | held |
| P6 CS fall on false ≥ F-recall × P1 − 10 | 22.2 ≥ 35.2 × 0.898 − 10 = 21.6 (21.6 with the plan's 89.9) | held, narrowly |
| P7 CS fall on true ≤ 15% | 11.1% | held |
| P8 soft: fewer false alarms, false falls within 5 points | false alarms 29.6% vs 11.1% | **failed** |

Why P8 failed: under soft verdicts, adding a support T→F lowers E_η[CS] by more than τ whenever F
carries real posterior uncertainty. Of the 32 soft false alarms on true derivations, 17 have
0.5 < η_F < 0.99, 9 have η_F = 0.5, 5 have η_F < 0.5, and only 1 has η_F ≥ 0.99. The soft scores follow the
verifier's uncertainty about correct claims, and FR2 is unsure about many of them. Exploratory: the
gap between the two fall rates is wider under soft verdicts (48.1 − 29.6 = 18.5 points) than
under hard ones (11.1) or GPT-6 (9.2).

**Where the falls occur** (macros `fqBd…`; App. C, Table `tab:eqa-cells`). The inserted relation is
violated only when T is true and the conclusion false, so CS can fall only in that cell. False
derivations in it: expert 108 (CS falls 97; 9 of the 11 others already had CS < τ), GPT-6 23 (21),
FR2 30 (24). GPT-6 accepts 80 of the 108 false conclusions and FR2 70; FR2 rejects T on 18. LCS and
clause evidence fall in the cell at least as often as CS, and also outside it (GPT-6, false
derivations: 24 and 22 of 85), from re-mining weights.

In the paper (2026-12-29): App. C paragraphs `app:eqa-fr2` and `app:eqa-cells`; FR2 rows for CS,
LCS and clause evidence in `tab:eqa-verdict`; the breakdown table `tab:eqa-cells`; one clause in §4.2.
