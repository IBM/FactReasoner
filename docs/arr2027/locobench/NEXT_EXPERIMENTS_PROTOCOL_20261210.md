# Next LoCoBench experiment package — 10 December 2026

**Status: designed; no new model calls or experiment results.** This protocol follows E1–E3 and addresses the three remaining priorities: stronger surface controls, the contribution of surrounding text, and a stronger full-release single-response judge comparison. The inexpensive extraction analysis has its own [specification](EXTRACTION_ANALYSIS_SPEC_20261210.md).

The proposed experiments are **E4, E5 and E6**, to avoid confusing them with completed E1–E3. Their inputs, outputs and reports will use new versioned directories. The original benchmark, earlier results, companion paper and pending human-study materials are preserved. Nothing here replaces the human study or assumes its results.

## 1. Questions, estimands and intended claims

| Work | Question | Main comparison | What a positive result would support |
|---|---|---|---|
| E4: complete surface controls | Can scores recover relation changes after controlling specified cues? | Complete matched short/long ladders; separate pairs holding stance and factual precision fixed | Sensitivity to the intended relation beyond the controlled counts and selected semantic decoys, in the admitted population |
| E5: surrounding context | How much does the rest of the response matter? | Full text versus two local views; near versus far linked endpoints | The measured contribution of text outside the edited passages, and sensitivity to relation distance |
| E6: strong direct-rating baseline | Does the LCS–judge gap persist with fine ratings and matched call counts? | Five-call LCS versus five-call truth-aware 0–100 ratings, on the full release | A comparison of complete evaluator procedures under the stated inputs and resource settings |
| X1: saved extraction outputs | Which extraction differences accompany ordering and stability failures? | Annotated edited/background pairs; declared negatives; controlled score recomputations | A more specific diagnosis of the relation-extraction pipeline |

Success is an informative measurement, not a required LCS win. Report null and reversed differences. No result here establishes general deductive validity, unrestricted natural-response performance, or human agreement.

## 2. Fixed populations and model configurations

### Selection

[`next_experiments_selection.json`](next_experiments_selection.json) records **48 increasing families**, four per primary-type/domain cell: 16 each CONFLICT, CHAIN and SIGN, across four domains. Their exact stripped questions are disjoint from the earlier 48-question panel. There were 140 eligible families with 138 distinct questions, and every cell could supply four. No evaluator scores were used for selection.

Selection is deterministic: exclude the earlier questions; visit `(primary, domain)` cells lexicographically; order candidates by SHA-256 of `20261210:next:<family_id>`; take the first four whose questions have not already been selected. The repeat subpanel takes zero-based family rank 0 in even-indexed cells and rank 1 in odd-indexed cells: 12 families, balanced across the two assigned generators. The first two families per cell form the 24-family distance subpanel. Do not replace failed or inconvenient families.

These are new **manipulations of existing benchmark families**, not an untouched test split: full-release evaluator outputs already exist. E6 covers all **1,192 responses / 240 families**, with the original 180 increasing ladders, 540 improving pairs and 888 invariance pairs. E4 and E5 are reported separately from that population.

Use the 12 increasing families of `locobench-slot3-pilot` only to debug construction, parsing and admission. Its domains are confounded with type, so it supplies no generalization evidence. IDs overlap textually with test IDs; every key must include the dataset. Freeze prompts and mechanical checks after this development stage and before test-family construction. No evaluator performance may guide prompt development or family admission.

### Evaluators

Use **GPT-6, gpt-oss and Muse** throughout. GPT-6 is the paper's reference anchor, gpt-oss supplies the existing open-weight anchor, and Muse adds a different model family with working collection coverage. This is a declared subset informed by prior work, not a new search for the best model.

| Short name | Full model name | Requested setting |
|---|---|---|
| GPT-6 | GPT-6-Sol | Existing provider defaults; record all returned settings |
| gpt-oss | gpt-oss-120b | Temperature 0.7; retain the previous configuration |
| Muse | Muse-Spark-Open-816B-A42B-NVFP4 | Minimum requested effort; reasoning may remain |

Request model strings and parameters are in [`next_experiments_design.json`](next_experiments_design.json), not in the manuscript's short-name table. Keep existing authorized endpoint configurations. Do not assume that requesting no reasoning disables it, and do not interpret model differences as reasoning-effort effects.

For every primary response, obtain **five graph samples and five independent integer 0–100 ratings**. Reuse E3's material-relation rubric and truth-labelled rating input. Graph extraction receives text and the full supplied claim list; factual labels enter LCS afterward. Thus both procedures have the supplied claims and verdicts available in their pipelines, but their prompts and decomposition differ. This is not an isolation of the scoring formula.

Keep the existing five-sample graph vote and weight rule, verdict world, flat prior, parser and probability clipping. Compute signed-sum scores from the same graphs as a secondary control, with no new calls. At one and three samples, apply the same vote rule with denominator one or three; do not reuse five-sample vote weights. Rating prefixes are arithmetic means. The five-call comparison is primary; the nested 1/3/5 prefixes are descriptive budget curves, not independent replications.

## 3. E4 — Complete matched ladders and semantic decoys

### E4a: six-cell families

For each selected family, jointly construct its three primary rungs at two length regimes: **three short and three long responses**. Rewrite only the relevant slot fillers, leaving the template, claims, truth labels and intended relations fixed. Preserve each original rung's stance across length regimes. Stance can still differ between the original SIGN rungs; that is handled separately in E4b.

Use a common per-slot word target across the three relation states. Under the previous E1 rule, the short target is the larger of the longest original filler for that slot and the two endpoint claims' combined word count plus eight. The long target is twelve words above the short target. Freeze the rule before test construction; adjust it on development families only if mechanically infeasible, and record that amendment. Within each regime, full-response word counts and every published marker-phrase count must match across rungs. All edited fillers must have zero matches in the existing marker lexicons; unedited context stays identical. Publish the exact lexicons, counting convention and per-cell audit, including sentence counts.

Require ordinary subject-matter prose. Validators separately flag commentary that merely announces compatibility between “claims/statements,” fabricated attributions, new factual content, omitted claims and changed stance. Mechanical matching is not a substitute for semantic validation. Matching these features does not eliminate every possible linguistic cue.

Assign the four families in each type/domain cell alternately to GPT-6.1 and DeepSeek with reasoning disabled: 24 each. This balances construction sources, but both rewrite existing templates, so it is not an independent-generator generalization study. A failed provider is an infrastructure failure, not a rejected family; any model substitution requires a dated protocol amendment before candidate outputs from that substitute are inspected.

**Admission unit: the entire six-cell family.** Admit it only when all six responses pass. Keep incomplete families and all rejection records, but do not use their available cells for the primary short-versus-long comparison. This prevents the comparison from silently changing population across regimes.

### E4b: two-cell decoys

Construct one additional two-response contrast per selected family. Hold the claim list, verdicts, stance vector and stance-aware factual precision fixed within the pair, and match full-response word and marker counts. These pairs are admitted separately from the six-cell ladders; do not require eight-cell joint admission or pool their populations.

| Source type | Required semantic contrast | Declared order |
|---|---|---|
| CHAIN | A discourse-only contrast/temporal presentation versus an endorsed inference between the same true claims | Adding the satisfied inference increases the score |
| CONFLICT | A discourse contrast versus an endorsed incompatibility between the same true claims | Removing the violated incompatibility increases the score |
| SIGN | Bare denial of the same false claim versus refutation grounded in the true claim; the false claim is denied in both | Adding the satisfied refutation increases the score |

The CONFLICT/CHAIN pairs must use misleadingly similar surface phrasing without inventing a third claim. Do not assume that a quoted, negated or temporal phrase is logically unlinked: validators must recover the planned relation state. If they cannot, reject the pair. Check the expected order by exact gold-graph scoring with fixed positive weights. In particular, changing factual precision must not explain the SIGN decoy's order.

### Construction, blinding and stopping

Generate a complete six-cell unit, or a complete decoy pair, together. Permit at most three unit attempts, using mechanical failures and standardized validator flags as feedback; never provide evaluator scores. The earliest attempt satisfying all gates is retained. Every attempt remains archived. No test-family replacement, post-result target changes, or selective use of individual successful cells.

Use the previous working validator committee: GPT-6 Luna, Gemini 3.1 Pro and Llama 3.3. Each receives a single complete response, claims and the spans to inspect, with opaque IDs and no intended coupling, rung, type, generator or condition labels. Require at least two of three to agree with every required edited relation/direction/stance, preserve the claims, find no added links and score fluency at least 4/5. Retain all individual readings. Validators also check specified unchanged relations and newly introduced scope/coreference problems. These are model-derived admission decisions with vendor overlap, not human validation.

Freeze the admitted six-cell and decoy manifests before evaluator calls. The collection target is all 48 units of each kind. If fewer than 24 six-cell families survive, or any type has fewer than six, or any type/domain cell is empty, label E4a **feasibility-limited**. Apply the analogous total/type rule to decoys. Report the admitted results and attrition without claiming broad cue robustness; do not relax gates or refill cells after seeing scores.

### Outcomes

- Primary E4a outcome: within each admitted family, strict rise averaged over all three rung pairs and both regimes; then average families equally. Also report joint pass separately by regime, and short-minus-long differences on those same complete families. These are dependent comparisons, not six independent samples per family.
- Primary E4b outcome: strict rise on the admitted two-cell decoys, overall and separately by type. SIGN is the direct test that removes the original stance/precision confound.
- Report original-template lexical baselines, length, marker and factual-precision controls on the new data. Their expected invariance is a mechanical check, not a learned-baseline result. Do not tune a new lexicon on evaluator errors.
- Report exact kept and absolute score changes for each of the three same-rung short/long pairs. On the fixed 12-family subpanel, draw a second disjoint five-call graph aggregate and five-call rating aggregate for every admitted cell, including decoys. Use those new-response repeats to contextualize score movement. Two aggregates provide a limited noise diagnostic, not an equivalence test. Missing subpanel families are not replaced.
- Report results by assigned generator descriptively, without treating the two generators or the three evaluators as independent experimental replications.

At 48 independent families, a conservative binomial 95% half-width is roughly 14 points; at 24 it is about 20 points. This experiment targets large effects and diagnostic counterexamples, not small differences between models. Dependent rung pairs do not increase the independent sample size.

## 4. E5 — Local views and controlled relation distance

### E5a: what does the rest of the text contribute?

Use the **original three primary rungs** of all 48 selected families, independently of E4 admission. Compare three text views:

1. Full response: reuse the exact new E6 request keys for these original responses.
2. Edited passages only: concatenate every primary slot's realized filler in original text order.
3. Local windows: take the sentences containing those fillers plus one preceding and one following sentence per span; merge overlaps and keep original order.

Build spans from saved templates/filler assignments, and verify reconstruction against the released response. Use only exact unique alignment or a deterministic template-splice alignment. Do not guess from evaluator outputs. Ambiguous alignment excludes the whole family from all paired view comparisons and is reported. If the local window equals the full response, retain it but mark it as an ineffective ablation; report a prespecified nontrivial-view subgroup with fewer retained words, without claiming a new independent test.

All views retain the **same question, full claim list, claim order and truth-labelled rating input**. Change only the response text field. Never expose slot IDs, rung indices, expected edges or the competing response. Use the same graph/rating prompts and sampling configuration. This is an oracle localization diagnostic because construction identifies the relevant passages; it does not represent a deployable text-only baseline. It measures the incremental value of surrounding prose **given supplied claims**.

Check that retained passages contain the intended local edit and its endpoint mentions. A trimmed view has fewer stated relations than the full response; do not require its absolute LCS or background-edge recall to match full text. Verify the declared order on the retained intended subgraphs. Compare within-view ordering and joint pass, not raw full-minus-local LCS values. Local-view invariance may be mechanically trivial and is not evidence of semantic robustness.

Primary contrasts are full-minus-passages-only and full-minus-local-window joint pass on common complete families. Report rise, reversals, tie rates, retained word counts and target-edge recovery alongside them. Similar observed performance does not prove context is unnecessary; report intervals rather than equating non-significance with equivalence.

### E5b: near versus far endpoints

Use the fixed **24-family distance subpanel**, eight per increasing type, independently of E4 admission. Construct a new three-rung ladder in two layouts: near and far, giving six cells per family.

Use an identical inventory of self-contained text blocks in both layouts. Move existing intervening blocks rather than adding words, claims or markers. A designated edited relation has endpoint mentions within 0–30 intervening whitespace-delimited words in the near version and 120–180 in the far version. The far text must not locally restate the missing endpoint. The relation-bearing clause and its wording are unchanged. Keep the total text, claim identities/order, stance vector, graph, weights and full-response counts fixed; only block order changes. Counterbalance early/late placement by the two families selected in each type/domain cell and record actual offsets for every rung.

This manipulation also changes placement and discourse organization; it is a controlled relation-separation test, not a perfectly isolated cognitive-distance effect. Validate fluency, scope, references, intended couplings and absence of cross-block links in every cell. Apply the same complete-six-cell admission and three-attempt rule as E4a. Use all 12 increasing development families to debug this construction; do not use test evaluator outputs for it. If fewer than 12 test families survive, or fewer than three per type, report feasibility-limited findings.

The primary contrast is far-minus-near joint pass on the same complete families. Also report target-edge recall, rise and same-rung near/far stability. A distance penalty would identify a context weakness; no observed penalty would bound the effect only at these distances and in this admitted population. This does not turn a roughly 450-word benchmark into a thousands-of-tokens long-context benchmark.

## 5. E6 — Full-release fine ratings and resource curves

Collect new five-call graph and five-call truth-aware 0–100 rating outputs for all 1,192 responses and the three evaluators. Interleave model, task and item jobs deterministically. Every request scores one response independently and hides ladder membership and all other rungs.

The primary comparison is LCS versus direct ratings **within model**, with five calls each and identical complete-family populations. Report joint pass as the primary ordering endpoint, with rise, fall, ties, ORDER kept and CONTROL kept. Retain the original relative `1e-10` tie rule. Supply question-cluster intervals for paired differences, not significance judgments from overlapping marginal intervals. Keep separation secondary and explicitly scale-dependent.

Use fresh calls for this primary comparison. The historical graph samples and E3's three fine ratings can support the offline extraction analysis and resource estimates, but combining old and new requests within a primary aggregate would confound the new budget comparison with collection period. Historical results remain separately visible.

From each five-call sequence, compute fixed first-1/first-3/first-5 budget curves. Compare graph and rating methods at each equal **call count**, and display total input/output tokens and recorded cost as well. Equal calls are not equal tokens or equal reasoning effort. Plot quality against measured resources; do not manufacture equal-token observations by interpolation, omit failed-call costs, or claim dollar parity when an endpoint is unpriced. A fixed five-call mean is not five independent benchmark replications.

There is no new pairwise judge sweep. The existing GPT-6 pairwise control remains a separately labelled easier task. Fine ratings are the stronger direct baseline; retaining simpler graph scores tests whether conclusions depend on LCS itself.

## 6. Analysis, missing outputs and multiplicity

- Fix all manifests, exact prompt bytes, model settings, request keys and source hashes before evaluator calls. The design JSON is not itself an executable runner or a claim that collection is ready.
- Use 5,000 paired bootstrap resamples, seed 20261210, clustering all original and derived texts by exact stripped question. Share draws across methods/conditions; keep all conditions and repeats of a selected family together. Preserve type/domain cells for E4/E5 using stratified question sampling; their selected questions are distinct. Use ordinary question-cluster sampling for E6, where repeated questions can span families.
- Report point estimates and 95% intervals. Primary endpoints are the rows in the estimand table, separately for the three prespecified evaluators. If making formal superiority claims, apply Holm correction across the declared model/contrast family within that experiment; label ordinary intervals as pointwise. Secondary type, generator, distance and prefix diagnostics are exploratory. Do not count the number of significant models as replication evidence.
- Require every assigned sample for an aggregate. A first-3 aggregate needs samples 0–2; it cannot substitute samples 3–4 for missing ones. Use common complete observations for paired methods, conditions and budget curves, and show each method's full available-case results separately. Joint pass needs all three rung scores.
- Distinguish construction rejection from model-call failure. Report candidate/admitted families, response coverage, complete comparisons, exhausted calls and all per-condition denominators. For E6, give worst/best bounds by treating unresolved planned ladders or pairs as failures/successes. Do not impute rejected construction cells as valid text outcomes or extrapolate their admitted performance.
- Disable provider response caching, retain IDs/timestamps/prompt hashes/usage/finish reasons/returned model metadata, and detect duplicate response IDs. Record reasoning tokens when available. Allow at most three provider attempts per request key; distinguish local network failures from provider attempts. Later runs do not replace exhausted sample indices. Any larger-token recovery arm would need a separate version and cannot overwrite the fixed-budget results.
- Bootstrap intervals condition on the sampled outputs except the explicitly repeated E4 subpanel. They do not cover provider drift. Retain raw score changes alongside exact equality; add no threshold selected from test performance.

## 7. Resources and execution order

Nominal evaluator requests assume every candidate unit is admitted. A request is one graph sample or one rating, before retries. Five graphs plus five ratings for three models costs 30 requests per response.

| Component | New responses or aggregates | Nominal requests |
|---|---:|---:|
| E6 full release | 1,192 responses | 35,760 |
| E4a matched ladders | 48 × 6 responses | 8,640 |
| E4b decoys | 48 × 2 responses | 2,880 |
| E4 second aggregates | 12 × 8 responses | 2,880 |
| E5a two trimmed views | 48 × 3 rungs × 2 views | 8,640 |
| E5b distance layouts | 24 × 6 responses | 4,320 |
| **Total** | Full-view E5 outputs reused from E6 | **63,120** |

At three attempts per key, the evaluator-only hard ceiling is 189,360 attempts; it is not the expected workload. Test construction has 120 units (48 six-cell, 48 decoy, 24 distance). Development has 36 units (12 of each kind). Three generation attempts per unit give at most **468 generator requests**. Validating all cells of every attempt with three validators gives at most **6,264 validator requests**, before transport/parse retries. Up to 24 neutral endpoint probes are additional; they must not contain test materials. Generate/validate within bounded queues and keep admission independent of evaluator outcomes.

Extrapolating prior valid-key usage gives approximately **161 million evaluator tokens** across the three models and **$171 in reported GPT-6 evaluator cost**. Construction, validators, changed text lengths and extra failures are additional. gpt-oss and Muse usage was unpriced in the prior logs; unknown dollars are not zero dollars. These are planning estimates, not a total-price quote.

Proposed technical ceilings are **$400 of gateway-reported/reserved cost** and **350 million tokens across all endpoints**, including construction, validation, failed attempts and conservative in-flight reservations. Persist a resource ledger; stop at the first ceiling and report incomplete coverage. Do not silently increase these limits. These ceilings are design choices, not a new user-specified budget or an extra approval requirement.

Recommended order:

1. Implement X1 offline; validate the annotated-pair universe and reproduce existing saved scores. Its findings cannot change this package's selected families or endpoints.
2. Debug E4/E5 construction on the excluded development data and perform neutral endpoint/format checks. Freeze all implementation choices and prompts before test construction; record any amendment to the defaults above.
3. Construct and validate test units, retaining rejections; build the deterministic E5 local views. Freeze admission and alignment manifests.
4. Collect E6 and the admitted E4/E5 responses with an interleaved scheduler and checkpointed resource ledger. Reuse E6 original-response keys for E5 full views exactly once.
5. Produce all prespecified estimates, coverage and resource accounting before revising claims. Update the manuscript only after results are checked; preserve the pending study placeholders.

If time or resources require a smaller subsequent version, the highest-value reduced package is X1 plus E6 and E5a. Declare that scope before its new calls rather than abandoning unfavorable conditions partway through.

## 8. Deliverables and implementation acceptance checks

Planned outputs: a new controls dataset with candidate/admission manifests; append-only call logs; saved aggregate graphs/scores; extraction records; a report JSON with every denominator and interval; and a claim-to-evidence table. Use a new `locobench-arr-controls-v2` dataset and `results/locobench_arr_next_package_20261210/` output directory, without overwriting v1.

Planned figures: (1) matched/decoy ordering with admission counts, (2) full/local and near/far paired differences, (3) full-release joint pass versus exact stability plus token-budget curves, and (4) extraction error categories for edited/background pairs. Use light colors, visible 95% whiskers and panel-specific legends; retain the paper's short model names.

Before collection, meaningful checks must verify: source reconstruction and family selection; disjoint sample indices; six-/two-cell admission; word/marker/stance invariants; intended graph orders; no hidden rung/type fields in rendered evaluator prompts; independent views changing only the text field; correct 1/3/5 vote denominators; restart idempotence; same-family bootstrap pairing; missing-key exclusions; and bounded spending. Do not run human-study analysis or change its materials.

This design task produced this protocol, the extraction specification and the two design/selection JSON files. It did not implement the collection runner, execute X1, generate new candidate text, call models, or change the paper's reported results.
