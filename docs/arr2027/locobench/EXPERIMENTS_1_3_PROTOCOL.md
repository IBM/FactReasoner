# Prospective protocol: LoCoBench experiments 1–3

Version: `locobench-arr-experiments-v1-20261209`. Fixed before collecting experiment outputs.
The user authorized these experiments on 2026-12-09. Endpoint connectivity was checked with
neutral READY prompts only. Original data, admission rules, saved results and pending human
study remain unchanged. The extension has its own version, manifest and output directory.

## Population, scope and resources

Select three families per primary-type × domain cell by a SHA-256 ordering seeded 20261209,
without consulting evaluator results. Keep exact-question clusters distinct in the selected
panel. The target is 48 families (12 each CONFLICT, CHAIN, SIGN, ORDER), with their available
CONTROL ladders and all distinct rungs. Publish selected IDs and source hashes before calls.
Do not replace difficult or failed families based on evaluator results.

This is a focused diagnostic panel, suited to substantial paired effects. With 36 independent
increasing families, a conservative binomial reference half-width is about 16 percentage
points; comparisons using dependent rung pairs do not create additional independent families.
Use question-cluster intervals and report uncertainty; do not claim sensitivity to small
model differences. Models: the existing GPT-6-Sol and gpt-oss-120b anchors. Generalization
across vendors is outside this package. Cap gateway-reported costs at $150, reserving budget
for in-flight requests. Internal RITS usage is recorded in tokens, with monetary cost unpriced.

## E1: counterbalanced surface extension

Use every selected increasing family. Rewrite only the primary ladder's edited slot fillers;
keep the template, other fillers, claims, verdicts and intended coupled relations fixed.
Generate three versions of each relevant filler:

- `short`: one family/slot-specific word target shared across all relation states;
- `long`: that target plus 12 words, shared across states;
- `original_length`: the original filler word count for that state.

All generated fillers must contain zero matches from the union of both published inference
and incompatibility marker lexicons. Exact word counts use whitespace splitting. Targets are
fixed from original claim/filler lengths; failed targets may receive at most three generation
attempts, with only structural feedback. No evaluator decisions enter generation or admission.
The remaining response text is byte-identical apart from normalized splice whitespace.

This creates: (a) short/short and long/long relation improvements with exactly matched word
counts and marker counts; (b) short/long invariant pairs with the same gold graph; (c) crossed
increasing pairs where length favors either rung; and (d) original-versus-original_length
same-graph contrasts with matched word count and changed marker wording. The latter measures
sensitivity to marker-neutralizing paraphrases, not an isolated causal effect of a token.
Lexical neutralization does not remove all possible stylistic or semantic cues.

Three model validators independently read the full new response, claims and edited spans,
without intended relation labels or ladder indices. They recover each edited coupling,
direction and local stance, flag changed claims/additional links, and rate fluency. Admit a
response only when at least two validators agree with every expected edited relation and
stance, report preserved claims/no extra links, and give fluency at least 4/5. Freeze the
admission manifest before evaluator calls. Keep all rejected variants and reasons; never
replace selected families with easier ones. Analyze available paired cells and report both
cellwise coverage and the fully admitted factorial subset. No human-study records are used.

SIGN's denial step intentionally changes stance; analyze 01 and 12 separately. Use all three
rungs for strict joint pass only when complete. Compute the original baselines and LCS,
signed count and weighted signed count on identical newly mined graphs. Evaluate aligned
truth-aware 1–5 ratings and truth-aware pairwise judgments on the extension with the same
settings as their original-panel counterparts.

## E2: independent repeats of complete evaluators

For each original-panel response and model, draw 15 fresh graph samples grouped by fixed
indices into three disjoint five-sample aggregates. Require all five valid samples; never
shrink a vote denominator. Reuse the published graph prompt, strict pair-majority vote,
modal sense/direction/band and weight definitions. Also obtain nine fresh aligned truth-aware
1–5 ratings, grouped into three disjoint means of three. The first mean is shared with E3;
sharing across analyses does not make the three aggregate replicates dependent on one another.

Gateway response caching is bypassed; no original output or sample is reused. Retain individual
request IDs, timestamps, prompt hashes, response content, requested settings, returned model,
finish reason, usage and available system fingerprint. Provider default values that are not
returned remain explicitly unknown. Interleave model/condition/run jobs deterministically;
transport retries do not count as new independent replicate indices.

For each score, compare absolute differences between independent aggregates of identical
text with differences between aggregates of CONTROL/ORDER variants. Average all eligible
comparisons within the corresponding item/pair before pooling by question; do not treat every
cross-product as independent data. Report exact equality, mean absolute differences, excess
change under transformation, and the variation of strict ordering/joint pass across replicates.
Provide question-only intervals conditional on runs and nested question/run resampling for
repeat comparisons, labeling the three-run empirical limitation. Keep the original exact-tie
endpoint; select no new equivalence tolerance from this panel.

## E3: matched rubric, information and rating resolution

All conditions use exactly the same material-relation definition and question/response text.
Only the information block changes: no claim list, supplied claims without labels, supplied
claims marked TRUE/FALSE. The common rubric says to use supplied truth labels when available
and infer truth values otherwise; factual accuracy alone is not the target.

Cross the three inputs with integer 1–5 and integer 0–100 response ratings. Use the same verbal
anchors, three calls per item/condition, fixed model-specific sampling settings and a common
4,096-output-token cap. Ask for a brief reason and one bracketed answer. Retain invalid and
truncated calls. Normalize score endpoints to [0,1] for descriptive comparisons; normalization
does not make different resolutions equivalent. Compare rating inputs at fixed scale and
scales at fixed input, on common available pairs.

Pairwise judgments use the same definition and three information conditions, one call per
presentation order. Report explicit equality, cancellation and net preferences separately.
Pairwise judgments remain a different task and are not reusable response scores. Record calls,
tokens and reported cost per evaluated population rather than equating their sampling budgets.

## Analysis and reporting

Freeze the original relative 1e-10 tie rule, strict rise/fall/tie, joint pass, ORDER/CONTROL
kept and pooled/equal-type summaries. Separation is secondary and scale-specific; retain
Lambda/W/LCS sensitivity for identical graph outputs. Use 2,000 paired question-cluster
bootstrap draws, seed 20261209. Treat secondary contrasts as exploratory with unadjusted
intervals; report estimates and intervals rather than counting significance across models.
E1: co-primary diagnostics are matched-cue Increase rise and same-graph length sensitivity.
E2: excess absolute change under CONTROL/ORDER relative to identical-text repeats.
E3: truth-versus-claims and claims-versus-text differences at fixed scale, and fine-versus-coarse
differences at fixed information. Publish per-type/step counts and complete available
populations, including attrition. No construction choice may be changed after viewing evaluator
outcomes; any necessary protocol amendment must be dated and scoped transparently.

## Infrastructure amendment (before any extension outputs)

The provider denied all Opus-5 generation requests with HTTP 403 (explicit IAM service-control
policy deny). No candidate text was produced. Replace the generator with GPT-6.1 and validators
with GPT-6 Luna, Gemini 3.1 Pro and Llama 3.3. Evaluation remains GPT-6-Sol and gpt-oss; the
sample, editing constraints, acceptance threshold, prompts and endpoints are unchanged.
The generator and some validators share a vendor with one evaluator; report that limitation.
Only transport errors, counts and latency were inspected before this amendment, not evaluator
decisions. The empty infrastructure-aborted extension snapshot is retained; it is not an
experimental rejection result. The controller was restarted with completed core calls retained.
A conservative $21.60 reserve covers interrupted calls with unrecorded cost. Denied HTTP 403
requests are not charged as completed model invocations. All raw records remain unchanged.

## User-authorized model expansion

During generation, before extension admission or evaluator results were inspected, the user
requested DeepSeek-V4.1 and GLM-5.3 from CurveBender in addition to GPT-6 and gpt-oss, with all
requests approved and current experiments uninterrupted. Add the same E1–E3 cells for both.
Use the existing request IDs `rits/deepseek-ai/DeepSeek-V4.1-Flash-1017` (default reasoning) and
`rits/zai-org/glm-5-3` (`reasoning_effort=low`, as in the published sweep). Other parameters
remain provider defaults and are recorded as such; item selection, repeats, rating scales,
information conditions and token caps are unchanged. CB collection runs in a separate append-
only log so the original collection continues uninterrupted. The gateway cap continues to
apply to gateway charges; CB usage/cost metadata are reported separately when available.

## Supplemental resource diagnostic (2026-12-10)

Early CB completion logs showed frequent token-limit failures for DeepSeek's default
reasoning setting (at 09:00 UTC, 112/171 rating attempts and 51/80 graph attempts were
truncated). Leave that run active and retain its full fixed-budget results. Add a separately
identified DeepSeek setting with `chat_template_kwargs.enable_thinking=false`, already
supported by the existing model sweep. Run the entire same panel and frozen extension,
with the same prompts, limits, sample indices and retry rule, in `calls-cb-nothink.jsonl`.
Do not pool the two settings or replace unsuccessful default-reasoning calls with successful
non-reasoning calls. This supplemental choice responds to completion counts, rather than
selection of favorable evaluator decisions; it is not a prespecified primary comparison.
The dated machine-readable amendment is `bounded_reasoning_amendment.json` in the result
directory. Four model families now have five separately reported configurations.

## Analysis implementation details

These details resolve implementation choices without changing the frozen endpoints:

- A missing member invalidates its complete three-rating or five-graph aggregate. No later
  run index substitutes for it. Report attempted calls, valid keys, exhausted keys and
  pending keys separately, including tokens consumed by failed calls.
  Local sandbox DNS failures did not reach the provider and do not consume a model-call
  attempt; the failed supplemental launch and approved restart are retained in
  `local_dns_incident.json` and the raw log. Future local DNS failures stop collection
  immediately. This does not alter the running original CB process.
- Graph compilation follows the existing implementation, including probability clamping
  and the 0.45 discount if a voted conflicting relation is marked resolved. The v2 prompt
  does not request that flag; none occurred in the completed anchor samples.
- For E2, average the nine cross-text absolute differences for each variant pair, and
  subtract the mean of the six within-text differences (three distinct run pairs at each
  endpoint). Equality uses the original relative tie convention. Report a separate
  identical-text summary across all complete responses.
- Question-only intervals condition on the three observed complete aggregates. The nested
  sensitivity analysis resamples questions, then selects two distinct observed aggregates
  per response within each sampled question. Reused responses retain the same selected
  runs. The four between-text comparisons and two within-text comparisons have the full
  empirical statistics as their expectations. This two-of-three inner resampling avoids
  artificial self-comparisons; with only three runs, interpret its interval as a limited
  sensitivity analysis rather than a precise estimate of provider variability.
- For E1, audit full-response word and marker counts, not just edited spans. Report all
  original-length paraphrases and, separately, those that actually change lexicon counts.
  Count unchanged-marker paraphrases in their stated population, not as isolated marker
  removals. Report empty complete-factorial populations explicitly.
- Bootstrap intervals can collapse at all-success/all-failure boundaries on small cells.
  Such intervals do not establish population certainty. Secondary intervals are
  unadjusted; paired differences use common available comparisons.

## Requested model replacement (2026-12-10)

The user requested stopping DeepSeek with reasoning and adding Inkling, Muse Spark and
Nemotron without reasoning. The shared DeepSeek/GLM collector was stopped; GLM resumes
alone with successful request keys retained. The 883 valid DeepSeek-default calls remain
archived and are excluded from the active planned population and comparative results.
In-flight calls at the shared-controller stop may lack returned usage/cost; this uncertainty
is recorded. The completed DeepSeek reasoning-off configuration is retained.

All three additions use the same frozen panel, admitted extension, prompts, token caps,
repeat indices and attempt limits. No evaluator score selects items or settings.

| Configuration | CB identifier | Requested controls | Observed reasoning behavior |
|---|---|---|---|
| Nemotron (off) | `rits/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` | `chat_template_kwargs.enable_thinking=false` | No reasoning returned in probes or initial experiment calls |
| Inkling (minimum) | `rits/thinkingmachines/Inkling-2-Small` | `reasoning_effort=none`, `chat_template_kwargs.enable_thinking=false` | Reasoning remains on full requests, especially graphs |
| Muse (minimum) | `rits/meta-models/Muse-Spark-Open-816B-A42B-NVFP4` | `reasoning_effort=none`, `chat_template_kwargs.enable_thinking=false` | Reasoning remains even at this lowest setting |

The user separately authorized Muse and Inkling at their lowest effort after their endpoint
limitations were explained. Their labels must say minimum effort, not reasoning off.
Inkling initially passed a short zero-reasoning probe, but full graph requests revealed
residual reasoning. Its batch was paused for a stronger disable-control check, then resumed
at the original minimum settings after clarification. Successful original keys are retained;
the four-call stronger-control probe is a separate excluded configuration. The historical
internal key `inkling_off` is retained solely for append-only resume compatibility.

The seven active configurations are GPT-6, gpt-oss, GLM-low, DeepSeek-off, Nemotron-off,
Inkling-minimum and Muse-minimum. Stopped/probe configurations never become missing
observations in the active population. The machine-readable replacement amendment and its
hash-addressed versions record the operational changes; all raw calls remain intact.
