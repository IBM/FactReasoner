# Plan: LCS on argument quality (Webis-ArgQuality-20) and fallacies (Touché 2026), in the style of ASAP (2026-12-07)

## Goal

Add two external checks to the coherence paper, both on human-written argumentative text. They run
the same pipeline as ASAP (`scripts/asap_lcs.py`): sample, atomize, mine, verify claims with the
committee, add baselines, then score with a length control. Each has a pilot tag and a held-out
tag, and the predictions are written down before the held-out mining.

| check | question | dataset | unit |
|---|---|---|---|
| **W** | Does LCS order arguments the way human judgments of *logical quality* do, beyond length? | Webis-ArgQuality-20 (Zenodo 3780049, CC-BY 4.0) | debate-portal argument, median 145 words |
| **T** | Does LCS separate fallacious comments from look-alike valid ones exactly where the definition says it should? | Touché 2026 Fallacy (Zenodo 20671661 v2, CC-BY 4.0) | Reddit comment, median 35 words |

The raw files are already downloaded to `/tmp/ext_webis/` and `/tmp/ext_touche_fallacy/data/`.
Copy them to `data/ext/webis-raw/` and `data/ext/touche-raw/`. Both are CC-BY 4.0, so they may be
redistributed with attribution, but keep `raw/` gitignored as with ASAP and commit only the
sampled items.

## What LCS predicts (from the definition and the Λ couplings)

LCS rewards relations that agree with claim truth. In `exteval/exact.py`, a support (entailment)
is violated only at (premise true, conclusion false), an equivalence at mixed truth, and a
contradiction or exclusive relation at (true, true). ASAP showed that, on natural text, the
signal is **support density**; conflicts almost never occur. LCS is neutral on missing or weak
support, and in the asserted world every claim is true.

- **W:** Webis's logical-quality prompt asks for "a clearly stated claim that is supported by
  relevant and sufficient evidence combined in a plausible way". This is support density plus
  plausibility, so LCS should track it, as with ASAP. The verdict world adds a penalty when a true
  claim supports a false one.
- **T:** the 8 fallacy types split by mechanism.
  - **Hasty generalization:** a true anecdote supports a false generalization, the violated cell
    (1, 0). **Verdict LCS should be lower than for the matched negatives.**
  - **False dilemma:** "only A or B" is visible only if the options are mined as *exclusive* and
    both are true (cell (1, 1)), or if the disjunction is a false claim that supports a true
    conclusion (not a violation). The prediction is weak and depends on atomization, so it is
    **exploratory**.
  - **Slippery slope:** the chain is mostly predictions, which the committee labels as opinions
    (truth 1), so LCS **probably won't detect it**. Also exploratory.
  - **Relevance types** (authority, population, natural, tradition, worse problems): the premise
    is usually true and only the inference is irrelevant. **No difference is expected.** This is
    the scope result: LCS measures consistency with truth, not whether an inference is valid.
  - **Asserted world:** no difference is expected for any type.

## Shared design (both checks)

- **Atomizer:** `gpt-6-sol`, as for ASAP, with a short *argument rule* in the style of the ASAP
  essay rule:
  - state each claim as the arguer's own, with no "the author argues";
  - resolve pronouns using the topic or thread title;
  - keep conditionals and disjunctions ("either A or B") as one claim, but also list each option
    as its own claim when the text asserts that the options exclude each other.

  The pilot checks the rule.
- **Miners:**
  - `graph_gpt6` (`mined:gpt-6-sol:graph:k5-tv2`), as for ASAP: the primary miner;
  - `graph_deepseek` (`mined:deepseek-v4.1-flash-think:graph:k5-tv2`, CB, free; validated on the
    LoCoBench test split today): the second miner. It replaces gpt-oss, which showed no signal on
    ASAP.

  Run through a copy of `scripts/run_asap_mined.sh` that takes the dataset as a parameter.
- **Verification (committee, outside knowledge, no source text):** GPT-6.1, Gemini 3.1 Pro and
  Claude Opus 5.5 via `exteval/committee.py`. Each claim gets one label:
  - `true`: factually correct by general knowledge;
  - `false`: a factual statement that is wrong, including an over-broad generalization stated as
    fact ("all X are Y" when they are not);
  - `unverifiable`: factual but impossible to check;
  - `opinion`: evaluations, recommendations, predictions, hypotheticals.

  The majority vote decides. The opinion share is a known risk: on ASAP 344 of 653 claims were
  opinions.
- **Committed worlds** (flat priors, exact Λ):
  - `asserted`: every claim set to 1;
  - `verdict`: 0 iff the committee majority labels the claim `false`;
  - `strict`: 0 also for `unverifiable`, as a robustness check only.
- **Baselines** (`scripts/run_slot3_baselines.py`, the same groups as ASAP):
  - `controls`: words, claims, relations, connectives;
  - `discourse`;
  - `judge:gpt-6-sol:geval`, `judge_rubric@gpt-6-sol`, `judge_rubric100@gpt-6-sol`;
  - factual precision from the committee labels: the share of factual claims labelled false
    (the LoCoBench precision shortcut, adapted).
- **Statistics:** Spearman, partial Spearman controlling for words, and the robustness block from
  `asap_lcs.analyze` (cubic and binned length, plus relations, the LCS − judge difference).
  Bootstrap CIs (2,000 resamples, seed 20261207), resampling arguments in W and comments in T.
  Report every LCS variant in the appendix: `lambda`, `lpc`, `wsum`, `indep`, `lin`.
- **Code:**
  - `scripts/webis_lcs.py` and `scripts/touche_lcs.py`, each with the `sample`, `atomize`,
    `verify`, `score` and `figure` stages, as in `asap_lcs.py`;
  - move the shared statistics helpers (`spearman`, `partial_spearman`, `partial_design`,
    `length_design`, `boot_ci`, `lcs_flat`) into `src/fact_reasoner/exteval/stats.py`. Leave
    `asap_lcs.py` importing them; its numbers must not change (re-run its `score` stage and diff
    `asap_numbers.tex`);
  - unit tests for the pair metrics and the stratified AUC.

## Check W: Webis-ArgQuality-20

**Sampling (whole topics, so the pairwise design stays intact):**
- **Pilot `wpilot`:** 1 topic, about 60 arguments, drawn with the seed.
- **Held-out `w4`:** 4 other topics drawn with the seed, about 250 arguments with all their
  within-topic pairs (about 2,000 logical-quality judgments).
- Keep every argument, including the 133 of 20 words or fewer, because the pairs depend on them.
  As a robustness check, report the subset of arguments with at least 3 claims.

**Outcomes:**
1. **Pair accuracy against the human logical-quality preferences.**
   - Consider non-tie pairs only. A pair scores 1 if LCS orders it as the human did, 0.5 if LCS
     ties, and 0 otherwise.
   - Report the same accuracy for words, relations, factual precision and the judges.
   - Report it again within **length-matched pairs** (|log(wA/wB)| < 0.2).
   - Reference ceiling: the fitted Bradley–Terry scores agree with only 70–72% of the individual
     judgments.
2. **Within-topic Spearman** with the logical BT score, averaged over topics, plus the partial
   correlation controlling for words. Also compare against the length-and-judge control, as with
   ASAP.
3. **Conditional logistic model:** P(A preferred) ~ β₁ ΔLCS_z + β₂ Δlog words, giving β₁ with a
   bootstrap CI over arguments.
4. **Discriminant check (secondary; the dimensions correlate 0.55–0.64):** the partial
   correlation of LCS with logical quality minus its partial correlation with rhetorical quality,
   with a CI.

**Predictions (write them in `results/ext/webis_w4/PREDICTIONS.md` before mining `w4`):**
- **W1:** LCS pair accuracy is above 0.5 overall and in the length-matched pairs.
- **W2:** the partial Spearman of LCS (asserted world) given words is above 0.
- **W3:** in the verdict world, LCS is at least as good as in the asserted world. This is weak,
  since ASAP's strict world did not replicate.
- **W4 (secondary):** LCS relates more to logical than to rhetorical quality.

## Check T: Touché 2026 Fallacy

**Sampling:**
- Use **all 1,171 comments** (train + test). Nothing is trained, so the official split doesn't
  matter.
- **Pilot `tpilot`:** 80 comments from train, 5 per (type, fallacy / negative) cell. They are
  excluded from the main run.
- **Held-out `tall`:** the remaining 1,091 comments.
- In the main run, each fallacy type has about 60–75 fallacious comments and about as many
  negatives that resemble it (the `resembles_fallacy` field).

**Input:**
- Primary: `text_raw`, with the thread title passed to the atomizer as context only.
- Secondary arm, `struct`: use `argument_base` {claim, supports} directly as the claims, which
  removes atomizer noise. Its author is undocumented and it sometimes adds implicit premises, so it
  is secondary only.
- Never use `text_enhanced`: it was written with the gold label in view.

**Outcomes:**
- **AUC** for "fallacious vs matched negative", scored by −LCS, computed within each type and then
  pooled per mechanism group (hasty; false dilemma; slippery slope; relevance = 5 types), weighted
  by the size of each type stratum.
- The same AUC within length tertiles, and from a logistic model with log words, to remove
  differences in length.
- Baselines:
  - factual precision: does any claim count as false?
  - words, relations;
  - the G-Eval coherence judge;
  - a zero-shot fallacy judge (GPT-6), as an upper reference only.

  LCS is not a fallacy detector; Touché's best system has F1 0.807, cited for context.
- **Mechanism diagnostics:**
  - the share of items with a violated support (premise true, conclusion false) by type and label;
  - the share of comments of each type with at least one claim the committee labels false;
  - the share of mined exclusive relations in false-dilemma comments.

**Predictions (`results/ext/touche_tall/PREDICTIONS.md`, before mining `tall`):**
- **T1:** for hasty generalization in the verdict world, AUC is above 0.5 with the CI excluding
  0.5.
- **T2:** for the relevance group in the verdict world, the AUC CI includes 0.5. The prediction is
  "no detectable difference", so also report the CI width.
- **T3:** in the asserted world, the AUC CI includes 0.5 for every group.
- **T4:** for false dilemma and slippery slope, report the verdict-world AUC descriptively, with no
  direction committed.
- **T5:** where T1 holds, LCS separates at least as well as factual precision alone. Otherwise the
  separation comes from claim truth alone, not from the relations, and the text says so.

**Go/no-go from the pilot:**
- If fewer than 30% of the pilot's hasty-generalization comments have a claim labelled `false`
  (that is, the committee calls generalizations opinions), T1 cannot be tested as designed.
  Revisit the `false` definition in the verify prompt once, on the pilot only, then freeze it.
- If comments average fewer than 2 claims, switch the primary input to `struct`.

## Pilots first (small, about half a day)

- **`wpilot` (60 arguments) and `tpilot` (80 comments):** atomize, mine with both miners, verify,
  and run the baselines.
- Check:
  - the number of claims and relations per text;
  - the label distribution, especially the opinion share;
  - whether the miner records the stated (fallacious) support;
  - the atomizer rule on disjunctions;
  - the go/no-go criteria above.
- Then freeze the prompts and write `PREDICTIONS.md` for both held-out tags.

## Cost (calls; DeepSeek on CB is free)

| | atomizer | GPT-6 graph miner (K=5) | committee (3 vendors) | judges (about 4 prompts) |
|---|---|---|---|---|
| W (60 + 250) | 310 | 1,550 | 930 | about 1,250 |
| T (80 + 1,091) | 1,171 | 5,855 (prompts about 4× shorter than Webis) | 3,513 | about 4,700 |

ASAP 120 for comparison: 120 atomizer calls, 600 miner calls, 360 committee calls. All of W
together is about 2.5× ASAP 120. T has about 10× ASAP's miner calls, on much shorter texts. If
cost matters, T could run on the 233 test comments only, but each type would then have only
12–16 comments per side, which is too few for T1.

## Paper use (after the numbers; never edited by hand)

- **Macros:** `docs/arr2027/coherence/numbers_webis.tex` and `numbers_touche.tex`, from each
  script's `score --macros`.
- **Appendix:** two subsections after ASAP in the external appendix (App. L), with one figure each:
  - W: pair accuracy by scorer, all pairs and length-matched;
  - T: AUC by mechanism group and world.
- **Main text (8-page limit):** at most one sentence each in the external-evidence section. W
  would support the "tracks human judgments beyond length" property alongside ASAP. T would
  support a scope sentence: "it reacts to fallacies that assert a falsehood and is blind to
  fallacies of relevance, as its definition implies."
- These results are not pre-registered and the paper does not say they are. The predictions file
  is for our own discipline, as with ASAP.

## Decisions for the user

1. **T scope:** all 1,171 comments (recommended, for power) or only the 233 test comments.
2. **Miners:** GPT-6 plus DeepSeek (recommended), or GPT-6 alone as for ASAP.
3. **Extra Webis judge:** a judge prompted with the annotators' own logical-quality definition, as
   the strongest baseline. Recommended; it is one more prompt in `run_slot3_baselines.py`.
4. **Placement:** appendix with one main-text sentence each (recommended), or appendix only.
