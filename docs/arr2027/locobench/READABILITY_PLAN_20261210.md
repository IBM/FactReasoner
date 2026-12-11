# LoCoBench narrative and presentation revision plan

Status: implemented on 2026-12-10. See
[READABILITY_AUDIT_20261210.md](READABILITY_AUDIT_20261210.md) for the delivered changes
and verification. The text below records the agreed plan.

## Purpose and baseline

Make this a clear benchmark paper: introduce enough of the companion paper's probabilistic
framework to understand LCS, explain how LoCoBench works, and show what the benchmark reveals
about evaluators that score one response at a time. Use LCS as the main graph score without
claiming that it consistently outperforms its simpler alternatives.

The current PDF has 75 pages, with the main conclusion on page 8. The single-response judge
sweep appears on page 33, the pairwise sweep on page 36, and the new controlled experiments
start on page 49. Their methods and findings are interleaved with long tables. The revision
will make the single-response sweep visible in the main results and give the additional
experiments a direct, question-led appendix structure.

Use the completed experiments and existing reference results. Preserve benchmark labels,
raw outputs, protocol amendments, missing results, and the companion paper. No new model
calls are needed. Keep the human-study sections as pending placeholders and use no human
results. The implementation and checks are recorded in the linked audit.

## 1. Establish one main-paper narrative

Proposed reading order:

1. **Introduction and brief related work.** Explain why claim factuality alone is insufficient
   and what a diagnostic benchmark contributes. State that the paper evaluates benchmark
   behavior rather than proposing a new scoring method or establishing a universally best score.
2. **Background: probabilistic logical coherence and LCS.** Give an intuitive account and the
   minimum equations needed to make the score self-contained.
3. **The LoCoBench benchmark.** Start with a running example, then explain the five ladder
   types, construction and validation, and what the release contains.
4. **Evaluation setup.** Define the tasks, information supplied, metrics, and evaluation
   populations before showing any results.
5. **Experiments.** Lead with LCS and the single-response judge sweep; add one pairwise control
   and a short summary of the three controlled follow-up experiments.
6. **Human validation: pending; conclusion.** Keep the study status unchanged and conclude
   with the benchmark's supported uses. Retain limitations and ethics statements afterward.

Retain the eight-page main-body target through consolidation and figure selection, not
smaller fonts or removal of necessary qualifications. Give the benchmark and experiments
most of the space; the framework should take roughly half to three quarters of a page.

## 2. Explain the probabilistic framework compactly and correctly

Use `coherence/sec_framework.tex` and its attached proofs as the source of definitions.

- Introduce claims with fixed truth labels, the assignment those labels specify, and relations
  drawn by the response. Explain a satisfied and a violated relation using the running example.
- Describe the baseline product distribution and relation factors: a factor is 1 when its
  relation is satisfied and `1-p_r` when violated. Normalize their product to obtain the
  relation model. Show this in one compact equation.
- Define LCS as the logistic transform of the change in log odds of the fixed truth assignment:
  `LCS = sigmoid(logit P_R(x*) - logit pi(x*))`. Explain its neutral value of 0.5 and its
  interpretation as evidence supplied by the relations. Do not describe it as a calibrated
  probability that the text is coherent.
- State the elementary-edit guarantee with its conditions: fixed claims, truth assignment,
  prior and unchanged relation weights, full support, and nontrivial positive finite penalties.
  Adding a satisfied relation or removing a violated one increases LCS. Keep the short proof
  and compilation details in the appendix and cite the companion paper for the full theory.
- Explain that the score assesses material agreement with truth labels, not premise relevance
  or deductive validity. Distinguish a guarantee on a fixed graph from empirical behavior after
  extracting relations again from edited text.

Mention **clause evidence, independent evidence, and the signed sum** in a brief paragraph.
They are the companion paper's three simpler variants. Cite the existing evidence that simpler
variants can be competitive with LCS; put any numerical comparison in one compact appendix
location. Do not introduce a second variants study or claim uniform equivalence.

Keep terminology exact: the weighted signed count used in the fresh experiments corresponds
to the companion paper's signed sum. The unweighted signed count is an additional baseline;
the log probability ratio and weight of evidence are related readouts, not the three variants.
Do not imply that all three variants were evaluated in every fresh experimental configuration.

## 3. Make the benchmark easy to understand

- Use one response family as a running example: original claims and truth labels, an edited
  relation, three response versions, and the expected score change.
- Introduce a *ladder* as three related responses; define *rung* only after showing those
  versions. Distinguish response families, ladders, responses and evaluated pairs once.
- Present the five types in one diagram: remove conflicts, complete a chain, replace a
  falsehood's derivation with its refutation, reorder independent paragraphs, and paraphrase
  a relation. Visually separate the first three expected increases from the two invariances.
- Explain what stays fixed and what changes, including the SIGN stance distinction and the
  fact that ORDER only reorders independent paragraphs.
- Show construction as a short sequence: plan claims and relations, write template and
  alternative fillers, check graphs, validate their textual realization, release the ladders.
  Move parser behavior, retries, repairs and detailed gate thresholds to the appendix.
- Keep one compact release table. Put the full schema and repeated statistics in the appendix.
- State plainly that gold-graph success is guaranteed by construction. The empirical task is
  to recover the intended behavior from text; the benchmark does not uniquely favor LCS.

## 4. Refocus the experiments

### Tasks and populations

Distinguish single-response scoring from comparing two complete responses. Name what each
system receives: text, claims, truth labels, and any extracted relations. Keep the historical
full-release evaluation separate from the fresh 48-question panel; identify run counts,
reasoning settings and available denominators rather than pooling results.

Explain metrics in plain language before shorthand: correctly ordering all three versions,
increasing on an improving pair, preserving the score on an unchanged-relation pair, and
separating improving changes from invariant changes. Preserve the existing primary metrics
and tie convention; moving secondary metrics out of a plot must not silently redefine success.

### Main comparison

- Make mined-graph LCS the main reference score and feature the broad **single-response judge
  sweep**, including its direct, truth-aware and G-Eval conditions where available.
- Organize the results around two questions: do scores recognize improvements, and do they
  remain stable when relations stay the same? Keep extraction failures and rerun variation
  visible when interpreting LCS.
- Use **truth-aware GPT-6 as the sole pairwise response-judge control** in the manuscript.
  It already has corresponding single-response and LCS configurations, so the choice has a
  clear comparison rationale rather than being the winner of a new model ranking.
- Explain why this is an easier comparison setting: both versions are visible together, so
  the judge can focus on their differences and need not produce scores comparable across
  separately presented responses. Do not frame it as an equal-task or equal-cost competitor.
- Use one clearly separated row/panel for that control. Remove the multi-model pairwise sweep
  and its repeated diagnostics from the paper's presentation; retain all existing outputs,
  full numerical reports and protocol details in the released artifacts with a clear pointer.
- Distinguish pairwise **response judging** from extracting relations between pairs of claims;
  the latter can remain an LCS extraction configuration with an unambiguous name.
- Briefly acknowledge competitive score variants and surface baselines. Preserve relevant
  counterevidence, but keep detailed variant comparisons and shortcut diagnostics out of the
  main narrative's center.

## 5. Rebuild the appendix around reader questions

Suggested top-level order, matching the main paper:

A. LCS definitions, relation compilation, and the elementary-edit proof.
B. Ladder examples, construction, and validation details.
C. Release, schema, and evaluation protocol.
D. Main evaluation: model settings, single-response sweep, LCS results, and the one control.
E. Additional controlled experiments.
F. Human validation: pending.
G. Exact prompts and reproducibility details.

Appendix E should open with a small experiment map giving the question, intervention,
population and outcome for each experiment. State the shared 48-question panel and common
uncertainty protocol once. Each experiment then follows the same order: **question, design,
main result, interpretation, limitation**.

- **E1 — Does ordering survive matched surface cues?** Explain matched word/marker counts,
  the short/long comparisons, admission attrition and the absence of complete factorial
  families. Show LCS first; keep selected rating results as context. Explain why unequal
  admitted populations cannot identify a length effect.
- **E2 — How much movement occurs when the same text is scored again?** Explain the disjoint
  complete-evaluator repeats, then compare identical-text and edited-text changes. Highlight
  that all seven nested excess-change intervals include zero without establishing equivalence.
  Show GLM's reduced complete population prominently.
- **E3 — How do rating resolution and supplied information affect single-response judges?**
  Separate the 1–5 versus 0–100 intervention from text/claims/truth-label inputs. Explain the
  ordering/stability tradeoff and model differences. Keep any pairwise context to the selected
  GPT-6 control. Place the brief same-graph variant comparison after the main findings.

Consolidate older resolution, aggregation and repeat diagnostics into the matching topic,
clearly labelled as analyses of historical saved outputs. Do not describe those analyses as
independent repeats of complete evaluators. Put detailed resource accounting, amendments and
exhaustive row-level results in the reproducibility material rather than between findings.

## 6. Replace dense comparisons with targeted plots

Generate publication-ready vector plots from saved analysis files; keep numerical source
tables available in the release. Reuse consistent model ordering, scales and colors, with LCS
visually prominent. Do not encode different populations as directly comparable effects.

| Location | Proposed display | What the reader should see |
|---|---|---|
| Main benchmark | One running example and five-type ladder diagram | What changes and which score behavior is expected |
| Main results | Compact dot plots for joint ordering and invariance, with uncertainty; LCS and single-response judges, plus a separated GPT-6 pairwise control | The ordering/stability tradeoff without a large mixed-task leaderboard |
| E1 | Small multiples for LCS on matched short/long pairs, plus a paired length-contrast panel | Retained ordering signal and the limited evidence about length effects |
| E2 | Paired dots for same-text versus edited-text change, and an excess-change interval plot centered at zero | How rerun variation changes the interpretation of invariance failures |
| E3 resolution | Paired changes in ordering and kept rates, with uncertainty | Better ordering can accompany worse exact stability |
| E3 information | Interval plot of claims-minus-text and truth-minus-claims effects | Whether the added information helps, and for which models |

Choose a table when exact values, settings or mappings are easier to read that way. Retain
compact tables for release composition, experiment design, model settings/coverage and the
brief variants summary. Avoid printing both a plot and a full duplicate table in the attached
appendix. Captions must state units, denominators, uncertainty, task and interpretation of
ties; report missingness and collapsed boundary intervals explicitly where relevant.

## 7. Language and consistency pass

Use short sentences, stable terminology and one principal point per paragraph. Prefer
“scores one response,” “remains unchanged,” “repeated evaluation,” and “shared available pairs”
to unexplained shorthand. Explain terms before using labels such as rise, kept, aggregate,
committed world or factorial cells. Keep exact technical definitions where necessary, but
avoid repeating them in every experimental section.

Remove operational chronology from the scientific narrative without losing it from the
reproducibility record. Clearly distinguish intended edits, guaranteed gold behavior, observed
text-level results and limitations. Keep the prose consistent with the actual plots and
retained appendix material, rather than leaving references to removed comparison tables.

## Implementation and acceptance

1. Save the current manuscript baseline and make a claim-to-evidence and figure inventory.
2. Rewrite the framework and running example; establish the main-paper outline.
3. Reorganize the main evaluation and appendix; apply the single pairwise-control policy.
4. Generate the selected plots and compact tables from existing records.
5. Rewrite the abstract, introduction and conclusion around the final benchmark narrative.
6. Check definitions and guarantees against the companion paper; verify every new numerical
   statement, plot interval, denominator, configuration label and result provenance.
7. Regenerate affected artifacts, run the relevant existing checks, rebuild and visually
   inspect the PDF. Keep the main conclusion within eight pages and substantially simplify
   appendix navigation; do not impose an arbitrary appendix page count.
8. Deliver the revised PDF, sources and an audit of changed claims, relocated material and
   verification. Keep historical results accessible, human placeholders unchanged, and
   unrelated workspace changes intact.

Completion requires consistent main/appendix terminology and claims, no unsupported claims
of LCS superiority or invariance, no silent removal of missing cases, no unresolved references
or layout overflow, and readable figures at their final printed size.
