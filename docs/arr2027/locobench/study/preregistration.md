# Pre-registration: LoCoBench human validation study

Frozen before any annotation. Deviations are logged at the end with their reasons.

## 1. Question and the three aspects

LoCoBench's labels and admission decisions are model outputs. A declared ladder order is a
statement about gold relation graphs, and the generator's plan gate checks it exactly. What
remains open, and what this study tests, is:

1. **Filler fidelity.** Rungs differ only in their slot fillers. By the companion paper's
   monotonicity theorem, a ladder's declared order depends only on the links its fillers draw,
   for any fixed relations. So the label that must be right is the link each filler draws: does
   it draw exactly its intended link between the slot's two claims, with the intended stances,
   and no link to any other statement?
2. **Ordering validity.** Do readers prefer the higher rung of every declared increase
   (CONFLICT, CHAIN, SIGN), and judge the CONTROL rewordings as equal?
3. **Committee validity.** Does the committee's filler verdict (SV5) agree with people's, on
   both sides of the gate?

**Not tested, and why.**
- *Fixed relations*: they are shared by every rung of a family, so they cannot change a declared
  order, only its size.
- *Factuality labels*: the benchmark is defined conditional on the verdicts, which are its input
  (the verdict world); annotators are told which claims are false.
- *ORDER*: it asks whether paragraph order counts as coherence, which is a question about the
  construct, not about the labels.

## 2. Annotators

*Amended by D4 (before any annotation).* At least three annotators per item, all trained and not
involved in building the benchmark (graduate students outside the project), naive to the ladder
design. The authors run the pilot only and do not annotate study items.

- **What annotators know.** The brief and the practice items, nothing else. Task screens carry
  no gold, ladder, rung, slot or committee information (enforced by `check_no_leak` in
  `scripts/locobench_study_build.py`). Annotators do not open the data, the key or the paper, and
  work alone.
- **Guards against answering from the screen layout.**
  - Task 1 mixes fillers the committee *rejected* with admitted ones, so "read it as intended" is
    not always the right answer.
  - Half of Task 2's pairs are CONTROL pairs, whose right answer is "about equal", so "always pick
    the edited side" fails.
  - Sides are randomized and balanced.
- **Adjudication.** None: every reading counts. Analysis is scripted and runs on the frozen key.
- **Reporting.** The paper reports who the annotators are and how they were trained.

## 3. Materials and sampling

All items come from the **test split**. Practice and attention-check items come from the
**development split**. Seed: `20261120` (`scripts/locobench_study_build.py`).

- **Task 1, fillers (120).** 80 admitted fillers, 8 for each of the 10 role/kind combinations
  (CONFLICT: conflict, none; CHAIN: link, none; SIGN: derive, none, refute; CONTROL: wordings
  1-3). 40 rejected fillers, 4 per combination, topped up from the largest pools where a
  combination has fewer. At most one filler per family, all from families not used in Task 2.
- **Task 2, families (30).** 10 each of CONFLICT, CHAIN and SIGN, round-robin over domains, each
  with its CONTROL ladder. Every rung pair of both ladders gives 90 Increase pairs (30 per type)
  and 90 Invariance pairs.
- **Assignment.** Each item goes to exactly three of the five annotators, dealt over the ten
  possible triples so that every pair of annotators overlaps equally. Each annotator has 72 Task 1
  items and 18 families (108 Task 2 screens).
- **Attention checks per annotator.** 4 development-split fillers whose three committee readings
  were unanimous on the first attempt; 2 identical-response pairs, whose only right answer is
  "about equal".
- **Gold key.** `docs/arr2027/locobench/study/locobench-study/key/key.json`, never imported into Label Studio. It is
  committed by hash before annotation: **SHA-256**
  `c60bb4d404b4c54c6c2b9b6e940d3c350e51a5d935578f7570a166e01ff64d7e`. The analysis refuses to
  run on a key that does not match this hash.

## 4. Procedure

1. Each annotator installs Label Studio locally and creates their four projects
   (`study/setup.md`).
2. **Practice:** 6 fillers and the 6 pairs of one family, all from the development split.
3. **Calibration discussion** (15 min, all annotators) on the practice items only, using
   `practice_answers.md`. No study item is discussed until everyone has finished.
4. **Task 1**, then **Task 2**, in sessions of at most 90 minutes, sequential task order, no
   skipping and no revision. At most 5 hours per annotator in total; the projected total is
   3.5-4 hours.

**Timing rule.** If, after the practice, an annotator's projected total exceeds 5 hours, Task 1
is rebuilt for everyone with 100 items, 7 admitted and 3 rejected per combination
(`locobench_study_build.py --reduced`), before anything else changes. The key's hash is then
re-committed here as a logged deviation.

## 5. Measures and scoring

**Task 1.** A rater's reading of a filler is **OK** when its connection matches the intended
link under the committee's own rule (`slots.label_matches`: links that constrain truth must match
exactly, including direction; all no-dependence answers are equivalent), and every claim the
filler itself asserts has the intended stance (SIGN's refuting filler: the false claim denied).
A filler **passes** when a majority of its raters are OK and no majority reports a link to another
statement. This is exactly the committee's SV5 rule, applied to people.

**Task 2.** A rater scores a pair +1 if they prefer the declared-higher rung (the later one),
0 for "about equal", and -1 otherwise. A pair's score is the sum over its raters: agree if
positive, disagree if negative, tie if zero.

## 6. Hypotheses, tests and pass criteria (alpha = 0.05)

| | Hypothesis | Test | Pass |
|---|---|---|---|
| **H1** | Admitted fillers draw their intended link, stances and nothing else | rate of the 80 admitted fillers, each combination reweighted to its share of the admitted population (D4); stratified bootstrap | one-sided 95% lower bound above 0.80 (the unweighted exact binomial test is also reported) |
| **H2** (primary) | Readers agree with declared increases | ladder-clustered sign-flip permutation test of agree minus disagree pairs (n ≈ 30 ladders, 10,000 permutations; D4) | p < .05 **and** the lower 95% bound of the agreement rate over all 90 pairs, ties counted as non-agreement, above 0.5 |
| H2 per type (secondary) | the same, per CONFLICT / CHAIN / SIGN, n = 30 each | Holm-corrected | reported per type |
| **H3** | CONTROL pairs read as equal | share of pairs with an "about equal" majority (Wilson interval, clustered by ladder); two-sided sign test for a side preference | the share's lower 95% bound above 0.5 (D4); side test reported |
| **H4** | The committee's verdict agrees with people's | 2x2 table on 120 fillers: agreement, Cohen's kappa; human pass rate among admitted and human fail rate among rejected, reweighted to the population of committee readings | descriptive, 95% intervals |

Rates are reported with Wilson 95% intervals. **Reliability** is Krippendorff's alpha: nominal
for the connection (raw and at the coupling level) and ordinal for the preference, with 0.67 as
the reference value. Annotation time is reported from Label Studio's `lead_time`.

**Secondary, not pre-registered as hypotheses.** Bradley-Terry strengths per ladder against the
declared order (Kendall tau). Every metric of the reference evaluation rescored against the human
majority on the non-tied Increase pairs.

**Power.**
- *H1:* critical value 71 of 80; power 0.72 / 0.90 / 0.99 at true rates of 0.90 / 0.92 / 0.95.
- *H2 pooled:* power about 1 when pairs agree 70% and disagree 15% of the time; 0.64 even at 50%
  vs 30%.
- *H2 per type:* power 0.89 at 70% vs 15%, so per-type results are reported rather than gated.

## 7. Exclusions and missing data

- An annotator failing 2 or more of their 6 attention checks is excluded, with all their
  answers.
- A screen with a missing required answer is dropped.
- A pair or filler with fewer than two remaining raters is dropped. With two raters, ties are
  scored as such and a filler passes only if both are OK.
- Exclusions are reported with counts.

## 8. Consequences, fixed in advance

- A filler that fails with people is flagged in the release; every reported result is re-run
  without its family.
- If H1 fails, the paper reports filler fidelity as not established at the 80% level and reports
  the per-combination rates.
- If H2 fails for a ladder type, that type is reported as not validated by readers.
- If no majority of CONTROL pairs reads as equal, the CONTROL invariance is reported as
  contested.
- H4 is reported whatever its value, with the reweighted rates.

## 9. Analysis code

`scripts/locobench_study_analyze.py`, tested end to end on simulated exports (`--simulate`)
before annotation; results go to `docs/arr2027/locobench/study/locobench-study/results/`.

## Deviations

- **D1 (2026-11-24, before any annotation): worked examples added to the annotator brief.**
  - **What changed.** `brief.md` gained a "Worked examples" section:
    - nine constructed Task 1 examples, one per answer option, on a topic that occurs nowhere in
      the study;
    - one real Task 1 screen from a development-split family that no practice item, attention
      check or study item uses (rendered by `render_brief` in
      `scripts/locobench_study_build.py`);
    - for Task 2, the screen layout and two worked "about equal" cases (a rewording, and a
      difference of style only).
  - **What it does not state.** No preference is given for the edited Task 2 differences
    (conflict, added inference, deriving or refuting a false claim), so the brief does not answer
    H2. The practice answers state them after the practice, as before.
  - **What did not change.** The key, the sample, every task file and both Label Studio configs.
    A rebuild with seed 20261120 reproduced the key hash above, and only `brief.md` differs.
  - **Cost.** Reading time grows by about 5 minutes; the projected load stays within 3.5–4 hours.
- **D2 (2026-11-24): the gold key was opened before annotation.** While preparing D1, the
  coordinator's AI coding assistant opened `key/key.json` to list which development-split families
  the practice items and attention checks use. It printed those family identifiers only. No
  test-split item, intended answer, committee verdict or assignment was read, and no annotator saw
  the key. The exclusion is now computed from the build's own seeded selection, so the key is not
  needed for it.
- **D3 (2026-11-28, before any annotation): corrected factuality labels on Task 2 screens.**
  - **Why.** The release had labelled both members of each exhaustive alternative (a claim and its
    negation, joined by an *Alternative* relation) true. The false member is now labelled false;
    a three-vendor committee vote with manual checks decided which member (`alt_relabel.json` in
    the data directory).
  - **What changed.** Only the "Take as given: the following claims are false" list. On 252 Task 2
    screens from 14 families it now also names the false alternative. The pair is the same on both
    rungs of every screen.
  - **What did not change.** The sample, the assignment, every other task field, the Label Studio
    configs and the gold key. A rebuild with seed 20261120 reproduces the key hash above.
- **D4 (2026-11-29, before any annotation): annotators, brief, statistics, and the label and
  stance repair.**
  - **Why.** The LoCoBench review (2026-11-28) found that author annotators who know the design,
    a brief that lists the typical differences, and tests that treat the 90 pairs as independent
    would not support the H2 claim, and the label repair changed some screens' false-claim lists.
  - **Annotators (§2).** Non-author annotators, at least three per item, naive to the design; the
    authors run the pilot only.
  - **Brief.** Task 2 now gives a neutral definition only; the list of typical differences and the
    sentence "Do not reward an answer for being longer or for adding a connective" are removed.
  - **Statistics (§6).** H2 is tested with a ladder-clustered permutation test and must also show an
    agreement rate above 0.5 over all pairs, ties included; H3 has a pass criterion; H1 is
    reweighted to the admitted population.
  - **Materials.** The bundles are rebuilt with seed 20261120 from the repaired release
    (18 labels in 14 families; `label_repairs.json` in the data directory). Only the "Take as
    given: the following claims are false" lists change, on 36 of the 550 Task 2 screens (2 of the
    14 families are in the sample); the sample, the assignment and Task 1 do not. A rebuild with seed 20261120 reproduces the key hash above; the key was
    not opened.
  - **Paper.** This version of the paper reports the study as a pre-registered protocol that has
    not been run; every label in the release is model-made.
- **D5 (2026-11-30, before any annotation): the coherence study's build read this study's key.**
  - **What happened.** The coherence paper's study builder (`scripts/coherence_study_build.py`,
    its v1 build of 2026-11-27 and v2 build of 2026-11-28) loaded `key/key.json` to list the
    family identifiers of this study's Task 1 and Task 2 items, so that the coherence study could
    avoid them. It used the family identifiers only; it printed none of them, and it read no
    intended answer, committee verdict or assignment. No annotator saw the key.
  - **Fix.** The builder now derives these families from this study's annotator bundles, by
    matching each screen's text to the release, and never opens the key. Matching gives 120 Task 1
    and 30 Task 2 families; the 20 Task 1 and 10 Task 2 screens that match no test text are the
    attention checks.
  - **What did not change.** This study's key, sample, assignment and screens.

