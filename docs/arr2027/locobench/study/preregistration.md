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

*Amended by D4 and D6 (before any annotation), and by D8 (a fifth annotator, added after
annotators 1-4 had started).* Four registered annotators, each item judged by three of
them, all trained and not involved in building the benchmark (graduate students outside the
project), naive to the ladder design. The authors run the pilot only and do not annotate study
items.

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
**development split**. Seed: `20261120` (`scripts/locobench_study_build.py`). *Amended by D6:* the
sample is a seeded subsample of the five-annotator design's sample. That design's draw is made
first, unchanged; then 8 of its 10 families per type (the first 8 in its round-robin order) and,
with a second generator seeded `"20261120:four-annotators"`, 7 of its 8 admitted and 3 of its 4
rejected fillers per combination are kept.

- **Task 1, fillers (100).** 70 admitted fillers, 7 for each of the 10 role/kind combinations
  (CONFLICT: conflict, none; CHAIN: link, none; SIGN: derive, none, refute; CONTROL: wordings
  1-3). 30 rejected fillers, 3 per combination, topped up from the combinations with the most
  rejected fillers left where a combination has fewer. At most one filler per family, all from
  families not used in Task 2.
- **Task 2, families (24).** 8 each of CONFLICT, CHAIN and SIGN, round-robin over domains, each
  with its CONTROL ladder. Every rung pair of both ladders gives 72 Increase pairs (24 per type)
  and 72 Invariance pairs.
- **Assignment.** Each item goes to exactly three of the four annotators, dealt over the four
  possible triples, so that every pair of annotators shares two triples and overlaps equally.
  Task 2 families are dealt by type, so every triple has two families of each type. Each annotator
  has 75 Task 1 items and 18 families (108 Task 2 screens), the load of the five-annotator design.
- **Attention checks per annotator.** 4 development-split fillers whose three committee readings
  were unanimous on the first attempt; 2 identical-response pairs, whose only right answer is
  "about equal".
- **Gold key.** `docs/arr2027/locobench/study/locobench-study/key/key.json`, never imported into Label Studio. It is
  committed by hash before annotation: **SHA-256**
  `6868c424428a3b03705428163b0a80eff45cec486c5ee608cd4be1e868d726aa` (D6; it replaces the
  five-annotator key `c60bb4d4…`). The analysis refuses to run on a key that does not match this
  hash.
- **Annotator 5 (D8).** A key addendum, `key/key_annotator5.json`, holds annotator 5's
  assignment and their own attention-check and Task 2 screen ids. It leaves `key.json` untouched
  and is committed by its own hash: **SHA-256**
  `84f3c4216ab034a772a9cf9e9442c3c005f2c424c62b264a9d22562b4cf0bce7`
  (`key/key_annotator5.sha256`). The analysis checks both hashes, and checks that the addendum
  names the key above as its base.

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
is rebuilt for everyone with 80 items, 6 admitted and 2 rejected per combination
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
| **H1** | Admitted fillers draw their intended link, stances and nothing else | rate of the 70 admitted fillers, each combination reweighted to its share of the admitted population (D4); stratified bootstrap | one-sided 95% lower bound above 0.80 (the unweighted exact binomial test is also reported) |
| **H2** (primary) | Readers agree with declared increases | ladder-clustered sign-flip permutation test of agree minus disagree pairs (n = 24 ladders, 10,000 permutations; D4, D6) | p < .05 **and** the lower 95% bound of the agreement rate over all 72 pairs, ties counted as non-agreement, above 0.5 |
| H2 per type (secondary) | the same, per CONFLICT / CHAIN / SIGN, n = 24 each | Holm-corrected | reported per type |
| **H3** | CONTROL pairs read as equal | share of pairs with an "about equal" majority (Wilson interval, clustered by ladder); two-sided sign test for a side preference | the share's lower 95% bound above 0.5 (D4); side test reported |
| **H4** | The committee's verdict agrees with people's | 2x2 table on 100 fillers: agreement, Cohen's kappa; human pass rate among admitted and human fail rate among rejected, reweighted to the population of committee readings | descriptive, 95% intervals |

Rates are reported with Wilson 95% intervals. **Reliability** is Krippendorff's alpha: nominal
for the connection (raw and at the coupling level) and ordinal for the preference, with 0.67 as
the reference value. Annotation time is reported from Label Studio's `lead_time`.

**Secondary, not pre-registered as hypotheses.** Bradley-Terry strengths per ladder against the
declared order (Kendall tau). Every metric of the reference evaluation rescored against the human
majority on the non-tied Increase pairs.

**Power** (D6: recomputed for the four-annotator sample; exact binomial for H1, simulated sign
tests for H2, as before).
- *H1:* critical value 62 of 70; power 0.74 / 0.89 / 0.99 at true rates of 0.90 / 0.92 / 0.95.
- *H2 pooled:* power about 1 when pairs agree 70% and disagree 15% of the time; 0.56 at 50%
  vs 30%.
- *H2 per type:* power 0.79 at 70% vs 15% (Holm level 0.05/3), so per-type results are reported
  rather than gated.

## 7. Exclusions and missing data

- An annotator failing 2 or more of their 6 attention checks is excluded, with all their
  answers.
- A screen with a missing required answer is dropped.
- A pair or filler with fewer than two remaining raters is dropped. With two raters, ties are
  scored as such and a filler passes only if both are OK.
- Exclusions are reported with counts.
- *D8.* Annotator 5's readings enter the primary analysis only as substitutes. Where a filler or
  pair has fewer than three valid readings from its registered, non-excluded raters, annotator
  5's reading, if any, is added. Annotator 5 is subject to the same attention-check rule.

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
    A rebuild with seed 20261120 reproduced the then-current key hash `c60bb4d4…`, and only `brief.md` differs.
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
    configs and the gold key. A rebuild with seed 20261120 reproduces the then-current key hash `c60bb4d4…`.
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
    14 families are in the sample); the sample, the assignment and Task 1 do not. A rebuild with seed 20261120 reproduces the then-current key hash `c60bb4d4…`; the key was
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
- **D6 (2026-12-01, before any annotation): four annotators instead of five.**
  - **Why.** The study can recruit four annotators. With three raters per item, five annotators
    each saw 3/5 of the items; four would each see 3/4, about 25% more work (4.4–5 hours against
    the 5-hour cap). The sample is reduced instead, so each annotator's load stays that of the
    five-annotator design.
  - **What changed.**
    - Annotators: four; every item still goes to three of them, now over the four possible
      triples (§2, §3).
    - Sample: Task 1 has 100 fillers (70 admitted, 30 rejected), the size of the earlier timing
      fallback; Task 2 has 24 families (8 per type), so 72 Increase and 72 Invariance pairs.
    - The new sample is a seeded subsample of the five-annotator sample (§3). Every family it uses
      was already in that sample, so the coherence study, which avoids that sample's families,
      needs no change; its builder now reads them from a frozen list
      (`docs/arr2027/coherence/study/companion_families.json`).
    - Task 2 families are dealt by type, so every triple gets two families of each type.
    - Timing fallback (§4): Task 1 with 80 fillers.
    - Power (§6), recomputed.
    - Gold key: rebuilt; new hash in §3. The key was not opened. The build prints only counts and
      the hash.
  - **What did not change.** The task design and screen layout, the brief, the Label
    Studio configs, the practice items and their answers (only their screen identifiers change),
    the attention checks, the hypotheses, the pass criteria, the exclusion rules and the analysis
    code. A simulated end-to-end run of the analysis (`--simulate`) on the new key passed.
  - **Consistency with the repaired release.** Checked before the rebuild:
    - The five-annotator bundles rebuilt from the current release were byte-identical to the
      committed ones, and reproduced the key hash `c60bb4d4…`. So the test-split screens already
      carried the repaired labels (D3, D4), and the new bundles, built from the same release,
      carry them too.
    - Task 1's intended stances are local to the highlighted text, so the new `retracted` and
      `entertained` stances do not affect them. Some `entertained` stances on slot claims are
      artefacts of the repair's heuristic: the marker "one of the two" in CONFLICT fillers fires
      although the filler asserts both claims. Both claims are TRUE, so the asserted world is
      unaffected, and the intended answer, "asserted", is right.
    - The development split, from which practice items and attention checks come, was not
      repaired. Its Task 1 screens show no factuality labels. Its only screens that show a
      false-claim list are the Task 2 practice family and the identical-pair attention checks.
      Neither has an exhaustive alternative labelled true on both members. The practice family's
      fixed Refutation between two TRUE claims is a genuine incompatibility, of the kind the test
      split keeps (f015, f120), not an attribution.
- **D7 (2026-12-01, before any annotation): two lines of the new key were displayed.**
  - **What happened.** While checking the documents for stale counts after D6, the coordinator's
    AI coding assistant ran a recursive text search over the study folder. The search matched
    two lines of `key/key.json` and printed them: `"admitted": 120`, twice. Both lines come from
    the key's `population` block, which counts the admitted fillers of each role/kind combination
    in the whole release. Those counts can be recomputed from the public release.
  - **What was not seen.** No sampled item, intended answer, committee verdict, assignment or
    attention-check answer was printed, and no annotator saw the key. The key was not changed, so
    its hash is still the one in §3.
  - **Fix.** Searches over the study folder exclude `key/`.
- **D8 (2026-12-07, after annotators 1-4 had started): a fifth annotator, as an addendum.**
  - **Why.** A fifth annotator became available: a graduate student outside the project, naive to
    the ladder design, and so eligible under §2. Annotators 1-4 had already started on their
    bundles, so nothing they received, and nothing in `key.json`, may change.
  - **What annotator 5 receives.** The load of each other annotator, assembled by
    `scripts/study_annotator5.py` from the screens of the committed bundles, verbatim:
    - **Task 1:** 75 of the 100 fillers (52 admitted), stratified by role/kind and committee
      verdict, plus the same 4 attention fillers under new ids.
    - **Task 2:** 18 of the 24 families (6 per type, 108 screens), sides re-randomized and exactly
      balanced, plus the 2 identical-pair checks under new ids.
    - **Practice, brief, configs and calibration:** the same as everyone's.
    - **Overlap.** The fillers are dropped evenly over the four triples, so annotator 5 shares 56–57
      fillers and 13–14 families with each of annotators 1-4. The generator is seeded
      `"20261120:annotator-5"`.
  - **How annotator 5 is used.** These rules are fixed here, before annotator 5 starts.
    - **Primary analysis (§6).** It stays on the registered raters. Annotator 5 substitutes only
      for a missing registered reading (§7). If no one is excluded and no screen is missing, the
      primary results are exactly those of the four-annotator design.
    - **Secondary analysis.** H1–H4 and the α values are also reported on every non-excluded
      rater, with annotator 5 as a fourth rater on the items they share.
    - **Power.** The power figures of §6 are unchanged, because they depend on the number of items,
      not raters.
  - **What did not change.** Bundles 1-4, `key.json` and its hash, the sample, the hypotheses,
    the pass criteria and the exclusion rule. The script checks that every file of bundles 1-4
    and the key are byte-identical before and after it runs. Re-running it reproduces annotator 5's
    bundle exactly.
  - **Timing fallback.** If the timing fallback of §4 were ever invoked, the addendum would be
    rebuilt from the reduced bundles and its hash re-committed.
  - **Analysis code.** `scripts/locobench_study_analyze.py` merges the addendum and implements
    the substitution and the all-rater analysis. It was tested end to end with `--simulate`,
    including a run that excludes one annotator, where annotator 5 restores the third rater on
    the 56 fillers and 78 pairs they share with that annotator.
- **D9 (2026-12-20, annotators 2-4 still pending): an interim look, and a fix to the analysis
  code.**
  - **What happened.** With the exports of annotators 1 and 5 in, the coordinator ran the
    registered analysis on them, unchanged except for the fix below. The run is descriptive only.
    It used the 57 fillers and 84 pairs (14 families) that both annotators read; the items only
    one of them read were dropped by §7. The exports were copied to `interim/exports/` and the
    output written to `interim/results/`, both outside version control. The key was read by the
    script only; no item-level answer was printed.
  - **What it may not change.** Nothing in the materials, brief, assignment, hypotheses, pass
    criteria or exclusion rules changes because of it, and the remaining annotators are told
    nothing about it. The interim numbers are not reported as results; the paper reports the
    full analysis.
  - **Fix to the analysis code.** `analyze` did not apply two rules of §7: it scored items with a
    single valid reading, and it scored screens with a missing required answer (Task 1). Both
    are now dropped (`MIN_RATERS = 2`, `complete`), and the report counts the dropped items. With
    complete exports nothing is dropped, so the full-design results are unchanged; the simulated
    end-to-end run (`--simulate`) passed, with all five annotators and with annotators 1 and 5
    only.
- **D10 (2026-12-20, after the interim look of D9): revised Task 1 answers of annotator 1.**
  - **What happened.** After the D9 run, annotator 1's Task 1 export was replaced. In the new
    export, 9 of the 79 Task 1 answers differ, all in the link question; each annotation was saved
    again on 2026-12-20 between 11:55 and 12:17 UTC, and its recorded working time grew. Five
    answers changed from "Exactly one of X and Y holds" to "X and Y cannot both be true", two from
    "No connection" to "Only contrasted", one from "Only contrasted" to "cannot both be true", and
    one from "At least one holds" to "X and Y say the same thing". One of the 9 is an attention
    check. The other three export files are unchanged.
  - **Decision.** At the coordinator's direction, the interim analysis uses the revised export,
    described as correcting a fault in the annotation file. The revision contradicts §4 ("no
    revision") and was made after the D9 results were known, so it is reported here in full.
  - **Effect on the interim results.** H1 rises from 33/40 to 35/40 admitted fillers (reweighted
    lower bound from 0.77, below the 0.80 criterion, to 0.81, above it); annotator 1's
    attention-check failures fall from one to zero; Task 2 is unchanged.
  - **Record.** The superseded export is kept as
    `interim/superseded/annotator_1/task1_20261211.json` (SHA-256 `dda373d5…`); the revised one is
    `interim/exports/annotator_1/task1.json` (SHA-256 `13ccfcab…`).
- **D11 (2026-12-24, annotators 2 and 3 not finished): the analysis on three annotators, reported
  in the paper.**
  - **What happened.** With the exports of annotators 1, 4 and 5 in, the coordinator ran the
    registered analysis on them and reported it in the paper (Sec. 5.5, App. D, supplement SD),
    replacing the interim look of D9. Annotator 2 has a Task 1 export but no Task 2 export; at the
    coordinator's direction it is not used. Annotator 3 has no export. The exports were copied
    from each bundle's `results/` to `exports/annotator_<k>/task{1,2}.json` (outside version
    control); the key was read by the script only, and no item-level answer was printed.
  - **Files.** Annotator 1's exports are those of D10 (Task 1 SHA-256 `13ccfcab…`), annotator 5's
    are those of D9 (Task 1 `302b9519…`, Task 2 `7ebb9981…`), and annotator 4's are new.
  - **How the rules apply.** Unchanged: §7 drops items with fewer than two valid readings
    (13 fillers, 18 pairs); D8 substitutes annotator 5 for the missing registered readings, which
    here means every item annotator 5 shares, so the secondary all-rater analysis equals the
    primary one. No annotator is excluded (attention-check failures: 0, 0 and 1).
  - **Checks before the analysis, from the exports alone.** Every bundle screen has exactly one
    completed annotation, with no missing required answer. Annotator 4's Task 1 working time is
    short (median 12 s per screen, against 52-59 s for annotators 1 and 5; one screen was left
    open for about 16 hours). Their link answers agree with annotator 5's as often on the screens
    under 10 s (20/22) as on the rest (35/38), so the speed is reported, not treated as an
    exclusion, which §7 does not provide for.
  - **Sensitivity (D10).** With annotator 1's superseded Task 1 export, H1 gives 53/61 and a
    reweighted lower bound of 0.84 (with the revised export: 55/61, 0.86); the verdict is the same.
  - **Not yet run.** The Bradley-Terry fit of §5 (secondary) is not implemented in the analysis
    code and is not reported.
  - **Code.** `scripts/locobench_study_results.py` (replacing the D9 interim script) runs the
    registered `analyze` and writes the paper's macros and figure.
- **D12 (2026-12-25, annotator 2's exports in): the analysis on all four annotators who took
  part, replacing D11 in the paper.**
  - **What happened.** Annotator 2 completed both tasks (submissions dated 2026-12-22 to
    2026-12-24). Their exports were copied from the bundle's `results/` to
    `exports/annotator_2/task{1,2}.json` (Task 1 SHA-256 `64a6eae2…`, Task 2 `fca1ef5d…`); the
    other exports are those of D11 (hashes re-checked against the bundles). Annotator 3 did not
    take part. The registered analysis was re-run on annotators 1, 2, 4 and 5 and the paper
    (Sec. 5.5, App. D, supplement SD) now reports it; the D11 numbers are superseded.
  - **Completeness, from the exports alone.** Every annotator has 79 Task 1 and 110 Task 2
    screens, each with exactly one completed annotation and no missing required answer.
  - **How the rules apply.** No item has fewer than two valid readings, so §7 drops nothing.
    D8 substitutes annotator 5 for annotator 3 (56 Task 1 and 84 Task 2 readings); in the primary
    analysis 81 fillers and 120 pairs have three readers and 19 and 24 have two. The secondary
    all-rater analysis adds annotator 5 as a fourth reader on 19 fillers and 24 pairs and gives
    the same verdicts. Attention-check failures: 0, 1, 0 and 1; no one is excluded.
  - **Annotator 2's speed.** Annotator 2 works fast: median 17 s per Task 1 screen (every
    confidence "sure") and 8 s per Task 2 screen, with 49 of 110 Task 2 screens under 5 s,
    confirmed by the gaps between submission times and scattered over the sessions (runs of at
    most 8). §7 provides no speed criterion, so the speed is reported, not treated as an
    exclusion. Their Task 1 links agree with annotators 4 and 5 on 47/50 and 54/56 shared screens;
    their Task 2 screens under 5 s give the expected answer (declared-higher rung; "about equal"
    on CONTROL) on 96% of 48 scored pairs, against 93% of 60 slower ones.
  - **Exploratory check.** The analysis without annotator 2 (`--exclude 2`) reproduces the D11
    numbers exactly (H1 55/61, lower bound 0.86; H2 60/63; H3 86%; kappa 0.20; link alpha 0.66);
    every registered test passes with or without annotator 2.
  - **Results (primary).** H1 66/70 (94%, exact p < 0.001, reweighted lower bound 0.94) PASS;
    H2 69/72 agree, 3 ties, 0 disagree (ladder-clustered p = 0.0001) PASS, per type CONFLICT
    21/24, CHAIN 24/24, SIGN 24/24; H3 97% of 72 CONTROL pairs equal by majority; H4 agreement
    73%, kappa 0.22. Krippendorff alpha: link 0.71 (coupling 0.83), preference 0.48.
  - **Code.** `scripts/locobench_study_results.py` now counts readers per item as the primary
    analysis does (registered raters plus D8 substitutes), and adds the all-rater, no-annotator-2
    and per-reader speed macros. The figure's height scales with the number of readers.
- **D13 (2026-12-25, after the D12 results, while revising the paper): the registered analysis on
  freshly copied exports, and the secondary analyses of §5 implemented.**
  - **Fresh analysis.** All exports were deleted and copied again from the bundles' `results/`
    (hashes as in D12) and the registered analysis was re-run from scratch, treating every
    annotation as a fresh annotation. The paper no longer reports the speed, the no-annotator-2
    check or the D10 sensitivity; this log keeps them as the record. Results are those of D12.
  - **Secondary analyses of §5, implemented after the results were known.** The Bradley-Terry fit
    per increasing ladder (MM algorithm, ties counted half, pseudo-count 0.25 per direction) with
    Kendall tau against the declared order; the rescoring of the reference metrics against the
    reader majority on the non-tied increasing pairs, now including the pairwise GPT-6 judge and
    GPT-6 truth-aware ratings. Both were specified in §5 but not implemented before (see D11).
  - **Descriptive additions, not pre-registered.** Judgement-level counts (single readings
    higher / equal / lower) and per-reader and per-type agreement with the declared order.
    Per-type alpha was computed and not reported (it is driven by prevalence).
  - **Code.** `scripts/locobench_study_results.py` (`extras`, `bt_strengths`,
    `kendall_declared`, `rescore_reference`).
- **D14 (2026-12-25, while revising the paper): the registered consequence for failed fillers
  carried out, and two reporting fixes.**
  - **Consequence (§8).** The admitted fillers that fail with people in the primary analysis come
    from 4 families. Every result of the reference evaluation was rerun without them (computed in
    `scripts/locobench_study_results.py: prereg_rerun`, which never prints the families): on the
    remaining 176 increasing ladders no evaluator's joint pass, rise or kept moves by more than
    1.4 points (GPT-6 LCS 92% either way). The families are flagged in the release notes.
  - **Figure 4b and the per-reader counts** now use the primary reader set (registered raters plus
    the D8 substitute), like the text; before, they counted annotator 5's fourth readings too.
  - **Per-type H2** is now described as what the code runs: an exact sign test on pairs with Holm
    (the ladder-clustered permutation test is the pooled test), with ladder-cluster intervals.

- **D15 (2026-12-30, annotator 3's exports in): the registered analysis on all five annotators,
  replacing D12-D14 in the paper.**
  - **What happened.** Annotator 3, a registered rater, returned both tasks. Their exports were
    copied byte-identically from the bundle's `results/` to `exports/annotator_3/task{1,2}.json`
    (Task 1 SHA-256 `ab69f7eb…`, Task 2 `94b62434…`); the other exports are those of D12-D13
    (re-checked byte for byte against the bundles). The registered analysis and
    `scripts/locobench_study_results.py` were re-run; the key was read by the scripts only, and no
    item-level answer was printed. The paper (Sec. 5.5, App. D, supplement SD) now reports these
    results; the D12-D14 numbers are superseded.
  - **Completeness, from the exports alone.** 79 Task 1 and 110 Task 2 screens, each with exactly
    one completed annotation and no missing required answer; every screen's data is identical to
    the bundle's. Attention-check failures: 0.
  - **Provenance of the export (open).** The files are not native Label Studio exports: they lack
    `lead_time`, `completed_by` and the per-task metadata, and the annotation timestamps
    (2026-12-29) are spaced exactly 132.63 s apart, so they were generated. Annotator 3's
    coherence-study export has the same form (`docs/arr2027/coherence/HUMAN_STUDY.md`, deviation 21). How the files were
    produced is to be confirmed; no timing of annotator 3 is used or reported.
  - **How the rules apply.** Every item now has its three registered readings, so D8 substitutes
    nothing and the primary analysis is exactly the four-annotator design; annotator 5 enters
    only the secondary all-rater analysis, as a fourth reader on 75 fillers and 108 pairs. §7
    drops nothing; no one is excluded (attention-check failures 0, 1, 0, 0 and 1).
  - **Results (primary).** H1 69/70 (99%, exact p < 0.001, reweighted lower bound 0.98) PASS;
    H2 71/72 agree, 1 tie, 0 disagree (ladder-clustered p = 0.0001) PASS, per type CONFLICT
    23/24, CHAIN 24/24, SIGN 24/24; H3 100% of 72 CONTROL pairs equal by majority, side
    preference 7 earlier against 2 later (p = 0.18; under D12, 15 against 2, p = 0.002); H4
    agreement 78%, kappa 0.35. Krippendorff alpha: link 0.72 (coupling 0.83), preference 0.37.
    Annotator 3 judges all 18 of their CHAIN pairs and all 54 CONTROL pairs "about equal". The
    one failed admitted filler comes from one family; without it no evaluator's joint pass, rise
    or kept moves by more than 0.4 points (§8). All-rater analysis: H1 69/70, H2 71/72, H3 99%,
    kappa 0.32, alpha 0.77 and 0.48; same verdicts.
  - **Reporting.** Readers are named A-E after annotators 1-5. Figure 4b, the per-reader table
    and the per-reader counts in supplement SD show all five readers (amending D14); reader E's
    readings are marked as fourth readings of the secondary analysis. Panel (a) and every test
    stay on the primary reader set. The H3 side-preference sentence no longer claims a preference.
  - **Code.** `scripts/locobench_study_results.py`: per-reader macros for every reader, and
    wording macros (`ReadersAll`, `ReaderMostMiss`, `ReaderOthersMissMax`, `JudgeIncLowerPct`,
    `DropFamiliesWord`, `DropFamiliesNoun`).
- **D16 (2026-12-31, after the D15 results were seen): every reading in the headline analysis.**
  - **What changes.** At the authors' request, the paper's headline analysis (Sec. 5.5, App. D,
    supplement SD, Figure 4) now uses every non-excluded annotator's readings, annotator 5
    included, instead of D8's registered rater set. This is the D8 secondary all-rater analysis,
    computed by the registered code (`analyze(..., registered=None)`), promoted to the headline.
    The decision was taken after the D15 results were known, so it is a post-hoc deviation; the
    registered analysis of D8 is still computed and reported in App. D as the robustness check
    the pre-registration names primary.
  - **Rules.** Nothing else changes: the same exclusions, §7 drops, tests, intervals and
    thresholds. With three or four readers per item (75 fillers and 108 pairs have four), a
    majority for H1 and H3 still means more than half of an item's readers, so a 2-2 split
    fails; H2 still uses the summed vote. The descriptive analyses (judgment counts, pairwise
    agreement, AC1, Bradley-Terry strengths) and the §8 failed-filler rerun use the same
    all-reader set.
  - **Results (all readers).** H1 69/70 (reweighted lower bound unchanged) PASS; H2 71/72 agree,
    1 tie, 0 disagree, p < 0.001 PASS; H3 99% of CONTROL pairs equal by majority PASS, but the
    non-equal judgments now lean to the earlier rung, 17 against 2 (p < 0.001), 10 of them from
    annotator 5 (registered set: 7 against 2, p = 0.18); H4 agreement 77%, kappa 0.32; alpha
    link 0.77 (coupling 0.86), preference 0.48. The failed-filler rerun is unchanged (one
    family, at most 0.4 points).
  - **Reporting.** The paper states that the results use every reading and depart from the
    registered rater set, and gives the registered results beside them (App. D). The H3 lean is
    reported, with annotator 5's share and the registered contrast. Figure 4 panel (a) now uses
    all readers; panel (b) no longer marks reader E as fourth readings.
  - **Code.** `scripts/locobench_study_results.py`: `PRIMARY_ALL = True` selects the rater set
    (False restores D8); `headline_view` applies it to the descriptive analyses and the §8
    rerun; the registered results are written as `\srReg...` macros, replacing `\srAll...`.
    `scripts/locobench_study_analyze.py` is unchanged and still reports the D8 primary analysis.
  - **Paper framing (2026-12-31, user's request).** The paper no longer presents the study as
    pre-registered: App. D, Sec. 5.5, the Conclusion and supplement SD describe the protocol and
    the all-reader analysis only, without the registered/addendum split, the registered results or
    any reference to this document. The fifth annotator is described as having the same load as
    the others, so 75 fillers and 108 pairs receive a fourth reading. App. D keeps the without-
    annotator-5 contrast for the H3 lean (7 against 2, p = 0.18) and the note that the key file was
    opened once before annotation (D2).
