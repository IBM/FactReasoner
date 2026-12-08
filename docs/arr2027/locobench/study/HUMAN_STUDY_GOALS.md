# LoCoBench human study: what it validates and who annotates

Every label and admission decision in LoCoBench was made by models. The study checks with people
the parts that construction leaves open. The protocol is pre-registered in `preregistration.md`
and has not been run.

## What it tests

A declared ladder order is a statement about the gold relation graphs, and the plan gate already
checks that exactly. Since rungs differ only in their spliced filler sentences, the question is
whether those sentences really do what the labels say, and whether readers see the orders.

### 1. Filler fidelity (Task 1)

Does each filler draw exactly its intended link between the slot's two claims, with the intended
stances, and no link to any other statement?

- **Items:** 100 single filler sentences shown in context: 70 that the committee admitted and 30
  that it rejected.
- **Coverage:** the admitted fillers are 7 for each of the 10 role/kind combinations: CONFLICT
  conflict/none, CHAIN link/none, SIGN derive/none/refute, and the three CONTROL wordings.
- **H1:** admitted fillers read as intended at a rate above 80%. The rate is reweighted to the
  admitted population, and the test is the one-sided 95% lower bound.

### 2. Ordering validity (Task 2)

Do readers prefer the higher rung of each declared increase, and judge rewordings as equal?

- **Items:** 24 families (8 CONFLICT, 8 CHAIN, 8 SIGN), each with its CONTROL ladder. This
  gives 72 Increase pairs and 72 Invariance pairs.
- **Screen:** annotators see two complete answers and the list of false claims, and choose which
  is more logically coherent given those facts, or that they are about equal.
- **H2 (primary):** readers agree with the declared increases. The test is a permutation test
  clustered by ladder. It must also show an agreement rate over all 72 pairs, ties counted as
  non-agreement, whose lower bound is above 0.5. Results per type are secondary, with Holm
  correction.
- **H3:** a majority judges the CONTROL rewordings about equal, with a lower bound above 0.5.

### 3. Committee validity (Task 1, both sides of the gate)

Does the committee's filler verdict agree with people's?

- **H4 (descriptive):** agreement and Cohen's κ on all 100 fillers. Also reported: the human pass
  rate on admitted fillers and the human fail rate on rejected ones, both reweighted to the
  population of committee readings.

### Deliberately not tested

- **Fixed relations:** they are shared by every rung, so they cannot change a declared order.
- **Factuality labels:** the benchmark is defined given the verdicts, and annotators are told
  which claims are false.
- **ORDER ladders:** whether paragraph order counts as coherence is a question about the
  construct, not about the labels.

### Reliability and guards

- **Reliability:** Krippendorff's α, nominal for the link and ordinal for the preference, with
  0.67 as the reference value.
- **Rejected fillers mixed in:** "read it as intended" is not always the right answer.
- **CONTROL pairs:** half of Task 2 has "about equal" as the right answer, so always picking the
  edited side fails.
- **Layout:** sides are randomized, and screens carry no gold, ladder or committee information.

## How many annotators

**Four are required.** They are trained graduate students from outside the project, naive to the
ladder design; the authors run the pilot only.

- **Raters per item:** each item is judged by exactly three of the four. Items are dealt over the
  four possible triples, so every pair of annotators overlaps equally, and every triple gets two
  families of each ladder type.
- **Load per annotator:**
  - 75 Task 1 fillers;
  - 18 families (108 Task 2 screens);
  - 6 attention checks;
  - practice items and a 15-minute calibration discussion.
- **Time:** projected at 3.5–4 hours each, capped at 5 hours, in sessions of at most 90 minutes.
  If the projection exceeds 5 hours after practice, Task 1 is cut to 80 fillers for everyone, as
  a logged deviation.
- **Exclusion:** an annotator who fails 2 or more of their 6 attention checks is excluded.

**Statistical power.**
- **H1:** 0.89 if the true pass rate is 92%.
- **H2 (pooled):** about 1 if pairs agree 70% and disagree 15% of the time.
- **H2 (per type):** 0.79 at those rates, which is why per-type results are reported rather than
  used as pass criteria.

**A fifth annotator (deviation D8).** Annotator 5 joined after annotators 1–4 had started, so
their bundle is an addendum built from the existing screens (`scripts/study_annotator5.py`).
Nothing annotators 1–4 have, and nothing in the key, changed.
- **Load:** the same as everyone's: 75 fillers, 18 families, 6 attention checks.
- **Overlap:** spread evenly, 56–57 fillers and 13–14 families with each of annotators 1–4.
- **Use:**
  - The primary analysis stays on the registered raters. Annotator 5 replaces a missing reading
    (an exclusion or a skipped screen).
  - A secondary analysis uses all five, as do the reliability figures.

**Why four and not five (deviation D6).** With four annotators and three raters per item, each
person would see 3/4 of the items instead of 3/5, about 25% more work. The sample was cut instead,
to a seeded subsample of the five-annotator sample (100 fillers and 24 families, against 120 and
30), so each annotator's load stays the same and the coherence study's avoided families still
cover it.
