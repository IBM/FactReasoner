# Coherence human study: what it validates and who annotates

The study asks whether people's judgments agree with what LCS predicts. It concentrates on the
places where LCS differs from its simpler variants, so that the paper's recommendation of LCS rests
on human data and not only on its axioms. The design is in `../HUMAN_STUDY.md` §9, and the v3
materials as built are described in §8.

## What it tests

### 1. Block A: edit pairs (the main test)

Annotators see two versions of one LoCoBench answer that differ in a single edit, with the truth
values shown. They choose A, B or about equal.

**Five confirmatory hypotheses**, each tested on the item majorities with Holm correction:

| | Item type | What is being tested | LCS predicts | Simpler variants predict |
|---|---|---|---|---|
| H1 | `repetition` (20 items) | Is a new inference better than restating an existing one? (saturation) | the new inference | tie |
| H2 | `premise` (16) | Is a conflict on a premise worse than a conflict on an idle claim? (contested-premise discount) | the idle-claim version | tie |
| H3 | `padding` (12) | Does restating an inference earn credit? | a small gain | the full gain |
| H4 | `sign_derive` (12) | Is deriving a falsehood from a truth worse than leaving them unlinked? | no link | no link |
| H5 | `selfcon` (12) | Is "T and F cannot both hold", with both asserted, coherent? | no prediction; the direction is reported | – |

H1–H3 are the tests that separate LCS from its variants. H4 checks the verdict-world sign. For H3
the hypothesis is that people give no credit for padding.

**Exploratory types and anchors:**
- `ff_derive`: an inference between two falsehoods (7 items).
- `nonseq` against `valid`: whether relevance matters.
- `chain`, `sign_refute` and `presentation`: anchors.
- `control`: invariance to rewording.
- `attention`: the exclusion check.

Block A has 128 items in all.

### 2. Block A0: naive judgments

Block A0 has 24 items, shown before any definition is given. It asks whether the construct matches
people's untutored sense of "reasons better", or only the paper's definition.

### 3. Block B: natural answers

Block B uses 48 ExpertQA answers.

**B1: two ratings per answer.** Annotators give a logical-coherence rating (1–7) and an
organization and clarity rating (1–7). The analysis checks three things:
- whether LCS correlates with the coherence ratings;
- **incremental validity:** whether LCS adds information beyond expert factual precision and
  length;
- **discriminant validity:** whether LCS tracks logical coherence more than organization.

**B2: relation checks.** Annotators judge 72 relations on 24 of the answers. This measures the
miner's precision.

## How many annotators

**Four are required** (five if available). They are graduate-student researchers of the group,
unpaid, with no external budget.
- **Raters per item:** every Block A item is judged by 3 of the 4 annotators, and every Block A0
  item by all 4. Each Block B answer gets 3 ratings, and each relation check 2.
- **Time:** about 3 hours each, in two sessions of about 1.5 hours, or 12 annotator-hours in all.
  With five annotators it is about 2 h 40 min each. One author also runs a timing pilot of about 2
  hours.
- **Who annotates:** students who are authors of neither paper come first, then authors of
  LoCoBench only, then authors of the coherence paper.
- **Status in the analysis:** each annotator's status is recorded in the key, never on screen, and
  results are reported per group. The primary analysis is repeated on non-authors whenever there
  are at least 3 of them.
- **Authors:** they do not annotate study items; they pilot the study and check the edits.

**A fifth annotator (deviation 16 in `../HUMAN_STUDY.md` §8).** Annotator 5, a non-author,
joined after annotators 1–4 had started.
- **Bundle:** an addendum built from the existing screens (`scripts/study_annotator5.py`), so
  nothing annotators 1–4 have, and nothing in the key, changed.
- **Load:** the same as everyone's: all 24 A0 items, 96 Block A items, 36 B1 answers and 36 B2
  checks.
- **Use:**
  - The primary analysis stays on the registered raters. Annotator 5 replaces a missing reading.
  - A secondary analysis uses all five.
  - Annotator 5 counts toward the 3 non-authors that the non-author analysis needs.

**Statistical power.** The sign tests over 12–20 items detect only a strong shared preference,
about 75% or more. Block B detects a correlation of 0.35 or more with 80% power.
