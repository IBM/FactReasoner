# Option B (review 9): where aggregation matters, and the verdict world on natural text

2026-12-27. The user approved parts 1 (free, existing data) and 2 (paid model calls). Part 3 (a new
human study) is dropped: there is no time before the deadline. The predictions and analyses below
were fixed **before** any B1/B2 result was computed. Anything added later is labelled exploratory.

Conventions are as in the paper:
- relative tie `REL_TIE`, τ = 0.01 on [0, 1] scales, flat priors;
- the verdict world takes a claim as true iff it is established. ExpertQA labels "Definitely correct"
  and "Probably correct" count as true; everything else counts as false.

## B1: free analyses on existing data (`scripts/arr_optb_free.py`)

**B1a. Presentation invariance on mined graphs.** Each LoCoBench graph (gold and every mined arm)
is re-encoded with equivalence-preserving rewrites that leave Φ_R unchanged on every world:
- \eqv{}(p) → \ent{}(a→b, p) + \ent{}(b→a, p);
- \exc{}(p) → \cnc{}(p) + \con{}(p).

Each relation is rewritten independently with probability ½ in each graph of a pair, over 20 seeds.
Measured: the share of pair decisions (rise / tie / fall, strict tie rule) that change relative to the
original encoding, for CS, LCS, Λ^cl, the conflict count, the signed count, the support count, Λ^⊥
and Σ±.
- *Prediction Q1:* 0 changes for the family members (theorem; up to float noise) and for the conflict
  count (every forbidden cell is forbidden by exactly one relation of the split). Some changes for the
  signed count, the support count, Λ^⊥ and Σ±, of unknown size.
- *Q2 (descriptive):* how often the graph-level miner itself encodes one claim pair differently across
  its five samples (\eqv{} in one, one or two \ent{} in another; \exc{} against \con{}/\cnc{}). This
  comes from the stored `graph_vote` records.

**B1b. Uncertain verdicts.** This is where computing over worlds is needed even for CS: with
per-claim posteriors η, E_η[CS] = Σ_x η(x) Φ_R(x) / max Φ_R, which is a partition function under the
prior η. By contrast, the expected conflict count is a closed-form sum. Evaluated on LoCoBench (gold
and GPT-6 graphs) against the error-free labels' declared orders:
- (i) simulated calibrated errors: c ~ U(0.5, 0.99), verdict wrong with probability 1 − c, the same
  draw on a ladder's rungs, 20 draws, as in `arr_priors.py`;
- (ii) the closed-book GPT-6 verifier's answers (TRUE .85 / UNSURE .5 / FALSE .15).

Scores: hard CS at the drawn verdicts, E_η[CS], the hard and expected conflict counts, hard LCS.
Reported: rises on conflict-removing increases and invariances kept, with family bootstrap CIs.
- *Prediction Q3:* the expected scores fall less often on conflict-removing increases than the hard
  ones. There is no prediction for E_η[CS] against the expected count.

## B2: natural text with expert verdicts (ExpertQA)

**Data** (`scripts/arr_optb_eqa_build.py` → `data/ext/eqa-verdict/`). ExpertQA answers with:
- at least 4 and at most 20 sentence-level claims;
- at least one claim labelled *Definitely* or *Likely incorrect*;
- at least two claims labelled correct;
- every claim locatable in the cleaned answer (adapter rule).

Three versions per answer, mined in one run with the claims fixed:
- `orig`: the unedited answer;
- `dfalse`: insert "That ⟨F⟩ follows from the fact that ⟨T⟩." directly after F's sentence, where F is
  an expert-incorrect claim and T an expert-correct one;
- `dtrue`: the same template with the same premise T and a correct conclusion T2 ≠ T, whose word
  overlap with T is closest to that of F.

T, F and T2 are drawn with a fixed seed (20261227) and none of them is chosen by looking at mined
graphs. This mirrors `ext_build_nonseq.py`.

**Model calls (paid):**
- the GPT-6 graph-level miner (k = 5, taxonomy v2) on all versions; `orig` records of the existing
  156-item pool are not reused, so all three versions come from the same run;
- one evidence-aware GPT-6 verifier call per answer: each claim with its attached ExpertQA evidence →
  TRUE / FALSE / UNSURE plus P(true);
- a GPT-6 absolute judge with verdicts (1–5, the human-study prompt) on every version;
- a GPT-6 pairwise judge with verdicts on (orig, edit) pairs, in random order.

**Primary predictions (expert verdicts, τ = 0.01):**
- *P1.* CS falls on ≥ 80% of `dfalse` pairs where the miner extracts a relation between T and F that
  forbids (T true, F false), and on ≥ 50% of all `dfalse` pairs.
- *P2.* CS falls on ≤ 5% of `dtrue` pairs.
- *P3.* At the all-true world (no verdicts), CS falls on ≤ 5% of `dfalse` pairs: the separation comes
  from the verdicts.

**Secondary (descriptive):**
- LCS on both edits.
- CS with the pipeline verifier's verdicts. Prediction P4: on extracted `dfalse` pairs it falls on at
  least the verifier's recall of F times the P1 rate, minus 10 points.
- The judges' fall rates.
- On `orig`:
  - the share of mined relations with an expert-false endpoint;
  - the share of answers with a verdict-world conflict;
  - the agreement of CS under expert and pipeline verdicts (Spearman ρ; agreement on CS < 1);
  - the verifier's accuracy against the experts.
- Sensitivity check: unsure claims counted as true.

**Not claimed:** no human logical-coherence labels exist for these answers. The edits are template
insertions on natural answers, a semi-natural test of the end-to-end pipeline with real verdicts, not
a natural-text validity study.

## Results

### B1 (2026-12-27; `results/arr2027_review9/optb_free/`)

**Q1 (re-encoding) holds.**
- CS, LCS, Λ^cl and the conflict count change no pair decision; the family's largest change in
  value is float noise.
- Across the 12 arms, the share of LoCoBench pair decisions that change:

  | Score | Changed decisions |
  |---|---|
  | Signed count | 19–36% |
  | Support count | 22–42% |
  | Σ± | 11–37% |
  | Λ^⊥ | 2–31% |

- 921–1,072 of the 1,192 graphs contain an \eqv{} or \exc{}.

**Q2 (the miner's own re-encodings) is small.**
- 11,520 GPT-6 claim pairs appear in at least two of five samples.
- 99.0% keep one encoding.
- \eqv{}↔\ent{} 0.08%, \exc{}↔\con{}/\cnc{} 0.21%, \ent{} direction 0.15%, none↔coupling 0.52%.
- So R2 protects against a change of extractor or taxonomy, not against GPT-6's sampling noise.

**Q3 (uncertain verdicts) fails for CS and for the count.**
- With simulated calibrated errors, the expected scores turn ties into rises, but do not fall less
  often on conflict-removing increases.
- On GPT-6 graphs they lose invariances, because every relation touching an uncertain claim now moves
  the score.
- Only LCS's falls shrink, from 36.2% hard to 23.2% for E_η[Λ].
- With the verifier's answers, hard and soft scores fall alike, at 0.3–0.7%.

| Graphs | Score | Hard: falls / kept | Expected: falls / kept |
|---|---|---|---|
| Gold | CS | 23.3% / 88.6% | 21.9% / 86.5% |
| Gold | Conflict count | 17.6% / 89.9% | 19.6% / 86.5% |
| GPT-6 | CS | 19.7% / 77.2% | 21.4% / 44.8% |
| GPT-6 | Conflict count | 18.0% / 85.1% | 20.9% / 70.0% |

**B1 verdict.** No setting here where inference over worlds makes CS more accurate. What the
framework buys is invariance to encoding (Q1); the counts that credit support lack it.

### B2: results (2026-12-27; `results/arr2027_review9/optb_eqa/eqa.json`, macros `numbers_optb_eqa.tex`, prefix `\rb`)

The first attempt failed with 401: the gateway moved to `…vpc-int.res.ibm.com`, and the old host was
hardcoded in configs and three scripts. This is fixed. The run used 109 answers and 327 mined items,
with 0 errors.
- The verifier answered 108/109; Azure's content filter blocks one answer.
- Judges: 981 absolute and 436 pairwise calls.
- The miner extracted the inserted T→F derivation in 109/109 `dfalse` items, so "found" = all.

| | `dfalse`: falls | `dtrue`: falls | `dtrue`: rises |
|---|---|---|---|
| **CS, expert verdicts** | **89.9% [84.4, 95.4]** | **6.4% [2.8, 11.0]** | 26.6% |
| CS, all-true world | 0% | 0% | 0% |
| CS, unsure counted as true | 92.7% | 4.6% | 22.0% |
| Conflict count, expert | 79.8% | 5.5% | 15.6% |
| LCS, expert | 93.6% | 23.9% | 66.1% |
| CS, pipeline verdicts | 19.4% [12.0, 26.9] | 10.2% [4.6, 15.7] | 8.3% |
| Absolute judge with verdicts (mean of 3) | 78.0% | 36.7% | 27.5% |
| Pairwise judge with verdicts | 100% (prefers orig) | 3.7% | 84.4% (prefers the edit) |

- **P1 holds:** 89.9% ≥ 80% (all pairs are found).
- **P2 fails narrowly:** 6.4% > 5%, CI [2.8, 11.0]. CS also *rises* on 26.6% of `dtrue` pairs. That
  is re-mining noise, since existing conflicts change weight when the text changes.
- **P3 holds:** 0% at the all-true world.
- **P4 holds formally:** 19.4% ≥ 0.259 × 89.9 − 10 = 13.3%. But the verifier marks the expert-false F
  FALSE or UNSURE on only 25.9% of answers, and CS with its verdicts falls on 10.2% of `dtrue`. End to
  end, the separation nearly vanishes, and the bottleneck is verification.
- **Natural `orig` answers:**
  - 4.5 relations per answer;
  - 55.0% of relations have an expert-false (or unsure) endpoint;
  - 48.6% of answers have a verdict-world conflict, and 0% at the all-true world;
  - U > 0 on 0 answers;
  - verifier against experts: accuracy 66.2%, false-claim recall 22.2%, true-claim recall 89.7%;
  - CS under expert and pipeline verdicts: Spearman 0.19, agreement on CS < 1 57.4%.
