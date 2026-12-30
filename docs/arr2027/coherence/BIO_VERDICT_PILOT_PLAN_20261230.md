# Verdict test on labelled biographies (pilot)

2026-12-30. A pilot of the ExpertQA verdict test (App. C, `app:eqa-verdict`, `app:eqa-fr2`,
`app:eqa-cells`) on the labelled biographies. It is exploratory: no predictions are fixed and nothing
goes into the paper. Its job is to show whether the design carries over, and what to fix before
preregistering a full run.

## Data

`data/factuality/fr-bio-labeled-wiki-doc.jsonl`: 157 FActScore-style biographies. Each has its
atoms (decontextualized claims, median 32, max 55) labelled S (supported, true) or NS, and the
retrieved Wikipedia contexts per atom (median 82 per biography).

## Items (`python scripts/arr_bio_verdict.py build` → `data/ext/bio-verdict/`)

As `scripts/arr_optb_eqa_build.py`, per biography:
- `orig`: the biography; claims = its atoms, unchanged, true iff labelled S.
- `dfalse`: "That F follows from the fact that T." with F an NS claim and T an S claim, inserted
  after the sentence of the biography that best matches F's original wording (atoms are
  sub-sentence).
- `dtrue`: the same premise with an S conclusion whose word overlap with T is closest to F's.

T and F are drawn with seed 20261230 among claims the template can restate (`eligible()`, as for
ExpertQA). Claims are restated with their case kept; only an article or preposition opener is
lowercased, since most bio claims open with a name. Pool: 140 eligible biographies; pilot: 10
(bio indices 37, 56, 63, 71, 77, 81, 99, 105, 133, 156; 13–42 claims, median 35).

## Relations

The GPT-6 graph-level miner, K = 5, taxonomy v2, the ExpertQA arm:
`zsh scripts/run_ext_mined.sh data/ext/bio-verdict results/ext/bio-verdict graph_gpt6`
(150 GPT-6 calls).

## Verdicts

- **Labels:** S/NS.
- **FactReasoner:** FR2 (`pipeline_version="v2"`), the biographies' **stored** Wikipedia contexts
  (no retrieval), Nemotron-3-Ultra on CurveBender with thinking off, `nli_method="direct"`,
  `nli_mode="all_pairs"`, Merlin. A claim is true iff its posterior > 0.5. Also scored: "half true"
  (posterior ≥ 0.5) and soft verdicts.
- **All true:** every claim true.

`python scripts/arr_bio_verdict.py fr2` → `results/ext/bio-verdict/fr2/nemotron/fr2_orig.jsonl`.

## Scoring: exact for long biographies, with Merlin

Bios have up to 55 claims, too many to enumerate as for ExpertQA (≤ 20). With flat priors every
member depends on the graph only through C(x*), U(R) = min_y C(y) and
log Z = log Σ_y 2^−n e^{−C(y)}:

- Λ∞ = U − C(x*), so CS = e^{Λ∞};
- Λ₁ = −C(x*) − log Z, so LCS = σ(Λ₁ + logit-terms);
- Λ₀ = E_flat[C] − C(x*), which is clause evidence (closed form).

U comes from Merlin MAP and log Z from Merlin PR. Both are exact: WMB with i-bound 40, and each
call checks that Merlin reports exact inference. Soft verdicts:
- E_η[CS] = exp(U + log Z_η), with η as unary factors (one more PR);
- E_η[Λ₀] in closed form;
- E_η[LCS] by Monte Carlo (20,000 samples, common random numbers across a bio's three versions).

**Check** (`python scripts/arr_bio_verdict.py check-scorer`, 40 ExpertQA graphs, against
enumeration): hard CS, LCS, clause evidence and count agree to ≤ 5e-7 (Merlin prints 6 decimals),
soft CS and clause evidence to ≤ 5e-7. Soft LCS by MC was within 0.008 at 4,000 samples, which is why
it now uses 20,000.

## Evaluation (`python scripts/arr_bio_verdict.py eval`)

Per world (labels, all true, FR2, FR2 half-true, FR2 soft) and score (CS, LCS, clause evidence,
conflict count): fall / tie / rise of the edit against `orig` at τ = 0.01 (counts; n = 10 per
kind). Plus the cell breakdown by the verdicts on (T, conclusion), FR2's agreement with the labels,
whether the miner extracted each inserted relation, and the posterior of T and of the conclusion.

## Questions the pilot answers

1. Does the miner extract the inserted derivation in long biographies (ExpertQA: 109/109)?
2. At the S/NS labels, does CS fall on the false derivations and not on the true ones? Biographies
   have many claims, so CS may already be near 0 before the insertion, and then its falls are below τ.
3. How well does FR2 recover the S/NS labels from the stored contexts, and how many claims stay at
   exactly 0.5?
4. Cost: Merlin time per graph; NLI calls per biography.

Results: §R below.

## §R. Pilot results (2026-12-30)

**Runs.** Mining: 30/30 records, 0 errors (150 GPT-6 calls, about 2 minutes). FR2: 10/10 bios,
12–144 s each (about 14 minutes). One claim (bio-156 a22) repeats another word for word;
FactReasoner merges the two, so it takes its twin's posterior.

**Miner.** It extracts the inserted relation in all 20 edited bios (entailment, p = 0.93). The
unedited bios have very sparse graphs: 0–9 relations among 13–42 claims, U = 0 everywhere. So CS
starts at or near 1, and the near-0 worry does not arise.

**Labels as verdicts.** CS falls on 10/10 false derivations and on 0/10 true ones (3 rise, from
re-mining). Per bio the drop is the inserted entailment's 1 − e^{−w} ≈ 0.925, or less where CS was
already below 1. LCS and clause evidence also fall on 10/10 false derivations, but on 3 and 4 of the
10 true ones (re-mining). With every claim true, CS never falls.

**FR2 vs the S/NS labels** (319 claims). Accuracy 75.5%; recall 76.4% on NS and 75.0% on S; 34.2%
of claims stay at exactly 0.5 (no evidence, so counted NS).

| Verdicts | CS falls on false derivations | CS falls on true derivations |
|---|---|---|
| S/NS labels | 10/10 | 0/10 |
| all true | 0/10 | 0/10 |
| FR2 (> 0.5) | 5/10 | 1/10 |
| FR2, 0.5 counted true | 2/10 | 0/10 |
| FR2 soft | 5/10 | 4/10 |

**Cells, FR2, false derivations.** 5 with T true and F false (CS falls on all 5); 4 with T and F
both false. T is S-labelled but sits at or near 0.5 without evidence, so the relation is satisfied.
1 with F accepted. CS *rises* on 2 false derivations at FR2 verdicts: re-mining the edited bio drops
or changes relations that the unedited graph violated (bio-056 +0.43, bio-133 +0.82).

### What the pilot shows

1. **The design carries over.** The insertion is always mined. At the labels, CS separates false
   from true derivations perfectly on these 10 bios; ExpertQA had 90% / 6%, with CS often near 0.
2. **FR2 is a much better verifier here than on ExpertQA.** 76% recall on NS against 32% on ExpertQA
   incorrect claims, because the labels are support labels against the same Wikipedia contexts FR2
   reads. Note that NS means *not supported*, not *false*.
3. **Missing evidence is the main end-to-end loss.** A third of the claims stay at 0.5. When the
   premise T is one of them, it counts as false and hides the derivation (4 of the 10).
4. **Re-mining noise matters more on sparse graphs.** One relation more or less moves CS by up to
   0.9, which gives the 2 rises at FR2 verdicts and the LCS/clause-evidence falls on true derivations.

### For a full run (to fix before it)

- **Scale:** 140 eligible bios; about 2,100 GPT-6 calls and about 3.5 h of FR2.
- **Re-mining noise floor:** mine each unedited bio twice, and report orig against orig' outcomes
  beside the edits.
- **Predictions to preregister:** the P1–P4 analogues at the labels, and P5–P8 for FR2.
- **A sensitivity world:** T taken from the labels and only the conclusion from FR2. That separates
  "verifier misses F" from "verifier lacks evidence for T".
