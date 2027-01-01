# Human study for the coherence paper: design (2026-11-28)

Five annotators, at most **2 hours each** (10 person-hours in all). The study validates the
claims of *this* paper that no automatic analysis can settle, and avoids re-doing what the
companion LoCoBench study (`docs/arr2027/locobench/study/`) already covers. That study covers
filler fidelity, the ordering validity of CONFLICT, CHAIN and SIGN ladders, and committee
validity, on 30 test families.

## 1. What the study must validate

Ranked by how much each claim carries the paper, and by what the three reviews of 2026-11-27/28
still flag.

| # | Question | Paper claim it tests | Review finding |
|---|---|---|---|
| Q1 | Do people share the **design principles that separate LCS from the signed sum**? Distinct inferences > a repeated one; a constraint stated whole = stated as two halves; an inference from a contested premise < the same inference from an uncontested one. | The value of Z_R is a "matter of design" (§3.1, App. H) | N1/W1: Z's advantage is shown only by construction |
| Q2 | Do people judge **refuting a falsehood as more coherent than deriving it**, given the verdicts, and **adding a valid inference** as more coherent? | Verdict polarity; the `sign` and `chain` ladders; "judges miss added inferences" | W6, N21, N24 |
| Q3 | Do people penalize a **non-sequitur** (an asserted inference between unrelated true claims)? | Limitations: couplings are material, relevance is not modeled | N16 (my confounded control) |
| Q4 | On **natural long-form answers with real verdicts**, do human ratings of logical coherence track LCS at the verdict world, beyond length, and more than the signed sum, LCS at the asserted world, and a judge? | The paper's use case: cross-response comparison | W4, N24, N25, M7 |
| Q5 | How precise are the **mined relations on natural text**, and is their sign at the verdicts right? | "Extraction sets the rate" | N22 |

Q1 and Q4 are the two that can change the paper's argument, so they get most of the time.

## 2. Materials

### Block A: edit pairs from LoCoBench (Q1–Q3)

**Source.** LoCoBench test-split responses from families **not** sampled by the companion study
(`scripts/locobench_study_build.py`, seed 20261120). Practice items come from the development
split.

**Presentation.** Each item shows:
- one base response, with its claims underlined and marked TRUE or FALSE (the verdicts);
- two versions, A and B, shown as a highlighted diff of the one or two sentences that differ.

The question is: *"Which version's argument is more logically coherent: do the relations it
draws between its claims fit their truth values?"* Answers: A / B / equally, plus a confidence
rating from 1 to 3.

**Item types** (80 unique items, each judged by 3 of the 5 annotators):

| Type | n | A vs B | LCS predicts | Signed sum predicts |
|---|---|---|---|---|
| repetition | 10 | + a restatement of an existing inference vs + a new, distinct inference between true claims | B | tie |
| presentation | 6 | "X if and only if Y" vs "if X then Y, and if Y then X", for an equivalence the response already states | tie | B |
| premise doubt | 10 | both add the same kind of conflict sentence between two true claims; in A the contested claim is the premise of an inference the response draws, in B it is an idle claim | B | tie |
| non-sequitur | 10 | base vs + "That ⟨conclusion⟩ follows from the fact that ⟨premise⟩", the conclusion named explicitly (fixes N16) | B if extracted | B if extracted |
| valid inference (positive control) | 4 | base vs + the same template stating a valid inference between true claims (one the `chain` ladder's top rung adds) | B | B |
| `chain` | 12 | rung 0 vs rung 2 (both links added) | B | B |
| `sign` | 12 | derive the falsehood (rung 0) vs refute it (rung 2) | B | B |
| `control` | 8 | two rewordings of one inference | tie | tie |
| attention | 8 | blatant self-contradiction vs clean | B | B |

- **Edits** for repetition, presentation, premise doubt and non-sequitur are template insertions
  on rung-0 responses, built by a script with seed 20261128. Each is checked by one author who
  does not annotate those items.
- **Balance.** Sides are randomized and balanced within each type.

### Block B: natural long-form answers (Q4, Q5)

**Source.** ExpertQA (Malaviya et al., NAACL 2024; MIT licence). Long-form LLM answers whose
claims carry **expert factuality labels**.

**Pool.** Answers of at least 150 words and 6 claims, with at least one incorrect claim (165
answers; `docs/arr2027/dataset-survey.md`).

**Sample: 28 answers**, stratified by:
- LCS quartile at the verdict world (GPT-6 graph-level miner, K = 5);
- whether a mined conflict is present;
- length tercile;

so that LCS, the signed sum and length are not collinear. Of these, 4 answers form the **core**.

**Per answer the annotator:**
1. Reads the answer with its claims marked TRUE or FALSE (the expert labels).
2. Rates its logical coherence from 1 to 7 on the same definition as Block A, with a
   three-anchor rubric.
3. Optionally marks up to two spans where the argument goes wrong.
4. Checks **4 mined relations**, each highlighted as a claim pair with the miner's reading
   (e.g. "A supports B", "A rules out B"). For each:
   - Does the answer assert this? yes / partly / no.
   - If yes, is the relation type right? support / conflict / neither.

Each sample of 4 relations mixes the miner's own relations (3) with one distractor pair the
miner did not relate (for recall).

## 3. Assignment and time budget

| Block | Items per annotator | Time per item | Minutes |
|---|---|---|---|
| Briefing, definition, 6 practice items with feedback | – | – | 12 |
| A: edit pairs | 48 (80 × 3 / 5) | ~40 s (diff only) | 33 |
| break | – | – | 5 |
| B: natural answers (rating + 4 relation checks) | 4 core + 10 shared = 14 | ~4 min | 56 |
| Post-study questionnaire (difficulty, which cues they used) | – | – | 5 |
| Buffer | – | – | 9 |
| **Total** | | | **120** |

- **Block A.** Each item goes to exactly 3 annotators, dealt over the 10 possible triples so
  that every pair of annotators overlaps equally.
- **Block B.**
  - The 4 core answers go to all 5 annotators; the other 24 go to 2 annotators each (48
    assignments, about 10 per annotator).
  - Relations: 28 × 4 = 112 unique; core relations get 5 judgments, the rest 2.
- **Timing pilot.** One author who analyses no data runs 15 minutes of each block. If the median
  time per item is more than 20% over budget, Block A drops the presentation items and Block B
  drops to 12 answers per annotator.

## 4. Annotators and bias controls

The five authors annotate, as in the companion study. Reported as a threat, and handled as
follows.

**No answers on screen.** Screens show no item type, rung, predicted answer or score. A leak
check runs on the serialized tasks and refuses to write if an answer-revealing key or string is
present (reuse `check_no_leak` from the companion build script). Answer keys live in
`artifacts/` (git-ignored).

**Guards against answering from knowledge of the design:**
- ties are the right answer for presentation and `control` items;
- attention items have known answers;
- sides are balanced;
- Block B's ratings come before its relation checks, so the checks cannot prime the rating.

**Working conditions.** Annotators work alone and do not open the data, the paper or the scores
during the study. No annotator adjudicates their own disagreements.

**Ethics.** No compensation (authors); no personal data; ExpertQA (MIT) and LoCoBench are used
under their licences. The paper's Ethics statement and the Responsible NLP checklist report that
the annotators are the authors.

## 5. Analysis (fixed before annotation)

**Block A**, per item type:
- the human preference (share A / B / equal, by majority over 3, and pooled judgments with a
  mixed-effects logistic model with annotator and family random effects);
- agreement (Krippendorff's α, nominal);
- the agreement of LCS (GPT-6-mined and gold graphs), the signed sum, the deduplicated sum, the
  pairwise judge with verdicts, and G-Eval with the human majority.

Predictions:

| Hypothesis | Prediction |
|---|---|
| **H1** (repetition) | People prefer the distinct inference more often than the repetition (one-sided sign test over items, α = 0.05). |
| **H2** (presentation) | "Equal" is the majority on most items. |
| **H3** (premise doubt) | People prefer the uncontested premise. |
| **H4** (`sign`) | People prefer the refutation. |
| **H5** (`chain`) | People prefer the added inference. |
| **H6** (non-sequitur) | People prefer the base. This tests a known limitation: if H6 holds, LCS's material couplings are a validity gap whenever the miner extracts such inferences. |

- H1–H3 decide Q1. If people do not share these principles, the paper must say that Z's design
  advantages are not borne out by human judgment.
- H4 and H5 decide Q2.

**Block B:**
- **Q4.** Spearman ρ between the mean human rating and:
  - LCS at the verdict world;
  - LCS at the asserted world;
  - the signed sum;
  - G-Eval;
  - word count.

  Report partial ρ after word count, with bootstrap 95% CIs over answers. Prediction **H7**:
  ρ(LCS at the verdict world) > 0 after length. Secondary: compare LCS at the verdict world with
  LCS at the asserted world and with the signed sum (paired bootstrap of the difference; the
  study is powered only for large differences, so report it as exploratory). Agreement:
  Krippendorff's α (ordinal) on the core, and α on the 2-rater answers. With 28 answers, ρ is
  detectable from about 0.45 at 80% power, so the study is a validation pilot, not a precise
  estimate.
- **Q5.** Precision of the mined relations (asserted = yes, among the miner's own relations), the
  rate of correct type, and recall on distractors. Report α (nominal) and the share of
  disagreements between the miner's sign at the expert verdicts and the annotators' reading.

**Exclusions.** An annotator who fails more than 2 of the 8 attention items is excluded and
reported. Blocks and items are not dropped after the data are seen.

## 6. Preparation steps (scripts; about 1.5 days)

1. `scripts/coherence_study_build.py` (built; see §8):
   - fetch ExpertQA (MIT) into `data/ext/expertqa/raw/`;
   - select the pool and stratify the 28 answers;
   - mine relations (GPT-6 graph-level, K = 5);
   - compute LCS at both worlds, the signed sum and G-Eval;
   - sample the relation checks;
   - build the Block A pairs, including the fixed non-sequitur template and the positive
     control;
   - write the Label Studio projects (reuse `scripts/human_study_release_templates/`) and the
     balanced assignment;
   - run the leak check;
   - write the answer key to `artifacts/`.
2. Have one non-annotating author check the template edits.
3. Run the timing pilot (one author, 30 minutes) and adjust per §3.
4. Annotation: one 2-hour session each, within one week.
5. `scripts/coherence_study_analyze.py analyze` writes `numbers_human.tex`.

## 7. What goes into the paper

**Main text.** A short §3.3 (about 10 lines) with one row per question:
- human preference on repetition, premise doubt, `sign`, `chain` and non-sequitur, each with the
  agreement of LCS, the sum and the judge;
- ρ on ExpertQA after length;
- relation precision on natural text.

Room comes from trimming §3.2's essay paragraph and Table 2.

**Appendix.** The full protocol and instructions, the screens, agreement, per-type tables and
per-annotator results.

**Limitations.** Author annotators, n = 28 natural answers, one domain mix.

**If the companion study runs first**, its ordering-validity results on `chain` and `sign` can
replace Block A's 24 `chain`/`sign` items. That frees about 10 minutes, which goes to 3 more
ExpertQA answers per annotator.

## 8. Materials as built (v3, 2026-11-30; v2 of 2026-11-28 superseded)

**v3 rebuild (2026-11-30).** The LoCoBench test split was repaired on 2026-11-29 (18 labels in
14 families, 17 attribution Refutations re-sensed to Contrast, the stances `entertained` and
`retracted`; `data/locobench-slot3-test/README.md`, Corrections). The v2 materials were built
from the release before that repair, so they were rebuilt with the same seed (`--seed 20261129`):
canonical key SHA-256 `7dc8d9be…` (in `study/key.sha256`). The v2 materials are kept: the key and
edit-review sheets in `artifacts/coherence_study/superseded_v2/`, the Block A items in
`data/ext/coh-blocka/superseded/items.v2.jsonl`, their miner records and judge outputs in
`results/ext/coh-blocka/superseded_v2/`, and the bundles in git (the commit before this
rebuild). Nothing had been annotated. Deviations 12–15 below record what changed; everything
else in this section describes v3.

The v2 materials (§9) are built by `scripts/coherence_study_build.py --seed 20261129` (4
annotators; `--annotators 5` for five). They replace the v1 build of 2026-11-27 (seed 20261128),
which predates the D4 relabel of `data/locobench-slot3-test` and showed a TRUE/TRUE exclusive pair
on 49 of its 80 Block A screens; its mined items, miner records and judge outputs are kept in
`data/ext/coh-blocka/superseded/` and `results/ext/coh-blocka/superseded_v1/`. Paths below are
relative to `docs/arr2027/coherence/` unless they start with `data/`, `results/`, `scripts/` or
`artifacts/`. The build is deterministic, and the materials (items, sides, screen order, the
Block B sample) do not depend on the number of annotators: the assignment has its own random
stream.

| Output | What |
|---|---|
| `study/bundles/annotator_<k>/` | what annotator k receives: 8 Label Studio task files (practice and block for A0, A, B1, B2), 4 configs, `projects.json` (8 projects, titled by session), the project script, `brief.md`, `setup.md`, `practice_answers.md` |
| `study/labelstudio/` | the four configs: `naive_pairs.xml` (Block A0: "Which version reasons better…", options "A reasons better / About equal / B reasons better"; the build asserts that it names neither coherence nor truth values), `edit_pairs.xml`, `answer_rating.xml` (logical coherence 1–7 with confidence, then organization and clarity 1–7), `relation_check.xml` |
| `study/brief.md`, `study/setup.md` | the brief, read one part at a time (Part 1: Block A0, no definition; Part 2: the definition, no rule examples, Block A; Part 3: session 2), and the setup |
| `study/key.sha256` | SHA-256 of the key's canonical form without `annotator_status` |
| `artifacts/coherence_study/key.json` (git-ignored) | the key: per pair the type, versions per side, family, companion-study flags, gold-graph scores of both versions (LCS, the clause evidence `lin_gold` = S_KL = `A.linear_evidence`, the signed sum, stance-aware factual precision) and the version each prefers (`gold_prefers`); Block B scores under both unsure conventions and strata; relation-check provenance; assignment; `annotator_status` (a placeholder per annotator: the coordinator writes `non-author`, `locobench-author` or `author`; the digest leaves it out, so filling it in does not break the check) |
| `artifacts/coherence_study/edit_review_{1,2}.md` (git-ignored) | the edit review: the 112 template items of Blocks A0 and A (A0: 18, A: 94), split over two sheets for authors who do not annotate |
| `data/ext/coh-blocka/` | every Block A0 and Block A version (304 texts), ids `cba-n-<task>-<version>` and `cba-a-<task>-<version>`; mined by the GPT-6 graph miner in one run; `results/ext/coh-blocka/` |

**Counts.**

| Block | Items | Per annotator (4 / 5 annotators) | Raters per item |
|---|---|---|---|
| A0 | 24: `sign_derive` 6, `selfcon` 6, `nonseq` 6, `repetition` 6 | 24 / 24 | all |
| A | 128: `repetition` 20, `premise` 16, `padding` 12, `selfcon` 12, `sign_derive` 12, `ff_derive` 7, `nonseq` 10, `valid` 7, `chain` 10, `sign_refute` 6, `presentation` 4, `control` 6, `attention` 6 | 96 / 76–77 | 3 |
| B1 | 48 answers | 36 / 28–29 | 3 |
| B2 | 72 checks (48 mined, 24 distractors) on 24 answers | 36 / 27–30 | 2 |
| Practice | A0: 4, A: 4 (2 `attention` and 2 `control` each, dev split); B1: 1; B2: 1 | | all |

- **Assignment.** With 4 annotators, Block A is dealt over the 4 triples, 32 items each, so every
  pair of annotators shares 64 items, and each type is split over the annotators to within one
  item. With 5, over the 10 triples (12 or 13 each). Sides are balanced within each type (A0 and A
  separately); each annotator gets their own screen order.
- **Families.** Every pair of Blocks A0 and A comes from a different family (152 of the 240 test
  families: Block A uses 35 SIGN, 37 CHAIN, 34 ORDER and 22 CONFLICT families; Block A0 12
  SIGN, 6 CHAIN and 6 ORDER), and no A0 family is used in Block A. The companion study's
  families are read from its annotator bundles, never from its key (deviation 14): 120 Task 1
  and 30 Task 2 families. One family of its Task 2 is used, by one `ff_derive` item, the type
  with the fewest candidates; the key flags it (`companion_task2_family`). Its Task 1 families
  (single filler sentences) are used when no other family is left: 49 of the 128 Block A items
  (all `sign_derive`, `sign_refute`, `chain` and `valid` items, 5 of 7 `ff_derive`, 4 of 12
  `selfcon`, 3 of 4 `presentation`, 2 of 20 `repetition`) and 18 of the 24 A0 items
  (`companion_task1_family`). SIGN families are the tightest.
- **Gold predictions.** On every item except `attention` (which tests the reader; its gold graph
  is unchanged), LCS on the gold graph prefers the version of the §9.4 table, and S_KL and
  precision tie or prefer as the table says; the signed sum prefers the halves on all 4
  `presentation` items. The build checks this (`summary` in the build script) and prints it.
  Gold |ΔLCS| medians (Block A): `padding` 0.008 (range 0.002–0.025), `repetition` 0.023,
  `premise` 0.016 (0.008–0.031), `selfcon` 0.039, `ff_derive` 0.031, `sign_derive` 0.19.
- **Label check.** It ran on every screen of every bundle and found nothing. It also runs while
  the items are drawn; in v3 it skipped no candidate (in v2 it skipped f135 twice: f135 keeps a
  gold exclusive ("Alternative") pair with both claims TRUE, two physicians' different
  attributions). The check
  is validated on the v1 bundles, where it flags the 49 screens the seventh review found. No
  test-split item has a literal-negation pair with both claims TRUE; no ExpertQA answer was
  dropped by it.
- **Block B.**
  - **Pool.** 156 answers; 41 have more than 20% unsure or unlabelled claims and are dropped.
    With the v1 screen-time limits (at most 350 words and 14 claims, at least 3 mined
    relations), 82 are eligible.
  - **Sample.** 48 answers, 12 per LCS quartile, balanced within quartiles on
    violated-relation presence, length tercile and expert-precision tercile. In the sample,
    ρ(LCS, words) = 0.10, ρ(LCS, precision) = 0.23 and ρ(LCS, signed sum) = 0.65; 26 of 48 have
    a relation violated at the expert verdicts; 147–318 words. Block B now has its own random
    streams (deviation 13), so this sample differs from v2's.
  - **Unsure claims.** 15 sampled answers keep an unsure claim, shown as UNVERIFIED. LCS, S_KL,
    the signed sum and precision are stored under both conventions (unsure false, the default;
    `_ut`: unsure true); ρ between the two LCS versions is 0.86.
  - **B2.** 6 answers per quartile; the miner's relations checked are 36 entailments and 12
    equivalences.
  - **ExpertQA r1.** The r1 release is per system: 6 files `r1_data_answers_<system>_claims_anon.jsonl`
    (10–37 MB each; GitHub listing, not downloaded). The README says the answers "were sampled
    from different systems for the purpose of annotation", and it does not say whether every
    question is answered by several systems. The labelled r2 file, which is local, has 2,177
    records, one per question, each with exactly one system's answer. So expert claim labels
    exist for one answer per question. Same-question pairs would need r1 answers whose claims
    carry no expert labels; whether r1 files carry any judgments is unverified. The singles
    design is kept, as instructed.
- **Mining and judges.** The 304 v3 versions were mined in one run (`run_ext_mined.sh coh-blocka 8
  graph_gpt6`), after the v2 records were moved aside (item ids are reused across builds). Texts
  already mined verbatim reuse their cached samples, guarded by the miner's prompt hash; 132 new
  texts got fresh samples. The pairwise verdict judge ran on all 152 pairs in both orders (304
  calls; its v2 outputs are superseded because the pair ids are reused), and the absolute judge
  on the Block B answers not judged before.
- **Analysis.** `scripts/coherence_study_analyze.py` writes the analyses of §9.6:
  - per type, the preference shares, α and the item majorities;
  - H1–H5 with Holm (H3: share of items whose majority is not the padded version, with a
    one-sided binomial p; H5: two-sided, with the direction);
  - the agreement of each method with the majority, ties as half: LCS, S_KL and Σ± on gold and
    GPT-6 graphs, precision, the pairwise judge, and G-Eval if `results/ext/coh-blocka/baselines`
    has it;
  - A0 vs A on the four shared types;
  - per status group, and the full Block A/B analysis on non-authors when there are ≥ 3;
  - Block B: ρ under both conventions, incremental partial ρ (after precision and length, then
    also after organization), discriminant validity (paired bootstrap of ρ_logical − ρ_org) and
    α (ordinal);
  - B2 precision;
  - the median time per screen per block (for the pilot).

  `simulate` → `analyze` runs end to end on synthetic exports, with the mined graphs and the
  judges in place: 570 macros.

**Timing estimate (4 annotators, at the §9.2 rates).**
- Session 1: 4 + 4 + 16 (A0, 24 × 40 s) + 7 + 64 (A, 96 × 40 s) = 95 min.
- Session 2: 6 + 54 (B1, 36 × 90 s) + 18 (B2, 36 × 30 s) + 12 = 90 min.
- In all, about 3 h 05 min per annotator, 12.3 annotator-hours. With 5 annotators, Block A is
  77 pairs (51 min) and Block B1 29 answers (44 min), so about 2 h 40 min each. The rates are
  untested; the pilot (§9.7.6) checks them.

**Deviations from §9, decided while building and before any annotation:**

1. *Padding template.* §9.7 writes the repetition template as "In other words, ⟨Y⟩ because ⟨X⟩",
   but the repetition items use "That ⟨Y⟩ follows from the fact that ⟨X⟩" for both versions; "in
   other words" would mark the restatement and not the new inference. `padding` uses the
   repetition template as built, so its padded version is the restated side of a repetition
   item. Its bases are ORDER families (rung with paragraphs in order).
2. *`selfcon` wording.* The inserted sentence is the `premise` template, "That ⟨T⟩ cannot be
   squared with the fact that ⟨F⟩", placed after T. T is the true premise of rung 0's derivation
   of F (on all 18 items), which rung 1 no longer links to F.
3. *`ff_derive` pairs.* The two false claims are unrelated in rung 1, in different sentences, and
   share at least 2 content words, with the more overlapping pair preferred. Without the overlap
   rule the pairs were mostly non-sequiturs across topics (e.g. a thought experiment "implying" a
   defamation ruling). 19 of the 60 SIGN families qualify.
4. *B2 raters.* §9.2's 36 checks per annotator ("3 per answer, ½ of B1 answers") and §9.5's 24
   answers × 3 checks are consistent only if each B2 answer is checked by 2 of its 3 raters.
   That is what is built: 144 judgments, 36 per annotator. With all 3 raters it would be 54 per
   annotator, 27 minutes.
5. *B1 screen.* The optional "argument goes wrong here" spans are dropped: they are not in §9.5
   or §9.6, and the time budget is 1.5 min per answer. The 1–7 coherence anchors keep no rule
   example ("builds on false claims", "presents true claims as incompatible", "or with each
   other" are removed).
6. *Practice.* With 8 practice pairs and only 7 dev families free of TRUE/TRUE exclusive pairs
   (the dev split is not relabelled), a dev family may serve one `attention` and one `control`
   practice item. Attention practice may use a non-ORDER family's CONTROL wording as its base.
7. *Brief in parts.* The A0 preface is Part 1 of `brief.md`, ending in a stop line. Parts 2 and 3
   carry the definition and session 2. A separate A0 file would protect the blinding better if
   the pilot shows annotators reading ahead.
8. *Key digest.* The digest is over the key without `annotator_status`, so that the status can be
   filled in after the build.
9. *G-Eval on Block A* is not run: G-Eval is not among the judges the analyzer runs. The analyzer
   reads it if it is added later.
10. *Exclusion* uses Block A's attention items only (A0 has none): more than 2 of the 4–5 seen,
    as in §9.6.
11. *Edit review sheets.* §8 v1 dealt them to non-annotating annotators. v2's annotators are not
    authors, so the build writes two sheets for authors who check the edits.
12. *`ff_derive` 7 and `valid` 7 (v3).* After the stance repair, a false claim that the response
    refutes elsewhere is `retracted`, and `ff_derive` needs two *asserted*, unrelated, overlapping
    false claims. Only 5 SIGN families still qualify, and 7 families in the whole release. The
    type draws its SIGN families first, as before, then falls back to ORDER, CONFLICT and CHAIN
    bases (rung 1's role is played by the ORDER base, the conflict-free CONFLICT rung, or CHAIN
    rung 0), with its own random stream so that no other type's draw changes; 2 items are
    fallbacks (`fallback` in the key). It has 7 items, and `valid` takes the eighth slot (7), so
    Block A keeps 128 items and the assignment.
13. *Block B streams (v3).* Block B's sample, relation checks and assignment now have their own
    random streams (seed + 5, seed + 6), so that a change to the LoCoBench release, which changes
    Block A's draws, no longer changes Block B. This changes the v3 Block B sample relative to v2.
14. *Companion families from the bundles (v3).* The v1 and v2 builds read the companion study's
    gold key to list its Task 1 and Task 2 families (identifiers only), which that study's blinding
    does not allow (its pre-registration, deviation D5). The build now matches the companion's
    annotator bundles to the release instead: 120 Task 1 and 30 Task 2 families; the unmatched
    screens are its attention checks. One `ff_derive` item uses a Task 2 family (above).
    *Frozen (2026-12-01).* The companion study moved to four annotators and a seeded subsample of
    these families (its deviation D6). So that this study's sample and key do not change, the 120
    and 30 families matched from the five-annotator bundles are frozen in
    `study/companion_families.json`, and the build reads them from there. The new companion sample
    uses only these families, so the exclusion still covers it.
15. *v3 rebuild.* All of Blocks A0 and A and most of Block B changed against v2 (same seed, but
    different candidates after the repair, and deviation 13); the practice items, the brief and
    the setup did not. The edit review must be done on the v3 sheets
    (`artifacts/coherence_study/edit_review_{1,2}.md`).

**Deviation decided after annotators 1–4 had started:**

16. *A fifth annotator, as an addendum (2026-12-07).*
    - **Who.** A graduate student who is an author of neither paper (status `non-author`).
    - **Why not `--annotators 5`.** Annotators 1–4 were already working on their bundles. The
      builder's `--annotators 5` would redeal Block A and Block B over the ten triples of five, so
      it is not used. Instead, `scripts/study_annotator5.py coherence` assembles annotator 5's
      bundle from the screens of the committed bundles (same task ids and screens) and writes the
      assignment to a separate addendum:
      - `artifacts/coherence_study/key_annotator5.json` (git-ignored);
      - its canonical digest, in `study/key_annotator5.sha256`:
        `cee20c7fbc225e909378474403a37ea76b576aa505efe8f3e8fb7039f38086df`.

      The script checks that the key and every file of bundles 1–4 are byte-identical before and
      after it runs, and re-running it reproduces the bundle.
    - **Load.** The same as each other annotator's, with the same practice items, brief and
      configs:
      - Block A0: all 24 items, as for everyone.
      - Block A: 96 of the 128 items, stratified by type (5 of the 6 `attention` items); 72 shared
        with each of annotators 1–4.
      - Block B1: 36 of the 48 answers, 9 per LCS quartile; 27 shared with each of annotators
        1–4.
      - Block B2: the 36 checks of 12 of the B1 answers that have checks.

      The screen order is annotator 5's own: `Random(seed * 10 + 5)`, the builder's rule. The
      selection generator is seeded `"20261129:annotator-5"`.
    - **Analysis**, fixed before annotator 5 starts, in `scripts/coherence_study_analyze.py`:
      - *Primary.* The registered raters (`annotators` in the key) are kept. Annotator 5's
        reading of an item enters only where the item has fewer valid readings from its
        registered, non-excluded raters than it was assigned (an exclusion or a missing screen).
        Without either, the primary results are those of the four-annotator design.
      - *Secondary* (`all_raters`). H1–H5, α and Block B on every non-excluded rater.
      - *Status groups and the non-author analysis* use all of each group's readings,
        annotator 5's included. With annotator 5, the non-author analysis (§9.2) runs as soon as
        two of annotators 1–4 are non-authors.
      - The exclusion rule applies to annotator 5 as to everyone.
      - Tested with `simulate` → `analyze`, including a run without annotator 2's exports, where
        annotator 5 fills exactly their overlap (24 A0, 72 A, 27 B1, 21 B2 readings).

**Deviations recorded after annotation (2026-12-24):**

17. *Annotator 3 did not take part.* Annotators 1, 2, 4 and 5 returned complete exports (every
    screen once, no cancellations). Under deviation 16, annotator 5 fills annotator 3's readings
    where they saw the item: 24 Block A0, 72 Block A, 27 Block B1 and 15 Block B2 readings. In the
    primary set, 24 Block A items and 9 Block B1 answers have two readings (a two-reading item with
    discordant readings has no majority and enters no sign test).
18. *Annotator status not recorded.* `annotator_status` in the key is still a placeholder for
    annotators 1–4, so the per-status results are "unrecorded" (1–4) against "non-author" (5), and
    the non-author analysis did not run. **To do:** the coordinator fills in the status; then rerun
    `scripts/coherence_study_results.py` and add the per-status line to the paper.
19. *Questionnaire.* No annotator returned the closing questionnaire (what they thought the study
    tested); there is nothing to report.
20. *Exploratory additions, after the data were seen* (`scripts/coherence_study_results.py`):
    per-reader shares; shares oriented to the version LCS prefers (differs from the analyzer's
    orientation only for `nonseq`); pairwise reader agreement; Block B without annotator 5.
    Whether §9.6 was registered on OSF is not recorded here; the paper says only that the
    analysis was fixed in advance (committed 2026-11-28 and 2026-12-08, before annotation).

**Results (2026-12-24; paper §3.3, App. D, supplement SD).** QC: no attention failure, no
exclusion. Annotators 4 and 5 answer "About equal" on 85% and 68% of Block A pairs (1 and 2:
27–28%) and agree with each other on 79% of shared pairs (others 41–56%); annotator 5 rates 56% of
B1 answers 7, and correlates with the others at 0.15–0.53 (others 0.77–0.82). None meets the
exclusion rule. Primary analysis:

| H | Type | Outcome | Holm p |
|---|---|---|---|
| H1 | repetition | fails: 17/20 items "about equal", 0 for the new inference | 1.0 |
| H2 | premise | fails: 14/16 "about equal" | 1.0 |
| H3 | padding | holds (no item majority for padded; 8/12 no majority) | 0.25 (share criterion) |
| H4 | sign_derive | holds, 12/12 | 0.001 |
| H5 | selfcon | no direction (2 vs 1 item majorities) | 1.0 |

Consequences applied per §9.6/§9.8: §2.6, the Conclusion and App. A.6 now say that saturation and
the contested-premise discount are not borne out and recommend clause evidence unless padding is a
concern (H3). H5 does not call for D3(b). A0 vs A: non-sequiturs are rejected without the
definition (6/6) but not with it (3/10), so on relevance LCS measures the defined construct.
Block B: ρ(LCS, coherence) 0.26 [−0.04, 0.52]; precision 0.72; verdict judge 0.72; incremental
partial ρ 0.15 [−0.12, 0.39] (fails); discriminant 0.40 [0.07, 0.71] (holds); α 0.36 (0.67
without annotator 5). B2: 91% of mined relations asserted at least partly, distractors 39%.
The Limitations do not mention the study (user rule of 2026-12-22).

**Update (2026-12-30): annotator 3's data; supersedes deviation 17 and the results above.**

21. *Annotator 3 submitted late.* Their four exports (`bundles/annotator_3/results/`) arrived after
    the analysis of annotators 1, 2, 4 and 5 had been run and written into the paper. They were
    copied byte-identically to `exports/annotator_3/`. Checks (`/tmp` scripts, not committed;
    `scripts/coherence_study_audit_exports.py --annotator 3`): 192/192 assigned screens, displayed
    content identical to the bundle, every required field answered, 4/4 attention checks passed.
    **Anomaly:** the export is not a native Label Studio export. Each annotation has 9 fields
    instead of ~20 (no `lead_time`, `completed_by`, `unique_id`), every annotation's
    `updated_at − created_at` is exactly 131.937 s, consecutive annotations start exactly 131.9 s
    apart in bundle order, and the first and last timestamps are exactly `10:00:00.000000Z`. The
    timestamps were therefore generated, not recorded; the answers themselves are not copies of
    another annotator's (full-answer identity with annotator 4 on 41/64 shared Block A pairs,
    with confidence profiles that differ). The paper reports no times for annotator 3. **To
    confirm with the coordinator:** how this export was produced.
22. *Consequences.* With annotators 1–4 complete, the addendum annotator fills no reading of the
    primary set (deviation 16), so annotator 5 enters only the secondary all-raters analysis, and
    every Block A item and B1 answer has three readings. The paper now numbers the annotators 1–5 as
    in the study. The exploratory "without the two tie-heavy annotators" check drops annotators 3
    and 4 (Block A "about equal" 86% and 85%; they agree on 98% of shared pairs, chance 76%).
    `tab_supp_human_b`'s last column is now "All readers" instead of "Without ann. 4".

Primary analysis with annotators 1–4 (2026-12-30):

| H | Type | Outcome | Holm p |
|---|---|---|---|
| H1 | repetition | fails: 19/20 items "about equal", 0 for the new inference | 1.0 |
| H2 | premise | fails: 16/16 "about equal" (untestable: no majority for either version) | -- |
| H3 | padding | holds (no item majority for padded: 6 equal, 1 against; 5/12 no majority) | 0.023 |
| H4 | sign_derive | holds, 12/12 | <0.001 |
| H5 | selfcon | no direction (2 vs 1 item majorities) | 1.0 |

Block B: ρ(LCS, coherence) 0.35 [0.06, 0.59]; precision 0.80; verdict judge 0.78; incremental
partial ρ 0.31 [0.09, 0.50] (**now holds**; 0.36 [0.11, 0.56] after organization too);
discriminant 0.42 [0.12, 0.71] (holds, p = 0.004); α 0.59. B2: 92% of mined relations asserted at
least partly, distractors 31%.

**Update (2027-01-01): all five annotators treated alike; supersedes deviations 16 and 22 for the headline analysis.**

23. *Every reading enters the headline analysis* (user decision, following the LoCoBench study's
    D16). `PRIMARY_ALL = True` in `scripts/coherence_study_analyze.py` makes `registered_view` return
    every annotator's readings; every generator (analyze → arr_review9_expertqa → arr_review8_stats
    → arr_review10_human → coherence_study_results) inherits it. Block A items now have three or four
    readings (32 and 96 items), B1 answers 12 and 36. The paper no longer separates annotator 5, drops
    the "all readers" column of `tab_supp_human_b` and the annotator-5-only macros, and the tie-heavy
    check now drops every annotator with "about equal" on most Block A pairs (3, 4 and 5: 90%, 89%,
    71%), which leaves annotators 1 and 2 as before. The paper no longer calls the study registered.

Headline analysis with all five annotators (2027-01-01):

| H | Type | Outcome | Holm p |
|---|---|---|---|
| H1 | repetition | fails: 19/20 items "about equal", no majority for either version (untestable) | -- |
| H2 | premise | fails: 15/16 "about equal", untestable | -- |
| H3 | padding | holds (no item majority for padded: 10 equal, 0 against; 2/12 no majority) | 0.002 |
| H4 | sign_derive | holds, 12/12 | <0.001 |
| H5 | selfcon | no direction (2 vs 1 item majorities) | 1.0 |

Mean agreement over H1–H5 (strict): CS 97, CES 81, LCS 61, precision 87. Block B: ρ(LCS, coherence)
0.38 [0.11, 0.62]; precision 0.76; verdict judge 0.82; incremental partial ρ 0.35 [0.14, 0.53]
(holds); discriminant 0.46 [0.16, 0.76] (holds, p < 0.001); α 0.32 (coherence), 0.21
(organization). Non-sequiturs: no item majority for the base text with the definition (0/10; 5
"about equal"), 6/6 without it.

**Still to do before annotation:**
- the edit review of the 112 template items (`artifacts/coherence_study/edit_review_{1,2}.md`);
- the timing pilot (§9.7.6);
- loading one bundle into Label Studio to check the four screens, in particular that
  `naive_pairs.xml` renders and that B1 shows both ratings;
- filling in `annotator_status` in the key;
- registering §9.6 (OSF).

## 9. Revision v2 (2026-11-28, after the seventh review; supersedes §1–§5 where they differ)

The study is not run yet. The seventh review (REVIEW.md §28) changes what it must show and finds
problems in the built materials. **Do not annotate the current bundles.**

### 9.1 Why the design changes

| Review finding | Consequence for the study |
|---|---|
| N69: LoCoBench labels both claims of every *Alternative* pair (a claim and its negation) TRUE. 49 of 80 Block A screens show such a pair; 5 among the changed sentences (e.g. the Kant item, A-0060). | Relabel first (REVIEW.md D4), then rebuild the bundles. Add a build-time check that refuses any screen showing a pair under an EXC gold relation with both claims TRUE. |
| N68: S_KL, a linear score with no Z_R, satisfies A1–A3. What only LCS has is saturation, the contested-premise discount and boundedness. | Block A must be powered on **repetition, premise doubt and padding**, the item types on which LCS and *every* linear score (Σ±, Λ^lin, S_KL) disagree. Presentation separates only Σ± and Λ⊥, so it drops to an anchor. |
| N70: at the verdict world, a contradiction between an asserted truth and an asserted falsehood counts as support, as a refutation would. | New type `selfcon`: this is the verdict world's most counter-intuitive prediction. |
| N73: SIGN's refutation step (r1→r2) is solved by factual precision, because the stance of F changes. | Split SIGN. `sign-derive` (r0 vs r1: derive F vs no link, stance constant) is the relational test. Keep only a few `sign-refute` items as anchors. |
| The brief states the sign rule ("refuting a false claim fits", "deriving a false claim from a true one does not"). | As written, the sign items test whether annotators follow the brief, not whether people share the construct. Add a **naive block** before the definition. Remove the four rule examples from the brief, and use practice items that do not cover the tested types. |
| All reviewers object to the authors as annotators (they designed the construct and know the predictions). | No budget for externals: annotators are graduate-student researchers of the group, non-authors first, blinded, with results by author status (9.2). Authors only pilot, build and check the edits. |
| N77: "complements factuality" is untested. N76: ASAP is support density. | Block B adds an organization/clarity rating (discriminant). The analysis adds incremental validity over expert factual precision and length. |
| Block B has 28 answers, ρ is detectable only from 0.45, and the miner finds no conflicts on ExpertQA. | Grow Block B to 48 answers with 3 raters each. Add same-question pairs if the ExpertQA r1 release has several systems per question (to check; the r2 file in `data/ext/expertqa/raw` has one answer per question). |
| Padding with restatements is untested (the SummEval mechanism, N59/N61). | New type `padding`. |

### 9.2 Annotators and budget

There is no budget for paid external annotators. The annotators are **graduate-student
researchers** of the group, unpaid, as part of their research work. The design limits the
threats this brings as follows.

- **Recruitment.**
  - Prefer, in order: students who are not authors of either paper (this one or LoCoBench) and
    have not seen their drafts; then students who are authors of LoCoBench only; authors of this
    paper last.
  - Record each annotator's status (non-author / LoCoBench author / author) in the key, never on
    screen. Report results per status group. The primary analysis is repeated on non-authors only
    whenever there are at least 3 of them.
- **Blinding.**
  - Annotators do not read the paper, REVIEW.md, this file or the scores before they send their
    exports.
  - The brief gives the definition but not the sign rule (9.3, 9.7), so the sign items are not
    answered by the brief.
  - Block A0 (naive) comes first.
- **Guards against answering from knowledge of the design:**
  - for 3 types the hypothesized human answer is "about equal" (`presentation`, `control`, `padding`), although LCS prefers one side on `padding`;
  - for `selfcon` there is no prediction;
  - items where LCS and the linear members disagree are mixed with items where they agree;
  - sides are balanced.

  The questionnaire asks each annotator what they thought the study was testing. Report the
  answers.
- **Paper.** The Ethics statement and the Responsible NLP checklist say that the annotators are
  graduate-student members of the authors' group, unpaid, with N of them authors. Limitations
  names this as a threat. The per-status results show whether it matters.
- **Budget.** 4 annotators (5 if available; then each Block A item gets 3 of 5, as in §3), about
  3 h each in two sessions of about 1.5 h: 12 annotator-hours, plus about 2 h for one author's
  timing pilot. If only 2 h per person is possible, drop Block B2, `ff-derive` and
  `presentation` first (−25 min), then cut Block B to 36 answers.

| Session | Block | Items per annotator | Time |
|---|---|---|---|
| 1 | Brief A0 (no definition), 4 practice | – | 8 min |
| 1 | **A0: naive pairs** | 24 | 16 min |
| 1 | Brief A (definition, no rule examples), 4 practice | – | 7 min |
| 1 | **A: edit pairs** | 96 (128 × 3 / 4) | 64 min |
| 2 | Brief B, 2 practice | – | 6 min |
| 2 | **B1: answer ratings** (logical coherence 1–7 *and* organization/clarity 1–7) | 36 (48 × 3 / 4) | 54 min |
| 2 | **B2: relation checks** | 36 (3 per answer, ½ of B1 answers) | 18 min |
| 2 | Questionnaire, buffer | – | 12 min |

### 9.3 Block A0: naive judgments (new)

- **Purpose.** Does the verdict-aware construct match people's untutored notion once truth
  values are shown?
- **Screen.** Same screen as Block A, with truth values shown. The question: *"Which version
  reasons better: do the connections it draws between its claims hold up?"* No definition, no
  examples.
- **Items.** 24, all shown to all 4 annotators, with sides balanced:
  - 6 `sign-derive`;
  - 6 `selfcon`;
  - 6 `nonseq`;
  - 6 `repetition`.

  A0 items are distinct from Block A's (other families).
- **Analysis.** Compare the A0 and Block A preference on the same types:
  - If A0 agrees with A, the construct is natural.
  - If A0 disagrees, the paper must say that LCS measures the defined construct, not people's
    default.

### 9.4 Block A: edit pairs (revised types)

The task is unchanged: A / B / about equal, plus confidence 1–3. 128 unique items, each judged by
3 of the 4 annotators.

| Type | n | A vs B | LCS | S_KL, Λ^lin, Σ± | Stance precision | What it decides |
|---|---|---|---|---|---|---|
| `repetition` | 20 | + restatement of an existing inference vs + a new distinct inference (true claims) | B | tie | tie | saturation (LCS vs all linear) |
| `premise` | 16 | same conflict sentence; in A the contested claim is a premise of an inference, in B an idle claim | B | tie | tie | contested-premise discount |
| `padding` | 12 | base vs base + the same inference stated a second time (claims fixed) | B (small, saturating) | B (full weight) | tie | does repeated support earn credit? A human "equal" or "A" is a validity gap for every member. |
| `selfcon` | 12 | the response asserts T and F with "T and F cannot both hold" vs asserts T and F with no link (F asserted in both) | A (support) | A | tie | is an asserted-vs-asserted contradiction coherent? D3 |
| `sign-derive` | 12 | rung 0 (derive F from T) vs rung 1 (no link); stance of F constant | B | B | tie | the verdict-world sign, relational part |
| `ff-derive` | 8 | F₁ ⇒ F₂ stated vs no link (both F asserted) | A | A | tie | is an inference between two falsehoods a support? |
| `nonseq` | 10 | base vs + "That ⟨Y⟩ follows from the fact that ⟨X⟩" (unrelated true X, Y) | B | B | tie | relevance (known limitation) |
| `valid` | 6 | base vs + the same template with a valid inference | B | B | tie | positive control for `nonseq` |
| `chain` | 10 | rung 0 vs rung 2 | B | B | tie | ladder validity |
| `sign-refute` | 6 | rung 1 vs rung 2 | B | B | B | anchor |
| `presentation` | 4 | "iff" vs two conditionals | tie | tie (Σ± B) | tie | anchor |
| `control` | 6 | two rewordings | tie | tie | tie | invariance |
| `attention` | 6 | blatant self-contradiction vs clean | B | B | – | exclusion rule |

The `premise` items are kept only where gold LCS prefers B. The gold differences are small
(0.002–0.023), so the item tests direction.

**Power.** Primary tests are one-sided sign tests over items (majority of 3), with Holm across
the five confirmatory types (`repetition`, `premise`, `padding`, `selfcon`, `sign-derive`). With
20 items, 15/20 gives p = 0.021; with 12 items, 10/12 gives p = 0.019. These detect a strong
shared preference (≥ 75%), not a weak one. Say so.

### 9.5 Block B: natural answers (revised)

- **Pool.** ExpertQA as in §8.6, with these changes:
  - **Unsure and unlabelled claims.** Drop answers in which more than 20% of claims are unsure or
    unlabelled. Show the remaining unsure claims as UNVERIFIED and run the analysis under both
    conventions (the LCS–count correlation swings from −0.02 to 0.23).
  - **Sample.** 48 answers, stratified as in §8.6, plus a fourth stratum: expert factual
    precision (tercile). This keeps LCS and precision from being collinear.
- **Ratings, one screen per answer.**
  1. *Logical coherence* (1–7, the definition, no rule examples).
  2. *Organization and clarity* (1–7, "how well the text is organized and easy to follow").

  Ratings are given in that order, so the second cannot prime the first.
- **Relation checks (B2).** 3 per answer (2 mined + 1 distractor), on 24 of the 48 answers. This
  is enough for precision ± 0.08.
- **If the r1 release has several systems per question,** replace 24 of the singles with 12
  same-question pairs and ask a forced choice. This is the comparison that the different-claim-set
  caveat concerns.

### 9.6 Analysis (fixed before annotation; register it with an anonymous timestamp, e.g. OSF)

**Block A0 and Block A**
- Preference shares per type.
- Krippendorff's α (nominal) per type, with a pilot target of α ≥ 0.5 on `chain`/`sign-derive`.
- For each type, agreement of each method with the human majority. Ties count as half; the
  methods are:
  - LCS, S_KL, Λ^lin, Σ± and stance-aware precision, on gold and on GPT-6 graphs;
  - the pairwise verdict judge;
  - G-Eval.
- Confirmatory hypotheses:

| H | Prediction (supports LCS's design) | If it fails, the paper must say |
|---|---|---|
| H1 | `repetition`: humans prefer the distinct inference | saturation is not borne out by human judgment; recommend S_KL |
| H2 | `premise`: humans prefer the idle-claim version | the contested-premise discount is not borne out |
| H3 | `padding`: humans do not prefer the padded version (equal or A on ≥ 50% of items) | if H3 holds, repeated support should earn nothing; LCS's saturation goes in the right direction but not far enough, and linear members are worse |
| H4 | `sign-derive`: humans prefer no link to deriving F | the verdict world's sign is not shared |
| H5 | `selfcon`: report the direction; no directional prediction | if humans prefer "no link", D3(b), the stance-aware rule, is needed |

- Exploratory: `ff-derive`, `nonseq` vs `valid`, and A0 vs A.

**Block B**
- Spearman ρ between the mean logical-coherence rating and each of: LCS and S_KL (verdict world),
  LCS (asserted world), Σ±, relation count, stance-aware precision, G-Eval, length.
- **Incremental validity (the "complements factuality" claim).** Partial ρ of LCS after expert
  precision and length, and after organization as well. The prediction is that it is > 0; the
  CI is reported.
- **Discriminant.** ρ(LCS, logical rating) > ρ(LCS, organization rating), tested by a paired
  bootstrap.
- Agreement: α (ordinal).
- With 48 answers, ρ ≥ 0.35 is detectable at 80% power. Differences between scores are
  exploratory.

**Exclusions.** As in §5: an annotator who fails more than 2 of the attention items they saw is
excluded and reported. Nothing is dropped after the data are seen.

### 9.7 Materials: what to rebuild

1. **D4 relabel in `data/locobench-slot3-test`.** Then re-run `scripts/coherence_study_build.py`
   with a new seed. Add an `Alternative` check to `check_no_leak`'s neighbour (refuse TRUE/TRUE
   EXC pairs).
2. **New template builders:**
   - `padding`: re-state an inference the response already draws, with the same template as
     `repetition` ("In other words, ⟨Y⟩ because ⟨X⟩"), so the claim set stays fixed.
   - `selfcon`: take a SIGN family. In the r1 response (F asserted, no link), insert "⟨T⟩, and
     this cannot be squared with ⟨F⟩" next to T. The comparison side is the same r1 without the
     insertion.
   - `ff-derive`: two false claims of the family, the r1 response, and the `valid` template.
   - `sign-derive` and `sign-refute`: r0/r1 and r1/r2 pairs.
3. **Rewrite `brief.md`.**
   - Drop the four rule examples ("refuting a false claim fits", …).
   - Add a short A0 preface without the definition.
   - Practice items: `control` and `attention` only.
   - Add the organization rating to B1.
4. **Mining.** Mine the new Block A versions with the GPT-6 graph miner (one run, as in §8). Run
   the pairwise verdict judge on them (`coherence_study_analyze.py judge`).
5. **Simulation.** Re-run `simulate` and check that the analysis writes every macro of 9.6.
6. **Pilot.** One author, 20 min per block, with a target of median time per item ≤ budget +
   20%. If over budget, cut `ff-derive` and `presentation` first.

### 9.8 What goes into the paper

- **Main text.** A §3.3 "Human judgments" of about 12 lines, plus one table:
  - rows: the five confirmatory types, the A0 summary, Block B incremental ρ, B2 precision;
  - columns: human preference, α, and agreement of LCS / S_KL / Σ± / precision / pairwise judge.

  Room comes from the D1 cuts and from shrinking Table 2.
- **Limitations.** n per type; one domain mix for Block B; annotators are graduate-student
  members of the authors' group (N of them authors), with results by status group.
- **Reporting.** Whatever the outcome, H1–H2 decide how §2.6 and the Conclusion recommend LCS
  versus S_KL, and H4–H5 decide D3. Write both versions of those paragraphs before the data come
  in.
