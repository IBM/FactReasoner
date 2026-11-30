# locobench-slot3-test

**240 families, 476 ladders, 1,192 responses.** The held-out test split of the slot3 LoCoBench
design (`.claude/plans/locobench-slot-ladders.md`; config and design in
`configs/locobench_slot3_test.README.md`). 3-rung ladders spliced from one template per family,
gold compiled with taxonomy v2, committed world = the claims' factuality labels. The 16-family
pilot (`data/locobench-slot3-pilot`) is the development split.

Generated 2026-11-19 by Claude Opus 5; committee GPT-6.1, Gemini 3.1 Pro and Claude Opus 5.5
(all through the IBM LiteLLM gateway), 12 workers, gateway response cache off.

## Contents

| ladder | admitted | of |
|---|---|---|
| CONFLICT | 60 | 60 |
| CHAIN | 60 | 60 |
| SIGN | 60 | 60 |
| ORDER | 60 | 60 |
| CONTROL | 236 | 240 |

Every topic (36) has 6-7 families and all four primary ladder types. Responses have 12-14 claims
and 369-593 words (the 420-520 target applies to each template's base splice). Gold follows the
committee's reading on 39 planned fixed relations (`gold_corrections` in `families.json`).

## Generation record

| | |
|---|---|
| family attempts | 270 for 240 families; 227 admitted on the first attempt |
| LLM calls | about 11,000 (23.9 per admitted ladder) |
| wall time | about 4 h 40 min, plus about 30 min of retries |
| key spend | about $430 (gateway `x-litellm-key-spend` deltas, `spend.jsonl`; includes any concurrent use of the key) |

`--report` on `fact_reasoner.locobench.cli_slot3` reprints the per-gate pass rates. The weakest
gate is the committee's first reading of a SIGN slot's refuting filler (0.54; fillers that also
linked a claim to a third statement or did not read as a denial), which regeneration repaired in
almost every case.

## Known gaps

- **4 CONTROL ladders missing** (in f049, f092, f147, f190): the control slot never got a
  filler the committee read as intended. Those families keep their primary ladder (3 items each).
- **10 families regenerated to fill CONFLICT and CHAIN** (f048, f061, f119, f123, f126, f170,
  f184, f235, f239, f240): in the main run each had lost its primary ladder (a designated slot and
  its spare, or a CHAIN link, failed the filler reading), keeping only CONTROL. They were archived
  (`rejected/superseded/<fid>.lost-primary.json`) and regenerated from a new question; all ten
  were admitted with both ladders on the first round (`run.fill.log`).
- **f115** first failed four times because the provider's content filter blocked claim
  generation for its question (`finish_reason: content_filter`, empty output); it was reset and
  regenerated from a new question. The superseded state is in `rejected/superseded/`.
- **f010, f140** were admitted on a re-run after two rejected attempts each (hedging and a short
  template; organization scores).

The aborted three-generator attempt at this split is in `data/locobench-slot3-test.aborted-3gen/`.

## Corrections

- **2026-11-28 (second pass), labels, attribution refutations, stances, verifiability.**
  `scripts/locobench_repair.py` applies this pass (LoCoBench review L2, L6–L10). All votes are
  *response-only*: the prompt shows the question and the response and nothing from the claim pool.
  The earlier prompt showed the pool's correct and holding claims, which can contradict the
  response, and that caused the f193 error. The prompts are in the script, the job files in
  `results/arr2027_slot3_test/repair/`, and the hand decisions in `label_repairs_manual.json`.
  The script used 1,707 LLM calls (1,704 job rows, retries included, plus 3 smoke calls).
  - **Hand-decision rule.** A member is relabelled when the response rules it out *from a TRUE
    premise*. The member is kept when the response only asserts or derives the false member, or
    rules out the true one from a FALSE premise: that is a planted error, by design a conflict at
    the verdict world.
  - **Exhaustive alternatives.** All 132 pairs were re-voted (GPT-6.1, Gemini 3.1 Pro, Claude Opus
    5.5).
    - The vote agrees with the current label on 68 pairs. On 55 it is uncommitted (the response
      picks neither member). It disagrees on 8 and splits on 1.
    - These 9 were decided by hand. Only **f193** changes: "used by the engineer himself" is now
      FALSE and "used by a person other than the engineer" TRUE. The response rules out the first
      member from the TRUE concurrent-sessions claim.
    - f051, f053, f077, f118, f158, f159, f189 and f216 keep their labels. In each, the response
      reaches the false member through a planted false premise or asserts both members.
    - `alt_relabel.json` still records the earlier decision; `label_repairs.json` supersedes it
      for f193.
  - **Disjunctive pairs and lone alternative members.** Each TRUE claim that a response uses was
    asked "does the response itself state or imply that the claim is false?". These are 299
    disjunct members (148 pairs and 3 lone members), the 9 lone alternative members, and the 4
    equivalence members of f042 / f052.
    - A claim is relabelled FALSE on a majority with no dissent (12 claims), or by hand.
    - f179's "no planet has ever been confirmed inside Mercury's orbit" was kept TRUE against a
      no-dissent vote: the response refutes it only from a FALSE premise.
    - Of the 11 split votes, 9 were kept TRUE by hand (f044, f056, f057, f060, f071,
      f117, f169, f214, f226), and the two f042 members were relabelled (below).
    - Co-necessity needs only one true member. Each disjunctive pair keeps a true member, except
      f159 (below).
  - **Families named in the review, all repaired** (the reason for each is in
    `label_repairs.json`):
    - f042: the autograph pair, by hand (the tribunal and panel holdings);
    - f052: the severance pair;
    - f067: the boundary-layer disjunct;
    - f076: disarticulation at deposition;
    - f111: dust dimming;
    - f112: the coaching claim;
    - f175: straight-line winds;
    - f186: "executed after the master's death";
    - f193: as above;
    - f159, by hand: both disjuncts (a diradical or a zwitterion as an energy minimum) are now
      FALSE. Each asserts an intermediate that the TRUE alternative and the holdings exclude, so
      the response's "at least one holds" is a genuine conflict.
  - **Label changes in all:** 18 claims in 14 families, 17 TRUE→FALSE and 1 FALSE→TRUE (f042, f052, f067, f071, f076, f111, f112,
    f132, f159, f175, f179, f186, f190, f193). They are listed
    with votes and reasons in `label_repairs.json`.
    - In f132, the relabelled disjunct restates a TRUE attribution, so that Restatement becomes a
      verdict-world conflict. It is left as is.
  - **Attribution "Refutations"** (fixed Refutations between two TRUE claims, 19 families, 20
    distinct relations).
    - 14 were read as attributions with no dissent. 3 more were re-sensed by hand: f106, f233 and
      f010, where both statements report views.
    - Each re-sensed relation is now `Contrast` (`level1_coupling` "none", both signs "none",
      `provenance.repair` set). That is 17 relations in 16 families: 85 relation instances in
      `items.jsonl`, plus the plan relations in `state.json`.
    - f233's plan already said Contrast; its gold had followed the committee's reading.
    - Not re-sensed:
      - f015 and f120 are read as incompatible, or as a generalization against an instance, not
        as attributions. They remain as 10 T–T conflict instances.
      - f190's relation became a proper T→F refutation after its relabel.
    - No slot relation changed. The fixed T–T Refutations fall from 143 instances in 28 families
      to 10 in 2. The verdict-world conflicts fall from 658 to 545.
  - **Stances.** Two new stances (`stance_repairs.json`):
    - **`entertained`:** the claim's only mentions are inside disjunction or alternative
      sentences. A mention is a sentence containing at least 75% of the claim's content words;
      the markers include "either … or", "at least one", "exactly one", "one of those two" and
      "perhaps both". Markers that belong to the claim's own wording do not count. A claim also
      affirmed in another sentence stays `asserted`.
      - 1,921 atom instances: 398 distinct claims in 177 families, 1,317 TRUE and 604 FALSE.
    - **`retracted`:** a FALSE claim, still `asserted`, that a fixed contradiction or exclusion
      sets against a TRUE claim.
      - 1,377 instances: 279 distinct claims in 186 families; 1,223 by contradiction and 154 by
        exclusion.
    - **The asserted world** is the response's final commitments: asserted 1; denied or retracted
      0; entertained = the claim's verdict. It is implemented in
      `scripts/arr_slot3_eval.py:asserted_value`.
    - `sign_assertion` was recomputed for every relation: 2,118 instances change. The
      asserted-world conflicts fall from 2,426 to 417.
    - On rung 0 of 7 SIGN ladders (f054, f066, f097, f116, f155, f179, f182), the slot's false
      target is retracted elsewhere in the response. Its slot relation is therefore now a
      conflict at the asserted world as well.
    - **Hand check of a fixed random sample** (seed 20261128, `stance-sample`; `stance_check.json`):
      - `entertained`: 19 of 20 are correct. The one error (f159) is a FALSE claim that is also
        affirmed in a paraphrase, so its asserted-world value is unchanged.
      - `retracted`: in 12 of 20 the text explicitly rejects the false claim. In 8 of 20 it
        states the conflict without choosing a side. In none does it keep the false claim over
        the true one.
  - **Verifiability.** Every atom in `items.jsonl` and every plan atom in `state.json` now has
    `verifiable: "world" | "stipulated"`. "Stipulated" means the claim is about an unnamed
    hypothetical case or an invented body, so its truth is fixed by the case.
    - Method: a regex first pass, then GPT-6.1 on every distinct claim (batched per family). The
      regex agrees with the model on 2,823 of 3,343 claims; the model's answer is kept.
    - Distinct claims: 2,727 world and 616 stipulated. Atom instances: 13,549 and 3,054.
    - 120 families have at least one stipulated claim; in 33 of them the stipulated claims are at
      least half. The records are in `verifiability.json`.
  - **Hygiene.**
    - In `families.json`, the stale `assertion` block of every ladder (476) was regenerated at the
      new asserted world as `{world, lambda, lcs}`. The wrong `assertion_lambda` and
      `assertion_order` fields are dropped.
    - The gold Λ/LCS of every ladder were recomputed; 55 change.
    - The plan atoms in `state.json` match `items.jsonl`.
    - The 7 stray `base` filler keys (f005, f158, f166) were removed.
    - f012's "by外部 auditors" now reads "by external auditors" in `items.jsonl`, `state.json`
      and `families.json`.
    - The derived sets `data/ext/loco-{nonseq,matched,shuffle}` were repaired by
      `apply-derived`, which carries labels, stances, verifiability and senses and recomputes
      both signs. Their verdict signs had been stale since the first relabel.
  - **Gate.** All 180 increasing ladders still clear the 0.05-nat gate; the smallest step is
    0.069 nats (f097-SIGN, rungs 1→2). No slot endpoint's label breaks its role.
  - **Originals.** `superseded/{items,state,families}.pre-repair.*`, and `items.pre-repair.jsonl`
    beside each derived set.

- **2026-11-28, exhaustive alternatives.** The claim pool tags two claims as exhaustive
  alternatives (`alt-pair-1`, `alt-pair-2`): a claim and its negation, joined in the response by an
  *Alternative* relation (exclusion). The rule "only the 4 incorrect claims are false" labelled both
  members true, so 663 gold exclusions were scored as conflicts at the verdict world.
  - **Decision.** A committee vote (GPT-6.1, Gemini 3.1 Pro, Claude Opus 5.5; prompt in
    `scripts/locobench_alt_relabel.py`) named the true member of each of the 132 pairs: 114
    unanimous, 11 with no dissent, 7 by hand (`alt_relabel_manual.json`).
  - **Records.** Every decision is in `alt_relabel.json`.
  - **Effect.** The false member is now `factual: false` in `items.jsonl` and in the plan atoms of
    `state.json`. Every relation's `sign_verdict` is recomputed: 713 of 4,522 in these families
    change, 658 of them exclusions. The gold Λ/LCS of the 263 affected ladders in `families.json`
    are recomputed.
  - **Gate and slots.** Every increasing ladder still clears the 0.05-nat gate (smallest step 0.069
    nats), and no slot relation changed.
  - **Originals.** `superseded/{items,state,families}.pre-alt-fix.*`.
  - **f135 is not affected.** Its gold exclusion joins two compatible true attributions, which the
    response wrongly presents as exclusive: a genuine conflict.
- **2026-11-20, `sign_assertion`.** The sign of each gold relation at the asserted world had been
  computed at the all-true world, ignoring stance, which mis-signed relations that touch the
  denied false claim on refuting SIGN rungs (contradiction: `conflict` -> `support`). Fixed in
  `slots.gold_relations` and applied to this file by `scripts/locobench_fix_sign_assertion.py`
  (test: 67 relations in 60 items; pilot: 5 in 4); no other field changed and no reported score
  reads this field. The original is `superseded/items.pre-sign-fix.jsonl`.
