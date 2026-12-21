# App. C revision plan: the construction and validation pipeline (2026-12-21)

Goal: App. C opens with a figure of the LoCoBench construction and validation pipeline and
then walks through it stage by stage, reusing the existing App. C content where it fits.
Rules from earlier today still hold: no claim that construction records are released, no
reasoning settings, every number a macro, and the appendix only holds what the main text
(here §4.4, "Appendix C records thresholds, repairs and admission rates") points to or needs.

## 1. What the pipeline actually does (from `src/fact_reasoner/locobench/pipeline_slot3.py`)

One family at a time, given a topic, a primary ladder type and two rare senses:

1. **P1 question** from the topic.
2. **P2 claim pool** of `\dzPoolClaims` tagged claims: true claims, plausible false claims,
   and typed pairs (exhaustive alternatives, disjunctive pair, equivalent pair, holding
   claims). Truth labels come from the pool tags, never from later outputs.
3. **S3 plan**: `\dzPlanClaimsMin`–`\dzPlanClaimsMax` claims in order, fixed relations,
   declared non-relations, and the slots each ladder needs.
   **Plan gate** (deterministic, includes the exact gold-ladder check with the
   `\dzMinStepNats`-nat margin). On failure S3 is retried with the gate's reason.
4. **S4 template and fillers** in one call; **structure check** (length, slot markers,
   paragraphs). Inside the same retry loop the committee reads the base splice and the
   coverage splices (so every filler some rung uses is read): **V3** fluency/leakage,
   **V4** claims present, **SV1** fixed relations read blind. A failure regenerates S4 with
   the complaint. Where SV1's majority reading departs from the plan, gold follows the
   reading (gold correction).
5. **SV5 filler reading**, blind (the two claims in random order, no intended link). A
   failed filler is rewritten alone (**SF**, at most `\dzFillerRewrites`, with the readings
   as feedback; rewrites must pass the lexical filler checks), then a spare slot stands in.
6. **ORDER**: paragraph permutations of the base response, each re-read with SV1; up to
   `\dzOrderCandidatesWord` candidates.
7. **Ladder check and admission**: the gold-ladder check is re-run on the corrected
   relations; admission is per ladder; a family is kept if a ladder survives. A family whose
   primary ladder fails is replaced by a new family on the same topic and type.
8. **Final labelling** of the release: exhaustive-alternatives vote (ALT), label and stance
   repairs, plan gate re-run on the final gold graphs.

This matches the four stages of §4.4 (plan → check gold graphs → write → read
independently), with admission and final labelling after stage 4.

## 2. The figure (`figures/pipeline.tex`, TikZ, `figure*`, label `fig:pipeline`)

Start from `archive/figures/pipeline.tex` (three swimlanes, colours `lbgen`/`lbdet`/`lbcom`
already defined in `preamble.tex`) and correct it:

- **Header band** with the four stages of §4.4, numbered 1–4, plus "Admit" at the right,
  so the figure and §4.4 use the same words.
- **Lanes**: generator (Claude Opus 5), deterministic checks, committee (GPT-6.1, Gemini 3.1
  Pro, Claude Opus 5.5). Each box carries its alias (P1, P2, S3, S4, SF, V3, V4, SV1, SV5,
  ALT), the same IDs as `fig:gates` and the supplement's prompts.
- **Fixes to the archived version**: template and fillers are one S4 call (the archive
  shows a separate filler step); V3/V4/SV1 run on the base *and coverage* splices inside the
  S4 loop; SF is a repair path, not a main step; add the ladder re-check after gold
  corrections, the spare-slot fallback, ORDER permutations, family replacement, and the
  final-labelling strip (ALT vote, label/stance repairs, gate re-run).
- **Arrows**: solid = data flow; dashed orange = what happens on a failure (retry S3 with the
  gate's reason; regenerate S4 with the complaint; rewrite the filler, then a spare slot;
  replace the family); dotted = gold follows the committee's reading and the order is
  checked again.
- **No numbers in the boxes** (the archived one has literal 26/14/4/12–14, which breaks the
  macro rule, and pass rates). Rates stay in `fig:gates`; the caption points there.
- Size: full width, about a third of a page; text at `\scriptsize` like the other TikZ
  figures.

## 3. New structure of App. C (`appendix_construction.tex`)

| Subsection | Content | Reused from current App. C |
|---|---|---|
| intro (no heading) | One paragraph: Figure `fig:pipeline`; lanes and colours; aliases match the supplement's prompts and Fig. `fig:gates`; the generator never sees the committee's prompts, and the committee never sees the plan. | — |
| **C.1 Planning** (stage 1) | P1, P2 (pool composition, labels from tags), S3 plan (claims, positions, fixed relations, non-relations, slots and their required endpoint labels per type); rare senses (moved from D.2: "Each rare sense appears in the plans of `\lbRareAlternative` families"). | first and third plan-check bullets become description |
| **C.2 Checking the gold graphs** (stage 2) | The plan gate: the bullet list; retry with the gate's reason, at most `\dzMaxAttemptsWord` attempts; the margin and the smallest/median step (`\lbGoldStepMin`, `\lbGoldStepMedian`); the gate is re-run whenever gold changes (C.4, C.5). | "The plan check" (all bullets) |
| **C.3 Writing the answers** (stage 3) | S4: one template with slot markers and the fillers of every slot (filler kinds by slot role: unlinked/incompatibility for CONFLICT, unlinked/entailment for CHAIN, derivation/unlinked/refutation for SIGN, `\dzControlWordingsWord` wordings for CONTROL; paragraphs for ORDER); a response is a splice; structure check and its small departures from the prompts; lexical filler checks. | "Structure", "Deterministic filler checks" |
| **C.4 Reading the text independently** (stage 4) | Blinding; V3, V4, SV1 on base and coverage splices with their thresholds; gold corrections; SV5 rule and its claim-order flip; SF rewrites then spare slots; Table `tab:readings` (rejected filler and its replacement); ORDER permutations; Fig. `fig:gates` (pass rates, first readings); committee agreement (κ, per-rater accuracy). | "Committee thresholds", "Gold corrections", "Committee agreement", `tab:readings`, `fig:gates` |
| **C.5 Admission and final labels** | Ladder re-check on corrected gold; per-ladder admission; family replacement and families without CONTROL; exhaustive-alternatives vote; label and stance repairs; final gate re-run. | "Admission and replacement", "Exhaustive alternatives" (label `app:alt`), "Label and stance repairs" |

Labels kept: `app:checks` (section), `app:alt`, `fig:gates`, `tab:readings`; new
`fig:pipeline` and `app:plan`, `app:gold-check`, `app:writing`, `app:reading`,
`app:admission` for the subsections. Estimated length: about 4 pages (now about 3.5).

## 4. Other edits

- **D.2**: drop the rare-sense sentence (moved to C.1).
- **§4.4 (main text)**: add one pointer, e.g. "(Figure `fig:pipeline` in App. C)" after
  "a four-stage pipeline". Optional; see decision 1.
- **Macros**: the pool composition (true, false, pair counts) has no macros yet. Add them
  to `numbers_spec.json` (extracted from `prompts/PROMPT_P2.txt`) and regenerate with
  `scripts/locobench_paper_numbers.py`, or describe the pool without counts (decision 2).
- README: App. C row.

## 5. Verification

`build.sh` (0 undefined/multiply defined), `scripts/locobench_check_paper.py` (no literal
digits, including inside the TikZ figure's text), render App. C pages to check the figure's
size and placement, and compare every stage described in the figure and text against
`pipeline_slot3.py`.

## 6. Decisions for the user

1. **Pointer from §4.4 to the figure**: add one (recommended), or keep the figure only in
   the appendix.
2. **Claim-pool composition**: add macros and give exact counts in C.1 (recommended), or
   describe the pool qualitatively.
3. **Numbers in the figure**: none, rates stay in `fig:gates` (recommended), or annotate
   boxes with pass rates as the archived figure did.
