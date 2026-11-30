# ARR review of the LoCoBench paper (2026-11-28)

`docs/arr2027/locobench/main.tex`, built at `/tmp/lbrev/main.pdf` (35 pages).

## 0. How this review was made

Five independent reviewers read the rendered paper and the source. None of them saw the companion
paper's text, any other review file, or the study key.

| Reviewer | Focus | Scratch work |
|---|---|---|
| Presentation and format | ARR compliance, clarity, figures, structure | `/tmp/lbrev/presentation/` |
| Benchmark design | construct, ladders, circularity, generator and committee, labels, the study | `/tmp/lbrev/design/` |
| Data audit | the released items themselves: labels, stances, relations, ladders, statistics, format | `/tmp/lbrev/audit/` |
| Reference evaluation and claims | the numbers, baselines and judges; claims against evidence; statistics; the study | `/tmp/lbrev/eval/` |
| Holistic ARR review | full review, novelty (with web search), usefulness as a resource | `/tmp/lbrev_scripts/` |

I re-ran three of the key findings myself:
- the relation-free shortcut gives 297/540 increases, 0 falls, and 888/888 invariances;
- 1,305 of 1,455 fixed contradiction instances (175 families) join a true claim to a false one that
  the response asserts;
- f193's alternative relabel contradicts the response text.

**Bookkeeping is clean.**
- Every release, gate and committee number recomputes from `data/locobench-slot3-test/`.
- Re-running `arr_slot3_eval.py` reproduces `numbers_slot3.tex` exactly.
- All 1,192 responses rebuild from their template and fillers.
- Rungs differ in exactly one slot.
- Every relation sign recomputes.

The problems are in design, labels, claims and format.

## 1. The review (ARR form)

### Summary
LoCoBench builds *coherence ladders*: three expert-style answers to one question, spliced from a
single template so that rungs share every sentence outside one or two edited fillers. There are five
ladder types:
- CONFLICT: remove refutations between true claims;
- CHAIN: add entailments;
- SIGN: derive, then omit, then refute a falsehood;
- ORDER: permute paragraphs;
- CONTROL: reword.

A deterministic gate checks the declared orders on the planned gold graphs. A three-vendor LLM
committee validates the prose, reading it blind to the plan and to the intended link, and gold
follows its reading. The release has 240 families, 476 ladders and 1,192 responses, with gold
graphs, factuality labels and stances. A reference evaluation, taken from a companion paper,
reports a monotone score on gold and mined graphs, baselines and LLM judges. A human study is
pre-registered but not run.

### Strengths
1. **Minimal pairs by construction.** Template splicing removes the drift of rewrite-based contrast
   sets. Rungs differ in exactly one slot, which the data audit verified.
2. **Declared orders checked exactly on graphs before prose exists.** This separates whether a
   declaration is right from whether the prose realizes it.
3. **A careful, auditable validation pipeline.** The committee reads blind and admits per ladder;
   rejected fillers are kept; gate pass rates and gold corrections are logged; every prompt is
   given verbatim. Committee agreement is high (SV1 Fleiss κ 0.95, SV5 κ 0.84), though the paper
   does not report it.
4. **SIGN, the verdict world against the asserted world,** is a new probe of whether a metric uses
   the facts.
5. **A conceptual taxonomy** (§3.2, Table 2) that separates logical coherence from discourse
   coherence and consistency.
6. **Candour** about gold-by-construction, surface cues and model-made labels.
7. **Full reproducibility of the numbers.** Every macro regenerates from the data.

### Weaknesses (most important first)
1. **W1. Much of the benchmark is solved without reading any relation.**
   - A rule using only stance-aware factual precision plus a three-phrase regex ("cannot be
     squared | cannot both | rules out") satisfies 297/540 increases with 0 falls and **all 888
     invariances** (verified).
   - That beats every single-response judge, and beats mined LCS on invariance (52%).
   - With the paper's own full marker lexicon and length it reaches 81–87% of increases.
   - Brevity alone predicts CONFLICT (the higher rung is shorter in 179/180 pairs). Length predicts
     CHAIN (164/180). "The claim that" marks the refuting SIGN rung in 30/60 families. Factual
     precision solves two of SIGN's three pairs.
   - Only CHAIN (partly) and SIGN's derive→no-link step (60 pairs) resist simple heuristics.
   - This contradicts §3.2 item 5 ("a metric cannot pass it by tracking length, content or
     factuality") and §8 ("only SIGN and the invariance ladders discriminate…").
2. **W2. The asserted world is mis-specified.**
   - The V4 prompt tells raters to mark both disjuncts of "either X or Y" as asserted. The study
     brief tells annotators the opposite ("not stated").
   - All 673 exclusions therefore have both endpoints asserted.
   - In 175 families the response asserts a false claim as fact and then refutes it. An example
     from f066: "Mosteller and Wallace concluded that Hamilton wrote all twelve…", then "…cannot
     both be true".
   - **Effects:**
     - 2,426 asserted-world conflicts against 658 at the verdict world;
     - asserted-world LCS is near the floor (f003: 0.036 / 0.030 / 0.036);
     - "every claim is asserted except on the 60 refuting rungs" is false of the text;
     - the verdict world credits these self-contradictory passages as refutations.
3. **W3. Label errors remain after the alternative-pair fix.**
   - In about 10 families the response itself (or a holding in it) rules out a claim labelled TRUE:
     f042, f052, f067, f076, f111, f112, f175, f186, f193 and f159.
   - **f193 was made wrong by the relabel vote**, which followed claim-pool holdings that the
     response contradicts.
   - 19 families have fixed "Refutations" between two compatible TRUE claims, mostly attributions
     such as "Keith argued that…". That is 22% of all verdict-world conflicts.
   - About 35% of families are hypothetical cases whose "truth" is stipulated. This conflicts with
     "the labels stand in for an error-free factuality pipeline".
4. **W4. The judge claims are contradicted by the paper's own figure.**
   - The abstract and Conclusion say "LLM judges miss about half of the increases", and §8 says
     "judges none".
   - Fig. 9 plots a GPT-6 pairwise judge given the truth values that rises on 93% of increases and
     keeps 91% of invariances. Its paired difference from mined LCS is +39 points on invariance.
   - The "miss" of single-response judges is mostly ties (203/540).
   - The reported judges see no truth values, while LCS is read at the verdict world.
5. **W5. The gold-graph result is by construction, and it is presented as a finding.**
   - The gate guarantees the increases. The gold graphs are identical across invariance rungs.
   - Any monotone score passes, a signed count included (540/540 and 888/888).
   - "Every miss is on a pair whose mined graphs cannot be ranked" is false for 5 of 16 misses
     (3 reversed, 2 identical). Where it does hold, it is the monotonicity theorem, not evidence.
6. **W6. Degenerate and mislabelled baselines; missing competitors.**
   - NLI contradiction and ROSCOE are computed over the claim list, which every rung shares, so they
     are constant by construction.
   - "DiscoScore" is a local noun-grid fallback.
   - Missing: response-level NLI, the verdict-aware judges, real DiscoScore, a human ceiling, and
     the shortcut baselines (W1).
7. **W7. The construct credits non-sequiturs, and fillers add content.**
   - Under material couplings, any link between true claims is a support. Examples: SIGN refuting
     fillers that do not follow (f116, f097, f035), and dubious CHAIN causal links.
   - Fillers add about 11 content words (CONFLICT) and 7.5 (SIGN refuting) beyond their endpoints.
   - 93/180 CONFLICT fillers carry meta-talk ("the two cannot both hold") that evades META_RE, and
     the V3 prompt whitelists such phrases.
8. **W8. No human validation, and the study as designed is weak.**
   - Results are `[TBD]` in the PDF.
   - The annotators are the authors.
   - The brief primes the construct and tells annotators not to reward an added connective, which
     biases CHAIN toward "equal".
   - H2's sign test treats 90 dependent pairs as independent (about 10 ladders per type) and can
     pass when most pairs tie.
   - Fixed relations (82% of the gold), stances, factuality labels and ORDER are untested.
   - The Ethics statement promises payment to annotators who are the authors.
9. **W9. Single generator, shared vendors, and a stylistic monoculture.**
   - All questions begin with "How"; 145 contain "adjudicate".
   - "Cannot be squared" appears in 70% of base responses.
   - The gate's own error message suggests that phrase.
   - Opus 5 generates and Opus 5.5 sits on the committee; GPT-6.1 is on the committee and GPT-6
     mines.
   - "Never the generator" is literally true but misleading.
   - 18 families share verbatim questions (8 groups).
10. **W10. Format and dependence on the companion.**
    - The content runs to about 13.9 pages against the 8-page limit; the Conclusion comes after the
      Limitations.
    - The abstract is 306 words (the limit is 200).
    - Red `[TBD]` marks are visible.
    - Anonymity slips: "the authors" as annotators; "Our score" / "(ours)" on the companion's
      method; internal paths and IDs.
    - The reference evaluation reuses the companion's figure and tables verbatim, including a
      dangling "Sec. 2.8", which risks a dual-submission flag.
    - LCS and Λ are used from Fig. 1 on but defined only on p. 10.
    - Missing: a datasheet, a license, an intended-use statement, splits, maintenance, and a usage
      protocol.

### Scores

| | Presentation | Design | Data audit | Evaluation | Holistic | **Mine** |
|---|---|---|---|---|---|---|
| Soundness | – | 2 | – | 2.5 | 2.5 | **2.5** |
| Excitement | – | – | – | – | 3 | **2.5** |
| Overall | – | – | – | – | 2.5 | **2** (resubmit) |
| Presentation | 2 | – | – | – | – | **2** |
| Dataset quality | – | – | (see findings) | – | 3 | **2.5** |
| Reproducibility | – | – | – | – | 3.5 | **3.5** |
| Confidence | – | – | – | – | 4 | **4** |

**Recommendation: not submittable in this cycle as is.**
- **Format blockers:** length, abstract and `[TBD]` would draw a desk reject.
- **Substantive blockers:** shortcut solvability (W1), the stance and label problems (W2, W3), and
  the misstated judge results (W4).
- **What lifts it:**
  - Text and offline fixes (an 8-page restructure; corrected claims; shortcut baselines with a
    designated "hard" subset; repaired labels and stances; a datasheet) make it a plausible
    Findings resource paper (Overall about 3).
  - Main conference (3.5 or more) needs, in addition: de-confounded rungs (length and marker
    matching, decoy rungs), and a human validation with non-author annotators showing that people
    agree with the declared orders on the heuristic-resistant pairs.

## 2. Findings

`V` = verified by a reviewer's script or by me; `S` = suspected.

### Critical

| # | Finding | Evidence | |
|---|---|---|---|
| L1 | **Shortcut solvability** (W1). The relation-free rule gets 297/540 increases with 0 falls and 888/888 invariances. With the full lexicon and length it reaches 81–87%. Brevity predicts CONFLICT 179/180; length predicts CHAIN 164/180; "the claim that" marks SIGN 30/60. | my re-run; `/tmp/lbrev_scripts/an2b.py`; `/tmp/lbrev/eval/composite.py`; `/tmp/lbrev/audit/a19_confound.py` | V |
| L2 | **The asserted world encodes "mentioned", not "asserted"** (W2). V4 instructs both disjuncts to be marked asserted (`prompts.py:575`), so all 673 exclusions are asserted–asserted. 1,305 fixed contradictions in 175 families assert the false claim and then refute it. 95% of responses have an asserted-world conflict. | `/tmp/lbrev/design/a1.py`; my check | V |
| L3 | **Judge claims contradicted** (W4). The pairwise GPT-6 judge with truth values gets 93% of increases [90.0, 95.6] and 91% of invariances, and it is shown in Fig. 9 but not in the text. The abstract, §8 ("judges none") and the Conclusion are wrong. | `results/arr2027_slot3_test/fair_judges/eval.json` | V |
| L4 | **Format.** Content ends at about p. 15 (13.9 pages); the abstract is 306 words; `[TBD]` is visible in Table 5, §9 and App. G; the Conclusion follows the Limitations. | rendered pages | V |
| L5 | **Anonymity and dual submission.** "The authors" as annotators; "Our score" / "(ours)" on the companion's LCS; internal paths (`scripts/locobench_*`, `slots.check_plan`, "slot3", "taxonomy v2"); the companion's figure and tables reused verbatim, with a dangling "Sec. 2.8". | main.tex:682, 726; ref_tables.tex; Fig. 9 | V |

### Major: data and labels

| # | Finding | Evidence | |
|---|---|---|---|
| L6 | **TRUE claims that the response rules out**: f042, f052, f067, f076, f111, f112, f175, f186 and f193 (**the relabel followed pool holdings that the response contradicts**), plus f159, whose label set is inconsistent. Most are disjunctive pairs (never relabelled) or lone alternative members. | `/tmp/lbrev/audit/a25_rulesout.py`; my f193 check | V |
| L7 | **Refutations between two compatible TRUE claims** (attributions such as "Keith argued that…", generalization against instance): 19 families, about 98 instances. Together with L6 these are 143 of the 658 verdict-world conflicts (22%), outside any ladder design. | `a2_suspect_rels.py`, `a6_ctxrel.py` | V (counts); S (judgment) |
| L8 | **Disjunction-only mentions marked asserted**: 188/273 alternative members and 172/299 disjunct members appear only inside "either…or" / "at least one of" sentences. Explicit denials are marked asserted in f052, f076, f111, f175, f186, f193 and f006. | `a11_disjonly.py`, `a10_mention.py` | V |
| L9 | **Stipulated truth.** About 35% of families are hypothetical cases (at least 340 plan claims about unnamed entities). The verdict world cannot "stand in for an error-free factuality pipeline" there. 30 of the 75 holding claims cite invented panels. | `/tmp/lbrev/design/`; holistic review | S (a lower bound) |
| L10 | **`families.json` asserted-world fields are stale or wrong.** `assertion.lambda/lcs` are the pre-relabel verdict values (261 ladders differ). `assertion_lambda` is computed at the all-true world and is wrong on all 60 refuting SIGN rungs. | `/tmp/lbrev/eval/asrt.py` | V |

### Major: design

| # | Finding | |
|---|---|---|
| L11 | **Circularity** (W5). The gate makes gold results true by construction, and gold invariance holds because the gold graphs are identical. All monotone scores pass, so the benchmark cannot separate them or test the compile map. Gold is LLM consensus, so miner agreement means agreement with the committee's vendors. | V |
| L12 | **Material couplings credit non-sequiturs** (W7): SIGN refutations that don't follow (f116, f097, f035), dubious CHAIN causal links, and 153 entailments from a false premise to a true conclusion counted as supports. The construct must be stated, or a relevance probe added. | V |
| L13 | **Fillers add content and leak meta-talk** (W7): median novel content words of 11 (CONFLICT) and 7.5 (SIGN refuting) against 0–1 for unlinked fillers; 93/180 CONFLICT fillers say "the two cannot both hold" and the like; the V3 prompt whitelists such phrases; refuting fillers use the "the claim, sometimes attached to…, that" hedge that S4 forbids. f127's filler adds a claim that contradicts the template. | V |
| L14 | **Monoculture** (W9): 240/240 questions start with "How", 238 are adjudication framings; "cannot be squared" in 70% of base responses; 24 pairs of families within a topic share three or more near-identical claims; 8 groups of verbatim duplicate questions (18 families). | V |
| L15 | **Rejection sampling selects for LLM legibility**: 198/1,496 fillers admitted on 2-of-3; regeneration with the committee's readings as feedback; vendor overlap (Opus 5/5.5, GPT-6/6.1). No same-vendor leniency was found (Opus 5.5 0.868, GPT-6.1 0.892, Gemini 0.859). | V (facts) |
| L16 | **ORDER is weak**: by an approximate mapping, 0/517 relations cross paragraphs, and 31/60 ORDER templates contain cross-references ("the second line") that dangle after permutation. | V (approx.) |
| L17 | **A Contrast/Concession invariance ladder is missing**: notion 2 of §3.2 is claimed to be "tested", but no ladder swaps an unlinked filler for a Contrast filler. That ladder would also defeat marker counting. | V |

### Major: evaluation and claims

| # | Finding | |
|---|---|---|
| L18 | **"Every miss … the coherence order cannot rank" is false**: of the 16 misses, 11 are incomparable pairs, 3 reversed and 2 identical. For the other miners only 6–22% of pairs are ordered. | V |
| L19 | **Degenerate baselines**: claim-list NLI and ROSCOE are constant (tie 540/540, invariant 888/888); "DiscoScore" is a noun-grid fallback in all 3,576 rows; "eleven baselines" overstates. Missing: response-level NLI, real DiscoScore, the verdict judges, a human ceiling, the shortcut baselines. Unreported: graph gpt-oss keeps only 30% of invariances within τ; graph Llama gets 76/108 against 103/108 for GPT-6 on the same subset. | V |
| L20 | **Figure 9 caption and table inconsistencies**: the caption says "within 0.01" but the plot shows exact rates (52%), while Table 9 gives 75% within τ. The figure has rows the text never introduces. Table 9 and Fig. 9 use different baseline sets. | V |
| L21 | **τ is not comparable across metrics**: length is in words/1024, claim count in n/64, judges move in 0.05 steps, and constant scores reach 100%. No joint per-ladder score is defined. | V |
| L22 | **Admission is misdescribed**: 10 families admitted with CONTROL only were replaced from new questions. "A family is released when at least one ladder survives" and "fillers never cause a template to be regenerated" are therefore not what happened. | V |
| L23 | **Statistics**: no intervals in the tables; no paired comparisons; no account of multiplicity; the tie rule is undiscussed although it decides the judge results. | V |

### Major: presentation and resource

| # | Finding | |
|---|---|---|
| L24 | **LCS, Λ and "nats" are used before they are defined** (Fig. 1, §3.5, the plan gate); Λ appears only in App. C. | V |
| L25 | **No usage protocol**: inputs, headline metric, tolerance rule, and what score is good. | V |
| L26 | **No datasheet**: license (and the generator's terms of service), hosting, intended and out-of-scope use, splits (the dev pilot is undocumented), cost, maintenance. Versioning matters: two post-hoc label corrections have already been made. | V |
| L27 | **Missing related work**: FBI (EMNLP 2024; direct prior art for "judges miss half"), Perturbation CheckLists (EMNLP 2021), ContraDoc (NAACL 2024), CoheSentia (EMNLP 2023), SNaC (EMNLP 2022), Laban et al. 2021 (the shuffle test), Mohiuddin et al. 2021, REVEAL (ACL 2024), Wachsmuth et al. 2017, Stab & Gurevych 2017, Jin et al. 2022 (logical fallacies), FOLIO / ProofWriter / RuleTaker / LogicNLI, FactCC, BeliefBank / ConCoRD / Maieutic, Datasheets (in the bib but uncited). | web-checked (holistic reviewer) |

### Minor

- **Gate figures:**
  - Pipeline figure "first reading 88%": it is 89% (1429/1600); 88% counts all readings.
  - V4 is shown at 99%, but its false-claim sub-gate is at 92%.
- **Gold corrections:** 9 of 39 lack rater labels; f203 was dropped without a majority; 13
  non-relations were read as linked but only 3 were added.
- **Committee agreement** (κ 0.95 / 0.84) is not reported.
- **Counts:**
  - "10,636 gold relations" is per response; there are 2,830 unique relations.
  - "One or two rare senses": it is exactly two.
  - The README says about 11,000 calls; the data give 11,610.
  - `\lbFillersAdmitted` includes 7 stray `base` keys (1,687 against 1,680).
- **Specification drift:**
  - pools of 27–28 claims;
  - fillers of 3–4 sentences (24 of them);
  - f227 has 6 paragraphs;
  - a length minimum of 369 against the 380-word structure floor;
  - inconsistent length constraints across P1, S4 and the checks.
- **Stray text:** CJK characters in f012's question.
- **Schema:**
  - undocumented fields;
  - `provenance` is an object;
  - atom `pos` is not the text order on ORDER rungs;
  - a0-based ids against a₁ in the paper.
- **Rule mismatch:** `slots.restated` checks less than the paper says.
- **Gold-follows-reading exemptions:** 25 no-coupling plan relations read "unlinked" were kept, and
  10 linked non-relations were left as non-relations.
- **Pipeline stage names** (P1/P2/S3/S4/SF/V3/V4/SV1/SV5) are opaque and have gaps; §4 says "five
  stages".
- **Figure fonts:** Fig. 5b legend about 4 pt; Figs. 2–4 and 8–9 use `\tiny` labels; ρ renders like
  "p".
- **Duplicated material:** Fig. 6 repeats App. B.1, Fig. 7 repeats App. B.3, and Fig. 8's caption
  repeats the text.
- **Bibliography:** missing pages; "Proceedings … ArXiv" mixes.
- **Abstract wording:** "added and removed conflicts" (CONFLICT only removes them).
- **Ethics:** the API terms of service and the data license; the ethics review is "will be
  reviewed".

## 3. Claims against evidence (summary)

| Claim | Verdict | Supported rewording |
|---|---|---|
| Rungs share every claim, truth value and word except the fillers | partly: SIGN's top rung changes a stance; ORDER permutes | "…share every claim and truth value and every sentence outside the edited one or two (SIGN's refuting rung also denies the falsehood; ORDER permutes paragraphs)" |
| Committee "never the generator" | misleading | "…none is the generator, though one is a later model from its vendor" |
| Every response can be read at its asserted world | no (L2) | fix the stances, or state the convention |
| Gold LCS satisfies 540/888 | by construction | "by construction, any monotone score of the gold graphs, a signed count included, satisfies all…" |
| LLM judges miss about half | no (L3) | "absolute 1–5 judges rise on 47–62%, mostly by tying; a pairwise judge given the truth values rises on 93% and keeps 91%" |
| A metric cannot pass by length, content or factuality | no (L1) | "…cannot pass by content; length (CHAIN), markers (CONFLICT) and factual precision (two SIGN pairs) can, and are reported as controls" |
| Only SIGN and the invariances discriminate | no (L1) | "only CHAIN (partly) and SIGN's derive→no-link step resist the shortcut baselines" |
| Every miss is on an unrankable pair | no (L18) | "11 incomparable, 3 reversed, 2 identical; GPT-6 graphs only" |
| Ladders isolate one property each | partly | name the confounds |
| A reference evaluation and a human study are contributions | the evaluation is the companion's; the study is not run | "a summary of the companion's evaluation, and a pre-registered protocol (not yet run)" |

## 4. Checked and correct

- Release counts (240 / 476 / 1,192 / 1,428 / 236 shared).
- Per-response statistics.
- All sense, coupling, band and sign counts (verdict and asserted world).
- Gate ratios and SV5 first-reading rates.
- Gold corrections (39 in 37 families).
- Alternative-relabel counts.
- Smallest gold step (0.0693).
- Rung splicing: responses rebuild, one slot differs, ORDER is a permutation.
- `arr_slot3_eval.py` reproduces `numbers_slot3.tex`.
- The SV5 per-rater rates.
- H1's critical value (71/80) and power.
- A sample of 32 claims checked against world knowledge, and 30 gold relations read in the text:
  1 questionable relation, no clear label error in the random sample. The errors are concentrated
  in the patterns of L6 and L7.
