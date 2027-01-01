# Coherence paper: aligning the appendix and supplement with the submission-ready main text (2027-01-01)

Reference: the main text as of commit 14bedd7bd plus the uncommitted `sec_choose.tex` edit (§4.4 renamed
"Choosing a Logical Coherence Score", "members" -> "scores"). The main text is frozen apart from the
edits listed in Phase 0.

Baseline build (`./build.sh /tmp/cohalign`): main 41 pp., supplement 68 pp., 0 undefined / 0 multiply
defined. The appendix runs **pp. 13-41 = 29 pp.**; the target is **<= 20 pp. (pp. 13-32)**, so about 9 pp.
have to move out.

| Appendix | Mirrors | Pages now | Target |
|---|---|---|---|
| A Framework: Details and Proofs | §3.1-3.6 | 13-24 (~11.5) | ~7.5 |
| B LoCoBench | §4.1 | 24-30 (~6) | ~5.5 |
| C Natural Text | §4.2 | 30-37 (~7) | ~4.5 |
| D Human Study | §4.3 | 37-41 (~4) | ~2.3 |
| E What Crediting Support Buys and Costs | §4.4 (not cited) | 41 (~0.5) | 0 (see D-2) |

## Rules

1. **The main text is the reference.** The appendix keeps only (a) what a main-text sentence, caption,
   Limitations or Ethics points to, (b) a number the main text quotes, or (c) what a kept item needs
   (definitions, proofs, designs). Everything else goes to the supplement. Nothing is deleted except
   the planned tests (Phase 1).
2. **Proofs:** the appendix keeps a proof only if it proves a statement the main text makes or relies on
   (list in Phase 2). Other propositions, remarks and examples go to the supplement with their proofs.
3. **Every main-text pointer must still land in the appendix.** The main text cites 45 appendix labels
   (list below). When content moves, a short statement in the appendix keeps the label.
4. **Labels that move** to the supplement are renamed with the `supp:` prefix. References to them from the
   appendix become "the supplementary material", and references from the supplement are updated.
   Nothing in main.tex `\ref`s the supplement.
5. **Supplement = overflow only**, numbered so that SX.k extends X.k. Numbers come only from macros.
6. After every phase, run `./build.sh /tmp/cohalign` (0 undefined and 0 multiply defined in both), check
   the page count, and copy main.pdf and supplement.pdf into the paper directory.

Main-text pointers that must stay in the appendix (from `sec_*.tex`, `main.tex`, `figures/voyager-pair.tex`):
app:committed, app:voyager, app:estimation, app:order, lem:order, thm/prop in §3.6 (app:lcs-lambda,
app:repeated, lem:contested, app:ces, app:alternatives), Limitations (app:converse, app:why, app:asym,
app:zcost, prop:blind, cor:flip, app:weight-sensitivity, app:split, app:loco-bytype, app:ces,
app:ext-lambda, app:touche, app:asap, app:webis, app:loco-mined, app:stability, app:ext-contra,
app:ext-order, app:ext-further, app:eqa-verdict, app:loco-data, app:expertqa), §4.1 (app:results,
app:setup-details, app:judges, app:loco-mined, app:equiv, app:cs-arms, app:reencode, app:split,
tab:model-ids, fig:dominance, fig:ladders-miners, fig:ladders-sweep), §4.2 (app:ext-contra,
app:ext-logical, app:ext-order, app:argq, app:eqa-verdict), §4.3 (app:human), Ethics (tab:ext-data),
and Limitations -> tab:planned (removed in Phase 0).

---

## Phase 0: main-text touches (the only ones)

- **Limitations, "Scope of the evidence":** replace "Several planned tests fail (Table~\ref{tab:planned});
  the follow-up analyses are exploratory, $\tau$ was fixed on a pilot split ..." with, e.g., "The
  natural-text analyses are exploratory; $\tau$ was fixed on a pilot split that overlaps the test split
  slightly, and the relative tie tolerance on the test split (App.~\ref{app:loco-data})." (D-3)
- If App. E moves (D-2), nothing changes in §4.4: it cites no appendix today.
- Re-check the fit afterwards: Conclusion and Limitations as before, no float moved.

## Phase 1: drop the 12 planned natural-text tests (appendix and supplement)

Delete (not move):
- C.1 paragraph "Planned and exploratory analyses" (`app:ext-analysis-status`) and **Table `tab:planned`**.
  Keep one neutral sentence in C.1: "All natural-text analyses are exploratory", naming the
  found/missed splits, the effect-size views and so on.
- C.2 "Score response": the clause "so its planned test fails" (gpt-oss ChatProtect). Keep the p-values
  as plain results.
- C.2 "Claim count": the clause "so the planned contradiction test still passes" (the paragraph itself
  moves, Phase 4).
- C.3 SummEval: rewrite "The planned criterion $|\rho|<0.1$ holds ... equivalence to zero is not
  established" as a plain result: the point estimate, its interval, and that it crosses $-0.1$.
- C.4: delete "The matched designs replace the design on which the tests were fixed ...
  (App.~\ref{app:ext-analysis-status})" and "The supplementary material gives ... the original design".
- C.6: delete "ContraDoc: the test fixed before mining fails" (the verdict-world ContraDoc test is one of
  the 12) and the sentence "The verdict-world test on ContraDoc predicted exactly that credit, so even a
  pass would not have validated the verdict world" in "What the miner calls a contradiction".
- Supplement SC.4: drop "and the Original Design" from the title, the paragraph "The tests fixed before
  mining, and the original design", and Table `tab:ext-order` (the original-design order table).
  Check SC.2/SC.3 for any remaining "planned"/"test fails" wording.
- `\rtPlan*` macros stay in their numbers file (unused macros are harmless); the generator is untouched.
- The GDTB, "sign sweep" and "recall by scope" tests have no other prose in the appendix or supplement.
  `\citep{gdtb}` disappears with the table.

## Phase 2: Appendix A, keeping only the proofs the framework needs (~11.5 -> ~7.5 pp.)

**Statements the main text makes or relies on, whose proofs stay:**

| Main-text claim | Appendix result kept |
|---|---|
| R2 <=> a function of rho; elementary improvements give a strict order (§3.5) | Lemma 1 (order) + proof |
| Thm 1: R2, normalization, additivity, strict R1, monotone in alpha, the limit | proof of Thm 1 (with the bound used by app:asym) |
| the limit and $U(\R)=0$ <=> joint satisfiability; $\CS=\prod(1-p_r)$ when $U=0$ (§3.6) | Prop. `prop:linf` + proof; Prop. `prop:blind` (i)-(v) + proof |
| Prop. anatomy, $K_0,K_1,K_\infty$, $\Lambda_1=\Lambda_0-\KL$ (§3.6) | proof of Prop. anatomy (it already contains the KL identity) |
| verdict flips move every member alike (Limitations) | Cor. `cor:flip` + proof |
| LCS = ½ on the empty graph, strictly increasing in $\Lambda_1$ | Prop. `prop:lcs-lambda` + proof |
| diminishing gains for repeated support | Lemma `lem:edit` + proof; "Repeated support" paragraph |
| contested-premise discount (§3.6, Limitations) | Lemma `lem:contested` + proof |
| $\CES$'s second form in Def. `def:ces` | Lemma `lem:powermean` + proof |
| CES saturates on dense graphs (§3.6, §4.1) | paragraph `app:ces-sat` + 3 lines: CES = σ(Λ₀) orders as Λ₀, m copies add m·w·v |
| linear-time sums fail R1 and R2 (§3.6) | the two counterexamples, as one short paragraph (`app:alternatives`) |
| no strictly monotone score reflects the order (Limitations -> app:converse) | Prop. `prop:noreflect` + proof, under the label app:converse |
| necessity results fix the tables and the readout world (Limitations) | Thm `thm:necessity` + Prop. `prop:unique`, with proofs |
| support credit bounded for alpha>0 (Limitations) | paragraph `app:asym` (rewritten without the one-relation example) |
| Z is #P-hard; approximation (Limitations) | paragraph `app:zcost` (components factorization stated inline) |

**Moves to the supplement (with proofs), each with its destination:**

| Item | ~pp. | To |
|---|---|---|
| A.1 "Relation to other notions of coherence" (`sec:notions`) | 0.15 | SA.1 |
| A.2 closure under negation; the compile map's three commitments | 0.23 | SA.2.4 / SA.2.2 (keep one sentence in A.2) |
| A.3 "Why weights stay below 1": all but the positivity sentence the proofs use | 0.1 | SA.3.2 |
| A.4 MRF reading (keep the two-sentence sign-definiteness note) | 0.1 | SA.4 |
| A.5 reachability example ("strictly larger than edit sequences") and normalization; keep the coordinatewise-test sentence (fig:dominance) | 0.3 | SA.5.1 |
| Remark `rem:gerber` (why power means) + tempering/unboundedness notes (one sentence on tempering stays, `lem:contested` uses it) | 0.15 | SA.6 (new first subsubsection) |
| Prop. `prop:converse` + proof; "Deciding comparability" (one sentence moves into B.4) | 0.4 | SA.6.2 Incomparable Graphs |
| One-relation closed form, its example, Table `tab:family-summary` | 0.35 | new SA.6.x "One Relation" |
| Prop. `prop:decomp` (per-relation terms, $I_\R$) + proof | 0.4 | SA.6.13 Per-Relation Terms |
| Prop. `prop:clause`, Prop. `prop:ces`, Remark `rem:ces-lcs` + proofs | 0.7 | SA.6.14 The Clause Evidence |
| Props. `prop:indep`, `prop:ssum`, `prop:nesting` + proofs (the counterexamples stay) | 0.6 | SA.6.15-16 |
| `prop:blind` worked examples (keep the odd-cycle one) | 0.15 | SA.6 |
| A.6.9 "The Members at a Glance" + Table `tab:which` | 0.55 | SA.6.19 (retitled, see Phase 5) |

Estimated saving ~4.2 pp., minus ~0.4 pp. of bridging sentences, gives ~3.8 pp. Every appendix `\ref`
to a moved label is rewritten: `app:proof-decomp`, `prop:clause`, `prop:decomp`, `app:one-rel-example`,
`tab:family-summary`, `prop:indep`, `prop:ssum`, `app:which`, `tab:which`.

## Phase 3: Appendix B, LoCoBench (~6 -> ~5.5 pp.)

Keep: B.1 data and decision rule, `tab:lb-ladders`, B.2 models, judges and baselines (`tab:model-ids`),
B.3, B.4 with `tab:cs-arms`, the three cited figures (fig:dominance, fig:ladders-miners,
fig:ladders-sweep), the B.5 paragraphs, and `tab:split` (it carries the signed-count number §4.1 quotes).

Move:
- `tab:family` (table*, alpha sweep) -> SB.5.1. App. `app:equiv` keeps its sentence with the
  quoted numbers (`\rfFm...`) inline.
- `tab:reencode` -> SB.5 (new "Equivalent Encodings by Arm"). `app:reencode` keeps the text with the
  range §4.1 quotes.
- Dominance paragraph: the per-miner "semantic order" counts -> SB.4.2 (one sentence stays).

Reserve, if the count is still over: `tab:split` -> text only (~0.35 pp.); shorten the B.1 data paragraph
(~0.15 pp.).

## Phase 4: Appendix C, natural text (~7 -> ~4.5 pp.)

Keep: C.1 `tab:ext-data` (Ethics) and `app:ext-lambda` (Limitations); C.2 with `tab:contra-base`
(it carries the rc* numbers §4.2 quotes) and the "found" rates; C.3 (rewritten, Phase 1); C.4;
C.5 ASAP/Webis/Touché (all cited by Limitations); C.6 "What the miner calls a contradiction"
(Limitations), ExpertQA (`app:expertqa`), template edits (`app:eqa-verdict`) with `tab:eqa-verdict`
(it carries the conflict-count number §4.1 quotes), FactReasoner verdicts (`app:eqa-fr2`, numbers quoted
in §4.2).

Move:
- `tab:pipeline` (table*, denominators) -> SC.2.1. C.2 keeps the found/missed sentence with the
  numbers.
- C.2 "Claim count" -> SC.2 (C.1 `app:ext-lambda` already states the general point).
- C.6 opening Block B paragraph -> one sentence pointing to App. D (the Limitations claim about the
  human-rated answers stays supported there).
- C.6 "ChatProtect: two populations" -> SC.6.
- C.6 "Where the falls occur" (`app:eqa-cells`) + `tab:eqa-cells` -> SC.6.1.
- C.5 ASAP: the reweighting sentence -> SC.5.1.
- ExpertQA predictions P1-P8: per D-1.

Estimated saving ~2.4 pp.

## Phase 5: Appendix D human study and Appendix E (~4.5 -> ~2.3 pp.)

Keep: the design (annotators, Blocks A0/A, H1-H5, Block B in two sentences), `tab:human`, the
confirmatory hypotheses, the exploratory types (§4.3 quotes non-sequiturs and false-false inferences),
`tab:human-family` (the H1-H5 means §4.3 and the abstract quote), $\alpha_K$, and a short Block B
paragraph with the registered incremental test (Limitations).

Move to SD.2:
- Figure `fig:human-pref` (per-type shares and per annotator). The main-text Fig. 4 already shows the
  shares.
- "Data checks", except one sentence (no exclusions).
- "Without the two tie-heavy annotators".
- "The companion study".
- Figure `fig:human-b` and most of "Natural answers" (the incremental test, the discriminant test and
  B2 stay in 3-4 sentences).

**Appendix E** (D-2, recommended): move `tab:choose` to the supplement, and add a row "support-adding
edits" (`\rhMeanSupp*`) to `tab:human-family`, because §4.3 quotes those numbers and E is today their
only home.

Estimated saving ~2.3 pp. (D ~1.8, E ~0.5).

**Budget:** A 3.8 + B 0.5 + C 2.4 + D/E 2.3 = ~9.0 pp., i.e. pp. 13-32. That is tight, because the
float-only pages 28-30 may repack. Reserve, in order: `tab:split` -> text, the B.1 trim, shortening the
Touché "two obstacles", and trimming the inverse/derivative in `prop:lcs-lambda`.

## Phase 6: align the supplement with the main paper

1. **Structure mirrors the new appendix.** Re-order SA.6 to follow the new A.6 order, insert the moved
   items at the SA.k/SB.k/SC.k/SD.k of their origin (tables above), and keep the `\setcounter{subsection}`
   sync. If App. E moves: a new **SE "Choosing a Logical Coherence Score"** (mirrors §4.4) takes
   `tab:choose` and the SA.6.19 usage guidance; related work -> SF, prompts -> SG. Otherwise SA.6.19 is
   only retitled.
2. **Opening paragraph** of supplement.tex: which sections mirror which appendices, and the new SE-SG.
3. **Titles and terminology** as in the main text: "Choosing a Member: Details" -> "Choosing a Logical
   Coherence Score"; "the members" stays for members of the family $\Lambda_\alpha$ (§3.6 uses it).
   The three named scores are "scores" wherever §4.4 says so.
4. **Stale claims:** check the supplement against the main text for superseded framing (a primary score,
   a recommendation of one member, planned/"fixed before" language outside the human study and
   ExpertQA, "headline") and for numbers quoted from the paper without macros.
5. **Orphans:** list the supplement subsections that extend neither a kept appendix item nor a
   main-text "supplementary material" mention (candidates: SA.1.2 Relation to Argumentation, which
   overlaps SF, and SA.2.3 Couplings and Natural Logic). Report the list before deleting anything.
6. **Prompts:** `tests/test_arr_prompts.py` still passes. No prompt belongs only to a dropped test.

## Phase 7: verification

- `./build.sh /tmp/cohalign`: 0 undefined and 0 multiply defined in both; the appendix ends on p. 32 or
  earlier; the main text fits as before (Conclusion and Limitations pages unchanged).
- Script check: every main-text `\ref` resolves to a label defined in an appendix file, and no
  main.tex file refers to a `supp:` label.
- Every macro the main text uses is still typeset in the appendix or the main text (spot check:
  `\rhMeanSupp*`, `\rfFm*`, `\rz*`, `\rb*`, `\fq*`).
- `grep -n 'planned\|tab:planned\|rtPlan' appendix_*.tex supp_*.tex sec_*.tex` returns nothing.
- Copy main.pdf and supplement.pdf into the paper directory. Tag `coherence-pre-align` before Phase 1.

## Decisions (user, 2027-01-01)

- **D-1 ExpertQA predictions P1-P8:** drop the framing and keep the numbers. Every ExpertQA/FactReasoner
  number stays. The P-labels, "fixed before mining/before any FactReasoner call" and the holds/fails
  wording go, in the appendix (C.6) and in the supplement (SC.6).
- **D-2 App. E:** move it to the supplement. `tab:choose` goes to the new SE "Choosing a Logical Coherence
  Score". A "support-adding edits" row (`\rhMeanSupp*`) goes into `tab:human-family`. No main-text edit.
- **D-3 Limitations:** "The natural-text analyses are exploratory; $\tau$ was fixed on a pilot split that
  overlaps the test split slightly, and the relative tie tolerance on the test split
  (App.~\ref{app:loco-data})." This is the only main-text edit.

## Status (2027-01-01, applied, uncommitted; tag `coherence-pre-align` marks the state before)

Build: main 32 pp. (appendix pp. 13-32 = 20 pp.), supplement 75 pp.; 0 undefined / 0 multiply defined in
both; main text pp. 1-9 unchanged (Conclusion p. 8, Limitations p. 9, Fig. 3 p. 8); `tests/test_arr_prompts.py`
passes. No main-text number macro lost its appendix support (checked against the tag).

Deviations from the plan:
- **D-4 (user, during execution): §4.2 and Fig. 3b switched to the matched order designs.** The
  "original design" table (`tab:ext-order`) was the data behind §4.2's order numbers and Fig. 3b, and its
  ContraDoc column was confounded (section headers split from their sections). §4.2 now quotes
  `\ormLm*`/`\ormSec*`/`\extLm*`/`\extSec*` (CS 96/93, LCS 77/33, CES 60/64, G-Eval 29/43),
  `scripts/arr_natural_figure.py` reads the same macros, `figures/fig_natural.pdf` was regenerated, and the
  caption says "paragraphs (ContraDoc: sections)". C.4 states the numbers. SC.4 keeps only the matched
  designs; the original-design table, the unmatched equivalence/drift paragraph and the first (confounded)
  matched ContraDoc design were dropped with the planned tests.
- SC.6 "ContraDoc in detail" (the ContraDoc verdict-world test) was dropped. C.6 "ChatProtect: two
  populations" was removed because SC.6 already has it in full.
- `tab:split` moved to the supplement and then came back as a compact single-column table (the full
  table* stays in SB.5 as `supp:tab-split`), because §4.1 quotes its judge and joint-mean numbers.
- `tab:lb-ladders` moved to SB.1. A float barrier is lifted before App. C (appendix_external.tex), so that
  B's three full-width figures share their pages with C's text.
- Extra moves to reach 20 pp.: the D.2 confirmatory/exploratory details, the D.1 addendum details, B2,
  the Touché validity discussion, the C.4 ICC sentence, ExpertQA's label softness/relation statistics/
  associations, and the inverse in `prop:lcs-lambda` (restated in SA.6).
- App. E -> `supp_choose.tex` (git mv), the new SE; related work -> SF, prompts -> SG. SA.6.19 became SE.2
  "Usage Guidance".

Orphan candidates in the supplement (not deleted; for the user to decide): SA.1.2 Relation to
Argumentation (overlaps SF), SA.2.3 Couplings and Natural Logic.

### Limitations/Ethics pass (2027-01-01)
Every \ref in sec_end.tex resolves and its target still carries the claim. Edits: "member" -> "score"
(No score is a fallacy detector; three scores are level; invisible to every score), "natural-text
test(s)" -> "analysis/analyses", LCS saturation "near 0 or 1" now points to App. loco-bytype (gold, near 1)
and loco-mined (pairwise, near 0), CES pointer -> app:ces-sat, missing verb fixed ("tie tolerance was set
on the test split"). App. C.4 now gives the re-mined within-tau rates of LCS and CES (supports "re-mining
alone moves many long-document scores"); App. C uses Lambda_1 instead of bare Lambda. Ethics unchanged
(tab:ext-data, ASAP source check in SC.5, volunteers/unpaid, Apache-2.0 all still hold).
Open: the 12-22 rule "Limitations must not mention the human study" vs. the human-study sentences added
12-27/12-30 (Modeling choices; Dependence on verdicts) -- kept, flagged to the user.
