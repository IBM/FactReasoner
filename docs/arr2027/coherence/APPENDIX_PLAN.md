# Appendix revision plan (2026-11-28)

The plan is based on three independent audits of the appendices against the current main text
(theory; LoCoBench; natural text). There are about 170 findings; their IDs are cited below as
T = theory, L/G/V/M = LoCoBench audit, N = natural-text audit.

**Verified, not an error.** T-F1 claimed that the LCS bound 1 − 2⁻ⁿ is wrong. It is right. With only
ENT and EQV, the all-false world is never penalized, so P_R(x*) ≤ P_R(0) ≤ ½. Over 4,000 random
graphs (n = 5) the largest LCS is 0.968, below the bound of 0.969. The fix is only to state that
reason.

## 0. Decisions needed first

| # | Decision | Recommendation |
|---|---|---|
| D-A | What to call each step of the sequence. Today "saturation" names three things: the Λ^cl→Λ⊥ step, the repeated-support discount (which comes from the interaction, since Λ⊥ also fails repetition, L21/L23), and weights near 1 pinning LCS at 0. | Λ^cl→Λ⊥ = **per-relation information** (each relation's own KL term). Λ⊥→Λ = **interaction**, which yields **saturation** (repeats) and the **contested-premise discount**. Weights near 1 **pin** the score. This also fixes §2.6 and the Limitations. |
| D-B | The released scorer's default (`confirmation_priors="auto"`) uses posteriors as priors, against the paper's recommendation of flat priors plus soft verdicts (V2, T-F5). | Change the default to flat priors, and add a soft-verdict option (soft Λ^cl). App. K becomes "Priors and uncertain verdicts" and documents both. This is a code change in `src/fact_reasoner/lcs/lcs_scorer.py`; flat priors give the same paper numbers. |
| D-C | The natural-text appendix uses H-codes with gaps (H1a…H4b′); the main text uses none (N-F10). | Replace them with descriptive names (order-LoCoBench, SummEval null, …) and keep a footnote mapping them to PREREG.md. |
| D-D | ExpertQA, the one natural-text set with human verdicts, sits inside the LoCoBench decomposition (L33, N-F58). | Move it into the natural-text appendix, under "The verdict world". |

## 1. Target structure (main-text order; existing labels kept, so main-text references stay valid)

| New | Content | From |
|---|---|---|
| **A. The Framework in Detail** | A.1 Committed world, naming the **three worlds** (verdict, asserted, all-true) · A.2 The Voyager responses in full · A.3 Couplings, senses, signs · A.4 Estimating relations · A.5 The MRF and the check reading · A.6 The order, the axioms, the range, the weight of evidence · A.7 Notions of coherence | current A + E (Voyager) |
| **B. LCS and Its Variants: Derivations** *(new; requested)* | see §2 below | new; absorbs parts of B, C, D, F, K and I.3 (priors theory) |
| **C. Why This Score** | Theorem 2 (necessity), Prop. 2 (readout world), both qualified for the log-ratio readout; alternative tables and readouts (current F merged, the row-stochastic duplicate removed, the mean marginal added as readout (f)); Prop. 3 for Λ with a variants column | current B.1–B.2 + F |
| **D. Proofs** | All statements, in order: Lemma 1, Thm 1, Prop. 1(i)(ii), the nesting proposition, the B-section lemmas (contested premise, bounds), Thm 2, Prop. 2, Prop. 3, Prop. 4 | current C, extended |
| **E. Randomized Verification** | Moved up. Extended to Λ^cl, Λ⊥ and Σ± (A1/A3 on improving edits), the Prop. 1 identities to 10⁻⁹, Λ^cl split invariance, the soft identity, and a mean-marginal row | current J |
| **F. Miners, Judges and Baselines** | The two pairwise-miner paragraphs merged; graph-miner weights (nine values, clip); **definitions of every baseline** (length, claim count, entity graph, both marker lexicons, stance-aware factual precision, signed count); judges plus the re-run after the relabel; prompts | current G |
| **G. Discourse Senses by Example** | unchanged | current H |
| **H. LoCoBench: Data and Full Results** | H.1 Data (incl. relabel, how 540/888 arise) · H.2 Setup and decision rule (tie rule, τ, ties as half, bootstrap, TOST margin) · H.3 Results by arm and type · H.4 Gold graphs and the verdict world (asserted-sign, **SIGN step split table**, f003 example with a Λ^cl row) · H.5 Mined graphs (extraction, pinned weights, invariance, dominance, outside-vendor miner) · H.6 LCS and its variants on LoCoBench (Table 12, constructed edits, **equivalence + direct tests, merged**, decomposition) · H.7 Verdict errors (**single flips, new**; noise with half credit; verifier) · H.8 Priors and soft verdicts (results; theory in B.7) · H.9 Text baselines and judges (extended Table 11, both lexicons, precision) · H.10 Non-sequitur control | current I, re-sectioned so each cited label prints its own number |
| **I. Natural Text in Detail** | preamble (data first, settings incl. variants and the all-true world, the sign test and clustering, tests fixed before mining with descriptive names) · I.1 Discourse coherence (SummEval) · I.2 Contradictions (ContraDoc and ChatProtect tables with all / found / missed / control, exact and at τ, variants, clusters) · I.3 Order (matched designs first, the original as history) · I.4 Essays (exploratory; reweighting; variants; citations) · I.5 **The verdict world** (ContraDoc, ChatProtect with populations defined, ExpertQA, Refutation labelling) · I.6 Miner recovery (sign sweep, GDTB, QT30) | current L + ASAP + ExpertQA |

Use `\FloatBarrier` at every appendix boundary, and remove both `\clearpage`s (L-F1/F2, N-F38).

## 2. New Appendix B: LCS and its variants, derivations

Each variant gets the same items: definition, derivation, per-coupling closed forms (flat and
general priors), A1/A2/A3 with proof or counterexample, bounds, behaviour under repeated and
contested support, attribution, behaviour under confident priors, the soft-verdict expectation,
cost, and the worked example.

- **B.1 Setup.**
  - The two-valued factor ψ_r.
  - v_r, with a **table of v_r per coupling for general priors** (ent π_s(1−π_t); eqv π_s(1−π_t)+(1−π_s)π_t; cnc (1−π_s)(1−π_t); con π_sπ_t; exc π_sπ_t+(1−π_s)(1−π_t)).
  - w_r = −log(1−p_r), q_r, and the event notation, with no bar used for the violation event (T-F33).
- **B.2 LCS and Λ.**
  - Derivation from the MRF.
  - The weight-of-evidence reading. The even-odds reader's prior is stated correctly.
  - Edit identity.
  - Bounds: the floor, the ceiling −log π(x*), and the 1−2⁻ⁿ case with its reason.
  - The map Λ→LCS (current D becomes B.2.x, or stays as D with a pointer).
  - Attribution: leave-one-out (signed, not additive) and sequential (additive, order-dependent).
  - Cost: variable elimination, exponential in induced width.
  - Behaviour under confident priors.
- **B.3 The clause evidence Λ^cl.**
  - Derivation via E_π[log P_R/π] = −KL; the MLN reading Λ^cl = Σ w_r(f_r(x*) − E_π f_r).
  - Per-coupling terms.
  - A1 strict (needs 0<v_r<1), A2 (a function of P_R and π) and A3.
  - **Exact cost-to-gain ratio (1−v_r)/v_r.**
  - Bounds: floor −Σ_con w_r(1−v_r), no ceiling.
  - Additive over any split. Effect of any positive table: log ψ(x*) − E_π log ψ, graph-free (T-F60).
  - Collapses to 0 under confident priors (T-F6).
- **B.4 The independent evidence Λ⊥.**
  - λ_r per coupling and sign (general priors).
  - Λ⊥ = Λ^cl − Σ_r KL(π‖P_{r}).
  - Shape: the gain is convex in p and the cost convex; the old "Curvature" bullet moves here.
  - A1/A3; A2 fails (counterexample).
  - Bounds; no saturation over copies.
- **B.5 The signed sum Σ±.**
  - Obtained from Λ^cl by setting v_r = ½ and replacing w_r with p_r.
  - Prior-independent.
  - A1/A3 (one line); A2 fails both ways (satisfied: 2p vs p; violated: 0 vs −p).
  - Bounds ±Σp_r; no asymmetry.
- **B.6 How the variants nest.**
  - Proposition: (a) Λ = Λ^cl − KL(π‖P_R); (b) Λ⊥ = Λ^cl − Σ_r KL_r; (c) I_R = KL − Σ_r KL_r; (d) Σ± = 2Λ^cl at v=½, w→p; (e) the shared first order Σ p_r(v_r − 1[viol]), which satisfies A1/A3 and fails A2.
  - What each step adds (asymmetry; per-relation information; interaction → saturation, contested premise, the refutation discount (M9)).
  - **New lemma: contested premise** (T-F30). For a⇒b with b otherwise unconnected, the gain is −log(1−p·P_R(a=1)·(1−π_b)), and a conflict on a lowers P_R(a=1). Proved in D.
  - **Saturation over copies** (Prop. 3(vii)), with the correct reason (coinciding forbidden sets, T-F23).
  - Asymmetry under λ_r (eqv/exc too, T-F31). Fig. 8a moves here.
- **B.7 Priors and uncertain verdicts, every variant.**
  - Posteriors as priors (current K and the I.3 theory, merged).
  - Soft formulas: E_ρ[Λ^cl] = Σ w_r(v_r − ρ(V_r)); E_ρ[λ_r]; E_ρ[Σ±] = Σ p_r(1 − 2ρ(V_r)).
  - **E_ρ[Λ] = E_ρ[Λ^cl] − KL(π‖P_R)**, which explains why soft Λ is worse (T-F10). Neither soft score is called monotone.
  - Notation ρ for posteriors, ε for the flip rate (T-F9).
  - The scorer default (D-B).
- **B.8 Worked examples.** All four scores, with per-relation terms, for Voyager A and B and for the three-claim example, from a new script. By hand, A: Λ^cl ≈ 2.10, Λ⊥ ≈ 0.99, Λ = 1.15, Σ± = 3.5.
- **B.9 Which variant to use.** The current B.3 with Table 5, extended with rows for bounded above, closed-form soft score, behaviour under confident priors, and soft Λ⊥ (computed; T-F54).

## 3. Consistency fixes (by file; IDs from the audits)

**Theory.**
- **Stale reasoning:**
  - Readout (e): "violates A2 because it scores against the prior" (T-F2), and "does not saturate" listed as a defect (T-F3).
  - "Where Z_R matters": retitle "What the KL term adds" (T-F4, L22).
  - Mixture tables need the log-ratio qualifier (T-F16).
  - The A2 example should lead with eqv = ent+ent (T-F17).
  - Fix "we nonetheless report LCS" (T-F15) and the Λ→LCS intro (T-F42).
- **Worlds:** "asserted" for x*=1 appears in 3 theory and 8 natural-text places (T-F12, N-F1–F6). Use "all-true world".
- **τ:** the notation table says τ is the tie tolerance; it is the resolution threshold, and ties use 10⁻¹⁰ (T-F14).
- **Duplicates:**
  - row-stochastic analysis (T-F38);
  - copy-count numbers (T-F36);
  - Prop. 4(i) and Prop. 3(v) (T-F43);
  - pairwise-miner paragraphs (G2);
  - "Settings" and "Robustness" (L42);
  - priors and posteriors-as-priors theory (V3, T-F45).
- **Notation sweep:**
  - ρ for posteriors, ε for the flip rate, k for samples and m for copies;
  - no v_i for marginals, no V_r/C_r as indicators, no w for an arbitrary weight;
  - "family" only for LoCoBench.

**LoCoBench.**
- **Stale numbers:**
  - 17 → 6 unresolved gold increases (L13);
  - the hard-coded pairwise LCS-pinning example values (L8);
  - "halves" → "about a third" (L38);
  - Λ^cl "best of the four" → tied with Σ± (L36).
- **Wrong statements:**
  - signed scores "fail" 67/180 → satisfy (L19);
  - "simpler ahead on most arms" → on the graph-level arms (L20);
  - gold invariance explained by the gate → by identical graphs (L18);
  - "the others are not solvable from surface cues" → CONFLICT and CHAIN are (L17);
  - "τ counts unused" (L5).
- **Missing:**
  - SIGN step table (G-a);
  - precision and lexicon definitions and results (G-b, G5, L11);
  - pair- and family-level direct tests on all arms (L30);
  - all six equivalence intervals (L29);
  - noise with half credit, per type (L35);
  - single flips (G-d);
  - judge re-run (G6);
  - non-sequitur filter (L40);
  - the refutation-discount mechanism (M9).
- **Wording:**
  - "polarity" → "world" in tables and figures (L10);
  - vendor overlap includes the generator (L4, L41);
  - gateway detail removed (L44);
  - "variant" → "version" for the prompt (G8);
  - Holm "family" → "set" (T-F50).

**Natural text.**
- **Missing:**
  - ChatProtect missed contradictions at τ (N-F28);
  - ASAP reweighting, ρ = 0.95 and citations (N-F45–F50);
  - within-summarizer CIs and Λ^cl (N-F24);
  - variant rows in the ContraDoc and ASAP tables, and a new ChatProtect table (N-F26, F27, F32, F50).
- **Fixes:**
  - "the effect is not between systems" contradiction (N-F24);
  - two ASAP overclaims (N-F45, F46);
  - two populations under one phrase on ChatProtect (N-F40);
  - order table shows the confounded design (N-F36);
  - figure 9(a) title and tie rule (N-F19);
  - duplicate ASAP panel (N-F20);
  - main-text refs for "by document and topic" (N-F15);
  - LCS's bound does not curb restatement credit (N-F25);
  - why ChatProtect has no G-Eval (N-F31);
  - licences (N-F22).

**Main text** (found by the audits; small).
- **Wrong numbers or wording:**
  - dominance "38 with each pairwise miner" → 38 and 33 (M1);
  - the lowest share beyond τ is 47%, not 55% (M2);
  - "half of SIGN" → precision solves two of the three rung pairs and only the derive step needs relations (M3; LoCoBench paper too);
  - pairwise arms: gpt-oss is equivalent to Λ^cl and Λ⊥ (M4, M5, M6);
  - Table 1 parentheses and the gpt-oss half-credit values (M7);
  - "no member" (M10);
  - "saturate" (M11, D-A);
  - the order tests "on mined graphs" failed (N-F18);
  - "pooled within summarizers" (N-F24).
- **Navigation:**
  - specific appendix pointers (M13);
  - add the ExpertQA pointer in the Limitations (N-F58).

## 4. Scripts (offline unless noted)

1. `scripts/arr_variants_example.py` → `numbers_variants.tex`: four scores and per-relation terms for Voyager A/B and the three-claim example; the general-prior v_r table is checked numerically.
2. `arr_priors.py`: add soft Λ⊥ and soft Σ± for every condition, and gpt-oss half-credit; ρ/ε naming in macro comments.
3. `arr_review7.py`:
   - pair- and family-level direct LCS−Σ± McNemar on all arms;
   - Λ⊥ equivalence on the pairwise arms;
   - the number of unresolved gold increases, and the gold-step bounds (L13);
   - the pinned-weight example values (L8);
   - median claims of the clean and permuted ContraDoc documents (N-F35);
   - ChatProtect table values (all / found / missed / control × exact / τ × variants);
   - the ASAP LCS−Σ± difference CI and the connectives CI (N-F51, F53).
4. Extend the randomized verification (current J) to the variants and identities, using the existing verification script or a new `arr_verify_variants.py`.
5. Regenerate `fig_decomp` with panel (a) moved to App. B, and `fig_external` (panel (a) at τ, panel (c) dropped).
6. D-B: the scorer default change, plus unit tests (`tests/`), if approved.

## 5. Order of work and checks

1. Decisions D-A to D-D.
2. Scripts (§4), then regenerate the macros.
3. **New App. B**, written first, since other sections will cite it.
4. Re-section A, C, D, E, F; then H and I.
5. Consistency fixes (§3) and the main-text items. Rebuild after each file.
6. **Checks:**
   - no undefined references; every cited label prints its own number;
   - a grep sweep for the stale terms (family/member, linear evidence, curvature as a step, asserted for x*=1, gateway, H-codes);
   - every hard-coded number either a macro or verified;
   - the main text still ends within half a column of p. 9.
7. **A fresh reviewer** (one agent, without REVIEW.md) reads the rebuilt appendix against the main text and reports any remaining inconsistency.

**Expected size.** The appendix grows by about 4–6 pages (App. B) and shrinks by about 3 (duplicates, moved material). About a day of work.
