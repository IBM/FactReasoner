# Plan: report clause evidence on (0,1) as CES, the clause evidence score (2026-12-30)

Status (12-30, later): renamed CE → CES. Step 3.1 done (`ces_from_l0`, `ces_decide` in src/fact_reasoner/lcs/variants.py; 4 tests in tests/test_lcs_variants.py). Step 3.2 run on LoCoBench only (scripts/arr_ces_saturation_locobench.py → results/ces/saturation_locobench.txt): **the saturation check fires**. CES > 0.99 for 15% of gold items, 7–40% on graph arms and 82–92% on pair arms (LCS: 0% on every arm). Sign decisions are identical on every arm. At τ = 0.01 on CES, support-step rise falls from 100 (Λ₀ nats) and 98.3 (LCS) to 45.4 on gold, and to 4–11% on pair arms; invariance kept rises (gold 100; pair arms 1–5 → 86–92). This contradicts §2.3 (the ExpertQA preview, where CES moved toward LCS). **Decision D5 (user, 12-30), later REVERSED (see §D5 and the status note below): τ for CES was first taken on Λ₀ (0.01 nats).** CES is reported on (0,1), but every CES decision (sign, tie and τ) is computed on its log-odds Λ₀. Consequences: N-thr becomes label-only (§2.2 superseded); figures only need their legends relabelled; the §2.3 sentences stay, reworded so that “nats” reads “on its log-odds Λ₀”. Page limit ignored for now (user, 12-30).

**Done (12-30):** `\CES` macro; Def. `def:ces` after eq:llin (§2.6); App. A.6.6 `app:ces`: Lemma `lem:powermean`, Prop. `prop:ces` (i)–(vi), Remark `rem:ces-lcs` (smallest counterexample: one eqv at p=½, satisfied: CES = 2−√2 < LCS = 3/5; exact condition KL < log((1−π(x*))/(1−P_R(x*))), checked with 0 mismatches on 4000 random graphs), saturation paragraph (two-sided shares, macros `\ces…` in numbers_ces.tex from scripts/arr_ces_saturation_locobench.py). tab:which now has a CES column, an additivity row and ½ under confident priors. β-rescaling sentences (appendix_family:204, appendix_locobench:356, supp_locobench:771) and the supp_locobench:420 compression sentence are done. Build is clean and the PDFs are copied.

**Done (12-30, later):** Fig. 1 shows CES (`\vaACes`/`\vaBCes`), and its caption is cut to 4 lines. The symbol Λ^cl is replaced by Λ₀ everywhere: `\Llin` now expands to `\Lambda_0`, the tautologies and the `\Llin_r` → `\Lambda_{0,r}` subscripts are fixed, and 7 figures were regenerated with Λ₀ labels (text diff: labels only; regenerated macros identical).

**Status (12-30, final):** D5 reversed, τ on CES. Regenerated: review9 consistency, cs_locobench_supp, optb_eqa, eqa_fr2 (exact E_η[CES]), review9_natural, review8_contra, cs_cl_natural, appendix_ext, incompat_cs_numbers, judge comparison; figures fig_ladders/_miners/_sweep, fig_incompatibility_sensitivity, labels on fig_dominance/human/expertqa/argq. Claims rewritten: ContraDoc CES found-tie rates (saturation), supp_incompatibility ContraDoc falls, supp_external order caption, appendix_locobench invariance sentence, tab:choose caption. Build clean (main 41 pp, supplement 68 pp). Open: §2.4 N-val CES value items; human-study τ column for CES not added.

**Next (superseded):** (a) redo the site inventory, since the 12-30 Explore list was not saved, and save it this time as `CES_SITES.md`; (b) the P and N-rank/N-thr label pass, with captions changed to “τ on its log-odds Λ₀”; (c) the §2.4 N-val CES values; (d) figure legends; (e) supplement tab:notation, the τ definition at supp_framework:37, the soft section and tab:score-choice. Saturation on the other corpora was not run, since D5 makes it moot for decisions; it is still worth having for the §2.4 value items (ICC/mean |Δ| on CES).

## 1. The score

**Definition.** `CES(R) = σ(Λ₀(R)) = 1 / (1 + e^{C_R(x*) − K₀(R)})`, where Λ₀ = `\Llin` (Eq. eq:llin).

**Two-world reading.** `CES = Φ(x*) / (Φ(x*) + e^{E_π log Φ})`: the posterior of x* against one competitor, the prior geometric mean of Φ.

**General identity.** `σ(Λ_α) = Φ(x*) / (Φ(x*) + M_α)`, where M_α is the order-α power mean of Φ under π:
- M₀ is the geometric mean;
- M₁ = Z;
- M∞ = max.

So `CS = Φ/M∞` and `σ(Λ₁) = Φ/(Φ+Z)`. LCS differs from σ(Λ₁) only by the factor `(1−π)/(1−P)`, which is ≈1 when P(x*) is small. The identity was checked numerically: maximum error 6e-16 on 4000 random graphs.

**Properties to state and prove** (appendix proposition, clause list):
1. Range (0,1), and ½ on the empty graph.
2. R1, R2 and strict monotonicity carry over, because σ is strictly increasing. Every rank-, sign- or Spearman-based CES result therefore equals the Λ₀ result.
3. CES ≥ σ(Λ₁), from Λ₀ ≥ Λ₁ (since Λ₀ − Λ₁ = KL ≥ 0).
4. **Do not claim** CES ≥ LCS. It fails in 149 of 4000 random graphs, with gaps up to 0.064, all on small graphs. State the failure explicitly in a footnote or remark.
5. Not additive over disjoint graphs (LCS isn't either). Additivity stays a property of Λ₀ in nats, and the text should say so where it is used.
6. Confident priors: Λ₀ → 0, so CES → ½ (not 0).
7. Saturation: for |Λ₀| > ~37 nats, CES is 1 or 0 in float64. All decisions are therefore computed on Λ₀ (the log-odds); see §3.

**Soft verdicts.** Use `CES_soft = σ(E_η Λ₀)`. This parallels the LCS surrogate `S_soft = σ(E_η Λ)` already used in supp_framework §soft and in tab:priors. It stays linear time, and its sign equals the sign of the existing E_η[Λ₀] rows. It is not E_η[CES]; say so in the same sentence the supplement already uses for the LCS surrogate.

**Naming.**
- New macro `\CES` = `\mathrm{CES}`. No collision: preamble has only `\LCS`, `\CS` and `\Llin`.
- Prose: "clause evidence score (CES)" for the [0,1] score; "clause evidence Λ₀ = `\Llin`" for the family member in nats.
- Keep `\Llin` for all theory.

## 2. What changes, by class

The inventory was made by an Explore agent on 12-30 over 20 files, with about 140 report lines.

| Class | Count | Meaning | Action |
|---|---|---|---|
| T | 31 | theory or definition of Λ₀ | keep in nats; add CES where a score is named; fix the linear-scale claims in §2.5 |
| P | 45 | prose naming the score | rename to CES where the reported score is meant |
| N-rank | 63 | rel-tie (1e-10), exact (1e-9), Spearman, partial ρ, AUC, strict agreement, TOST | **values unchanged**; rename the row or column label to CES |
| N-thr | 24 | τ = 0.01 *nats* | **recompute at τ = 0.01 on the CES scale** (same τ as CS and LCS); new macros |
| N-val | 20 | printed values in nats | per item (§2.4): CES value, or CES with Λ₀ in parentheses |
| N-unclear | 1 | supp_locobench:748, equal increments under premise doubt | keep as a statement about Λ₀ increments; add "so CES ranks them alike" |

### 2.1 N-rank: no value changes, verify anyway

Regenerate each generator with a `--member ces` path that decides on Λ₀, and diff the macros. They must be byte-identical. The generators are:
- arr_review9_consistency (`\rq…Cl…`);
- arr_cs_locobench_supp (`\cslo…Lin…` rel-tie);
- arr_review8_family;
- arr_review10_cs;
- arr_review7;
- arr_review8_judges;
- arr_decomp (ρ);
- arr_z_stress;
- arr_priors;
- arr_phaseb noise;
- run_claim_verifier;
- arr_appendix_ext (Ex, rank);
- ext_eval;
- asap_lcs;
- arg_paper;
- arr_review8_stats;
- arr_review10_human;
- coherence_study_results.

One caveat: the rel-tie of 1e-10 is applied to Λ₀, not to CES, so saturation cannot turn a decision into a tie. The paper states this once, in a caption of tab:cs-arms and in the τ definition in supp_framework:37.

Hard-coded tables need only their header or label changed, with no number changes:
- tab_miner_scores, tab_miner_equivalence, tab_weight_sensitivity and tab_judge_comparison (rise/fall columns);
- tab_human, tab_supp_human_{types,b};
- tab_argq_{webis,touche}.

### 2.2 N-thr: SUPERSEDED by D5 (τ stays on Λ₀; relabel only, no new macros)

The table below is kept for the inventory of citation sites only: change the labels and captions to CES, with “τ on its log-odds Λ₀”, and keep the numbers.


| Generator | Macros (new name pattern) | Where cited |
|---|---|---|
| arr_review9_consistency | `\rq<Arm>CesKeptTol` (+RiseTol) | tab:cs-arms τ column, appendix_locobench:138-155 |
| arr_cs_locobench_supp | `\cslo<Arm>CesA?{InvTolPct,IncTol}` | tab:ladders, tab:bytype |
| arr_optb_eqa_eval | `\rb…Ces{Fall,Rise}` | tab:eqa-verdict, appendix_choose, appendix_external:344 |
| arr_eqa_fr2_eval | `\fqD*HardCe*`, `\fqBd…Ce…` | tab:eqa-verdict, tab:eqa-cells, App. C.6 prose |
| arr_review9_natural | `\rnCes{Cd,Cp}FoundFallPct`, `\rnCesCpCtlRisePct` | appendix_external:167, appendix_choose |
| arr_review8_contra | `\rc…CesFallPct` | tab:contra-base |
| arr_appendix_ext | `\ae…CesTau…`, `\ae…CesTauDec…` | tab:pipeline, tab:ext-contradoc, tab:ext-chatprotect |
| arr_cs_cl_natural | `\orm…InvCe…` | sec_external:59 (main), tab:ext-order, tab:ext-order-matched |
| incompat_cs_numbers | `\imCe…` | supp_incompatibility:100-118, fig_incompatibility_sensitivity |
| arr_judge_comparison_table | Inv_τ column (hard-coded 100.0 / 52.0) | tab:baselines |

Figures with a dark τ part:
- fig:ladders (arr_review9_fig_ladders, member "L0");
- fig:ladders-miners and fig:ladders-sweep (arr_ladders_miners_figure, key "cl").

Redraw them with the τ applied to CES.

**Rule:** add the CES macros next to the old ones; do not edit or delete the old nats-τ macros. Then switch the citations. Old macros stay defined but uncited, so a rollback is a citation swap. Before and after, diff every non-CES macro file. Only new lines may appear.

**Main text impact:**
- sec_external:59 gets new invariance numbers.
- §4.1 decisions (sec_locobench:62-65, 95) are rel-tie, so they do not change.
- The clause in §4.2 cites only CS, so it does not change.
- Fig. 1 is covered in §2.4.

### 2.3 Expected direction (what to watch)

The ExpertQA preview at τ = 0.01 (fall/rise %, Λ₀ nats → CES → LCS):
- dfalse with expert verdicts: 98.2/1.8 → 96.3/0.9 → 93.6/0.9.
- dtrue with expert verdicts: 29.4/69.7 → 22.9/65.1 → 23.9/66.1.

CES moves toward LCS, because τ on (0,1) is looser than 0.01 nats around the median CES of 0.70. Any sentence of the form "clause evidence is stricter at τ" or "read in nats, its τ column is stricter" (appendix_locobench:337-338) is then obsolete. Rewrite those sentences after the numbers are in.

### 2.4 N-val: per item

| Item | Decision |
|---|---|
| Fig. 1 `\vaACl`, `\vaBCl` (voyager-pair.tex:135,138) and caption 149-150 | **DONE 12-30:** `\vaACes`=0.891, `\vaBCes`=0.109 (3 decimals like CS/LCS, from arr_variants.py); caption names CES as the logistic of Λ^cl and refs Defs. def:cs–def:ces |
| tab:family-summary `\exZeroSat`/`\exZeroVio` | CES, with Λ₀ in a footnote if the text uses the nats gap |
| `\rgClSup` (support credit w/4), "unbounded both sides" (appendix_family:199-200) | keep as Λ₀ in nats; the sentence is about the member's anatomy; add "CES = σ of it" |
| copies 0.576/1.151/1.727 (appendix_family:270-273), `\vaCopyCl*` (supp_framework:1020-1023, 1124-1125) | keep Λ₀ (linear growth is the point) and add the CES values (they grow with saturation) |
| tab:confident, soft-η table, tab:var-examples (supp_framework) | add a CES column or row; keep the Λ₀ rows, since these tables exhibit identities in nats |
| `\alExLin*` (supp_locobench:392) | CES |
| `\dcBand*`, `\dcEx*DLin`, fig:decomp (b) (linear-fit residuals in nats) | keep Λ₀: the decomposition is of the member, not the score |
| `\orm…MeanClGpt` (mean \|Δ\|) and `\orm…IccClGpt` (ICC on raw values) | recompute on CES, so they are comparable with the CS and LCS columns of tab:ext-order-matched |
| `\aeCdClAllLin…`, `\aeCpCl…Lin…` (per-cluster mean change: only its sign is reported) | recompute on CES; signs can differ, because the mean of σ is not σ of the mean |
| supp_framework:477-480 hard-coded 0.35 vs 0.58 | add the CES values |

### 2.5 Linear-scale claims to fix (T items)

- Prop. clause (iv), additivity: restrict to Λ₀ and add "CES is not additive".
- tab:which (appendix_family:615): change the `\Llin` column to a CES column:
  - range (0,1);
  - ½ on the empty graph;
  - "→ ½ under confident priors";
  - "not additive".

  Keep one row "Λ₀: additive, unbounded".
- "β only rescales" clause evidence (appendix_family:204, appendix_locobench:356, supp_locobench:768-771). This becomes "β rescales Λ₀, so it changes no CES ranking or sign decision but moves CES values and τ-decisions". Check that the τ-decision claim at supp_locobench:768-775 still holds, or report the counts.
- "Λ and `\Llin` in nats are not compressed" (supp_locobench:420): restate for Λ₀; CES is compressed like LCS.
- sec_end:54, "clause evidence counts each copy in full": true of Λ₀. For CES, write "each copy adds the same evidence in log-odds".

## 3. Implementation

1. **Shared helper.** Add `ces_from_l0(l0)` and `ces_decide(l0_a, l0_b, tau)` in one module (`scripts/arr_common_scores.py`, or next to the existing LCS helper if there is one; check first).
   - Sign decisions compare Λ₀ with the existing rel-tie.
   - τ decisions compare |CES_b − CES_a| ≥ τ, where CES is computed with `scipy.special.expit`.
   - Unit tests:
     - the identity σ(Λ_α) = Φ/(Φ+M_α) on random graphs;
     - CES ≥ σ(Λ₁);
     - ½ on the empty graph;
     - sign agreement with Λ₀.
2. **Saturation check (first, before any paper edits).**
   - For every corpus (LoCoBench gold and the 5 mined arms, ExpertQA, ContraDoc/ChatProtect, SummEval, ASAP, ArgQ, the human study), report:
     - the median and 10–90% range of Λ₀;
     - the share with CES > 0.99 or < 0.01.
   - Concern: LoCoBench gold graphs may sit at large Λ₀, where τ on CES makes many pairs ties, so KeptTol goes up and RiseTol goes down.
   - If a corpus has more than 20% saturated, add one sentence and keep the Λ₀ τ-numbers in the supplement as a robustness row.
   - Write the results to `results/ces/saturation.json` and macros `\cesSat…`.
3. **Generators.** Under D5, no τ or rank macros change. Add only the §2.4 CES value macros (new lines; the old macros stay), and run a check that the rank and sign numbers are byte-identical.
   - Gate: `git diff` on the numbers_*.tex files shows only added lines.
4. **Figures.** Under D5, relabel the legends from “Λ^cl” to “CES” in every figure; no redraw of the τ parts is needed.
5. **Paper text.**
   - **§3 (sec_framework:266-273):** after eq:llin add "We report it on (0,1) as:" and a Definition (`def:ces`), `CES(R) = σ(Λ₀(R))`. Add one sentence giving the two-world reading and "½ for R = ∅, strictly increasing in Λ₀, CES ≥ σ(Λ₁)", parallel to the sentence after Def. LCS.
   - **Intro, §4, §5, Limitations:** rename per P/N-rank. Use the new sec_external:59 numbers.
   - **Appendix family:**
     - New proposition (`prop:ces`) with clauses 1–6 of §1 and proofs. The power-mean identity is the main new lemma (`lem:powermean`). It also gives CS and σ(Λ₁) a single reading, so cite it after Def. CS too.
     - Add a remark with the CES ≥ LCS counterexample: the smallest graph found, with values.
     - Apply the fixes in §2.5.
   - **Appendix external/locobench/choose/human:**
     - swap the citations to CES macros;
     - change the captions "τ on `\Llin`'s own scale (nats)" to "τ = 0.01 on every score";
     - rewrite the obsolete "stricter in nats" sentences.
   - **Supplement:**
     - tab:notation: add CES;
     - τ definition (supp_framework:37): one τ for all three scores; the human study's 0.04-nat variant is uncited, so drop that mention;
     - soft section: add `σ(E_ηΛ₀)` next to `σ(E_ηΛ)`;
     - tab:score-choice row: CES;
     - apply the §2.4 items.
6. **Build and check.**
   - Run build.sh, copy main.pdf and supplement.pdf into the paper dir, and grep the log for undefined refs and macros.
   - Check xr labels: `def:ces`, `prop:ces` and `lem:powermean` are defined in main, so the supplement can reference them.
7. **Update memory** (arr-coherence-paper): CES = σ(Λ₀) is the reported clause-evidence score.

## 4. Open decisions (defaults chosen; flag to the user)

- **D1. Soft CES.** Default `σ(E_ηΛ₀)`, which parallels the LCS surrogate. The alternative is E_η[CES], which parallels E_η[CS] but needs Monte Carlo.
- **D2. Old nats-τ numbers.** Default: drop them from the paper and keep the macros defined. They return as a supplement robustness row only if the saturation check fires.
- **D3. Fig. 1.** Default: show CES only.
- **D4. Name.** Default: "clause evidence score (CES)" (renamed from CE, user 12-30), with Λ₀ remaining "clause evidence".
- **D5. τ scale (user, 12-30).** First decided as τ on Λ₀, then **REVERSED the same day: τ is applied on the CES (0,1) scale, like CS and LCS**. Signs and relative ties are taken on Λ₀ (identical by monotonicity). All Cl/Lin τ macros were regenerated; saturation is reported in App. app:ces-sat and supp tab:ces-tau (scripts/arr_ces_saturation_locobench.py).
## 5. Effort

- Generators (~10 N-thr scripts and ~18 rank checks): about 1 day, mostly rerun time. No paid model calls: all scores derive from stored graphs and verdicts.
- Text: about 140 touch points across 20 files, half of them label-only.
- New appendix proposition with proofs: about half a day.
