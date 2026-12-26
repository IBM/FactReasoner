# Review-8 execution plan (2026-12-26)

The user approved Tiers 0, 1 and 2 of `REVIEW_20261226.md`, with the paper reframed as a
**family of monotone scores** ("if it is better": it is, see below). The pre-edit state is git tag
`coherence-pre-review8`.

## Framing decision: the family Λ_α

For a fixed x\*, let Φ_R = Π_r ψ_r and ρ_R(x) = Φ_R(x)/Φ_R(x\*), the relative penalty of world x.
- R2 ⇔ S depends on R only through ρ_R.
- Semantic order: R′ ⪰ R iff ρ_{R′} ≤ ρ_R pointwise. It contains Def. 4 (the edit order) and is
  invariant under R2-equivalence. R1 is stated for this order.
- Family: Λ_α(R) = −(1/α) log E_π[ρ_R^α] for α > 0, with Λ_0 = −E_π[log ρ_R] = Λ^cl (clause evidence)
  and Λ_1 = Λ (so LCS = its [0,1] reading). Also Λ_∞ = −(C(x\*) − U(R)), the excess violation over
  the best world.
- Properties:
  - Every Λ_α (α ∈ [0,∞)) satisfies strict R1 in the semantic order, R2, normalization (∅ ↦ 0) and
    additivity over disjoint claim sets.
  - Λ_α = Λ(R^(α))/α, with tempered weights p ↦ 1−(1−p)^α.
  - Λ_α is nonincreasing in α.
  - Λ_α is bounded above by −log π(x\*)/α iff α > 0, i.e. it saturates; α = 0 is additive and
    linear-time.
  - Remark: Λ_α is the entropic certainty equivalent of the log-penalty gap. Additivity over
    independent parts characterizes the exponential family among certainty equivalents
    (Pfanzagl 1959; Gerber 1974; verify the refs).
- Names: LCS = α=1 member (bounded readout), clause evidence = α=0. Σ± and Λ^⊥ are
  R1-only approximations (appendix). LoCoBench "families" stay; the score family is the "score
  family"/"family of scores".
- Intrinsic inconsistency U(R) = min_x Σ_{r violated by x} w_r: truth-independent, and 0 iff the
  relation set is jointly satisfiable. It is reported beside the score (fixes T3).
- Premise-gated variant (diagnostic for T4): a support earns credit only if its source claim is
  true at x\*; conflicts are always charged. Scored on existing graphs.

## Work items and owners

| # | Item | Owner | Status |
|---|---|---|---|
| T0.1 | Fit 8 pages | me (last) | done: main 8 pp (Conclusion ends p. 8), 0 undefined refs, no overfull boxes |
| T0.2 | Rebuild supplement; SD rewrite check; "Figure 5" refs | me | done: supplement rebuilt (62 pp) |
| T0.3 | Fig. 2 / Fig. 6 labels; ladder-vs-pair footnote | me | done for Fig. 2 (labels, E6 row); Fig. 6 labels not revisited |
| T0.4 | Overlap statement; trim judge sweep | me | done: overlap statement in §3.1; judge sweep kept in the appendix |
| T0.5 | Typos, test ids, repo path, atomizer wording, tie rule, F1 labels, 54% | me | done |
| T0.6 | Proof patches | me | done (appendix_framework, appendix_props, appendix_proofs) |
| T1.7–8 | Family framing, semantic order, theorems | me | done: Def. 4 semantic order, Def. 5 family, Thm 1, Prop. anatomy |
| T1.9 | U(R) proposition + reporting | me + agent D | done: prop:blind; U reported (zero on gold/graph-level; ≤1.8% of pairwise graphs) |
| T1.10 | Premise-gated variant + false-premise symmetry proposition | me + agent D | done: prop:falseprem (App. A.6), randomized check numbers_r8_gate.tex, Limitations statement |
| T1.11 | Verdict-flip bound | me (+ check by D) | done: cor:flip |
| T1.12 | Claim-count dependence (Λ-based cross-text check) | agent E | done: §3.2 + App. C.2 'Claim count' |
| T1.13 | Honest framing (count rows, e2e verdicts, all-true caveat) | me | done: all-true caveat, signed count rows, verifier result in §3.1 |
| T1.14 | Tie-robust metrics | agent A | done: App. B.5 tab:tie-robust |
| T1.15 | Planned-test table with Holm; dev families; question-cluster bootstrap | agent E | done: tab:planned (Holm), pilot-split statement, question-cluster bootstrap sentence |
| T1.16 | Human τ-tie agreement; accounting; reconcile with LoCoBench study | agent E + me | done: tab:human-family, accounting (360 judgments), companion-study paragraph, preregistration wording |
| T1.17 | Presentation (Table 1 in main, H1–H4, glossary, fonts, related work) | me | done: compact Table 1 (tab:compile) in §2.2, world names unified, Limitations scope-only; fonts/colours by agent F |
| T2.18 | Fine-scale verdict-aware judge | agent A | done: E6 0–100 reused; equal-call construct-prompt 0–100 and 5-run 1–5 judges (8,344 paid calls), tab:tie-robust + §3.1 sentence |
| T2.19 | Contradiction baselines (ContraDoc, ChatProtect) | agent B | done: Fig. 3a + tab:contra-base (2,440 paid calls) |
| T2.20 | Family / gated / U on existing graphs and human items | agent D | done: tab:family |
| T2.21 | Mining stability (k, temperature) | agent C | done: App. B.4 tab:stability + Limitations sentence (2,880 paid GPT-6 calls); follow-up 12-26 (about 15,600 calls): GPT-6 K=20 increases, full-split K=5/10 invariances, ContraDoc K=5/10/20 re-mining and permutation rows; supp. "untested" sentence replaced |

Macro files written by the agents: `numbers_r8_judges.tex`, `numbers_r8_contra.tex`,
`numbers_r8_stab.tex`, `numbers_r8_family.tex`, `numbers_r8_stats.tex`.
