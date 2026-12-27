# Reframing: a scoring framework with three members, evaluated side by side

Status: design for review (2026-12-27). Nothing in the paper has changed yet.

## 1. The story

The paper currently presents one family of scores, makes CS (α→∞) the "primary" score, and keeps
LCS (α=1) beside it. The new story has no primary score.

- **The framework.** There is one family Λ_α. Every member is the same violation cost C_R(x*) plus
  a support term K_α that ignores the verdicts. α sets how much support counts.
- **Three anchor members, named and evaluated everywhere:**
  - clause evidence Λ^cl (α=0) gives every support full credit;
  - LCS (α=1) gives diminishing credit;
  - CS (α→∞) gives none.
- **The empirical question.** Since the violation term is shared, the evaluation asks: *what does
  crediting support buy, and what does it cost?*
- **The answer has two regimes:**
  - The **shared violation term** does the work everywhere it matters for consistency:
    conflict-removing increases, inserted contradictions, false derivations under expert verdicts,
    and the sign rule in the human study.
  - The **support term** buys two things: rises on support-only increases, and tracking essay
    quality (though no better than a relation count). It costs three: about half of LoCoBench's
    invariances, rises on consistent insertions, and disagreement with annotators.
  - Λ^cl and LCS are nearly indistinguishable on every test. The ordering among support-crediting
    members matters less than whether support is credited at all.
- **The takeaway is a "choosing α" guide, not a winner.** CS for consistency checking in
  factuality pipelines; LCS where support should count; Λ^cl as LCS's linear-time approximation.

The registered hypotheses stay registered for LCS, and the paper keeps saying so. In the new
framing that is a finding rather than a post-hoc switch: the study tested whether annotators credit
support, and they don't.

## 2. Checks done for this design

**Λ^cl's 78% human agreement (vs. 58% for LCS) is real but narrow.** Per-type agreement on gold
graphs (strict rule, `results/arr2027_review10/human.json`):

| type | Λ∞ (CS) | Λ1 (LCS) | Λ0 (cl) |
|---|---|---|---|
| H1 repetition | 97 | 47 | 97 |
| H2 premise | 97 | 47 | 97 |
| H3 padding | 88 | 38 | 38 |
| H4 sign_derive | 100 | 100 | 100 |
| H5 selfcon | 79 | 57 | 57 |
| chain | 81 | 56 | 56 |
| valid | 83 | 33 | 33 |
| nonseq | 71 | 36 | 36 |
| ff_derive | 70 | 20 | 20 |

- On H1 and H2, Λ^cl ties like CS. It has no diminishing returns and no premise discount, which
  are exactly what those items test.
- On every type that adds support, Λ^cl and LCS agree identically.
- So Λ^cl's advantage is an artifact of what H1 and H2 target. The text must say so.

**Coverage of Λ^cl.** The numbers already exist for:
- LoCoBench, every arm (`\rq…Cl…`);
- ContraDoc and ChatProtect, as counts (`\aeCd/Cp…Lin…`);
- SummEval (`\extSeLinRhoCohGpt`);
- ASAP (`\asapParLinAsserted`);
- the human study (`\rtHsMeanHypLinStrict`, `\hsBRhoLinV`).

**Missing:** the ExpertQA inserted-derivation test, and percentages for ContraDoc/ChatProtect on
the same footing as the `\rn…` CS/LCS macros.

## 3. Computations (offline, no LLM calls)

| # | Script | Adds |
|---|---|---|
| C1 | `scripts/arr_review9_natural.py` | Λ^cl rows next to CS/LCS: `\rnLinCd{All,Found,Missed}{Fall,Rise,…}Pct`, `\rnLinCp…`, `\rnLinCpCtlRisePct` |
| C2 | `scripts/arr_review9_expertqa.py` | Λ^cl at the expert verdicts, all-true and pipeline: `\rbDf/DtExpClFall`, `\rbDf/DtPipeClFall` |
| C3 | `scripts/arr_review10_human.py` | Mean agreement over the support-adding types (padding, chain, valid, nonseq, ff_derive), per member: `\rhSuppTypes{Linf,Lcs,Lin}`; currently about 79 / 37 / 37 |

If C1 or C2 show Λ^cl diverging from LCS, the sentence "behaves like LCS on every test here" in
the guide must change.

## 4. Main-text changes (drafts)

### 4.1 Abstract (replaces the current one; ~215 words, down from ~260)

> Claim-level factuality metrics cannot distinguish responses with identical claims and truth
> values but different logical relations. We formalize *logical coherence* as agreement between the
> relations a response draws among its claims and the truth values a factuality pipeline commits
> to. Modelling relations as weighted constraints in a Markov random field, we order relation
> graphs by coherence and derive a one-parameter family of monotone scores. Each member charges the
> committed world's weighted violations and adds a support term that ignores the truth values; the
> parameter sets how much support counts, from full credit (clause evidence) through the weight of
> evidence (the Logical Coherence Score, LCS) to none (the Consistency Score, CS). We evaluate the
> three side by side. Every member penalizes violations alike: given gold claims and verdicts, with
> GPT-6-extracted relations, all rise on \rqGraphGptCsViolRise% of the LoCoBench improvements that
> remove a conflict, and on natural text they fall on inserted contradictions the extractor finds
> and, with expert verdicts, on inserted false derivations. Crediting support lets LCS and clause
> evidence rise on improvements that only add support and track essay quality, no better than a
> relation count, but they keep about half of LoCoBench's invariances against \rqGraphGptCsKept% for
> CS (\rqFineGptFiveKept–\rqFairAbsKept% for GPT-6 judges) and rise on consistent insertions.
> Annotators penalize deriving a falsehood from a truth but do not credit added support: CS agrees
> with their majorities on \rtHsMeanHypLinfStrict% (exploratory), LCS, the subject of our
> registered hypotheses, on \rtHsMeanHypLcsStrict%.

### 4.2 Introduction, end of the modelling paragraph (`sec_intro.tex`)

The current text ends with "…The Consistency Score (CS) credits none; the LCS … credits it with
diminishing returns. Our registered hypotheses were stated for LCS; … we made CS the primary
score." Replace those sentences with:

> Three members anchor the family: *clause evidence* credits every support in full, the *Logical
> Coherence Score* (LCS), the weight of evidence \citep{good1950} for the committed world, credits
> it with diminishing returns, and the *Consistency Score* (CS) credits none. Rather than choose
> one in advance, we evaluate the three side by side and ask what crediting support buys and costs
> (\S\ref{sec:choose}).

### 4.3 Contributions

The first bullet is unchanged. The second is replaced by two:

> **Evaluations that separate the two terms** (\S\ref{sec:eval}). The shared violation term does
> the work: on LoCoBench, a synthetic benchmark with prescribed coherence improvements and
> invariances, all three members with GPT-6 relations rise on \rqGraphGptCsViolRise% of the
> improvements that remove a conflict, given gold claims and verdicts, and on natural text they
> fall on inserted contradictions and false derivations. The support term trades stability for
> coverage: LCS and clause evidence also rise on improvements that only add support and track essay
> quality, but keep \rqGraphGptLcsKept% of the invariances against \rqGraphGptCsKept% for CS (GPT-6
> judges that see the verdicts: at most \rqFairAbsKept%), and annotators do not credit it. An
> unweighted conflict count matches CS, so the gain over judges comes from making relations
> explicit.
>
> **Guidance for choosing the member** (\S\ref{sec:choose}), tied to whether support among claims
> should count.

### 4.4 §2.6 A Family of Monotone Scores (`sec_framework.tex`)

- Change the Table 1 caption to: "**Three members of the family**, evaluated side by side in
  §3…".
- Keep the order of the paragraphs (α→∞, α=1, α=0). Each paragraph opens with the name the paper
  uses from then on: "**α→∞: the Consistency Score**", "**α=1: the Logical Coherence Score**",
  "**α=0: clause evidence**".
- Add one closing sentence: "We report all three; Λ^⊥ and S_sum serve as comparisons
  (App. …)."
- No theory changes.

### 4.5 §3 Empirical Evaluation

**Overview sentence (`sec_eval.tex`):**

> We test the three members side by side on LoCoBench (§3.1), natural text (§3.2) and human
> judgments (§3.3), and summarize what crediting support buys and costs (§3.4).

**§3.1 LoCoBench:**
- *Gold and mined graphs.* Open with the shared term: "On gold graphs every member rises on every
  conflict-removing increase and keeps every invariance; CS ties on the support-only increases,
  which LCS and clause evidence rise on, as Theorem 1 guarantees." The mined-graph CS sentence
  stays. The LCS sentence becomes "LCS and clause evidence also rise on 93.3% and 95.8% of the
  support-only increases, but keep only 51.7% and 52.0% of the invariances…".
- *The family and counts.* Shorten. The α-sweep sentence stays. Λ^⊥/S_sum get only an appendix
  pointer.
- *Baselines and judges.* In "Averaging the two rates…", add clause evidence (\rqGraphGptClJointViol).
  Replace "This split is ours, made after the first results" (no change) and its follow-up with:
  "…over all declared increases the three members are level (74.5, 74.4, 75.1) and below the
  signed count".

**§3.2 Natural text:**
- *Contradictions.* After the LCS figures, add "(clause evidence: …, from C1)". For consistent
  insertions: "where LCS and clause evidence rise on 62% and …% because the sentence adds
  support".
- *Discourse.* Add Λ^cl (−0.03) to "neither score does" → "no member does".
- *Essays.* Add "clause evidence +0.49" next to LCS +0.50.
- *ExpertQA.* Add the member figures from C2: "every member falls on …".

**§3.3 Human study:**
- *Design.* Unchanged. It still says that every edit makes LCS prefer one version, and that
  H1–H5 were registered on LCS.
- *Added support is not credited.* Replace the closing sentence (the five agreement figures) with:

  > In the terms of Proposition~\ref{prop:anatomy}, annotators respond to the violation cost
  > C_R(x*), not to the support term K_α. Averaged over the types of H1–H5 (an exploratory
  > analysis), CS, which keeps only the former, agrees with the item majorities on 92%, factual
  > precision on 82%, the pairwise judge on 76%, clause evidence on 78% and LCS on 58%. Clause
  > evidence gains over LCS only on H1 and H2, whose edits test the diminishing returns and premise
  > discount it lacks; on the edits that add support both agree on \rhSuppTypesLcs% and CS on
  > \rhSuppTypesLinf%.

- *Fig. 4 caption.* "…not the credit that LCS and clause evidence give added support."

### 4.6 New §3.4 Choosing a Member (`\label{sec:choose}`), with Table 5

Column-width table (footnotesize). † = new macro from C1–C3; numbers are GPT-6 graphs unless
noted.

| | CS (α→∞) | LCS (α=1) | Λ^cl (α=0) |
|---|---|---|---|
| *Violations (shared)* | | | |
| LoCoBench: conflict-removing increases, rise | 100 | 100 | 100 |
| ContraDoc: found contradictions, fall | 98 | †C1 | †C1 |
| ExpertQA: false derivations at expert verdicts, fall | 90 | †C2 | †C2 |
| Annotators: derived falsehood worse (H4) | 100 | 100 | 100 |
| *Support* | | | |
| LoCoBench: support-only increases, rise | 1 | 93 | 96 |
| ASAP: partial ρ beyond length (relation count +.44) | .00 | .50 | .49 |
| *Costs of support* | | | |
| LoCoBench: invariances kept (judges 3–43) | 93 | 52 | 52 |
| ChatProtect: consistent insertions, rise | 0 | 62 | †C1 |
| Annotators: support-adding types | †79 | †37 | †37 |
| Annotators: H1–H5 mean (exploratory) | 92 | 58 | 78 |
| *Requires* | | | |
| | no prior; closed form if U=0 | prior, partition function | prior, linear time |

Paragraph after the table:

> \paragraph{Choosing α.} The members differ only in their support term, so the choice is one of
> construct, not of accuracy: over all declared LoCoBench increases and invariances the three are
> level. Where coherence means consistency with verified claims, as in a factuality pipeline, CS is
> the most stable member and the closest to our annotators, and needs neither priors nor a
> partition function; report U(R) beside it, since no member sees intrinsic inconsistency. Where
> support among claims should count, as for essay or argument quality, LCS credits it with
> diminishing returns at the price of re-extraction noise; report its support term K_1 separately,
> and expect no more than a relation count delivers. Clause evidence behaves like LCS on every test
> here in linear time, but credits each restatement in full. Report factual precision beside any
> member.

### 4.7 Conclusion (`sec_end.tex`)

> We formalized logical coherence as agreement between a response's claim relations and the truth
> values a factuality pipeline commits to, and derived a family of monotone scores, each a
> violation cost plus a verdict-free support term weighted by one parameter. Evaluated side by
> side, the members share their strength: the violation cost catches conflicts with the truth
> values on synthetic and natural text, and annotators respond to it. They differ in support:
> crediting it lets LCS and clause evidence reward added inferences and track essay quality, but
> makes them sensitive to re-extraction and redundancy; CS, which drops it, is the most stable
> member and the closest to annotators, and a conflict count matches it. The choice of member is a
> choice of construct, which §3.4 ties to the use.

### 4.8 Limitations

Replace "We made CS primary after an exploratory analysis… (App. split)" with:

> Our human-study hypotheses were registered for LCS; the agreement figures for CS and clause
> evidence are exploratory, under a brief that asks for "about equal" when relations fit the truth
> values equally well. CS's advantage lies in stability and agreement, not in accuracy on
> increases: by design it ties on support-only ones, and over all declared increases the three
> members are level (App. split).

## 5. Figures

- **Fig. 2 (`scripts/arr_review9_fig_ladders.py`).** It already has CS, LCS and Λ^cl. Rename the
  group headers:
  - "Our score: CS at the verdict world" → "CS (α→∞): no credit for support";
  - "Members that credit support, GPT-6 graphs" → "LCS (α=1) and clause evidence (α=0): credit
    for support, GPT-6 graphs".

  Blue stays CS and green stays the support-crediting members, so colour encodes the regime.
- **Fig. 3 (`scripts/arr_natural_figure.py`).** Relabel only. Λ^cl goes in Table 5 rather than
  adding rows, to save height.
- **Fig. 4.** Caption only (§4.5).

## 6. Appendix and supplement wording

- `appendix_family.tex` (App. which, ~l.692): replace "We therefore make CS the primary score…"
  with a pointer to §3.4, keeping the reasons as properties of CS. Keep the "use LCS (or Λ^cl)
  where support should count" guidance and align it with §3.4.
- `appendix_locobench.tex` ~l.489: drop "together with the choice of CS as the primary score".
- `supp_framework.tex` l.541 "(CS is primary)" and l.1171 "The primary score" → neutral wording.
- `preamble.tex` l.148: comment only.
- Unrelated uses of "primary" stay ("primary ladder", "primary annotator set", "primary
  analysis").

## 7. Page budget

- The main text must still end the Conclusion on p.8.
- New: about 18 table lines plus the guide paragraph (~9 lines) plus the §3.4 heading.
- Offsets:
  - shorter abstract (~4 lines);
  - "The family and counts" trim (~3);
  - the Λ^⊥/S_sum sentence out of §2.6 (~2);
  - Conclusion (~1);
  - folding the per-member numbers in §3.2 into Table 5 rather than prose (~3–4).
- If still over: shorten "Instructions and reliability" in §3.3.

## 8. Order of work

1. Run C1–C3 and regenerate the macros.
2. Confirm that "Λ^cl behaves like LCS" holds on ContraDoc/ChatProtect/ExpertQA.
3. Make the text edits in §4 and §6, and relabel the figures (§5).
4. Build with `build.sh`: 0 undefined refs; check the p.8 limit; grep for leftover "primary".
5. Show the diff before committing.

## 9. Implementation notes (2026-12-27)

Done as designed, with these deviations:

- **C1–C3.** Computed. Clause evidence got its own bootstrap RNG in both natural-text scripts, so
  every existing macro and JSON interval is byte-identical.
  - ExpertQA, falls on false / true derivations (CS / LCS / Λ^cl): 90/6, 94/24, 98/29. The true-
    derivation row went into the costs part of the table.
  - Mean over the human study's support-adding types: 79 / 37 / 37.
- **Table (`sec_choose.tex`, Table 3 in the build).** Compacted to fit a column:
  - arrows ↑/↓ for rises/falls, and the α values moved to the caption;
  - the "Requires" rows moved into the guide paragraph.
- **Prose.** The per-member numbers for clause evidence in §3.2–3.3 point to the table rather than
  repeating it. The human-study sentence on H1/H2 stays.
- **Fig. 3 (natural text) moved to App. K.** The new material cost about 45 lines on top of a full
  p.8. Fig. 3 is full width (about 54 column lines), and its key numbers are now in Table 3 or
  quoted in §3.2. References to `fig:natural` still resolve.
- **Contributions.** Merged into two bullets. **Conclusion:** shortened.
- **Result.** main 43 pp, supplement 62 pp, 0 undefined refs. The Conclusion ends on p.8. The
  abstract is about 256 rendered words.

## 10. CS and clause evidence in the appendix and supplement tables (2026-12-27)

All values were computed offline; no model calls. 18,020 pre-existing macros are unchanged
(checked against HEAD) and 677 are new.

**New scripts and macro files:**
- `scripts/arr_cs_locobench_supp.py` → `numbers_cs_loco.tex` (`\cslo…`): tab:ladders, tab:bytype.
- `scripts/arr_cs_cl_natural.py` → `numbers_cs_natural.tex` (`\orm…`): tab:ext-order.
- `scripts/arr_cs_argq.py` → `results/ext/{webis_w4,touche_tall}/eval_cs.json`, read by `arg_paper.py`.

**Extended scripts (additions only):**
- `arr_variants.py`
- `arr_review_followup.py`, with new modes `--time-cs` and `--weight-family`
- `arr_appendix_ext.py`
- `arr_review8_contra.py`
- `asap_lcs.py`
- `arg_paper.py`
- `arr_priors.py`
- `arr_phaseb.py`
- `arr_review9_consistency.py`
- `arr_review10_cs.py`
- `arr_slot3_figures.py --only dominance`
- `arr_ladders_miners_figure.py`
- `arr_miner_comparison_tables.py`
- `arr_judge_comparison_table.py`
- `arr_natural_figure.py`

**Build.** main 43 pp; supplement 63 pp (was 62); 0 undefined refs. Pages 1–9 are unchanged.
