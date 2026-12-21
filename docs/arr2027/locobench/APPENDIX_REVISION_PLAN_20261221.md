# Appendix revision plan (2026-12-21)

Scope: `main.tex` appendix (A–L, now pp. 13–43, about 31 pages). The goal is a shorter
appendix that holds only what a main-text statement points to or needs, that names every
run the same way throughout, and that never points the reader to files, records or
analyses they cannot see.

Out of scope: **App. K (`appendix_human.tex`) is not touched** while the study is pending;
no new model calls; no changes to data, statistics or generated numbers. Main-text edits are
limited to the pointer fixes listed in §6.

## 1. Rules for the revision

1. **Keep test.** An item stays in the appendix only if a main-text sentence (incl.
   Limitations and figure/table captions) points to it, or if a kept item cannot be
   understood without it (definitions, designs). Everything else goes to the supplement
   (`supp:` label, no `\ref` from the paper) or is cut.
2. **Design next to results.** Each diagnostic appendix starts with a short design paragraph for
   its own subset (selection, size, calls) and then gives the results. App. E keeps only
   what is shared: measures, evaluator configurations, the run table and the common
   inference rules.
3. **State shared caveats once.** E.1 gets one "Inference" paragraph covering: intervals are
   question-cluster bootstrap, pointwise, conditional on saved outputs; family-balanced
   rates; Holm families; sign-flip tests; collapsed intervals are flagged with Wilson
   bounds; null differences are not equivalence; no family is replaced after scoring;
   missing outcomes are excluded, not imputed. After that, each result paragraph keeps at
   most one caveat, and only if it bears on the main-text claim.
4. **No pointers to unseen material.** No file names, paths, JSON/py names, "saved analysis",
   "numerical record", "released records", "archived", "frozen input manifest", "retained
   with". A result is either reported (with macros) or not mentioned. Released artifacts are
   described by content, in L.1 only.
5. **One name per run** (§3), used in text, captions, table rows and generated captions.
6. All numbers stay macros; generated tables are fixed in their generator, never by hand.

## 2. New outline (old → new, with the decision for each item)

| New | Content | Decision | Main-text anchor |
|---|---|---|---|
| (front) | Model Names box, `tab:model-ids` | keep as is | Fig. 4 caption, §5.2 |
| **A** The Logical Coherence Score | A.1 factor model, compile map, proof; A.2 truth labels and stance, Fig. `fig:worlds` | keep; tighten. A.2: replace "committed world" by the main text's terms (verdict / asserted world); cut repeated stance definitions already in §4.2 | §3, §4.2, §5.2 |
| **B** Worked Ladder (f009) | family f009 + three gold graphs | keep unchanged (user choice) | §4.1 |
| **C** Construction and Validation | gates figure, rejected-filler table, plan check, structure, deterministic checks, committee thresholds, admission, gold corrections, alternatives, repairs, agreement | keep; tighten: "Specification drift" to 2 sentences; "Structure" to 2 sentences; merge "Label and stance repairs" and "Gold corrections" lead-ins | §4.4, Limitations |
| **D** The Release | D.1 datasheet; D.2 composition (`fig:composition`, `tab:topics`) | keep; **cut `tab:senses`** (same data as Fig. `fig:composition`b; move exact counts into the figure caption or supplement data-format section); datasheet "Model calls" paragraph → one clause pointing to L.3 | §4.5 |
| **E** Evaluation Protocol | E.1 measures, ties, **inference rules (new, shared)**; E.2 evaluators and inputs (`tab:config`, sweep paragraph, relation-extraction paragraph from old E.3); E.3 runs and subsets (`tab:panels`, extended, §3) | **cut `tab:experiment-map`** (merged into `tab:panels` as a "Reported in" column); fold old E.3 (miner) into E.2; move old E.4 (baseline definitions) to F.1; **dissolve E.6–E.8**: each subset's design moves to the appendix that reports it; sweep request settings appear only in `tab:settings` (L.2), E.2 keeps parsing/coverage | §5.1, §5.2, `tab:config`, `tab:panels` |
| **F** Main Results and Equal Call Counts | F.1 surface baselines (definitions + results, labels `app:cues` and `app:cue-results`); F.2 equal-call comparison: design (old E.7 part), by-type table `tab:next-types`, token-use table `tab:next-resources` (label `app:budgets` kept) | **move `fig:next-budget`** (prefix-budget curves) to the supplement: no main-text statement uses them; keep the token sentence the Limitations cites. Post-hoc cue paragraph: see decision D1 | §5.3, §5.4 "Equal call counts", Limitations |
| **G** Stability | G.1 kept and separation in the equal-call comparison (`tab:stability-summary`); G.2 repeat subset: design (old E.8 part), $D$/$B$ definition, `fig:five-repeats`, `tab:repeat-summary` | **move `fig:score-movement`** (CDFs) to the supplement; cut the run-sensitivity paragraph to one sentence | §5.4 "Sources of instability" |
| **H** Evaluator Inputs | H.1 seven-model subset: design (old E.6, incl. one-sentence coverage), `tab:panel-results`, `fig:ex-resolution`, `fig:ex-information`; H.2 claim-order subset: design + `fig:claim-order`; H.3 rating prompts: design + `fig:rating-prompts`; `tab:ablation-tests` | **move `tab:ex-coverage`** to the supplement (already cited from `supp_collection.tex`), keep a one-sentence coverage summary with the GLM and Inkling gaps that captions rely on | §5.4 "Evaluator inputs" |
| **I** Passage Selection | automatic vs oracle on the selection subset: design, `fig:selection`, `tab:local-coverage`, selector definition (short) | **move old I.1 (construction-guided local views: `tab:next-local`, `fig:next-context`) and `tab:local-extraction`** to the supplement; the main text's sentence on local views points there in words (§6) | §5.4 "Relevant context" |
| **J** Surface Controls and Construction Limits | J.1 matched surface cues (seven-model subset, `tab:ex-admission`, `fig:ex-surface`); J.2 stance-preserving decoys and matched ladders (surface-control subset); J.3 what could not be built (`tab:construction-summary`) | keep, tighten. J.3: keep the distance and new-writer paragraphs (Limitations cites them), merge the two distance designs into one paragraph; **move "Matched semantic pairs" paragraph** to the supplement (its table row stays) | §4.3, Limitations |
| **K** Human study | — | **untouched** | §5.5 |
| **L** Reproducibility | L.1 released artifacts; L.2 request settings (`tab:settings`, model access, limits); L.3 model calls (`tab:calls`) | L.1 rewritten without file names (§4); L.2 drops the NLI sentence (supplement-only baseline); L.3 rows renamed (§3) and rows for supplement-only runs removed (Llama graph miner, claim-pair miners, text-only pairwise, earlier multi-run GPT-6 G-Eval/direct, development format checks) — they move to a calls table in the supplement's collection notes | §4.5 |

Estimated length after the revision: about 23–25 appendix pages (down from about 31). The
savings come from the dissolved E.6–E.8 and `tab:experiment-map` (~2 pp.), the moved
figures and tables (~4 pp.: `fig:next-budget`, `fig:score-movement`, `fig:next-context` +
`tab:next-local`, `tab:local-extraction`, `tab:ex-coverage`, `tab:senses`), and shorter caveats (~1–2 pp.).

## 3. Run names (one name each)

Defined once in `tab:panels` (E.3), which gets the columns Name, Families, Ladders,
Evaluators, Calls per response, Reported in.

| Canonical name | What it is | Replaces |
|---|---|---|
| **reference evaluation** | full release: judge sweep, LCS on mined graphs (5 samples), pairwise control, surface baselines, gold control | "Full release: reference evaluation"; "historical GPT-6 reference runs" (now "earlier GPT-6 ratings", supplement only) |
| **judge sweep** | the single-response part of the reference evaluation | — (already consistent) |
| **equal-call comparison** | full release, GPT-6 / gpt-oss / Muse, 5 graph calls vs 5 fine ratings | "five-call comparison", "fresh full-release comparison", "full-release comparison", "five-call package", "full-release and context collection" |
| **seven-model subset** | 48 families, 7 configurations, resolution × information; also hosts the matched-surface extension (J.1) | unchanged (both capitalisations → lower case except at sentence start) |
| **surface-control subset** | 48 increasing families for matched ladders and decoys, its 24-family part for near/far layouts (and the local views in the supplement) | "surface and context subset(s)", "context subset", "distance subset" (→ "its 24 distance families") |
| **claim-order subset** | 48 families, canonical vs 2 permutations | "final subsets", "final diagnostic collection" |
| **repeat subset** | 32 claim-order families, 5 complete evaluations | "five-repeat subset" |
| **selection subset** | 24 increasing families; automatic vs oracle selection, and the rating-prompt comparison on the same families | "Selection and prompt subset" |

Also: drop "fresh" as a run adjective (keep it only where it means "new calls, not reused",
at most once per section); drop "final", "next", "package", "collection" as run names.
`tab:calls` uses the same names as row groups. Macro names (`\nx…`, `\tx…`, `\co…`) are
invisible and stay.

## 4. Pointers to files and unseen records (all removed)

| Location | Now | Change |
|---|---|---|
| `appendix_protocol.tex` (sweep para.) | "Full values … remain in `reference_results.json` and the accompanying numerical tables" | cut |
| `appendix_protocol.tex` (sweep para.) | "Additional reasoning-off sweep records are retained in the release" | cut (reasoning-off runs are not reported) |
| `appendix_protocol.tex` (`tab:config` caption) | "Historical GPT-6 reference runs … retained in the data" | cut |
| `appendix_ordering.tex` F.1 | "archived exploratory analysis … remain in the released analysis code and `review_followup.json`" | replace per decision D1 |
| `appendix_ordering.tex` F.3 | "Exact prompt hashes … retained with the released records" | cut |
| `appendix_stability.tex` G.1 | "retained in the numerical record"; "remain in the saved analysis" | cut |
| `appendix_stability.tex` G.2 | "complete sensitivity records remain available" | cut |
| `appendix_judge_inputs.tex` H.3 | "retained in the complete numerical record" | cut |
| `appendix_context.tex` | "remain in the saved analysis"; "retained with the frozen input manifest" | cut (I.1 moves anyway) |
| `appendix_reproducibility.tex` L.1 | eleven paths (`scripts/…py`, `numbers_spec.json`, `*_presentation_data.json`, `reference_results.json`, `review_followup.json`), "Directory names are provenance identifiers", "archived raw records" | rewrite as content: the benchmark (items, family records, generator state, corrections log); every evaluator output and model response; analysis code that regenerates every number, table and figure offline; the frozen designs and selections of each subset |
| `appendix_reproducibility.tex` L.2 | "recorded in the released configuration" (×2) | "are released with the code" once |
| `appendix_reproducibility.tex` `tab:calls` | "(released records)" row label | row removed (supplement-only run) |
| `tab_presentation_panel.tex` caption (generator `scripts/locobench_presentation.py`) | "Exact differences and intervals are in the released analysis." | cut in generator |
| `tab_presentation_coverage.tex` caption (same generator) | "archived pairwise comparisons" | reworded in generator (table moves to the supplement) |

Check after editing: `grep -nE '\\path|\.json|\.py|saved analysis|numerical record|released (records|analysis)|archiv|retained (in|with)|manifest' appendix*.tex tab_*.tex` returns nothing for files in the appendix.

## 5. Generated captions to rename (fix in generators)

- `tab_next_types.tex` ("five-call comparison"), `tab_consolidated_stability.tex` ("Fresh
  full-release five-call"): `scripts/locobench_consolidate_paper.py`.
- `tab_next_resources.tex` ("fresh full-release comparison"):
  `scripts/archive/locobench/locobench_next_paper.py`.
- Figure captions in the appendix .tex (`fig:next-budget` moves; `fig:score-movement`
  moves; `fig:five-repeats`, `fig:selection`, `fig:claim-order` reworded by hand).
- Check rendered figure titles/legends for run names (`fig_consolidated_*.pdf`,
  `fig_next_*.pdf`); regenerate if they say "fresh"/"next"/"final".

## 6. Required edits outside the appendix

Main text (pointer fixes only):
- §5.3 Surface baselines: "(App. `cues` defines the baselines; App. `cue-results` discusses
  their results)" → one pointer to App. F.1.
- §5.4 Relevant context: "App. `next-context` compares full responses with oracle views …" →
  "the supplementary material compares …" (no `\ref`).
- Limitations "post-hoc cue analysis (App. `cue-results`)": keep or reword per D1.
- No other main-text change; K-related statements (Limitations, Ethics) wait for the study.

Supplement:
- New `supp:` homes for moved items: local views (`supp:local-views`), prefix budgets and
  score-change CDFs (into `supp_ordering` or a new "Further diagnostics" section),
  `tab:ex-coverage` and the trimmed `tab:calls` rows (into `supp_collection`), matched
  semantic pairs, `tab:local-extraction`.
- Update supplement refs into the paper that change: `app:eval-design` (supplement.tex
  intro), `app:miners`, `app:cues`, `app:protocol` (supp_ordering), `fig:worlds`
  (supp_ladders); `tab:ex-coverage` becomes local.
- Apply the §3 run names in the supplement too, so the two documents agree.
- Optional (D3): the supplement also points to files (`reference_results.json`,
  `cross-encoder/…` model id is fine); clean those as well.

## 7. Order of work

1. E: write the shared inference paragraph; merge miner into E.2; extend `tab:panels`;
   remove `tab:experiment-map`, E.6–E.8 (their text is redistributed in steps 2–5).
2. F: merge baseline definitions and results; build F.2 from old F.2 + F.3 + E.7 design.
3. G, H, I, J: move each subset's design in; move the items marked for the supplement;
   tighten caveats per rule 3.
4. A, C, D: terminology and tightening; cut `tab:senses`.
5. L: rewrite L.1, trim `tab:calls`, rename rows.
6. Generators: caption fixes (§5); regenerate tables; rebuild figures if titles change.
7. Supplement: receive moved items, fix refs, apply names.
8. Main-text pointers (§6).
9. Verify: `build.sh` (0 undefined / multiply defined, both documents);
   `scripts/locobench_check_paper.py` (no paper refs into the supplement, macros only);
   the §4 grep; a grep for the replaced run names in §3; page count of main and supplement;
   read the rebuilt appendix once end to end.

## 8. Decisions for the user

- **D1 Post-hoc cue analysis (F.1).** The appendix describes an analysis whose results are
  only in a JSON file, and Limitations cites it. Options: (a, recommended) report its
  result in two sentences with the existing `\rfCue…` macros, restricted to evaluators in
  Fig. 4 (LCS with GPT-6 and gpt-oss, the sweep judges as a median/range, the pairwise
  control), no table; (b) restore the archived table `archive/examples/ref_cues.tex`
  (its rows use the older evaluator set, so it would need regeneration); (c) cut the
  paragraph and the Limitations clause.
- **D2 `tab:senses`.** Cut (recommended; Fig. `fig:composition`b shows the same counts) or keep.
- **D3 Supplement file pointers.** Clean them in the same pass (recommended) or leave the
  supplement as is.
