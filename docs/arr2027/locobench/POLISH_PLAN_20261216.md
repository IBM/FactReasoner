# LoCoBench paper: polishing plan (2026-12-16)

Scope: writing, structure and number hygiene only. No new model calls, no new
analyses beyond re-emitting values that the saved analyses already contain, and no
change to any reported value. The 240-family release and every collected result
stay as they are.

## 0. Constraints (from the user)

1. **No costs.** No `$`, USD, spend, price or "cost" accounting anywhere in the PDF.
   Model-call counts are reported where they are available.
2. **Page budget.** The main content (Sections 1-8; Limitations, Ethics and
   References do not count) must fit in 8 pages, with about one column held free as
   a placeholder for the human study.
3. **Appendix restructure.** One coherent appendix that mirrors the main paper.
4. **Macros only.** Every number in the PDF comes from a generated macro or a
   generated table; no hand-typed numbers in the `.tex` prose.

## 1. Current state (measured on today's build)

- 59 pages; clean build; no undefined references or citations.
- Main content: pages 1-7 are full; on page 8 the left column holds the 2-paragraph
  §7 stub (about 0.12 column) and the Conclusion (about 0.30 column). Non-study
  content therefore fills about **14.3 of 16 columns**.
- Budget: 16 columns − 1 column for the study = **15 columns** for everything else.
  **Slack ≈ 0.7 column.** The polish can be roughly length-neutral; the target is
  ≤ +0.4 column net, keeping a margin.
- Numeric literals in hand-written `.tex`: about 530 tokens (raw scan). Most are
  design constants; several dozen are results (inventory in §4.2).
- Cost appears in `appendix_resources.tex` (`\nxGatewayCost`, "\$139.20"),
  `appendix_collection.tex` ("\$21.60", `\exGatewayCost`, "cost is unknown"),
  `tab_next_resources.tex` ("Reported US\$" column), and `sec_evaluation.tex`
  ("do not match costs"). `tab_experiments_coverage.tex` has a USD column but is
  not included in the paper.
- Call counts already available as macros: `\lbCalls` (construction, 11,610, with
  per-stage `\lbCalls*`), `\rfSweepCalls` (judge sweep, 153,678), `\exValidCalls`/
  `\exPlannedCalls` (seven-model panel, 89,340/89,838). Fresh full-release (45,000
  keys) and final panels (52,320 keys) exist only as literals and need macros.

## 2. Main paper

### 2.1 Page layout and the study placeholder

- §7 "Human Validation" keeps its heading, gets a 2-3 sentence description of what
  the study tests (the three aspects plus a pointer to App. K), and a reserved block:
  ```tex
  % preamble.tex
  \newlength{\studyreserve}\setlength{\studyreserve}{0.78\textheight}
  \newcommand{\StudyPlaceholder}{\par\noindent\fbox{\parbox[c][\studyreserve][c]{\dimexpr\columnwidth-2\fboxsep-2\fboxrule}{\centering\color{red}[Human study results: reserved space]}}\par}
  ```
  Tune `\studyreserve` so that heading + text + box ≈ one column. Remove the macro
  when the results arrive.
- Target layout: §7 (with the reserve) and the Conclusion end on page 8, and Limitations
  starts on page 8 or 9. Check with the page-budget script in §6.
- Space sources, if the rewrite runs long, in this order:
  1. Merge §6.6 "Summary of Findings" into the Conclusion. The two repeat each other
     (≈0.35 column).
  2. Move the per-experiment caveats into one "Scope of the evidence" paragraph in §5.
  3. Tighten Figure 4's caption.
  4. Shorten the Limitations (they do not count, but they sit on page 8).

### 2.2 Abstract (currently 149 words; keep it ≤ 180)

Rewrite around one through-line instead of a list of short sentences:
requirement → benchmark (ladders, fixed claims and labels, exact gold orders,
committee-checked prose) → three findings (ordering gap at equal calls; exact
stability fails for every system; automatic context selection loses the oracle's
benefit) → release + pending human validation. Mention "simpler graph scores are
competitive" once at most, as a qualifier on the LCS finding.

### 2.3 Introduction and Related Work

- The fourth paragraph ("We evaluate judges...") duplicates the abstract. Turn it
  into an explicit contribution list (benchmark; evaluation protocol with joint
  pass/kept/separation; findings), one sentence each.
- Name the two evaluation populations once, consistently, for the whole paper:
  the **reference evaluation** (historical, full release: sweep, reference LCS,
  pairwise control, surface baselines) and the **five-call comparison** (fresh, full
  release, equal calls). Then panels.
- Related Work: no changes beyond wording; it already fits.

### 2.4 §3-§5

- §3: unchanged apart from replacing literals (12--14, 1/2) with macros.
- §4.4: replace literals (0.05 nats, 12--14) with design macros; keep the vendor
  caveat.
- §5 "Systems": "These configurations do not match costs" → "do not match call
  counts, token use or reasoning effort". Add one sentence on the two evaluation
  populations (§2.3). Add the "Scope of the evidence" paragraph that holds the
  shared caveats now repeated in §6: intervals condition on saved outputs; panels
  reuse families; no equivalence claims from nonsignificant differences; agreement
  with model-derived annotations is not human accuracy.

### 2.5 §6 Experiments: accuracy and readability

- **6.1**
  - Explain the two LCS-GPT-6 numbers in one clause: reference \rfLcsGptJoint\%
    vs five-call \nxGptLcsJoint\%.
  - Replace 49/31/20/"over 99" with macros.
  - Keep the result that factual precision has zero joint pass, because it shows
    stability is not sensitivity.
- **6.2**
  - Reframe: "LCS keeps 3.8–52.7% of CONTROL pairs, fine ratings 2.4–4.1%;
    neither is stable under exact equality". The current "only" implies ratings do
    better.
  - Point to separation as the magnitude view.
- **6.3**
  - Delete "Claim-list order also deserves separate inspection".
  - State the gpt-oss result as the example of cancellation. One sentence on the
    prompt panel.
- **6.4**: correct the overclaim. Local views raise observed joint pass, but
  none of the six primary LCS tests passes Holm (App. I). Then the BM25 result,
  whose three tests do pass.
- **6.5**: keep it as a short scope statement and move the control counts to macros.
- **Hedge budget**: each subsection keeps at most one caveat that is specific to it.
  Shared caveats go to §5 (§2.4). The phrase "Simpler graph scores remain
  competitive" appears once in §6.1 and once in the Conclusion.

### 2.6 Conclusion, Limitations, Ethics

- Conclusion absorbs §6.6: three findings plus the scope of the controls, ≤ 0.35 column.
- Limitations:
  - Drop the operational GLM sentence; App. E keeps it.
  - Move remaining literals (108) to macros.
  - Keep the four paragraph headings.
- Ethics: keep the red pending item for the study's ethics review; no other
  changes.

## 3. Appendix restructure

The new order mirrors the main paper. Each main-text section points to exactly one
appendix. The model-name table stays as the appendix opener, because §5 and
Figure 3 reference it.

| New | Title | Contents (from current file) |
|---|---|---|
| A | The Logical Coherence Score | A.1 factor model, guarantee, compile map (`appendix_framework` §A.1); A.2 truth labels and stance (A.2); A.3 related constructs, Table notions (A.3) |
| B | Worked Ladders | f009, f224, f003 + worlds figure, f055 (`appendix_ladders`) |
| C | Construction and Validation | pipeline checks, gates figure, rejected-filler table, thresholds, admission, gold corrections, alternatives, repairs, agreement (`appendix_construction`) |
| D | The Release | datasheet, composition and statistics, data format (`appendix_release` minus metrics) |
| E | Evaluation Protocol | E.1 measures, tie rule, uncertainty, sensitivity conventions (now `app:protocol` in `appendix_release`); E.2 evaluators and inputs: Table config, sweep settings, relation extraction (`appendix_miners`), surface-baseline definitions (from `appendix_controls`), pairwise protocol; E.3 experiments and panels: Table experiment-map + **one new panel table** (population, families, responses, pairs, models, calls per response, planned/valid calls, seed); E.4 inference and multiple testing |
| F | Ordering Results | sweep coverage, per-type table, pairwise diagnostics, five-call comparison, truth-status groups, surface baselines and cue analysis, same-graph variants and readouts, sampling budgets (from `appendix_reference`, `appendix_controls` §G.1, `appendix_resources`) |
| G | Stability and Repeatability | unchanged content (`appendix_stability`) |
| H | Sensitivity to Evaluator Inputs | unchanged content (`appendix_judge_inputs`) |
| I | Context and Relation Extraction | local views, BM25 vs oracle, extraction audit (`appendix_context`, `appendix_extraction_audit`) |
| J | Surface Controls and Construction Limits | matched surface, matched ladders and decoys, what could not be assessed (`appendix_controls` minus G.1) |
| K | Human Validation Protocol | `appendix_human`, with its results placeholder |
| L | Reproducibility | artifacts; **model and request-settings table** (model × experiment: reasoning setting, temperature, output cap); **model-call table**; collection notes condensed to protocol decisions |
| M | Verbatim Prompts | `appendix_prompts` prompt part, unchanged |

Notes:

- **Panel table (E.3).** It replaces three prose subsections that list populations
  (seven-model panel; fresh full-release and context; claim-order, repeat,
  selection and prompt). The prose keeps only design rationale and inference. All
  cells are generated from the design/selection JSONs.
- **Model-call table (L).** Rows:
  - construction: `\lbCalls`, split by stage
  - judge sweep: `\rfSweepCalls`
  - seven-model panel: valid/planned
  - five-call full-release comparison: keys
  - context and decoys: keys
  - final panels: keys
  - historical reference evaluation, if the saved records give a count; otherwise
    "not recorded"

  No tokens or dollars.
- **Token use.** `tab_next_resources` becomes a tokens-per-procedure table with no
  US\$ column. It is the evidence for the "equal calls ≠ equal tokens" caveat in §6.1.
  The aggregate-token sentences tied to spend ("133,433,883 tokens and \$139.20",
  "\nxTokens tokens and \$...") are deleted. *Decided (user, 2026-12-16): the
  per-procedure token counts stay.*
- **Process narrative removed.** These go to the collection README/logs, not the PDF:
  - DeepSeek default-reasoning stop and the scheduling amendment
  - collector restart
  - DNS failures
  - network interruption
  - "the intended provider denied the initial generator request"
  - Inkling probe pause/resume
  - "interrupted calls" reserve

  What stays is any protocol decision a reader needs to interpret results: added
  models, reasoning settings, the background-check correction made before test
  construction, and the stratification correction.
- **Anonymity.**
  - Replace gateway/endpoint identifiers (`rits/...`, `azure/...`, `aws/...`,
    "CB/RITS") with public model names plus "served through an institutional API
    gateway". The exact identifiers go into the released configuration, which is
    withheld for review.
  - Remove repository paths from the prose: a single "Released artifacts" list in L,
    with paths relative to the anonymous repository.
  - Fix the checkpoint name mismatch (`_20261211` vs `_20261212`).
- **Small fixes.**
  - "Increase ties are misses; Invariance pairs pass when tied" → lower case.
  - The duplicated "Evaluation Protocol" titles disappear with the restructure.
- **Labels.** Keep every existing `\label` so cross-references from the main text and
  other appendices survive. Moved blocks carry their labels. Retire dead stubs
  (`appendix_diagnostics.tex`, `appendix_experiments.tex`,
  `appendix_next_experiments.tex`) and move the unused `tab_*.tex` files to an
  `archive/` folder, or leave them unlisted, so the source tree shows what the PDF uses.

## 4. Numbers: macros only

### 4.1 Policy

| Kind | Example | Rule |
|---|---|---|
| Result / data-derived | rates, CIs, p-values, counts of families/pairs/calls, coverage, tolerances (8.4e-16) | Macro emitted by the script that owns the source data |
| Design / protocol constant | seeds, bootstrap draws, budgets (150 words), output caps, thresholds (0.05 nats, 75%, 4/5), bands, scale ends (1--5, 0--100), claim range 12--14 | Macro in a new generated `numbers_design.tex`, read from the configs/design JSONs where they exist |
| Study protocol | sample sizes (100/70/30, 24, 72), H1 bound 0.80, power 0.89 | Macro `\sd...` in `numbers_study.tex`, from the study builder's constants and bundle manifests — **never from `key/`** |
| Mathematics and definitions | $0.5$ neutral, $\pi_i(1)=1/2$, ½ credit, 50% for a constant score, $1/25$ in a formula, "three versions", "five edit types" | Literal is allowed (inside math, or definitional words) |
| Names | GPT-6.1, Opus~5, Llama~3.3, Apache-2.0, 2026 | Literal is allowed (allowlist) |

Result counts written as words ("nine decoy pairs", "seven Inkling ratings",
"Six intervals exclude zero") are also replaced by macros (digits).

### 4.2 Inventory of result literals to convert (by owner script)

- `locobench_review_followup.py` (`\rv`): surface-baseline joint/kept/separation
  (48.9/30.6/20.0, 99.8/99.7, 60.7/49.7, and the rounded 49/31/20 in §6.1); SIGN
  step counts (1/60, 53/60, 60/60, 50/60, seven retracted); readout separations
  93/93/92 and 61/61/55; signed-sum advantage 1.1 [0.0, 2.7].
- `locobench_reference.py` (`\rf`):
  - sweep populations 540/888/180 and Haiku 535/537/537, 874/874/885, 178/179/179
  - pairwise diagnostics 808/179/629, 504/2/22/12
  - truth-status groups 163/489/159, 17/51/16, 58 vs 31, 26 [9,42], 26 [11,41], 97 vs 100
  - pooled pair counts 708/180
- `locobench_experiments_paper.py` (`\ex`):
  - seven-model panel sizes 48/240/36/12/48, 108/36/144
  - Inkling 106/32/142, 106/104
  - "seven Inkling ratings", "one gpt-oss pairwise call"
  - seed/draws 20261209/2,000 (design)
  - surface design 36/132/396/324/12 words
  - 65 paraphrases
  - interval counts ("Six intervals", "two intervals")
- `locobench_next_paper.py` (`\nx`):
  - 45,000 keys (35,760 / 8,640 / 540 / 60), 4,500 groups, 171 failed attempts
  - 180 families / 175 questions, adjusted p < 0.01
  - decoy 9 = 2/4/3
  - local-view panel 48 and 16 per type, 24, 12
  - 2,996 prompt files, 7.8e-16
  - extraction audit tolerance 8.4e-16
- `locobench_consolidate_paper.py` (`\co`):
  - 52,320 keys (40,800 / 4,320 / 7,200), 336 development keys, 1,224 mappings
  - panels 60/48/36/12/32/24/8, 160 responses, 120 responses
  - claim-order +6.9/−1.4/+11.1
  - prompt gains 16.7/25.0, interval [8.3, 41.7], p 0.070/0.422
  - selection coverage 41.0/100, 140.7/110.9 words, 42.7/100
  - Wilson [86.2, 100.0]
  - shared-question counts
- `locobench_paper_stats.py` (`\lb`): claim-pool sizes 27--28 vs 26; template with
  six paragraphs; any residual release counts.
- Hand-written figure/table captions in the appendix files (e.g. "48 families",
  "24 increasing families", "106/32/142") switch to the same macros.
- Generated tables (`tab_*.tex`, `examples/*.tex`) already come from scripts and
  stay as generated. Their generators lose the US\$ columns and cost macros (§3).

### 4.3 Mechanism

1. Each owner script gains the missing macros, reading only saved analyses. No model
   calls. Macro names have no digits (`\coClaimOrderGptDiff`, `\nxKeysTotal`).
2. Remove the emitters of `\nxGatewayCost` and `\exGatewayCost` (and the aggregate
   `\nxTokens` sentence), so cost cannot return through a regeneration.
3. Add `numbers_design.tex` and `numbers_study.tex` generators and `\input` them in
   `main.tex`.
4. Add `scripts/locobench_check_paper.py`. It strips comments, math, `\ref`/`\cite`/
   `\label`/`\input`/paths and allowlisted names, then fails on:
   - any remaining digit in a hand-written `.tex` file;
   - `\$`, `USD`, `cost`, `spend`, `price`;
   - internal identifiers (`rits/`, `azure/`, `aws/`, `CB`, `RITS`);
   - `\tbd` and red text outside the two sanctioned study placeholders.

   It also reports where Conclusion and §7 end, using pymupdf on the built PDF, and
   checks the 8-page rule with the reserve.
5. **Value-freeze check.** Before and after, diff the *expanded* value of every
   macro used in the PDF (dump with a `\typeout` pass or the generators' JSON). No
   existing macro may change value. Also compare a text dump of the old and new PDF
   for every number, as a cross-check against the literals the macros replaced.

## 5. Execution order

1. **Hygiene, no prose changes.** Remove cost; anonymize identifiers; add the missing
   macros and replace the literals; add the lint. Build; lint passes; value-freeze
   check passes.
2. **Appendix restructure.** Move blocks between files under new names, keeping
   labels; build the panel, request-settings and call tables; delete process
   narrative. Build: no undefined references, and every `\ref` still resolves to
   the intended content (spot-check the main-text pointers).
3. **Main-paper rewrite.** Abstract → Intro → §5 scope paragraph → §6 → Conclusion
   (absorbing §6.6) → Limitations. Insert `\StudyPlaceholder` and tune it.
4. **Final gates.**
   - lint clean
   - value freeze
   - page-budget report (main content ≤ 8 pages including a reserve of about one column)
   - clean build
   - README "Reading order" table updated to the new appendix layout
5. Commit per phase (three commits), only when you ask.

## 6. Verification checklist

- [ ] `latexmk` clean: no undefined refs/citations, no overfull boxes > 5pt in the main text
- [ ] `locobench_check_paper.py`: 0 literal digits, 0 cost terms, 0 internal identifiers
- [ ] Value freeze: every pre-existing macro unchanged; every replaced literal equals its new macro's value
- [ ] Main content + study reserve ≤ 8 pages; reserve ≈ one column
- [ ] Every main-text section points to exactly one appendix; every appendix is referenced
- [ ] No overclaim: each main-text inference matches the corresponding appendix test outcome (Holm results in §6.3/§6.4)
- [ ] Study materials untouched; nothing under `data/locobench-study/**/key/` read
