# Fix plan after the second ARR review (2026-12-06)

The second review (2026-12-05) was given in chat; this file records its status against the paper
at commit 5b1d9c0f and the plan for what is open. Constraint (user, 2026-12-06): **no new data
generation**, so every fix is writing, an offline analysis of existing results, or human annotation.

## Status of the review's findings

| finding | status |
|---|---|
| Judges are GPT-6 only | **fixed**: 10-model sweep, five protocols (Fig. 4, App. G) |
| "Report on world-verifiable claims" but the paper does not | **fixed**: Sec. 6 paragraph, every system within 2 pt on 489 pairs |
| ORDER: no coupled relation crosses paragraphs | **fixed**: stated in Sec. 3.3 (`\rfOrderCoupled`) |
| Overlap with the coherence paper (names, numbers) | **mostly fixed**: same row names and shared numbers; one defect left (E below) |
| Headroom (best systems 93–98%, incl. the hard subset) | **open** (A) |
| Confounds from the S4 prompt's own markers | **open** (B) |
| No human results | **open** (C) |
| Over 8 pages | **open, deferred**: the main text now ends on p. 10; the limit is suspended (D) |

## A. Headroom and framing (highest priority; writing plus offline analysis)

The ceiling is reached only by systems that need what a deployed metric lacks: GPT-6 *pairwise,
given the truth values* (93 / 91 / 98 on the hard pairs / 86 joint) and $\LCS$ on GPT-6-mined graphs
(97 rise, but 52 kept). Where a metric scores one response, the range is wide: 8–47% rise from text,
41–65% given truth values, separation near 50.

1. State the intended use in the Introduction and Sec. 5: LoCoBench validates *single-response*
   coherence metrics. Pairwise-with-truth is an upper reference (an oracle-like setting: two
   near-identical rungs and the gold verdicts), not a competitor. Rewrite the abstract's last
   result sentence to that effect.
2. Make the headline criteria ones with room: **separation** and **joint ladder pass** (a ladder
   passes only if every pair is satisfied), with rise/kept as components. They are already computed.
   Reorder the Figure 4 panels or the text so that they lead.
3. Demote the **hard subset**. It is post hoc, small (83 pairs, 73 of them SIGN, 4 CONFLICT) and
   solved (98%). Keep it as a diagnostic named "shortcut-open pairs", drop it from the abstract and
   conclusion, and remove the advice to report results on it.
4. Report the invariance failure of mined graphs as the open problem it is (52% kept for GPT-6
   because re-mining changes the graph). This is the headroom for graph-based metrics.

## B. Marker and length confounds (offline analysis of existing scores)

The S4 prompt asks for explicit markers ("cannot be squared", "rules out"), so CONFLICT edits move
marker counts and CHAIN edits move length.

1. New script step in `locobench_reference.py`: rise rates of every Figure 4 system
   **conditional on the cue**. Pairs are split by whether the marker count (resp. length) moves
   with the edit, does not move, or moves against it. Per-system reliance is the gap between
   the cue-with and cue-against cells. This is computed from the existing per-item scores, with no new calls.
2. One compact table in the appendix, one sentence per finding in Sec. 6 (macros `\rfCue...`).
3. In Sec. 4, state the explicit markers as a **design decision** (they make the gold link
   verifiable by a blind committee) with this cost. Point to the analysis, not only to Limitations.

## C. Human validation (decision needed)

Running the pre-registered study is annotation, not data generation: 4 annotators, about 5 h each,
bundles built, key hash 6868c424… committed (`--reduced` = 80 fillers). Without it, the
paper's Soundness rests on model-made labels.
- Option 1: run it before submission; Sec. 7 and App. H report results under the pre-registration.
- Option 2: keep the protocol only, and tighten Sec. 7 and Limitations (current state).

## D. Length (last, once the writing is settled)

Main text p. 1–10, target 8. Candidates:
- the two judge paragraphs of Sec. 6 (macro-dense ranges): keep one sentence per claim, with the
  rest in App. G;
- the sentence-level NLI and stipulated-truth paragraphs: one sentence each in the main text;
- Sec. 3 and the Related Work: trim.

## E. Coherence paper (side fix)

`docs/arr2027/coherence/sec_external.tex:95–103`: the "Human Study" subsection is a broken splice.
After `\tbd{results pending}` it runs straight into LoCoBench ladder counts ("(\sThreeNConflict{}
conflict, ..."). Restore the protocol paragraph and move the counts back where they belong.

## Progress

- 2026-12-06: A1–A4 and B3 done. Hard subset renamed *shortcut-open pairs* (table column S-open), Figure 4 panel (d) = joint pass, new Sec. 6 paragraph "Where there is room", new `\rfSweep*Joint*` / `\rfSweepSingle*` macros and two claim checks in `locobench_reference.py`. Main text now ends p. 11.
- 2026-12-06: B1–B2 done. `cue_reliance` in `locobench_reference.py`: within-type contrasts (CHAIN marker, SIGN length, SIGN marker count) stratified by rung step × the other cue, Mantel–Haenszel pooled, cluster-bootstrap CIs; macros `\rfCue*`, table `examples/ref_cues.tex` (tab:ref-cues, App. G `app:cues`), 7 claim checks (`cue_claims`); Sec. 6 paragraph "Surface cues move the judges that read only the text". CONFLICT is untestable (cues constant).

## Order of work

1. A1–A4 and B3 (writing; no runs).
2. B1–B2 (offline script and table).
3. E (coherence paper).
4. Decision C.
5. D (compression), then a third review pass on the rendered PDF.
