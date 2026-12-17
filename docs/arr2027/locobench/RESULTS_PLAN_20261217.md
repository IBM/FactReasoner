# Plan: reorganize Section 6 (Experiments), 2026-12-17

## Problem with the current section

- 6.1 mixes the reference evaluation (Figure 3) with the five-call comparison (Table 2) and the
  same-graph variants, so the main figure and the targeted experiments blur together.
- Figure 3 has three panels (all three ordered, kept, separation), but the text reads only the
  first. The invariance side of the headline result (LCS/GPT-6 keeps 52%, which is in the abstract)
  appears nowhere in 6.1. Separation, which resolves the tension between the two panels, is never read
  off the figure.
- The order of the targeted subsections (stability, inputs, context, controls) does not follow
  the conclusion's findings, and each subsection opens with a result, not with the question it answers.
- The five-call paragraph re-describes the run already defined in 5.3.
- There is no slack left on page 8: the plan must not add net lines.

## Story

One question, then why. **Can a single-response evaluator recover the orders, and what limits it?**

1. *Headline (reference evaluation, Figure 3):* LoCoBench is hard for judges; a graph-based procedure
   orders far better but is not stable; separation shows that the judges' stability is insensitivity.
2. *Targeted experiments, each a question with an answer-first sentence:*
   a. Is LCS's ordering advantage an artifact of budgets or coarse ratings? No (five-call run).
      It belongs to the graph procedure, not the formula (same-graph variants).
   b. Why is no evaluator stable? Partly sampling variation (repeat panel), not only rewording.
   c. Which inputs matter? Rating resolution does; truth labels and claim order not consistently.
   d. Does the evaluator find the relevant context? An oracle view helps a little; an automatic
      selector loses most of the signal (Figure 4).
   e. What the controls cannot yet show (surface, distance, new writers).

This order matches the conclusion: (a) equal calls and the graph procedure, (b) stability,
(d) passage selection, (e) surface cues and failed constructions. Inputs (c) slot between
stability and context, because it moves from scoring noise to input choices.

## Proposed structure

```
\section{Results}                                   (was "Experiments"; label sec:reference kept)
  lead-in (2 sentences): reference evaluation first, then targeted runs and panels (Table 8)

\subsection{The Reference Evaluation}                (Figure 3, reference run only)
  P1 Ordering. Judges: sweep passes 0-41% of ladders; truth-aware ratings best but change rubric
     and inputs together. LCS: gold 100% by construction; GPT-6 92% (rises on 97% of pairs),
     gpt-oss 61%; the 16 misses come from extracted graphs that violate the guarantee's conditions.
     Pairwise GPT-6 86%: the order is recoverable when both versions are visible.
  P2 Stability and separation. Judges keep more invariance pairs than LCS (coarse ratings tie),
     LCS/GPT-6 keeps 52%. Separation explains the gap: judges sit near the 50% of a constant
     score, LCS/GPT-6 reaches its separation value, so its invariance moves are small next to its rises.
  P3 Surface baselines. Marker count 49% (beats every judge; lexicon written after the fillers,
     so descriptive), length 31%, RC 20%. Factual precision and the entity proxy keep 99% of
     invariance pairs but pass no ladder: stability alone is not sensitivity.

\subsection{Targeted Experiments}
  one-sentence lead: each run asks one question on the full release or a panel (Table 8)
  \paragraph{Equal call counts.}        a: Table 2 + same-graph variants (drop the re-description
                                         of the run; point to 5.3)
  \paragraph{Sources of instability.}   b: kept/separation on the five-call run + five-repeat panel
  \paragraph{Evaluator inputs.}         c: scale, labels, claim order, prompts
  \paragraph{Relevant context.}         d: local views, BM25 vs oracle (Figure 4)
  \paragraph{What the controls cannot show.}  e: matched controls, decoys, distance, writers
```

Run-in `\paragraph`s instead of five `\subsection`s save about five heading lines, which pay for
the two lead-ins and the new P2.

## Numbers

All needed macros exist (checked in `numbers_ref.tex`); no script changes:
- judges, per protocol: kept `\rfSweep{Geval,Direct,AbsVerd}InvMin/Max` (32-92 overall),
  separation `\rfSweep*SepMin/Max` (36-60 overall);
- LCS/GPT-6: joint 92, rise 97, kept 52, separation 92 (`\rfLcsGpt{Joint,Inc,Inv,Sep}`);
- LCS/gpt-oss: joint 61, kept 5, separation 68 (`\rfLcsOss*`);
- pairwise GPT-6: joint 86, rise 93, separation 94 (`\rfPairVerd*`).

## Knock-on edits

- Introduction, contribution 3: list the targeted experiments in the new order.
- Conclusion: same order; no new claims.
- Section 5 lead-in: "the runs" already points to 5.3; no change.
- App. F opening ("This appendix completes Section 6") stays valid.

## Checks

build.sh (0 undefined refs, 0 overfull), lint (0 problems; main text ends on page 8),
sentence diff against the current PDF to confirm no result is lost.

## Progress (2026-12-17)

Implemented as planned in sec_results.tex: section renamed "Results"; 6.1 reads all three panels of
Figure 3 (ordering, stability/separation, surface cues); 6.2 has five run-in question paragraphs.
The 6.2 lead sentence and the repeated GPT-6 five-call value (in Table 2) were cut for space.
Contribution 3 in the introduction lists the experiments in the new order; the conclusion already
follows it. Build: 43 pages, 0 undefined, 0 overfull; lint 0 problems; main text fills page 8
exactly (Limitations at the top of page 9). Sentence diff: no result lost (pairwise rise restored).
