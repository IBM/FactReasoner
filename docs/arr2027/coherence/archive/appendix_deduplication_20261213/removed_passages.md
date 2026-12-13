# Peripheral passages removed from the active appendix

Editorial archive, 13 December 2026. These passages were shortened or removed to keep the appendix focused on the main paper. They are not inputs to either PDF. The repair outcome and missingness caveat remain in the active appendix; raw results and numerical macros are unchanged.

## Unused pairwise-miner alternatives

```tex
(For backends without
log-probabilities the released code offers a self-consistency estimate \citep{simbauq} and the
affirmative fraction over samples, and a verbalized \texttt{[p=0.NN]} variant, which is weakly
calibrated \citep{xiong}; none is used here.)
```

## Peripheral SummEval dimensions

```tex
\paragraph{Ratings.} $\LCS$ at the all-true world correlates with SummEval's expert ratings as
follows:
\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]
\item coherence, $\extSeRhoCohGpt$ \asapCI{\extSeRhoCohGptLo}{\extSeRhoCohGptHi};
\item consistency, $\extSeRhoConsistencyGpt$;
\item fluency, $\extSeRhoFluencyGpt$;
\item relevance, $\extSeRhoRelevanceGpt$.
\end{itemize}
SummEval's ``consistency'' is faithfulness to the source article, which the score does not
measure. The G-Eval judge correlates with the same coherence ratings at
$\rho=\extSeJudgeRhoCoh$, as a discourse-coherence measure should.
```

## ContraDoc repair development counts

```tex
\paragraph{Repair follow-up.}
A subsequent ContraDoc ablation crossed an additional blind proposal pass with
a verifier that inventories literal predicates and scope before a separate
same-model fidelity check. On the common \crRepRawN{} replacements,
\crInsRawN{} insertions and \crCtlRawN{} clean controls, expanded proposals
changed raw target recovery from \crRepRawBase{} to \crRepRawProposal{}
and from \crInsRawBase{} to \crInsRawProposal{}, respectively, while clean
alarms changed from \crCtlRawBase{} to \crCtlRawProposal{}.
Revised verification reduced recovery to \crRepRawVerify{} and
\crInsRawVerify{}, with \crCtlRawVerify{} alarms. Broader search added few
detections, and the revised verifier traded recovery for fewer alarms.
The complete-case populations exclude \crMissing{} documents lacking an arm;
missing outputs are not negatives. This follow-up establishes no further
score-sensitivity gain: the repaired graphs were not rescored, and the repairs
were not tested on ChatProtect.
```
