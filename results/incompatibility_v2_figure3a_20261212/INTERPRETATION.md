# Verdict: v2 and Figure 3a

**V2 substantially improves benchmark contradiction recovery and Figure 3a's
overall score sensitivity, especially on ChatProtect.** The strongest results
include contextual findings with explicit assumptions. Adding v2 to the original
graphs also increases control alarms, so this is a sensitivity gain with a
precision tradeoff, not an unqualified improvement in semantic accuracy.

The run completed without a budget stop: 3,564 new API attempts and 7,842,752
reported input/output tokens. All 1,832 detection jobs were processed; 21
provider-filtered jobs remain unavailable. These affect 22 of 2,727 graph
members. There were no exact-inference failures. The historical figure was
reproduced exactly, 32 targeted tests passed, and the final provenance, grounding,
projection, scoring and usage audit passed. The existing paper is unchanged.

[New Figure 3a comparison](figure3a_comparison.pdf) ·
[Numeric report](README.md) · [Companion tables](COMPANION.md) ·
[Evidence audit](EVIDENCE_AUDIT.md)

## What changes in Figure 3a

The table uses the same available pairs in every arm, fixed new-edge weight 0.72,
and a fall threshold of ΔLCS < −0.01. Combined means strict plus contextual.

| Population | Original | Add v2 strict | Add v2 combined | Combined paired gain, 95% cluster interval |
|---|---:|---:|---:|---|
| ChatProtect positives, n=716 | 215 (30.0%) | 352 (49.2%) | 504 (70.4%) | +40.4 pp [34.8, 45.7] |
| ContraDoc insertions, n=176 | 120 (68.2%) | 130 (73.9%) | 143 (81.3%) | +13.1 pp [7.6, 19.4] |
| ChatProtect consistent controls, n=113 | 5 (4.4%) | 6 (5.3%) | 6 (5.3%) | +0.9 pp [0.0, 3.2] |

Positive intervals resample 30 ChatProtect topics and 101 ContraDoc sources;
the control interval resamples 27 topics. Both positive sensitivity increases
exclude zero. No previously falling pair becomes a non-fall under augmentation
in this run. That is an empirical result; augmenting both ContraDoc members does
not guarantee a more negative paired difference.

The principal visual change is that **many more pairs enter the found group**.
On ChatProtect that group grows from 182/716 (25.4%) to 492/716 (68.7%), and
every found pair still falls. On matched ContraDoc insertions it grows from
96/176 (54.5%) to 143/176 (81.3%). The conditional fall rate among found
ContraDoc pairs remains about 89–91%; the stronger result is the all-positive
row. The figure retains all available original pairs, so its original ContraDoc
column has 178 pairs and 97 found, whereas the paired table excludes two
unavailable cases. With either possible outcome for those two cases, the
combined full-population fall rate is 80.3–81.5%.

Fixing the old-claim background also preserves the improvement: ContraDoc falls
increase from 87/176 to 130/176, and ChatProtect from 183/716 to 493/716. At new
edge weights 0.5, 0.72 and 0.9, the main combined counts are respectively
136, 143 and 150 on ContraDoc, and 501, 504 and 504 on ChatProtect. The size of
the ContraDoc effect depends on weight, but its direction is stable here.

## Detector recovery, graph recovery and controls

| Population | Matched n | Original graph | Raw v2 combined | Mapped v2 combined | Original + v2 combined |
|---|---:|---:|---:|---:|---:|
| ChatProtect positives | 716 | 182 | 484 | 484 | 492 |
| ContraDoc insertions | 176 | 96 | 141 | 133 | 143 |
| ContraDoc replacements | 260 | 16 | 56 | 49 | 56 |
| ContraDoc all positives | 436 | 112 | 197 | 182 | 199 |
| ChatProtect controls | 113 | 0 | 1 | 1 | 1 |
| ContraDoc clean documents | 434 | 53 | 74 | 45 | 90 |

The ContraDoc positive counts require touching the annotated edit. Finding any
conflict anywhere would overstate recovery: raw v2 flags 241 positive documents
but reaches the annotated edit in 197. It reaches both the edit and an exactly
located reference in 156/347 evaluable documents, falling to 141/347 after
sentence projection. These are localization proxies, not semantic adjudications.

Combined augmentation adds 37 new ContraDoc control flags, taking the rate from
12.2% to 20.7% (+8.5 pp; clustered interval 5.8–11.2). Detector-only sentence
graphs flag 45/434 (10.4%), against the original 53/434 (12.2%); the difference
interval crosses zero. The union accumulates mostly different alarms from the
two detectors. Across evaluated after/clean members, 89 accepted span findings
cross atom boundaries or cannot map, 18 lie inside one atom, and 20 fail the
full-sentence bridge. Counts are findings, not unique missed documents.

Replacing the old conflict layer while retaining supports is therefore worth
further evaluation. With combined v2 it gives 499/716 ChatProtect score decreases
and 136/176 ContraDoc decreases, versus 215 and 120 originally. Their paired
gains are +39.7 pp [33.9, 45.1] and +9.1 pp [1.2, 17.2]. This arm also changes
old conflict weights and removes old factors; it is not a controlled comparison
of extraction alone. Strict-only replacement does not establish a ContraDoc
score-sensitivity improvement.

## What the evidence audit reveals

The ledger includes all 75 raw detector-flagged controls, all 38 newly flagged
graph controls, and 50 seeded newly recovered positives. Selected assistant
reviews are in [qualitative_control_review.json](qualitative_control_review.json).
They are exploratory, with no benchmark relabeling or independent human precision
estimate.

New positive recoveries include straightforward birth, founding and construction
date conflicts, plus conditional readings that align two PhDs, graduations,
lighting upgrades or career episodes. The same-event and exclusivity assumptions
are substantive and must remain visible. Strict-only results also improve, but
capture considerably less than the combined policy.

Several error types survive full-sentence verification:

- **Reported disagreement:** the Wistert biography and other statistical sources
  give different totals (`cdn-wiki_train_29438-orig`). Reporting both accounts
  does not commit the author to both totals. Similar problems occur with an
  allegation and an agency denial (`cdn-news_train_180-orig`).
- **Name spelling as logical conflict:** “Phillipa” versus “Philippa” survives
  projection even though the two sentences describe compatible actions
  (`cdn-wiki_train_28998-orig`). The London Session(s) Orchestra example is
  rejected at projection, showing that the bridge sometimes helps but is not a
  complete remedy.
- **Fiction/history and qualitative scope:** fictional Bathurst's age is compared
  with the historical person's age; “markedly weaker” and “slightly weaker” are
  treated as a strict contradiction without a defined degree scale.
- **Cross-target checking:** the single ChatProtect control alarm
  (`cp-c_c_glm0.75-3808-d1`) contrasts “round of 16” with “second round.” Its
  rationale relies on first-round tournament arithmetic in the prefix. A problem
  with one sentence's consistency with the prefix is insufficient evidence of a
  contradiction specifically between the two target claims.

Other controls contain plausible real inconsistencies: two birth years for
Jennifer Blow, an age inconsistent with a birth/enlistment date, and “five” total
hurricanes versus “five others.” Thus a control alarm is not automatically a
semantic false positive. The benchmark labels remain the basis of every count.

## Where to improve next

The largest remaining ContraDoc weakness is **replacement interpretation**.
Of 260 available replacement positives, 67 have no target candidate, 137 have
target candidates that are all rejected, seven lose recovery in projection, and
49 produce mapped detections. By comparison, insertions have only one proposal
miss, 34 verification misses, eight projection losses and 133 mapped detections.
The full funnel is in [contradoc_failure_funnel.json](contradoc_failure_funnel.json).

Inspection of seeded replacement misses shows both defensible compatibility
judgments and unresolved narrative meaning: an ally betraying someone, delight
versus outrage, helpful intent versus a harmful outcome, and claims involving
different suppliers or speakers. Increasing proposal volume alone would not
address the dominant rejection stage. No completed document search hit its
12-proposal limit.

The next controlled ablation should reuse candidates and separate author
commitment, reported disagreement, exact-name inconsistencies, and conflicts
requiring event/time/quantity assumptions. It should also require a conflict
witness involving both target claims. This builds on the existing v3 scope work
while measuring its recall cost explicitly; the current results do not justify
promoting v3, or making all contextual findings unconditional logical factors.

These full-corpus results include development examples. Recovery improves in
the newly processed subsets too, but ChatProtect topics were previously seen and
this is not an untouched held-out confirmation. No fresh original-miner run was
made: saved five-sample graphs supply the baseline. Keep this comparison as a
separate reported experiment, with both policies and the control tradeoff visible.
