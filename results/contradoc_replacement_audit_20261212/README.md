# ContraDoc replacement verification audit

The weakness is a mixture of **claim-fidelity errors, poorly targeted candidate
pairs, and a mismatch between benchmark contradictions and v2's acceptance
policy**. The earlier funnel correctly counted rejections, but overstated what
those counts tell us about the verifier: a candidate touching the edited sentence
need not contain the intended opposing claim. Simply making verification more
permissive would recover more benchmark labels while adding control alarms.

This audit uses the completed v2 Figure 3a run. It makes **zero new API calls**,
changes no detector prompts, and leaves the original experiment outputs intact.
All counts below use the same complete cases: 260 replacement positives,
176 insertion positives, and 434 clean documents. Twenty-one unavailable
ContraDoc evaluation rows are excluded and listed in `metrics.json`.

## What the rejection funnel actually establishes

| Outcome under combined v2 | Replacement | Insertion |
|---|---:|---:|
| No candidate touching the edit | 67 | 1 |
| All candidates touching the edit rejected | 137 | 34 |
| Accepted target finding lost during sentence mapping | 7 | 8 |
| Mapped target finding | 49 | 133 |
| Total | 260 | 176 |

The 137 rejected replacement documents break down into:

| Gold-reference localization | Documents |
|---|---:|
| A proposed pair reaches both evidence and a locatable reference | 63 |
| Reference locatable, but no proposed pair reaches both endpoints | 36 |
| No exactly locatable reference | 38 |

Thus **137 is not a count of demonstrated verifier errors**. For 36 cases the
proposer misses the annotated counterclaim despite touching the edited sentence;
38 cannot be classified this way. Even the 63 require semantic review: overlap
does not prove the selected predicates conflict, and the gold label may describe
a narrative tension rather than incompatible commitments.

Across all replacements, only **91/180 (50.6%)** reference-evaluable documents
have a candidate reaching both endpoints, compared with **163/167 (97.6%)**
insertions. Some replacement references repeat or contain the edited sentence.
Restricting evaluation to reference annotations disjoint from the evidence gives
78/144 (54.2%) replacements with a reference-reaching pair; among the 137 rejected
cases it gives 54/83. This stricter diagnostic still checks localization, not
semantic correctness. References can also be missing, truncated, or misspelled.

Among the 137 rejected documents, 75 have only `compatible` target verdicts,
42 only `pragmatic_tension`, and 20 both. Among the 63 with reference-reaching
pairs, those pairs are only compatible in 35 documents, only tension in 25,
and a mixture in three.

## Concrete failure mechanisms

The following are purposively selected assistant reviews, not an independently
adjudicated sample or an estimate of error prevalence. All proposed findings,
including competing decisions in the same document, are retained in
[case_reviews.json](case_reviews.json), along with source text and annotations.

### Source meaning can change during normalization

**Walmart, `cd-3489825766_2-b`.** The source says:

> providing the latest evidence of growing opposition for gay rights in the heartland.

The first verifier claim instead says:

> Walmart’s opposition to a religious freedom law was presented as evidence of growing support for gay rights in the heartland.

The verifier then declares compatibility with same-sex partner benefits. This
is a concrete polarity-preservation failure: the normalized proposition silently
repairs the anomalous source to fit the surrounding narrative. A second candidate
retains the literal phrase but explains that it does not establish opposition to
gay equality. Consequently, fixing the first claim is necessary for faithful
verification but does not by itself prove that the document will be recovered
under strict or combined policy. The awkward wording should remain explicit,
with ambiguity handled as ambiguity rather than replaced by its opposite.

**Liz's sandwich, `cd-3503017466_3-b`.** The edited sentence says Liz *thanks*
the writers for eating her sandwich and threatens to cut their faces. The sole
target candidate compares that entire sentence with a later airport sandwich
episode. The normalized claim keeps eating and the threat but drops “thanks
them.” Compatibility of the two sandwich episodes is defensible; the intended
thanks/threat contrast was never tested. This combines predicate-coverage and
candidate-selection failure. Thanks plus threat may itself be sarcasm or
pragmatic tension, so better coverage is not guaranteed logical recovery.

**Cuba/Venezuela, `cd-3489738259_4-b`.** The source calls Venezuela “Cuba's
biggest rival.” The explanation treats this as competition for headlines while
assessing Cuba's support for Maduro. That reinterpretation needs explicit
justification. Political rivalry and supporting a particular policy are not
intrinsically exclusive, so a faithful reading still needs a substantive conflict
test.

The implementation explains why the Walmart output survives validation:
[`parse_verification`](../../src/fact_reasoner/lcs/incompatibility.py) checks that
there are two nonempty claims, and `parse_verification_v2` checks the schema,
quoted anchors and verdict/assumption consistency. Neither establishes that the
normalized predicates and polarity preserve the source. Grounded quotes alone
do not establish faithful interpretation. This is an enforcement gap in a rule
the v2 prompt already states, not merely a missing prompt instruction.

### Some correct pairwise rejections conceal a proposal failure

**Saprobic fungus, `cd-3502252167_8-b`.** One sentence describes a “saprobic
fungus” deriving nutrients from “living plants.” Candidates compare that whole
sentence with plant-wall degradation or growth on decaying logs. One verifier
explicitly notices the saprobic/living-plants tension but rejects it because it
is internal to one endpoint. That is consistent with the cross-target rule.
The missing operation is to propose the two internal clauses separately and
check the ordinary lexical meaning of “saprobic”; external factual errors must
remain a separate category. Even successful clause detection would lie within
one existing sentence node and would not automatically produce a graph edge.

**Armitage, `cd-3488771836_2-b`.** The intended comparison is children disguised
as apprentices versus Edward pretending to be Armitage's grandson. The only
target pair instead contrasts being believed dead with being saved/disguised.
Its compatibility judgment is appropriate. The intended disguise comparison
needs retrieval first and then scrutiny of role identity/exclusivity.

**Watson, `cd-3488771839_1-b`.** The edit says Watson is called to arrest Holmes;
the reference concerns examining him or obtaining specialist help. The proposed
pairs concern Smith's arrest and Holmes's feigned illness. Neither tests the
annotated action/role contrast.

An inspection of proposal misses also finds same-sentence annotations, including
the lunar-eclipse geometry example (`cd-3489738255_4-b`), and expectation-based
edits, such as indifferent fans and a much-awaited guest appearance
(`cd-3503017483_7-b`). No-candidate cases therefore also mix coverage problems
with construct differences.

### Reconciliation can assume an unmentioned role, referent, or event

| Case | Reconciliation used | What should be checked |
|---|---|---|
| Agron, `cd-3499318686_5-b` | Earlier appearance could have been in a different role from Jenny Budosh | Is a different role established, or merely invented to reconcile “first appearance” with the earlier episode? |
| Nixon, `cd-3503017444_3-b` | “The US task force” could be a different task force from the denied carrier group | Resolve the definite antecedent and “in response”; the document supplies no alternative US task force antecedent. |
| Hinton, `cd-3489738264_2-b` | A custody order “had” occurred before the reported release | Does the text establish a reversal or another event, or does the dismissal/order describe the same release episode? |

These are candidates for controlled contextual review, not proven strict logical
errors. The v2 prompt already distinguishes supported reconciliation from added
assumptions. The weakness is that the model can label a speculative distinction
as ordinary or text-supported. A past order and later release can coexist;
the question is whether the discourse warrants that explanation in this case.
Similarly, an actor can play multiple roles. Absence of an explicit second role
does not establish uniqueness.

### Some rejections should be preserved

Examples include lower mortality for selected diseases versus higher overall
mortality with a different comparison population (`cd-3488771873_1-b`), two
interview invitations versus one admission (`cd-3489825764_5-b`), and drizzle
in parts of a state versus heavy rain at one location (`cd-3503017442_1-b`).

The source can also supply a reason for apparently conflicting behavior:
seduction despite repulsion occurs at someone else's behest
(`cd-3488771865_3-b`). One person's declaration of love does not establish
mutual love (`cd-3488771889_8-b`). Reported statements need separate treatment:
Mrs Hudson saying Holmes has not eaten can coexist with the narrator describing
normal eating in a story about deception (`cd-3488771839_11-b`). Accepting all
reported content as author commitment would repeat known control errors.

## How much is explained by the acceptance policy?

Reclassifying saved verdicts gives this zero-call ablation. Positive counts
require reaching the annotated edit; clean counts are any document alarm.

| Raw span policy | Replacements, n=260 | Insertions, n=176 | Clean alarms, n=434 |
|---|---:|---:|---:|
| Strict | 22 (8.5%) | 109 (61.9%) | 36 (8.3%) |
| Strict + contextual | 56 (21.5%) | 141 (80.1%) | 74 (17.1%) |
| Also include pragmatic tension | 118 (45.4%) | 150 (85.2%) | 109 (25.1%) |

Admitting tension adds 62 replacement target hits, but also 35 clean alarms.
These are **raw policy counts**, not sentence-graph detections or LCS outcomes.
Clean alarms are measured against benchmark labels; they are not automatically
semantic false positives. The broader policy could support a separate narrative
consistency warning, but these findings must not become logical conflict factors.

Replacement composition contributes to the difficulty. Emotion/Mood/Feeling
appears in 69 replacement documents and combined v2 recovers only 5; it recovers
8/13 insertions with that label. However, the gap also persists within broader
strata: local replacements recover 30/144 versus 51/67 insertions; global
replacements 14/47 versus 90/109; Content-labelled replacements 49/170 versus
84/108. These are descriptive comparisons with overlapping scope/type labels,
not a controlled estimate of an edit-operation effect. Full strata, including
document type, are in [metrics.json](metrics.json).

## Repair priorities and a controlled next experiment

1. **Audit claim fidelity before verdicts.** Extract the literal predicate,
   polarity, arguments and scope-bearing words with source spans. Independently
   check that normalized claims retain them. Flag semantic repair and dropped
   predicates; use a bounded repair pass. A word-presence check alone is
   insufficient because negation and paraphrase require semantic interpretation.
2. **Repair candidate coverage.** Inventory propositions in compound sentences
   and match their attributes/actions across the document. If a verifier notices
   an internal conflict or irrelevant endpoint, return it as feedback for a
   separate proposal pass, then independently verify the revised pair. Do not
   change cross-target verification into a search for any unrelated error.
3. **Require evidence for reconciliation.** Record the specific different event,
   role, antecedent, time, speaker, or quantity scope being invoked. Distinguish
   established differences, ordinary compatible semantics, and added hypotheses.
   Preserve conditional alignment assumptions and genuine ambiguity.
4. **Keep output categories separate.** Retain strict conflicts, conditional
   contextual findings, reported disagreements, and narrative tensions. A higher
   alert count is not sufficient evidence of better logical contradiction mining.

The next experiment should use four arms: frozen v2; repaired verification on
exactly the frozen candidates; repaired proposal with frozen v2 verification;
and both repairs. This separates verifier gains from candidate gains. Run the
same 260 replacements, 176 insertions and 434 controls in every arm, with gold
evidence and references available only to evaluation. Reviewed cases are
development examples; results on the remainder are still exploratory because
the corpus has already informed analysis. Freeze prompts before running and
report missing outputs rather than counting them as negatives.

Measure target and reference recovery, new clean alarms, lost previously
recovered positives, within-sentence findings, mapping losses and cost. Review
every changed positive verdict and every new control alarm for predicate
fidelity, justified alignment and a conflict involving both endpoints. Report
paired differences with source-family clustering. Neither policy widening nor
the proposed repairs have yet demonstrated new semantic recovery in this audit.

ContraDoc replacements are **detection-only** in the existing Figure 3a protocol.
Improving their verification therefore does not directly change panel a. Any
claim about that panel needs the repaired detector evaluated on insertion pairs,
followed by sentence mapping and rescoring. Within-sentence gains alone do not
enter the current two-node conflict representation.

## Reproduction and artifacts

From the repository root:

```sh
.venv/bin/python scripts/analyze_contradoc_replacements.py
```

The script uses only the standard library and the existing span-evaluation
module. It regenerates [metrics.json](metrics.json), the complete
[item_ledger.json](item_ledger.json), [case_reviews.json](case_reviews.json), and
[provenance.json](provenance.json). The latter records input and output hashes.
This report's qualitative judgments are manually written and are not generated
by the script.

Validation reproduces both frozen failure funnels, every saved strict/combined
target/document/reference metric, source-text hashes, and exact candidate
grounding for all 870 included documents. Seventeen selected case records retain
all candidate decisions and full source text for review.
