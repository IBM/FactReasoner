"""Reproduce the replacement audit from saved v2 outputs; no model calls.

Run from any directory with Python 3.10+. Only the standard library is needed.
Gold evidence is used exclusively for this retrospective evaluation.
"""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/incompatibility_v2_figure3a_20261212"
OUT = ROOT / "results/contradoc_replacement_audit_20261212"
EVAL_PATH = ROOT / "src/fact_reasoner/exteval/incompatibility.py"
spec = importlib.util.spec_from_file_location("span_evaluation", EVAL_PATH)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)

POLICIES = {
    "strict": {"logical_incompatibility"},
    "combined": {"logical_incompatibility", "contextual_incompatibility"},
    "including_tension": {
        "logical_incompatibility", "contextual_incompatibility", "pragmatic_tension"
    },
}
CASES = {
    "cd-3489825766_2-b": "Polarity changed in normalization; second candidate also rationalizes the wording.",
    "cd-3503017466_3-b": "Edited predicate omitted; proposed pair misses thanks versus threat.",
    "cd-3489738259_4-b": "Political rivalry reinterpreted as competition for headlines.",
    "cd-3502252167_8-b": "Internal saprobic/living-plants conflict needs separate clause endpoints.",
    "cd-3488771836_2-b": "Proposer misses annotated apprentice/grandson comparison.",
    "cd-3488771839_1-b": "Proposer misses annotated arrest/examination comparison.",
    "cd-3499318686_5-b": "Reconciliation posits a prior different acting role.",
    "cd-3503017444_3-b": "Definite US task force reinterpreted as an unrelated task force.",
    "cd-3489738264_2-b": "Earlier custody order reconciled with release without established intervening change.",
    "cd-3488771873_1-b": "Defensible distinction between disease-specific and overall mortality/populations.",
    "cd-3489825764_5-b": "Defensible distinction between interview invitations and admissions.",
    "cd-3503017442_1-b": "Defensible distinction between parts of a state and a specific location.",
    "cd-3488771865_3-b": "Text supplies a motive for seduction despite repulsion.",
    "cd-3488771889_8-b": "Unreciprocated love is compatible with absence of mutual love.",
    "cd-3488771839_11-b": "Reported lack of eating versus narrator assertion; attribution matters.",
    "cd-3489738255_4-b": "No target candidate; same-sentence reference to eclipse geometry.",
    "cd-3503017483_7-b": "No target candidate; indifferent fans versus much-awaited appearance.",
}


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def read(path):
        content = path.read_bytes()
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    rows = read(SOURCE / "detection_items.json")
    members = read(SOURCE / "inputs/members.json")
    frozen_funnel = read(SOURCE / "contradoc_failure_funnel.json")
    ledger, excluded, reviews = [], [], []
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["dataset"] != "contradoc":
            continue
        if row["detection_error"] or row["projection_error"]:
            excluded.append({k: row[k] for k in (
                "id", "label", "edit", "detection_error", "projection_error"
            )})
            continue
        member = members[row["id"]]
        raw = member["evaluation"]
        detector = read(SOURCE / "detections" / (member["job"] + ".json"))["detector"]
        assert detector["text_sha256"] == hashlib.sha256(raw["text"].encode()).hexdigest()
        # Reference annotations can duplicate/contain the edited sentence itself.
        gold = raw["gold"]
        references = gold.get("reference_spans", [])
        separate = [span for span in references if all(
            min(span[1], ev[1]) <= max(span[0], ev[0])
            for ev in gold.get("evidence_spans", [])
        )]
        disjoint_raw = {**raw, "gold": {**gold, "reference_spans": separate}}
        findings = []
        for index, finding in enumerate(detector["findings"]):
            candidate = finding["candidate"]
            for side in ("left", "right"):
                span = candidate[side]
                assert raw["text"][span["start"]:span["end"]] == span["quote"]
            findings.append({
                "index": index,
                "target_hit": evaluation.matches_target(raw, candidate, mode=detector["config"]["mode"]),
                "reference_hit": evaluation.matches_reference(raw, candidate) is True,
                "separate_reference_hit": evaluation.matches_reference(disjoint_raw, candidate) is True,
                **finding,
            })
        policies = {}
        for policy, verdicts in POLICIES.items():
            accepted = [f for f in findings if f["verdict"] in verdicts]
            policies[policy] = {
                "target": any(f["target_hit"] for f in accepted),
                "document": bool(accepted),
                "reference": any(f["reference_hit"] for f in accepted),
                "separate_reference": any(f["separate_reference_hit"] for f in accepted),
            }
        candidate_target = any(f["target_hit"] for f in findings)
        for policy in ("strict", "combined"):
            for metric in ("target", "document", "reference"):
                assert policies[policy][metric] == row["raw_" + policy]["detected_" + metric], row["id"]
        assert candidate_target == row["raw_combined"]["candidate_target"]
        assert bool(references) == row["raw_combined"]["reference_evaluable"]
        stage = None
        if raw["label"]:
            stage = ("mapped" if row["mapped_combined"] else
                     "lost_in_projection" if policies["combined"]["target"] else
                     "all_target_candidates_rejected" if candidate_target else
                     "no_target_candidate")
        record = {
            "id": row["id"], "group": row["group"], "label": raw["label"],
            "population": row["edit"] if raw["label"] else "Clean",
            "metadata": raw["metadata"], "gold": gold,
            "source_detection": str((SOURCE / "detections" / (member["job"] + ".json")).relative_to(ROOT)),
            "stage": stage, "candidate_target": candidate_target,
            "reference_evaluable": bool(references),
            "separate_reference_evaluable": bool(separate),
            "candidate_reference": any(f["reference_hit"] for f in findings),
            "candidate_separate_reference": any(f["separate_reference_hit"] for f in findings),
            "policies": policies, "mapped_combined": row["mapped_combined"],
            "findings": findings,
        }
        ledger.append(record)
        if row["id"] in CASES:
            reviews.append({**deepcopy(record), "review_note": CASES[row["id"]], "text": raw["text"]})

    def counts(items):
        result = {"n": len(items)}
        for key in ("candidate_target", "reference_evaluable", "separate_reference_evaluable",
                    "candidate_reference", "candidate_separate_reference", "mapped_combined"):
            result[key] = sum(r[key] for r in items)
        result["policies"] = {policy: {
            metric: sum(r["policies"][policy][metric] for r in items)
            for metric in ("target", "document", "reference", "separate_reference")
        } for policy in POLICIES}
        return result

    populations, strata = {}, {}
    for population in ("Replace", "Insert", "Clean"):
        items = [r for r in ledger if r["population"] == population]
        stages = {stage: counts([r for r in items if r["stage"] == stage])
                  for stage in sorted({r["stage"] for r in items if r["stage"]})}
        populations[population] = {**counts(items), "stages": stages}
        if population != "Clean":
            assert {s: c["n"] for s, c in stages.items()} == frozen_funnel[population]["stages"]
    for field in ("scopes", "types", "doc_type"):
        groups = defaultdict(list)
        for record in ledger:
            if not record["label"]:
                continue
            values = record["metadata"][field]
            for value in ([values] if isinstance(values, str) else values):
                groups[value, record["population"]].append(record)
        strata[field] = {value: {pop: counts(groups[value, pop]) for pop in ("Insert", "Replace")}
                         for value in sorted({value for value, _ in groups})}
    rejected = [r for r in ledger if r["population"] == "Replace" and r["stage"] == "all_target_candidates_rejected"]
    verdict_sets = {}
    for hit in ("target_hit", "reference_hit"):
        verdict_sets[hit] = dict(Counter(
            "+".join(sorted({f["verdict"] for f in r["findings"] if f[hit]})) or "no_matching_pair"
            for r in rejected
        ))
    assert len(reviews) == len(CASES)
    metrics = {
        "description": "Offline complete-case v2 audit. All policy counts are raw spans, not LCS results.",
        "definitions": {
            "target": "At least one candidate endpoint overlaps the edited evidence; controls count any alarm.",
            "reference": "Both endpoints reach evidence/reference spans under the existing overlap rule; localization proxy only.",
            "separate_reference": "Reference annotation must not overlap the evidence annotation at all; still a localization proxy.",
            "including_tension": "Descriptive alert-policy ablation only; never exported as logical graph edges.",
            "strata": "Scopes and types can overlap; strata are descriptive, not matched causal comparisons.",
            "reviews": "Purposively selected assistant reviews, not independent human adjudication or error prevalence estimates.",
        },
        "populations": populations, "strata": strata,
        "rejected_replacement_verdict_sets": verdict_sets,
        "excluded": excluded,
    }
    save("metrics.json", metrics)
    save("item_ledger.json", ledger)
    save("case_reviews.json", reviews)
    for path in (EVAL_PATH, Path(__file__), ROOT / "src/fact_reasoner/lcs/incompatibility_prompts.py",
                 ROOT / "src/fact_reasoner/lcs/incompatibility.py"):
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    save("provenance.json", {
        "new_api_calls": 0, "input_sha256": dict(sorted(inputs.items())),
        "output_sha256": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
                          for name in ("metrics.json", "item_ledger.json", "case_reviews.json")},
        "validation": "Recomputed every strict/combined raw metric, grounded every candidate, reproduced frozen failure funnels.",
    })
    print(json.dumps({"populations": populations, "reviewed_examples": len(reviews), "excluded": len(excluded)}, indent=2))


if __name__ == "__main__":
    main()
