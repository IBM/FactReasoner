"""Critical invariants of the approved, budgeted graph intervention."""

import asyncio
from collections import Counter
import json

import pytest

from fact_reasoner.exteval.augmentation import (
    BudgetStop, RunBudget, atom_spans, embedding, fixed_background, integrate,
    joint_verdict, map_candidate,
)
from fact_reasoner.exteval.exact import lambda_exact
from fact_reasoner.lcs.incompatibility import IncompatibilityError


def test_occurrences_and_whitespace_are_preserved():
    atoms = [{"id": "a0", "text": "X is open."}, {"id": "a1", "text": "X is open."},
             {"id": "a2", "text": "X is closed."}]
    text = "X is open.\nX  is open.\nX is closed."
    spans = atom_spans(text, atoms)
    assert spans[1]["start"] > spans[0]["end"]
    assert spans[1]["quote"] == "X  is open."
    candidate = {"left": spans[1], "right": spans[2]}
    mapped, error = map_candidate(candidate, spans)
    assert error is None and [s["id"] for s in mapped] == ["a1", "a2"]
    with pytest.raises(ValueError):
        atom_spans("X is closed.", atoms)


def test_same_atom_and_cross_atom_spans_do_not_become_edges():
    spans = atom_spans("A and B. C.", [{"id": "a0", "text": "A and B."}, {"id": "a1", "text": "C."}])
    assert map_candidate({"left": {"start": 0, "end": 1}, "right": {"start": 6, "end": 7}}, spans)[1] == "same_atom"
    assert map_candidate({"left": {"start": 0, "end": 10}, "right": {"start": 9, "end": 11}}, spans)[1] == "unmapped_or_cross_atom"


def test_legacy_punctuation_spacing_does_not_require_rewriting_source():
    spans = atom_spans('Mrs.Jacox said: "Yes!".', [{"id": "a0", "text": 'Mrs. Jacox said : " Yes! ".'}])
    assert spans[0]["quote"] == 'Mrs.Jacox said: "Yes!".'
    with pytest.raises(ValueError):
        atom_spans("The therapist.", [{"id": "a0", "text": "The the rapist."}])


def test_bridge_cannot_promote_a_contextual_span_to_strict():
    assert joint_verdict("contextual_incompatibility", "logical_incompatibility") == "contextual_incompatibility"
    assert joint_verdict("logical_incompatibility", "compatible") is None
    assert joint_verdict("logical_incompatibility", "uncertain") is None


def test_deduplication_preserves_original_supports_and_conflict_weights():
    old = [[0, 1, "exclusive", 0.6], [1, 2, "entailment", 0.9]]
    edges = [{"source": 1, "target": 0, "verdict": "logical_incompatibility"},
             {"source": 1, "target": 2, "verdict": "contextual_incompatibility"}]
    assert integrate(old, edges, "original") == old
    assert integrate(old, edges, "augment_strict") == old
    assert integrate(old, edges, "augment_combined") == old + [[1, 2, "contradiction", 0.72]]
    assert integrate(old, edges, "replace_strict") == [old[1], [0, 1, "contradiction", 0.72]]
    assert old == [[0, 1, "exclusive", 0.6], [1, 2, "entailment", 0.9]]


def test_counterfactual_embedding_removes_background_remine_changes():
    a = [{"id": "a0", "text": "A"}, {"id": "a1", "text": "B"}]
    b = [{"id": "a0", "text": "A"}, {"id": "a1", "text": "C"}, {"id": "a2", "text": "B"}]
    mapping = embedding(a, b, ["a1"])
    graph = fixed_background([[0, 1, "entailment", 0.8]],
                             [[0, 2, "entailment", 0.4], [1, 2, "contradiction", 0.72]], mapping, [1])
    assert graph == [[0, 2, "entailment", 0.8], [1, 2, "contradiction", 0.72]]
    b[2]["text"] = "D"
    with pytest.raises(ValueError):
        embedding(a, b, ["a1"])


def test_conflict_addition_lowers_exact_lambda_on_fixed_universe():
    old = [[0, 1, "entailment", 0.8]]
    augmented = integrate(old, [{"source": 1, "target": 2, "verdict": "logical_incompatibility"}], "augment_strict")
    assert lambda_exact(3, augmented)["lambda"] < lambda_exact(3, old)["lambda"]


async def test_budget_caps_concurrent_dispatch_and_survives_resume(tmp_path):
    path = tmp_path / "budget.json"
    budget = RunBudget(path, call_cap=2, token_cap=20000)
    reservations = await asyncio.gather(*(budget.reserve("hello") for _ in range(3)), return_exceptions=True)
    assert sum(isinstance(r, BudgetStop) for r in reservations) == 1
    assert budget.state["attempts"] == 2
    await budget.finish("1", {"prompt_tokens": 10, "completion_tokens": 20})
    restarted = RunBudget(path, call_cap=2, token_cap=20000)
    assert restarted.state["accounted_tokens"] == 30 + len("hello") + 4096 + 1024
    with pytest.raises(BudgetStop):
        await restarted.reserve("more")


async def test_token_cap_and_unknown_usage_cannot_be_bypassed(tmp_path):
    budget = RunBudget(tmp_path / "b.json", token_cap=5200)
    uid = await budget.reserve("hello")
    with pytest.raises(BudgetStop):
        await budget.reserve("hi")
    await budget.finish(uid)
    assert budget.state["accounted_tokens"] == 5125
    with pytest.raises(BudgetStop):
        await budget.reserve("hi")


async def test_prior_content_filter_is_never_resubmitted(tmp_path):
    from scripts.figure3a_experiment import BudgetDetector, digest

    class NoCalls:
        async def complete(self, prompt):
            raise AssertionError("Filtered input must not be resubmitted")
    detector = BudgetDetector(NoCalls(), model_key="mock", cache_dir=tmp_path, variant="v2")
    key = digest({"version": detector.version, "model": "mock", "stage": "verify", "prompt": "data"})
    (tmp_path / (key + ".json")).write_text(json.dumps({"key": key, "error": "filtered",
        "attempts": [{"finish_reason": "content_filter"}]}))
    with pytest.raises(IncompatibilityError, match="content_filter"):
        await detector._call("data", "verify", lambda x: x, Counter())


async def test_budget_stop_does_not_get_retried_as_model_failure(tmp_path):
    from scripts.figure3a_experiment import BudgetDetector

    class Limit:
        calls = 0
        async def complete(self, prompt):
            self.calls += 1
            raise BudgetStop("cap")
    client = Limit()
    detector = BudgetDetector(client, model_key="mock", cache_dir=tmp_path, variant="v2")
    with pytest.raises(BudgetStop):
        await detector._call("data", "verify", lambda x: x, Counter())
    assert client.calls == 1


def test_paired_report_distinguishes_recovery_from_a_new_control_alarm(tmp_path):
    from scripts.figure3a_analysis import ARMS, paired_scores, score
    from scripts.figure3a_experiment import save

    members, scored, pairs = {}, {}, []
    for uid, ds, label in (("cp-positive", "chatprotect", True), ("cp-control", "chatprotect", False),
                           ("cd-positive", "contradoc", True)):
        a, b = uid + "-a", uid + "-b"
        expected = {"check": "chatprotect" if ds == "chatprotect" else "contradoc",
                    "s_atom": "a0", "s2_atom": "a1", "evidence_atoms": ["a1"]}
        members[a] = {"n": 1}
        members[b] = {"n": 2, "dataset": ds, "expected": expected}
        pairs.append({"id": uid, "a": a, "b": b, "dataset": ds, "label": label,
                      "group": uid, "mapping": {"0": 0}, "inserted": [1]})
        old = ([[0, 1, "contradiction", 0.6]] if ds == "contradoc" else
               [] if label else [[0, 1, "entailment", 0.8]])
        edges = [{"source": 0, "target": 1, "verdict": "logical_incompatibility" if label else "contextual_incompatibility"}]
        scored[a], scored[b] = {"weights": {}}, {"weights": {}}
        for weight in (0.72, 0.5, 0.9):
            scored[a]["weights"][str(weight)] = {arm: {"graph": [], "scores": score(tmp_path, 1, []), "found": False} for arm in ARMS}
            scored[b]["weights"][str(weight)] = {}
            for arm in ARMS:
                graph = integrate(old, edges, arm, weight)
                scored[b]["weights"][str(weight)][arm] = {"graph": graph, "scores": score(tmp_path, 2, graph),
                    "found": any(r[2] in ("contradiction", "exclusive") for r in graph)}
    save(tmp_path / "manifest.json", {"pairs": pairs})
    _, summary = paired_scores(tmp_path, members, scored)
    positives = summary["0.72:independent_background:chatprotect:positive"]
    controls = summary["0.72:independent_background:chatprotect:control"]
    assert positives["original"]["common_lcs"]["tie"] == 1
    assert positives["augment_strict"]["paired_fall_difference"] == 1
    assert positives["augment_strict"]["paired_outcome_transitions"] == {"tie->fall": 1}
    assert controls["original"]["common_lcs"]["rise"] == 1
    assert controls["augment_strict"]["common_lcs"]["rise"] == 1
    assert controls["augment_combined"]["common_lcs"]["fall"] == 1
    assert controls["augment_combined"]["paired_outcome_transitions"] == {"rise->fall": 1}
    cd = summary["0.72:independent_background:contradoc:positive"]
    assert cd["augment_combined"]["common_lcs"] == cd["original"]["common_lcs"]


def test_raw_control_alarm_remains_auditable_when_projection_is_unavailable(tmp_path):
    from scripts.figure3a_analysis import detection_report
    from scripts.figure3a_experiment import save

    finding = {"candidate": {"left": {"quote": "A.", "start": 0, "end": 2},
                             "right": {"quote": "B.", "start": 3, "end": 5}},
               "verdict": "logical_incompatibility", "explanation": "Synthetic flagged control.",
               "interpretation": {"assumptions": []}}
    raw = {"dataset": "contradoc", "label": False, "text": "A. B.", "group": "source",
           "metadata": {}, "gold": {}}
    member = {"dataset": "contradoc", "role": "after", "job": "job", "evaluation": raw,
              "original": [], "previously_used": False, "expected": {"check": "contradoc_neg"}}
    save(tmp_path / "detections/job.json", {"detector": {"findings": [finding], "config": {"mode": "document"}}})
    save(tmp_path / "projections/control.json", {"error": "content_filter"})
    report = detection_report(tmp_path, {"control": member}, {})
    group = report["groups"]["contradoc:control:all"]
    assert group["complete"] == 0 and group["raw_available"] == 1
    assert group["raw_counts"]["combined"] == 1
    assert report["audit_control_flags"] == 0
    assert report["audit_all_detector_controls"] == 1
    assert "Synthetic flagged control." in (tmp_path / "EVIDENCE_AUDIT.md").read_text()
