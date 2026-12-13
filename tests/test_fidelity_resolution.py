"""Fidelity gating, bounded repair, evidence grounding and ablation isolation."""

from copy import deepcopy
import json

import pytest

from fact_reasoner.lcs.fidelity_resolution import (
    FidelityDetector, parse_checked, parse_frames, parse_proposals,
)
from fact_reasoner.lcs.incompatibility import IncompatibilityError, parse_candidates
from tests.test_incompatibility import Client, LEFT, RIGHT, TEXT, proposals


def pair():
    return parse_candidates(json.dumps(proposals((LEFT, RIGHT))), TEXT, maximum=1)[0]


def frames():
    return {"frames": [{"claim": span + ".", "predicates": [
        {"quote": span, "meaning": span, "operators": []}], "selected": [0]}
        for span in (LEFT, RIGHT)], "scope_notes": "Same gate and time.", "coverage_notes": "none"}


def checked(valid=True, verdict="logical_incompatibility"):
    return {"fidelity_valid": valid, "fidelity_issues": [] if valid else ["Polarity changed."],
            "verdict": verdict, "explanation": "Opposite gate states.", "coexistence": None,
            "interpretation": {"alignment": "same_explicit", "anchor_quotes": [{"source": "text", "quote": LEFT}],
                               "reconciliation": "none", "reconciliation_detail": "Same gate at the same time.",
                               "assumptions": []}}


def detector(client, **kwargs):
    return FidelityDetector(client, model_key="mock", attempts=1, **kwargs)


@pytest.mark.parametrize("change", ["quote", "operator", "index"])
def test_ungrounded_frames_fail(change):
    value = frames()
    if change == "quote":
        value["frames"][0]["predicates"][0]["quote"] = "The gate is unlocked"
    elif change == "operator":
        value["frames"][0]["predicates"][0]["operators"] = ["not"]
    else:
        value["frames"][0]["selected"] = [1]
    with pytest.raises(IncompatibilityError):
        parse_frames(json.dumps(value), pair())


def test_verifier_cannot_rewrite_claims():
    value = checked()
    value["claims"] = ["A silently repaired proposition", "Something else"]
    finding = parse_checked(json.dumps(value), pair(), frames(), TEXT, "")
    assert finding.claims == tuple(f["claim"] for f in frames()["frames"])


def test_reconciliation_needs_evidence_and_cannot_require_added_story():
    value = checked(verdict="compatible")
    value["interpretation"].update(reconciliation="text_supported", anchor_quotes=[])
    with pytest.raises(IncompatibilityError, match="needs evidence"):
        parse_checked(json.dumps(value), pair(), frames(), TEXT, "")
    value["interpretation"].update(reconciliation="requires_added_assumption")
    with pytest.raises(IncompatibilityError, match="unsupported reconciliation"):
        parse_checked(json.dumps(value), pair(), frames(), TEXT, "")


async def test_one_repair_then_independent_reverification(tmp_path):
    first = frames()
    first["frames"][0]["claim"] = "The gate is closed."
    client = Client(first, checked(False), frames(), checked())
    result = await detector(client, cache_dir=tmp_path).averify_candidates(TEXT, [pair()])
    assert len(client.prompts) == 4
    assert result.findings[0].accepted
    assert result.findings[0].claims[0] == LEFT + "."
    assert result.findings[0].interpretation["fidelity_history"][0]["frames"] == first
    assert result.stats["fidelity_repairs"] == 1
    # Replay is exact and cannot spend new calls.
    replay = await detector(Client(), cache_dir=tmp_path).averify_candidates(TEXT, [pair()])
    assert replay.findings == result.findings


async def test_persistent_fidelity_failure_is_uncertain_not_a_factor():
    client = Client(frames(), checked(False), frames(), checked(False))
    result = await detector(client).averify_candidates(TEXT, [pair()])
    assert len(client.prompts) == 4
    assert result.findings[0].verdict == "uncertain"
    assert result.to_mining_result(include_contextual=True).relations == []


async def test_proposal_receives_only_text_and_candidates():
    response = {**proposals((LEFT, RIGHT)), "inventory": [
        {"quote": LEFT, "predicates": ["is open"]}]}
    client = Client(response)
    result = await detector(client).propose_repairs(TEXT, [])
    payload = json.loads(client.prompts[0].splitlines()[-1])
    assert set(payload) == {"text", "existing_pairs"}
    assert len(result["candidates"]) == 1
    wrong = deepcopy(response)
    wrong["inventory"][0]["predicates"] = ["is closed"]
    with pytest.raises(IncompatibilityError, match="not grounded"):
        parse_proposals(json.dumps(wrong), TEXT, 12)


async def test_fixed_candidates_never_invoke_search_and_tension_stays_separate():
    value = checked(verdict="pragmatic_tension")
    client = Client(frames(), value)
    result = await detector(client).averify_candidates(TEXT, [pair()])
    assert len(client.prompts) == 2
    assert result.findings[0].verdict == "pragmatic_tension"
    assert result.to_mining_result(include_contextual=True).relations == []
