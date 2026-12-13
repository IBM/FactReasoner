"""Exact scope checks: grounding, attribution, interval arithmetic and orchestration."""

from copy import deepcopy
import json

import pytest

from fact_reasoner.lcs.incompatibility import IncompatibilityDetector, IncompatibilityError, parse_candidates
from fact_reasoner.lcs.scope_resolution import numeric_check, parse_scope, parse_scoped_verdict
from tests.test_incompatibility import Client, LEFT, RIGHT, TEXT, proposals


def pair():
    return parse_candidates(json.dumps(proposals((LEFT, RIGHT))), TEXT, maximum=1)[0]


def scope():
    anchor = [{"source": "text", "quote": LEFT}]
    return {"frames": [
        {"claim": claim, "witness": claim, "speaker": {"holder": "author", "mode": "author_assertion"},
         "event": "gate state", "time": "noon", "quantity": None} for claim in (LEFT, RIGHT)],
        "comparison": "state_value",
        "links": {"event": "same_explicit", "time": "same", "commitment": "joint", "quantity": "not_numeric"},
        "evidence": {"event": deepcopy(anchor), "time": deepcopy(anchor), "commitment": [], "quantity": []},
        "assumptions": [], "explanation": "The two descriptions concern the same gate."}


def quantity(low, high, unit="count", **kwargs):
    return {"lower": str(low) if low is not None else None, "upper": str(high) if high is not None else None,
            "lower_inclusive": True, "upper_inclusive": True, "unit": unit, "per": None,
            "measure": "amount", "population": "bin", "period": "now", "aggregation": "total",
            "quote": LEFT, **kwargs}


def numeric(a, b, relation="same"):
    obj = scope()
    obj["comparison"] = "quantity"
    obj["links"]["quantity"] = relation
    obj["evidence"]["quantity"] = [{"source": "text", "quote": LEFT}]
    obj["frames"][0]["quantity"], obj["frames"][1]["quantity"] = a, b
    return obj


def decision(verdict="logical_incompatibility", valid=True):
    return json.dumps({"scope_valid": valid, "verdict": verdict, "explanation": "Model sees opposing values.", "coexistence": None})


@pytest.mark.parametrize("a,b,expected", [
    (quantity(0, 600000000), quantity(100, 100), "overlap"),
    (quantity(10, None), quantity(None, 7), "disjoint"),
    (quantity(0, 10), quantity(10, 20), "overlap"),
    (quantity(0, 10, upper_inclusive=False), quantity(10, 20), "disjoint"),
    (quantity(2, 2, "kilometer"), quantity(2000, 2000, "meter"), "overlap"),
    (quantity(50, 50, "percent"), quantity("0.5", "0.5", "fraction"), "overlap"),
    (quantity(100, 100, per="minute"), quantity(6000, 6000, per="hour"), "overlap"),
    (quantity(100, 100, per="minute"), quantity(2, 2, per="second"), "disjoint"),
    (quantity(1, 1), quantity(2, 2, "week"), "different_scope"),
    (quantity(2, 2), quantity(2, 2, population="other bin"), "unresolved"),
])
def test_numeric_ranges_units_rates_and_domains(a, b, expected):
    assert numeric_check(numeric(a, b))["status"] == expected


def test_subset_exceeds_whole_even_across_contained_periods():
    small = quantity(3, 3, period="January", population="January events")
    whole = quantity(2, 2, period="whole season", population="all events")
    assert numeric_check(numeric(small, whole, "left_subset"))["status"] == "disjoint"
    assert numeric_check(numeric(whole, small, "right_subset"))["status"] == "disjoint"
    small["lower"], small["upper"] = "1", "1"
    assert numeric_check(numeric(small, whole, "left_subset"))["status"] == "unresolved"


def test_subset_percentages_do_not_compare_different_denominators():
    assert numeric_check(numeric(quantity(80, 80, "percent"), quantity(20, 20, "percent"), "left_subset"))["status"] == "unresolved"


def test_distinct_interval_totals_are_not_added_to_a_global_total():
    obj = numeric(quantity(1, 1, "week", period="January"), quantity(2, 2, "week", period="February"), "different")
    result = parse_scoped_verdict(decision(), pair(), obj)
    assert result.verdict == "compatible"
    assert result.interpretation["policy_gates"] == ["different_numeric_scopes"]


def test_two_attributed_sources_cannot_become_an_author_contradiction():
    obj = scope()
    obj["frames"][0]["speaker"] = {"holder": "source A", "mode": "attributed_content"}
    obj["frames"][1]["speaker"] = {"holder": "source B", "mode": "attributed_content"}
    result = parse_scoped_verdict(decision(), pair(), obj)
    assert result.verdict == "reported_disagreement" and not result.accepted


def test_speech_events_can_conflict_without_stripping_report_operators():
    obj = scope()
    for f in obj["frames"]:
        f["speaker"]["mode"] = "speech_event"
    assert parse_scoped_verdict(decision(), pair(), obj).accepted


@pytest.mark.parametrize("kind,expected", [("state_value", "compatible"), ("event_attribute", "logical_incompatibility")])
def test_situation_time_is_separate_from_asserted_event_time(kind, expected):
    obj = scope()
    obj["comparison"], obj["links"]["time"] = kind, "different"
    assert parse_scoped_verdict(decision(), pair(), obj).verdict == expected


@pytest.mark.parametrize("mode", ["hypothesis", "retracted"])
def test_nonasserted_or_retracted_content_is_not_joint_commitment(mode):
    obj = scope()
    obj["frames"][0]["speaker"]["mode"] = mode
    assert parse_scoped_verdict(decision(), pair(), obj).verdict == "compatible"


@pytest.mark.parametrize("verdict", ["logical_incompatibility", "reported_disagreement"])
def test_explicit_correction_takes_precedence_over_attribution(verdict):
    obj = scope()
    obj["frames"][0]["speaker"]["mode"] = "attributed_content"
    obj["links"]["commitment"] = "nonasserted"
    assert parse_scoped_verdict(decision(verdict), pair(), obj).verdict == "compatible"


def test_unverified_frame_cannot_be_used_as_a_negative_or_positive_claim():
    assert parse_scoped_verdict(decision(valid=False), pair(), scope()).verdict == "uncertain"


def test_inferred_identity_stays_conditional():
    obj = scope()
    obj["links"]["event"] = "inferred_same"
    obj["assumptions"] = ["Both describe the same time."]
    result = parse_scoped_verdict(decision(), pair(), obj)
    assert result.verdict == "contextual_incompatibility"
    assert result.interpretation["model_verdict"] == "logical_incompatibility"


@pytest.mark.parametrize("verdict", ["logical_incompatibility", "contextual_incompatibility"])
def test_verifier_can_record_an_additional_exclusivity_assumption(verdict):
    reply = json.loads(decision(verdict))
    reply["assumptions"] = ["The event had only one location."]
    result = parse_scoped_verdict(json.dumps(reply), pair(), scope())
    assert result.verdict == "contextual_incompatibility"
    assert result.interpretation["verification_assumptions"] == reply["assumptions"]


@pytest.mark.parametrize("field", ["lower", "upper", "per"])
def test_absent_numeric_fields_must_be_explicit_nulls(field):
    obj = numeric(quantity(0, 10), quantity(3, 3))
    obj["frames"][0]["quantity"].pop(field)
    with pytest.raises(IncompatibilityError):
        parse_scope(json.dumps(obj), pair(), TEXT, "")


@pytest.mark.parametrize("change", [
    lambda o: o["frames"][0].update(witness="missing source quotation"),
    lambda o: o["evidence"]["time"][0].update(quote="later"),
    lambda o: o["frames"][0]["speaker"].update(mode="endorse_everything"),
    lambda o: o["evidence"].update(event=[]),
    lambda o: o["frames"][0].pop("quantity"),
])
def test_grounding_and_scope_schema_are_strict(change):
    obj = scope()
    change(obj)
    with pytest.raises(IncompatibilityError):
        parse_scope(json.dumps(obj), pair(), TEXT, "")


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "1e999", True, 3])
def test_invalid_numeric_bounds_are_not_silently_coerced(bad):
    obj = numeric(quantity(0, 10), quantity(3, 3))
    obj["frames"][0]["quantity"]["lower"] = bad
    with pytest.raises(IncompatibilityError):
        parse_scope(json.dumps(obj), pair(), TEXT, "")


async def test_v3_resolves_then_verifies_and_preserves_frame_provenance(tmp_path):
    client = Client(scope(), json.loads(decision()))
    detector = IncompatibilityDetector(client, model_key="mock", variant="v3", attempts=1, cache_dir=tmp_path)
    result = await detector.adetect_pair(LEFT, RIGHT)
    assert len(client.prompts) == 2
    assert result.config["version"] == "incompatibility-v3"
    assert "scope_frames" in json.loads(client.prompts[1].splitlines()[-1])
    assert result.incompatibilities[0].interpretation["scope"]["frames"][0]["witness"] == LEFT
    assert result.to_mining_result().relations[0].provenance["detector_version"] == "incompatibility-v3"
    again = await detector.adetect_pair(LEFT, RIGHT)
    assert again.stats["cached_calls"] == 2
    assert len(client.prompts) == 2


async def test_reported_disagreements_never_enter_even_conditional_graphs():
    obj = scope()
    obj["frames"][0]["speaker"]["mode"] = "attributed_content"
    result = await IncompatibilityDetector(Client(obj, json.loads(decision())), model_key="mock", variant="v3").adetect_pair(LEFT, RIGHT)
    assert len(result.reported_disagreements) == 1
    assert result.to_mining_result(include_contextual=True).relations == []


@pytest.mark.parametrize("repaired_valid", [True, False])
async def test_invalid_scope_gets_one_independently_verified_repair(repaired_valid):
    client = Client(scope(), json.loads(decision(valid=False)), scope(),
                    json.loads(decision(valid=repaired_valid)))
    result = await IncompatibilityDetector(client, model_key="mock", variant="v3").adetect_pair(LEFT, RIGHT)
    assert len(client.prompts) == 4
    assert "reader_feedback" in json.loads(client.prompts[2].splitlines()[-1])
    assert "reader_feedback" not in json.loads(client.prompts[3].splitlines()[-1])
    assert result.stats["scope_repair_attempts"] == 1
    assert result.stats["scope_repairs_verified"] == int(repaired_valid)
    finding = result.findings[0]
    assert finding.verdict == ("logical_incompatibility" if repaired_valid else "uncertain")
    assert len(finding.interpretation["scope_history"]) == 1
    assert not finding.interpretation["scope_history"][0]["scope_valid"]
