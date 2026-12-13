"""Check leakage and localization boundaries in the experimental contradiction audit."""

import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "ext_contradiction_debug",
    Path(__file__).resolve().parents[1] / "scripts/ext_contradiction_debug.py",
)
debug = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(debug)


def pair_item():
    texts = ["The tower is red.", "The tower is blue.",
             "Ada arrived on Monday.", "Ada arrived on Tuesday."]
    return {
        "response": " ".join(texts),
        "atoms": [{"id": f"a{i}", "text": text} for i, text in enumerate(texts)],
        "expected": {"dataset": "chatprotect", "s_atom": "a2", "s2_atom": "a3",
                     "contradiction": True, "nonfactual": "both"},
    }


def answer(q1, q2):
    return json.dumps({"label": "contradiction", "findings": [
        {"quote1": q1, "quote2": q2, "reason": "Incompatible descriptions."}
    ]})


def test_document_conflict_is_not_automatically_annotated_pair_detection():
    item = pair_item()
    result = debug.parse_answer(answer("The tower is red.", "The tower is blue."), item, "document")
    assert result["detected_document"]
    assert not result["detected_target"]
    result = debug.parse_answer(answer("Ada arrived on Tuesday.", "Ada arrived on Monday."), item, "pair")
    assert result["detected_target"]


def test_fabricated_witness_is_not_counted_as_detection():
    item = pair_item()
    result = debug.parse_answer(answer("Ada arrived on Monday.", "Ada never arrived."), item, "pair")
    assert not result["detected_document"]
    assert not result["detected_target"]
    assert len(result["ungrounded_findings"]) == 1


def test_internal_sentence_contradiction_can_be_localized():
    evidence = "Ada was alone, but Ben was with Ada."
    item = {"response": evidence, "atoms": [{"id": "a0", "text": evidence}],
            "expected": {"dataset": "contradoc", "check": "contradoc", "evidence": evidence}}
    result = debug.parse_answer(answer("Ada was alone", "Ben was with Ada"), item, "document")
    assert result["detected_target"]


def test_gold_metadata_never_enters_blind_document_or_pair_prompt():
    item = pair_item()
    for mode in ("pair", "document"):
        before = debug.make_prompt(item, mode)
        changed = json.loads(json.dumps(item))
        changed["expected"].update(contradiction=False, nonfactual="none", evidence="SECRET_GOLD")
        changed["atoms"][0]["factual"] = False
        assert debug.make_prompt(changed, mode) == before


@pytest.mark.parametrize("value", ["global, intra", "['global', 'intra']", ["global", "intra"]])
def test_multiscope_annotations_are_preserved(value):
    assert debug.scopes(value) == ["global", "intra"]


def test_contradiction_without_witnesses_is_an_error_not_a_negative():
    with pytest.raises(ValueError, match="Findings must agree"):
        debug.parse_answer('{"label":"contradiction","findings":[]}', pair_item(), "pair")
