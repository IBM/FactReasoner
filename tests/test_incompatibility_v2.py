"""Event-alignment evidence and explicit separation of contextual assumptions."""

import json

import pytest

from fact_reasoner.exteval.incompatibility import detection_metrics
from fact_reasoner.lcs.incompatibility import (
    IncompatibilityDetector, IncompatibilityError, parse_candidates, parse_verification_v2,
)
from tests.test_incompatibility import Client, LEFT, RIGHT, TEXT, proposals, verdict


def verified(label="logical_incompatibility", **audit):
    return {**verdict(label), "interpretation": {
        "alignment": "same_explicit", "anchor_quotes": [{"source": "text", "quote": LEFT}],
        "reconciliation": "none", "assumptions": [], **audit}}


def engine(client, **kwargs):
    return IncompatibilityDetector(client, variant="v2", model_key="mock", attempts=1, **kwargs)


async def test_known_pair_is_verified_without_proposal_gate():
    client = Client(verified())
    result = await engine(client, samples=2).adetect_pair(LEFT, RIGHT)
    assert len(client.prompts) == 1
    assert len(result.incompatibilities) == 1
    assert result.findings[0].candidate.proposal_samples == ()
    assert result.stats["direct_pair_candidates"] == 1
    assert result.config["version"] == "incompatibility-v2"


async def test_complementary_document_searches_are_union_candidates():
    client = Client(proposals((LEFT, RIGHT)), proposals(), verified())
    result = await engine(client, samples=2).adetect(TEXT)
    assert len(client.prompts) == 3
    assert client.prompts[0].startswith("Search focus: repeated entities")
    assert client.prompts[1].startswith("Search focus: local and within-sentence")
    assert result.findings[0].candidate.proposal_samples == (0,)


async def test_contextual_findings_require_explicit_graph_opt_in():
    client = Client(verified("contextual_incompatibility", alignment="inferred_same",
                             reconciliation="requires_added_assumption",
                             assumptions=["The two descriptions concern the same time."]))
    result = await engine(client).adetect_pair(LEFT, RIGHT)
    assert not result.incompatibilities and len(result.contextual_incompatibilities) == 1
    assert result.to_mining_result().relations == []
    graph = result.to_mining_result(include_contextual=True)
    assert len(graph.relations) == 1
    relation = graph.relations[0]
    assert relation.provenance["detector_version"] == "incompatibility-v2"
    assert relation.provenance["verdict"] == "contextual_incompatibility"
    assert relation.provenance["interpretation"]["assumptions"]
    row = {"dataset": "chatprotect", "first": LEFT, "second": RIGHT, "gold": {}}
    assert not detection_metrics(row, result.to_json())["detected_target"]
    assert detection_metrics(row, result.to_json(), include_contextual=True)["detected_target"]


@pytest.mark.parametrize("answer", [
    verified(alignment="inferred_same"),
    verified(assumptions=["It is the same event."]),
    verified(anchor_quotes=[]),
    verified(anchor_quotes=[{"source": "text", "quote": "Later, the gate reopened."}]),
    verified("contextual_incompatibility"),
    verified("contextual_incompatibility", alignment="inferred_same"),
    verified("compatible", reconciliation="requires_added_assumption"),
    verified("compatible", reconciliation="unclear"),
])
def test_unsupported_interpretations_are_rejected(answer):
    pair = parse_candidates(json.dumps(proposals((LEFT, RIGHT))), TEXT, maximum=1)[0]
    with pytest.raises(IncompatibilityError):
        parse_verification_v2(json.dumps(answer), pair, TEXT, "")


async def test_fixed_candidate_ablation_does_not_call_proposer():
    pairs = parse_candidates(json.dumps(proposals((LEFT, RIGHT))), TEXT, maximum=1)
    client = Client(verified())
    result = await engine(client).averify_candidates(TEXT, pairs)
    assert len(client.prompts) == 1
    assert result.config["candidate_source"] == "supplied"
    with pytest.raises(IncompatibilityError, match="grounded"):
        await engine(Client()).averify_candidates("Another source.", pairs)


async def test_v1_and_v2_caches_do_not_mix(tmp_path):
    old = Client(proposals((LEFT, RIGHT)), verdict())
    await IncompatibilityDetector(old, model_key="mock", cache_dir=tmp_path).adetect(TEXT)
    new = Client(proposals((LEFT, RIGHT)), verified())
    await engine(new, cache_dir=tmp_path).adetect(TEXT)
    assert len(new.prompts) == 2
    assert len(list(tmp_path.glob("*.json"))) == 4
