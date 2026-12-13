"""Evidence, verification gates and cache behavior without a model service."""

import asyncio
import json

import pytest

from fact_reasoner.lcs.incompatibility import (
    DetectionResult, IncompatibilityDetector, IncompatibilityError,
    locate_span, parse_candidates, parse_verification,
)


TEXT = "The gate is open, but the gate is closed."
LEFT, RIGHT = "The gate is open", "the gate is closed"


def proposals(*pairs):
    return {"candidates": [{"left": {"quote": a}, "right": {"quote": b}} for a, b in pairs]}


def verdict(label="logical_incompatibility"):
    return {"verdict": label, "claims": ["The gate is open.", "The gate is closed."],
            "explanation": "The same gate at the same time has opposing states.", "coexistence": None}


class Client:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []

    async def complete(self, prompt):
        self.prompts.append(prompt)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return {"text": json.dumps(output), "finish_reason": "stop",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


def detector(client, **kwargs):
    return IncompatibilityDetector(client, model_key="mock-v1", attempts=1, **kwargs)


def test_exact_quotes_and_ambiguous_occurrence():
    text = "café\nopen; café\nopen"
    with pytest.raises(IncompatibilityError, match="explicit occurrence"):
        locate_span(text, {"quote": "café"})
    span = locate_span(text, {"quote": "café", "occurrence": 1})
    assert span.start == 11
    assert text[span.start:span.end] == span.quote
    for bad in ({"quote": "cafe"}, {"quote": "café", "occurrence": True},
                {"quote": "café", "occurrence": -1}, {"quote": ""}):
        with pytest.raises(IncompatibilityError):
            locate_span(text, bad)


def test_overlapping_evidence_is_rejected():
    with pytest.raises(IncompatibilityError, match="non-overlapping"):
        parse_candidates(json.dumps(proposals((LEFT, "gate is open"))), TEXT, maximum=2)


@pytest.mark.asyncio
async def test_within_sentence_graph_and_verification_provenance(tmp_path):
    client = Client(proposals((LEFT, RIGHT)), verdict())
    result = await detector(client, cache_dir=tmp_path).adetect(TEXT)
    assert len(result.incompatibilities) == 1
    assert result.findings[0].candidate.proposal_samples == (0,)
    graph = result.to_mining_result()
    assert len(graph.atoms) == 2
    assert len(graph.relations) == 1
    relation = graph.relations[0]
    assert relation.level2_sense == "Incompatibility"
    assert relation.level1_type == "contradiction"
    assert relation.provenance["origin"] == "detected_incompatibility"
    assert graph.config["committed_world"] == "all_true"
    assert graph.config["node_priors"] == {"a0": 0.5, "a1": 0.5}
    assert result.stats["fresh_calls"] == 2
    assert result.stats["prompt_tokens"] == 10
    json.dumps(graph.to_json())
    json.dumps(result.to_json())
    payload = json.loads(client.prompts[1].splitlines()[-1])
    assert set(payload) == {"text", "context", "left_span", "right_span"}
    for side in ("left_span", "right_span"):
        span = payload[side]
        assert TEXT[span["start"]:span["end"]] == span["quote"]


@pytest.mark.parametrize("label", ["pragmatic_tension", "external_knowledge", "compatible", "uncertain"])
async def test_only_logical_incompatibilities_become_edges(label):
    result = await detector(Client(proposals((LEFT, RIGHT)), verdict(label))).adetect(TEXT)
    assert len(result.findings) == 1
    assert result.incompatibilities == []
    graph = result.to_mining_result()
    assert graph.atoms == {} and graph.relations == []
    assert result.to_json()["verdict_counts"] == {label: 1}


async def test_union_of_samples_deduplicates_reversed_pairs(tmp_path):
    client = Client(proposals((LEFT, RIGHT), (RIGHT, LEFT)), proposals(), verdict())
    result = await detector(client, samples=2, cache_dir=tmp_path).adetect(TEXT)
    assert len(result.findings) == 1  # one of two samples is enough to propose
    assert len(client.prompts) == 3
    assert result.findings[0].candidate.proposal_samples == (0,)
    assert len(list(tmp_path.glob("*.json"))) == 3


async def test_repeated_samples_keep_support_indices():
    result = await detector(Client(proposals((LEFT, RIGHT)), proposals((RIGHT, LEFT)), verdict()),
                            samples=2).adetect(TEXT)
    assert result.findings[0].candidate.proposal_samples == (0, 1)


async def test_pair_boundaries_and_context_are_not_endpoints():
    first, second = "The gate is open.", "The gate is closed."
    client = Client(proposals((first, second)), verdict())
    result = await detector(client).adetect_pair(first, second, context="At noon.")
    assert result.config["mode"] == "pair"
    assert result.findings[0].candidate.right.start == len(first) + 2
    with pytest.raises(IncompatibilityError):
        await detector(Client(proposals(("At noon.", second)))).adetect_pair(first, second, context="At noon.")
    with pytest.raises(IncompatibilityError):
        await detector(Client(proposals(("The gate", "is open")))).adetect_pair(first, second)


async def test_cached_results_and_concurrent_requests_do_not_rebill(tmp_path):
    client = Client(proposals((LEFT, RIGHT)), verdict())
    engine = detector(client, cache_dir=tmp_path)
    a, b = await asyncio.gather(engine.adetect(TEXT), engine.adetect(TEXT))
    assert a.findings == b.findings
    assert len(client.prompts) == 2
    again = await detector(Client(), cache_dir=tmp_path).adetect(TEXT)
    assert again.findings == a.findings and again.stats["cached_calls"] == 2
    changed = Client(proposals())
    await IncompatibilityDetector(changed, model_key="mock-v2", cache_dir=tmp_path).adetect(TEXT)
    assert len(changed.prompts) == 1
    context_changed = Client(proposals())
    await detector(context_changed, cache_dir=tmp_path).adetect(TEXT, context="Later.")
    assert len(context_changed.prompts) == 1


async def test_failures_cannot_be_negative_results(tmp_path):
    bad = detector(Client({"candidates": "none"}), cache_dir=tmp_path)
    with pytest.raises(IncompatibilityError, match="failed after"):
        await bad.adetect(TEXT)
    # A failed cache entry is not reused as an empty candidate set.
    good = await detector(Client(proposals()), cache_dir=tmp_path).adetect(TEXT)
    assert good.findings == [] and good.stats["fresh_calls"] == 1


async def test_truncated_response_is_rejected():
    class Truncated:
        async def complete(self, prompt):
            return {"text": '{"candidates": []}', "finish_reason": "length"}
    with pytest.raises(IncompatibilityError):
        await detector(Truncated()).adetect(TEXT)


async def test_filtered_completions_are_neither_accepted_nor_retried():
    class Filtered:
        calls = 0

        async def complete(self, prompt):
            self.calls += 1
            return {"text": '{"candidates": []}', "finish_reason": "content_filter"}

    client = Filtered()
    with pytest.raises(IncompatibilityError, match="content_filter"):
        await IncompatibilityDetector(client, model_key="mock", attempts=3).adetect(TEXT)
    assert client.calls == 1


def test_malformed_or_self_identical_verification_is_rejected():
    pair = parse_candidates(json.dumps(proposals((LEFT, RIGHT))), TEXT, maximum=1)[0]
    for bad in ({**verdict(), "claims": [LEFT, LEFT]}, {**verdict(), "verdict": []},
                {**verdict(), "claims": [LEFT]}, {**verdict(), "explanation": ""}):
        with pytest.raises(IncompatibilityError):
            parse_verification(json.dumps(bad), pair)


@pytest.mark.parametrize("weight", [0, 1, -0.1, float("nan"), float("inf"), True])
def test_graph_rejects_degenerate_weights(weight):
    with pytest.raises(ValueError):
        DetectionResult("hash", "mock", [], {}).to_mining_result(weight=weight)


async def test_duplicate_propositions_contribute_only_one_factor():
    result = await detector(Client(proposals((LEFT, RIGHT)), verdict())).adetect(TEXT)
    result.findings *= 2
    assert len(result.to_mining_result().relations) == 1


def test_sync_entry_point():
    assert detector(Client(proposals())).detect(TEXT).findings == []


async def test_input_limits_and_running_event_loop():
    engine = detector(Client(), max_chars=10)
    with pytest.raises(ValueError, match="max_chars"):
        await engine.adetect(TEXT)
    with pytest.raises(RuntimeError, match="await adetect"):
        engine.detect(TEXT)
