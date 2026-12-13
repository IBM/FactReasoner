"""Data corrections and annotation localization, separate from model prompts."""

import json

from fact_reasoner.exteval.incompatibility import (
    contradoc_group, detection_metrics, load_chatprotect, load_contradoc, span_matches,
)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def candidate(left, right):
    return {"left": {"start": left[0], "end": left[1]}, "right": {"start": right[0], "end": right[1]}}


def result(*pairs, mode="document"):
    return {"config": {"mode": mode}, "findings": [
        {"candidate": p, "verdict": "logical_incompatibility"} for p in pairs]}


def test_duplicate_metadata_is_merged_and_demo_removed(tmp_path):
    write(tmp_path / "glm/reconciled/a.json", [
        {"id": 1, "prefix": "Context", "target": "topic", "text": "A---;;;B", "label": ["strong"]},
        {"id": 2, "fn": "demo", "target": "demo", "text": "demo---;;;demo", "label": ["strong"]},
    ])
    write(tmp_path / "verifiable_sc/b.json", [
        {"id": 3, "prefix": "Context", "target": "topic", "text": "A", "alt": "B", "gt_label": "strong", "nonfactual": "1"},
    ])
    rows, corrections = load_chatprotect(tmp_path)
    assert len(rows) == 1 and rows[0]["id"] == "cp-a-1-d1"
    assert rows[0]["metadata"]["nonfactual"] == "1"
    assert len(rows[0]["metadata"]["sources"]) == 2
    assert corrections == {"demo_rows_removed": 1, "duplicates_merged": 1, "verdicts_recovered": 1}


def test_whitespace_reference_mapping_preserves_source_offsets():
    text = "One\n\t two. One  two!"
    matches = span_matches(text, "One two.")
    assert len(matches) == 2
    assert [" ".join(text[a:b].split()) for a, b in matches] == ["One two", "One two"]


def test_contradoc_variants_share_a_source_group():
    assert contradoc_group("3488771835_1") == contradoc_group("3488771835_2")
    assert contradoc_group("news_train_11") != contradoc_group("news_train_12")


def test_contradoc_intrasentence_references_and_mixed_scope(tmp_path):
    text = "The gate is open but it is closed."
    write(tmp_path / "ContraDoc.json", {"pos": {"10_1": {
        "text": text, "evidence": text, "ref sentences": [text], "scope": "['global', 'intra']",
        "contra_plug": "Replace", "doc_type": "fiction", "contra_type": "logical",
    }}, "neg": {}})
    rows, corrections = load_contradoc(tmp_path)
    row = rows[0]
    assert row["metadata"]["scopes"] == ["global", "intra"]
    assert corrections["reference_annotations_retained"] == 1
    metrics = detection_metrics(row, result(candidate((0, 16), (20, 32))))
    assert metrics["detected_target"] and metrics["detected_reference"]


def test_unrelated_document_conflict_is_not_target_recovery():
    row = {"dataset": "contradoc", "label": True,
           "gold": {"evidence_spans": [(20, 30)], "reference_spans": [(40, 50)]}}
    metrics = detection_metrics(row, result(candidate((0, 5), (10, 15))))
    assert metrics["detected_document"] and not metrics["detected_target"]
    assert not metrics["detected_reference"]
    target_only = detection_metrics(row, result(candidate((20, 30), (10, 15))))
    assert target_only["detected_target"] and not target_only["detected_reference"]
    both = detection_metrics(row, result(candidate((20, 30), (40, 50))))
    assert both["detected_reference"]


def test_chatprotect_requires_cross_target_spans():
    row = {"dataset": "chatprotect", "first": "A long claim", "second": "Another claim",
           "gold": {"first_span": (10, 22), "second_span": (23, 36)}}
    assert detection_metrics(row, result(candidate((0, 3), (14, 20)), mode="pair"))["detected_target"]
    assert not detection_metrics(row, result(candidate((0, 3), (5, 8)), mode="pair"))["detected_target"]
    assert not detection_metrics(row, result(candidate((0, 3), (23, 30))))["detected_target"]
