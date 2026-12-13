"""Versioned ContraDoc/ChatProtect inputs and span-based detection evaluation.

Gold annotations are consumed by evaluation only. Detector calls take the ``text``
or the unlabelled ``first``, ``second``, ``context`` fields explicitly. Historical
item IDs are retained to compare with the paper's saved relation graphs.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import re


DATA_VERSION = "incompatibility-data-v1"


def _load(path):
    return json.loads(Path(path).read_text())


def span_matches(text, phrase):
    """Whitespace-normalized exact matching with offsets in the original text."""
    phrase = " ".join(phrase.split()).strip().rstrip(" .!?;:,")
    if not phrase:
        return []
    pieces, bounds = [], []
    for match in re.finditer(r"\s+|\S", text):
        pieces.append(" " if match.group().isspace() else match.group())
        bounds.append((match.start(), match.end()))
    normalized = "".join(pieces)
    return [(bounds[m.start()][0], bounds[m.start() + len(phrase) - 1][1])
            for m in re.finditer(f"(?={re.escape(phrase)})", normalized)]


def contradoc_group(uid):
    """Numeric source IDs share a family across variants and positive/clean rows."""
    return uid.split("_")[0] if uid[0].isdigit() else f"neg-{uid}"


def load_chatprotect(raw: str | Path):
    raw = Path(raw)
    paths = sorted((raw / "glm/reconciled").glob("*.json"))
    paths += sorted((raw / "verifiable_sc").glob("*.json"))
    groups, corrections = {}, {"demo_rows_removed": 0, "duplicates_merged": 0, "verdicts_recovered": 0}
    for path in paths:
        for source in _load(path):
            if source.get("fn") == "demo" and source.get("target") == "demo":
                corrections["demo_rows_removed"] += 1
                continue
            if "alt" in source:
                first, second = source["text"].strip(), source["alt"].strip()
                label, verdict = source.get("gt_label"), source.get("nonfactual")
            else:
                first, separator, second = source["text"].partition("---;;;")
                if not separator:
                    raise ValueError(f"Missing ChatProtect pair delimiter: {path.name}/{source['id']}")
                first, second = first.strip(), second.strip()
                label, verdict = (source.get("label") or [None])[0], None
            if not first or not second:
                raise ValueError("Empty ChatProtect target claim")
            if label not in (None, "strong"):
                raise ValueError(f"Unknown ChatProtect label: {label}")
            context = source.get("prefix", "").strip()
            key = (context, first, second)
            provenance = {"file": path.name, "id": source["id"], "nonfactual": verdict}
            if key in groups:
                row = groups[key]
                if row["label"] != (label == "strong"):
                    raise ValueError("Duplicate contradiction labels disagree")
                existing = row["metadata"]["nonfactual"]
                if existing is not None and verdict is not None and existing != verdict:
                    raise ValueError("Duplicate factuality labels disagree")
                if existing is None and verdict is not None:
                    row["metadata"]["nonfactual"] = verdict
                    corrections["verdicts_recovered"] += 1
                row["metadata"]["sources"].append(provenance)
                corrections["duplicates_merged"] += 1
                continue
            text = " ".join(s for s in (context, first, second) if s)
            start = len(context) + 1 if context else 0
            groups[key] = {
                "id": f"cp-{path.stem}-{source['id']}-d1", "dataset": "chatprotect",
                "text": text, "context": context, "first": first, "second": second,
                "label": label == "strong", "group": source.get("target") or context,
                "gold": {"first_span": [start, start + len(first)],
                         "second_span": [start + len(first) + 1, len(text)]},
                "metadata": {"nonfactual": verdict, "sources": [provenance]},
            }
    return list(groups.values()), corrections


def load_contradoc(raw: str | Path):
    data, rows = _load(Path(raw) / "ContraDoc.json"), []
    for uid, source in sorted(data["pos"].items()):
        evidence = source["evidence"].strip()
        evidence_spans = span_matches(source["text"], evidence)
        if not evidence_spans:
            raise ValueError(f"Missing ContraDoc evidence: {uid}")
        references = source.get("ref sentences", [])
        if isinstance(references, str):
            references = [references]
        scope = source["scope"]
        if isinstance(scope, str) and scope.startswith("["):
            scope = ast.literal_eval(scope)
        if isinstance(scope, str):
            scope = scope.split(",")
        rows.append({
            "id": f"cd-{uid}-b", "dataset": "contradoc", "text": source["text"],
            "label": True, "group": contradoc_group(uid),
            "gold": {"evidence": evidence, "evidence_spans": evidence_spans,
                     "references": references, "reference_spans": [span for ref in references
                         for span in span_matches(source["text"], ref)]},
            "metadata": {"edit": source["contra_plug"], "scopes": [s.strip() for s in scope],
                         "doc_type": source["doc_type"], "types": source["contra_type"]},
        })
    for uid, source in sorted(data["neg"].items()):
        rows.append({"id": f"cdn-{uid}-orig", "dataset": "contradoc", "text": source["text"],
                     "label": False, "group": contradoc_group(uid), "gold": {},
                     "metadata": {"doc_type": source["doc_type"]}})
    return rows, {"reference_annotations_retained": sum(bool(r["gold"].get("references")) for r in rows)}


def _overlap(span, gold):
    overlap = max(0, min(span[1], gold[1]) - max(span[0], gold[0]))
    return overlap >= 0.5 * min(span[1] - span[0], gold[1] - gold[0])


def matches_target(row, candidate, *, mode):
    left = (candidate["left"]["start"], candidate["left"]["end"])
    right = (candidate["right"]["start"], candidate["right"]["end"])
    if row["dataset"] == "chatprotect":
        if mode == "pair":
            first, second = (0, len(row["first"])), (len(row["first"]) + 2, len(row["first"]) + 2 + len(row["second"]))
        else:
            first, second = row["gold"]["first_span"], row["gold"]["second_span"]
        def inside(span, container):
            return container[0] <= span[0] < span[1] <= container[1]
        return (inside(left, first) and inside(right, second)) or (inside(right, first) and inside(left, second))
    if not row["label"]:
        return True
    return any(_overlap(span, gold) for span in (left, right) for gold in row["gold"]["evidence_spans"])


def matches_reference(row, candidate):
    if row["dataset"] != "contradoc" or not row["gold"].get("reference_spans"):
        return None
    left = (candidate["left"]["start"], candidate["left"]["end"])
    right = (candidate["right"]["start"], candidate["right"]["end"])
    ev, refs = row["gold"]["evidence_spans"], row["gold"]["reference_spans"]
    return ((any(_overlap(left, s) for s in ev) and any(_overlap(right, s) for s in refs)) or
            (any(_overlap(right, s) for s in ev) and any(_overlap(left, s) for s in refs)))


def detection_metrics(row, result, *, include_contextual=False):
    mode = result["config"]["mode"]
    findings = result["findings"]
    labels = {"logical_incompatibility"}
    if include_contextual:
        labels.add("contextual_incompatibility")
    accepted = [f for f in findings if f["verdict"] in labels]
    return {
        "candidate_target": any(matches_target(row, f["candidate"], mode=mode) for f in findings),
        "detected_target": any(matches_target(row, f["candidate"], mode=mode) for f in accepted),
        "detected_document": bool(accepted),
        "reference_evaluable": bool(row["gold"].get("reference_spans")),
        "detected_reference": any(matches_reference(row, f["candidate"]) is True for f in accepted),
        "target_verdicts": dict(_counts(f["verdict"] for f in findings if matches_target(row, f["candidate"], mode=mode))),
    }


def _counts(values):
    counts = defaultdict(int)
    for value in values:
        counts[value] += 1
    return counts
