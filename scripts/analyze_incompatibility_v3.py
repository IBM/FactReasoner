"""Audit and compare frozen scope-resolution runs without model calls."""

from collections import Counter
import json
import math

from analyze_incompatibility_v2 import records, found
from run_incompatibility import ROOT, cluster_interval, digest, load, save
from fact_reasoner.exteval.incompatibility import detection_metrics
from fact_reasoner.lcs.incompatibility import Candidate, EvidenceSpan, DetectionResult
from fact_reasoner.lcs.scope_resolution import parse_scope, parse_scoped_verdict


OUT = ROOT / "results/incompatibility_v3_20261212"


def audit(path, rows, source_rows):
    inputs = {r["id"]: r for ds in ("chatprotect", "contradoc") for r in map(
        json.loads, (path / "data" / ds / "items.jsonl").read_text().splitlines())}
    config = load(path / "run_config.json")
    frozen = load(OUT / "scope_policy_freeze.json")
    for key in ("prompt_sha256", "scope_policy_sha256", "detector_code_sha256", "scope_repair_attempts"):
        assert config[key] == frozen[key], (path, key)
    counts, gates, numeric, links, usage = (Counter() for _ in range(5))
    for uid, row in rows.items():
        assert row["fingerprint"] == digest(config), uid
        assert row["candidate_input_sha256"] == digest(source_rows[uid]), uid
        assert row["input_sha256"] == digest(inputs[uid]), uid
        assert [f["candidate"] for f in row["detector"]["findings"]] == [
            f["candidate"] for f in source_rows[uid]["detector"]["findings"]], uid
        raw, detector = inputs[uid], row["detector"]
        text, context = raw["text"], ""
        if raw["dataset"] == "chatprotect":
            text, context = raw["first"] + "\n\n" + raw["second"], raw["context"]
        findings = []
        for finding in detector["findings"]:
            candidate = Candidate(EvidenceSpan(**finding["candidate"]["left"]),
                                  EvidenceSpan(**finding["candidate"]["right"]),
                                  tuple(finding["candidate"]["proposal_samples"]))
            for span in (candidate.left, candidate.right):
                assert text[span.start:span.end] == span.quote, uid
            interpretation = finding["interpretation"]
            scope = parse_scope(json.dumps(interpretation["scope"]), candidate, text, context)
            replay = parse_scoped_verdict(json.dumps({
                "scope_valid": interpretation["scope_valid"], "verdict": interpretation["model_verdict"],
                "explanation": finding["explanation"], "coexistence": finding["coexistence"],
                "assumptions": interpretation.get("verification_assumptions", []),
            }), candidate, scope)
            assert replay.verdict == finding["verdict"], uid
            assert replay.interpretation == {k: v for k, v in interpretation.items() if k != "scope_history"}, uid
            for previous in interpretation.get("scope_history", []):
                parse_scope(json.dumps(previous["scope"]), candidate, text, context)
                assert previous["scope_valid"] is False, uid
                prior = parse_scoped_verdict(json.dumps({
                    "scope_valid": False, "verdict": previous["model_verdict"],
                    "explanation": previous["explanation"], "coexistence": previous["coexistence"],
                    "assumptions": previous.get("verification_assumptions", []),
                }), candidate, previous["scope"])
                assert prior.verdict == "uncertain", uid
                assert prior.interpretation == {k: v for k, v in previous.items()
                                                if k not in ("explanation", "coexistence")}, uid
            counts["repaired_candidates"] += bool(interpretation.get("scope_history"))
            findings.append(replay)
            counts["candidates"] += 1
            counts["invalid_semantic_scope"] += not interpretation["scope_valid"]
            counts["policy_overrides"] += interpretation["model_verdict"] != finding["verdict"]
            counts["reported_disagreements"] += finding["verdict"] == "reported_disagreement"
            gates.update(interpretation["policy_gates"])
            numeric.update([interpretation["numeric_check"]["status"]])
            links.update(f"{k}:{v}" for k, v in scope["links"].items())
        for mode, key in ((False, "metrics"), (True, "contextual_metrics")):
            assert detection_metrics(raw, detector, include_contextual=mode) == row[key], uid
        result = DetectionResult(detector["text_sha256"], detector["model"], findings, detector["config"])
        strict = result.to_mining_result()
        assert len(strict.relations) == len(row["conflict_graph"]["relations"]), uid
        assert math.isclose(row["conflict_clause_evidence"], 0.75 * math.log1p(-0.72) * len(strict.relations)), uid
        for graph in (strict, result.to_mining_result(include_contextual=True)):
            assert all(r.provenance["verdict"] in ("logical_incompatibility", "contextual_incompatibility")
                       for r in graph.relations), uid
        usage.update({k: v for k, v in detector["stats"].items() if isinstance(v, (int, float))})
    return {"audited_records": len(rows), **counts, "policy_gates": dict(gates),
            "numeric_status": dict(numeric), "scope_links": dict(links), "usage": dict(usage)}


def compare(name, left, right):
    old, old_missing = records(left)
    new, new_missing = records(right)
    common = sorted(old.keys() & new.keys())
    datasets, transitions = {}, []
    for ds in ("chatprotect", "contradoc"):
        datasets[ds] = {}
        for label in (True, False):
            ids = [uid for uid in common if old[uid]["dataset"] == ds and old[uid]["label"] == label]
            baseline = [old[uid] for uid in ids]
            entry = {"n": len(ids), "groups": len({r["group"] for r in baseline}),
                     "candidate_target": sum(r["metrics"]["candidate_target"] for r in baseline)}
            for arm, rows in (("v2", old), ("v3", new)):
                refs = [uid for uid in ids if rows[uid]["metrics"]["reference_evaluable"]]
                entry[arm] = {mode: {
                    "target": sum(found(rows[uid], mode) for uid in ids),
                    "document": sum(found(rows[uid], mode, "document") for uid in ids),
                    "reference": sum(found(rows[uid], mode, "reference") for uid in refs),
                    "reference_n": len(refs),
                } for mode in ("strict", "contextual")}
                entry[arm]["reported_disagreement_items"] = sum(
                    bool(rows[uid]["detector"]["verdict_counts"].get("reported_disagreement")) for uid in ids)
                entry[arm]["reported_disagreement_target"] = sum(
                    bool(rows[uid]["metrics"]["target_verdicts"].get("reported_disagreement")) for uid in ids)
                # A diagnostic content-conflict inventory, never the author-contradiction graph.
                entry[arm]["including_reported_target"] = sum(
                    found(rows[uid], "contextual") or
                    bool(rows[uid]["metrics"]["target_verdicts"].get("reported_disagreement")) for uid in ids)
            entry["difference_ci95"] = {mode: cluster_interval(baseline,
                lambda r: int(found(new[r["id"]], mode)) - int(found(r, mode)))
                for mode in ("strict", "contextual")}
            datasets[ds]["positive" if label else "control"] = entry
            for uid in ids:
                transitions.append({"id": uid, "dataset": ds, "label": label,
                    "v2_strict": found(old[uid]), "v3_strict": found(new[uid]),
                    "v2_combined": found(old[uid], "contextual"), "v3_combined": found(new[uid], "contextual"),
                    "v3_verdicts": new[uid]["detector"]["verdict_counts"]})
    save(OUT / (name + "_transitions.json"), transitions)
    return {"common_completed": len(common), "v2_unavailable": old_missing, "v3_unavailable": new_missing,
            "datasets": datasets, "audit": audit(right, new, old)}


def main():
    results = {"development": compare("development", OUT / "development_candidates", OUT / "development_v3_repaired"),
               "confirmation": compare("confirmation", OUT / "confirmation_v2", OUT / "confirmation_v3_repaired")}
    save(OUT / "comparison.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
