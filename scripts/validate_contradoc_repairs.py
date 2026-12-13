"""Offline provenance, grounding, isolation and completion audit of the repair study."""

from collections import Counter
from dataclasses import asdict
import json

from contradoc_repair_experiment import OUT, ARMS, candidate, code_hashes
from run_incompatibility import digest, load, save
from fact_reasoner.lcs.fidelity_resolution import VERSION, parse_frames, parse_checked, parse_proposals
from fact_reasoner.lcs.incompatibility import Candidate, EvidenceSpan, parse_verification_v2
from fact_reasoner.exteval.augmentation import joint_verdict, map_candidate


def validate(out=OUT):
    config, inputs, status = (load(out / name) for name in ("run_config.json", "inputs.json", "run_status.json"))
    assert status["finished"] and status["counts"]["documents"] == len(inputs) == 870
    assert config["code_sha256"] == code_hashes()
    assert config["items_sha256"] == digest(inputs)
    fingerprint, counts, failures = digest(config), Counter(), []

    def check_stage(uid, name, source):
        record = load(out / name / (uid + ".json"))
        assert record["id"] == uid
        assert record["fingerprint"] == digest([fingerprint, source]), (uid, name)
        counts["stages"] += 1
        if record.get("error"):
            failures.append({"id": uid, "stage": name, "error": record["error"]})
        return record

    for uid, item in inputs.items():
        member, baseline = item["member"], item["baseline"]
        text = member["text"]
        frozen = [candidate(f["candidate"]) for f in baseline["findings"]]
        fixed = check_stage(uid, "fixed_verified", [text, baseline])
        proposals = check_stage(uid, "proposals", [text, [asdict(c) for c in frozen]])
        if "result" in proposals:
            keys = {c.key for c in frozen}
            added = [candidate(c) for c in proposals["result"]["candidates"] if candidate(c).key not in keys]
            for name in ("added_v2", "added_verified"):
                check_stage(uid, name, [text, [asdict(c) for c in added]])
        for arm in ARMS:
            path = out / "arms" / arm / (uid + ".json")
            if not path.exists():
                assert arm != "v2"
                continue
            record = load(path)
            assert record["fingerprint"] == fingerprint
            detector = record["detector"]
            counts["arm_records"] += 1
            if arm == "v2":
                assert detector == baseline
                continue
            projected = check_stage(uid, "projection_" + arm, [member, detector])
            if "result" not in projected:
                continue
            projection = projected["result"]
            for entry in projection["ledger"]:
                finding = detector["findings"][entry["finding_index"]]
                assert finding == entry["span_finding"]
                endpoints, error = map_candidate(finding["candidate"], member["atom_spans"])
                if error:
                    assert entry["status"] == error
                else:
                    assert entry["endpoints"] == sorted(int(s["id"][1:]) for s in endpoints)
                    joint = joint_verdict(finding["verdict"], entry["bridge"]["verdict"])
                    assert entry["verdict"] == joint
                    assert entry["status"] == ("accepted" if joint else "bridge_rejected")
                counts["projection_findings"] += 1
            for edge in projection["edges"]:
                assert edge["source"] != edge["target"]
                witnesses = [projection["ledger"][i] for i in edge["witness_indices"]]
                assert witnesses and all(e["status"] == "accepted" for e in witnesses)
                assert all(e["endpoints"] == [edge["source"], edge["target"]] for e in witnesses)
                assert edge["verdict"] == ("logical_incompatibility" if any(e["verdict"] == "logical_incompatibility" for e in witnesses) else "contextual_incompatibility")
                counts["projected_edges"] += 1

    allowed = {"text", "context", "left_span", "right_span", "literal_frames",
               "previous_frames", "reader_feedback", "existing_pairs"}
    for path in (out / "calls").glob("*.json"):
        call = load(path)
        stage = call["stage"]
        version = "incompatibility-v2" if stage == "verify" else VERSION
        assert call["key"] == path.stem == digest({"version": version, "model": call["model"], "stage": stage, "prompt": call["prompt"]})
        data = json.loads(call["prompt"].splitlines()[-1])
        assert set(data) <= allowed  # No labels, gold edits or references in model inputs.
        counts["prompt_payloads_checked"] += 1
        if call.get("error"):
            continue
        assert call["completion"]["finish_reason"] == "stop"
        answer = call["completion"]["text"]
        if stage == "propose_repair":
            parse_proposals(answer, data["text"], config["max_new_candidates"])
        else:
            pair = Candidate(EvidenceSpan(**data["left_span"]), EvidenceSpan(**data["right_span"]))
            if stage in ("literal_frames", "repair_literal"):
                parse_frames(answer, pair)
            elif stage == "verify_literal":
                parse_checked(answer, pair, data["literal_frames"], data["text"], data.get("context", ""))
            elif stage == "verify":
                parse_verification_v2(answer, pair, data["text"], data.get("context", ""))
            else:
                raise AssertionError(stage)
        counts["successful_calls_reparsed"] += 1
    usage = load(out / "usage.json")
    assert not usage["inflight"]
    from review_contradoc_repairs import PROMPT, payload, parse
    review_rows, review_config = load(out / "evidence_review.json"), load(out / "review_config.json")
    assert review_config["source_ledger_sha256"] == digest(review_rows)
    assert review_config["prompt_sha256"] == digest(PROMPT)
    notes = load(out / "qualitative_review.json")["items"]
    for row in review_rows:
        data, origins = payload(row)
        record = load(out / "reviews" / (row["id"] + ".json"))
        assert record["fingerprint"] == digest([data, PROMPT, review_config["model"]])
        assert record["pairs"] == data["pairs"] and record["origins"] == origins
        assert set(data) == {"text", "pairs"}
        if record.get("error"):
            assert row["id"] in notes, ("Missing manual follow-up", row["id"])
            counts["failed_audits_with_manual_followup"] += 1
        else:
            parse(json.dumps(record["audit"]), data)
            counts["successful_evidence_audits"] += 1
            counts["audited_pairs"] += len(record["audit"]["reviews"])
    review_usage = Counter()
    for path in (out / "review_calls").glob("*.json"):
        for attempt in load(path).get("attempts", []):
            review_usage["returned_completions"] += 1
            for key, value in attempt.get("usage", {}).items():
                review_usage[key] += value
    report = {"passed": True, "counts": dict(counts), "stage_failures": failures,
              "unreturned_attempts": usage["attempts"] - usage["returned"],
              "review_returned_usage_including_initial_audit": dict(review_usage),
              "usage_note": "Tokens count returned provider usage only; unreturned attempts may have unknown provider-side cost.",
              "run_config_sha256": digest(config), "inputs_sha256": digest(inputs)}
    save(out / "validation.json", report)
    print(json.dumps({**report, "stage_failures": len(failures)}, indent=2))
    return report


if __name__ == "__main__":
    validate()
