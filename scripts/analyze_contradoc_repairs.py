"""Offline paired analysis and evidence-review ledger for the frozen repair study."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from contradoc_repair_experiment import ARMS, OUT, candidate, code_hashes
from run_incompatibility import digest, load, save
from fact_reasoner.exteval.augmentation import ACCEPTED, map_candidate
from fact_reasoner.exteval.incompatibility import detection_metrics, matches_reference, matches_target


POLICIES = {"strict": {"logical_incompatibility"}, "combined": ACCEPTED}


def interval(rows, value, seed=20261218):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(value(row))
    if not grouped:
        return None
    totals = [(sum(v), len(v)) for _, v in sorted(grouped.items())]
    rng, estimates = random.Random(seed), []
    for _ in range(2000):
        sample = rng.choices(totals, k=len(totals))
        estimates.append(sum(s for s, n in sample) / sum(n for s, n in sample))
    estimates.sort()
    return [estimates[49], estimates[1949]]


def projected(member, projection, labels):
    edges = [e for e in projection["edges"] if e["verdict"] in labels]
    raw = member["evaluation"]
    target_nodes = {int(x[1:]) for x in member["expected"].get("evidence_atoms", [])}
    entries = [e for e in projection["ledger"] if e["status"] == "accepted" and e["verdict"] in labels]
    return {
        "target": any({e["source"], e["target"]} & target_nodes for e in edges) if raw["label"] else bool(edges),
        "document": bool(edges),
        "reference": any(matches_reference(raw, e["span_finding"]["candidate"]) is True for e in entries),
        "statuses": dict(Counter(e["status"] for e in projection["ledger"]
                                 if e["span_finding"]["verdict"] in labels)),
    }


def analyze(out=OUT, plots=True):
    config, inputs = load(out / "run_config.json"), load(out / "inputs.json")
    assert config["code_sha256"] == code_hashes()
    assert config["items_sha256"] == digest(inputs)
    rows, review, unavailable = [], [], []
    development = {r["id"] for r in load(out.parent / "contradoc_replacement_audit_20261212/case_reviews.json")}
    fidelity_counts = Counter()
    for uid, item in sorted(inputs.items()):
        member, base = item["member"], item["baseline"]
        raw = member["evaluation"]
        row = {"id": uid, "group": raw["group"], "label": raw["label"],
               "population": raw["metadata"]["edit"] if raw["label"] else "Clean",
               "metadata": raw["metadata"], "reviewed_development_example": uid in development, "arms": {}}
        detectors = {"v2": base}
        for arm in ARMS[1:]:
            path = out / "arms" / arm / (uid + ".json")
            if path.exists():
                record = load(path)
                assert record["fingerprint"] == digest(config)
                detectors[arm] = record["detector"]
        for arm, detector in detectors.items():
            assert detector["text_sha256"] == base["text_sha256"]
            for finding in detector["findings"]:
                for side in ("left", "right"):
                    span = finding["candidate"][side]
                    assert raw["text"][span["start"]:span["end"]] == span["quote"]
            assert len(detector["findings"]) == len({candidate(f["candidate"]).key for f in detector["findings"]})
            metrics = {policy: detection_metrics(raw, detector, include_contextual=policy == "combined") for policy in POLICIES}
            if arm == "v2":
                assert all(metrics[p] == item["baseline_metrics"]["raw_" + p] for p in POLICIES)
                projection = item["baseline_projection"]
            else:
                path = out / ("projection_" + arm) / (uid + ".json")
                projection = load(path).get("result") if path.exists() else None
            mapped = {policy: projected(member, projection, labels) for policy, labels in POLICIES.items()} if projection else None
            if arm == "v2":
                assert all(mapped[p]["target"] == item["baseline_metrics"]["mapped_" + p] for p in POLICIES)
            row["arms"][arm] = {"raw": metrics, "mapped": mapped,
                "candidate_reference": any(matches_reference(raw, f["candidate"]) is True for f in detector["findings"]),
                "candidate_count": len(detector["findings"]),
                "within_node_accepted": sum(f["verdict"] in ACCEPTED and
                    map_candidate(f["candidate"], member["atom_spans"])[1] == "same_atom" for f in detector["findings"])}
        if "proposal" in detectors:
            for p in POLICIES:
                assert not row["arms"]["v2"]["raw"][p]["detected_target"] or row["arms"]["proposal"]["raw"][p]["detected_target"]
        # Every candidate-level positive verdict change, plus new positive accepted
        # pairs and every newly alerted control document, enters the review ledger.
        maps = {arm: {candidate(f["candidate"]).key: f for f in d["findings"]} for arm, d in detectors.items()}
        if "verification" in maps:
            assert set(maps["verification"]) == set(maps["v2"])
        if "proposal" in maps:
            assert all(maps["proposal"][key] == finding for key, finding in maps["v2"].items())
        if "both" in maps and "proposal" in maps:
            assert set(maps["both"]) == set(maps["proposal"])
        if "both" in maps and "verification" in maps:
            assert all(maps["both"][key] == finding for key, finding in maps["verification"].items())
        changes = []
        for left, right in (("v2", "verification"), ("proposal", "both")):
            if left not in maps or right not in maps:
                continue
            for key in maps[left].keys() & maps[right].keys():
                if left == "proposal" and key in maps["v2"]:
                    continue
                before, after = maps[left][key], maps[right][key]
                if before["verdict"] != after["verdict"]:
                    changes.append({"comparison": [left, right], "before": before, "after": after,
                        "target_hit": matches_target(raw, after["candidate"], mode="document"),
                        "reference_hit": matches_reference(raw, after["candidate"]) is True})
        new_pairs = []
        for arm in ("proposal", "both"):
            for key, finding in maps.get(arm, {}).items():
                if key not in maps["v2"] and finding["verdict"] in ACCEPTED:
                    new_pairs.append({"arm": arm, "finding": finding,
                        "target_hit": matches_target(raw, finding["candidate"], mode="document"),
                        "reference_hit": matches_reference(raw, finding["candidate"]) is True})
        new_alarm_arms = [arm for arm in ARMS[1:] if arm in row["arms"] and any(
            row["arms"][arm]["raw"][p]["detected_document"] and not row["arms"]["v2"]["raw"][p]["detected_document"]
            or (row["arms"][arm]["mapped"] is not None and row["arms"][arm]["mapped"][p]["document"]
                and not row["arms"]["v2"]["mapped"][p]["document"]) for p in POLICIES)]
        if raw["label"] and (changes or new_pairs) or not raw["label"] and new_alarm_arms:
            review.append({"id": uid, "population": row["population"], "text": raw["text"], "gold": raw["gold"],
                           "changes": changes, "new_pairs": new_pairs, "new_alarm_arms": new_alarm_arms,
                           "detectors": detectors})
        for arm in ("verification", "both"):
            for key, finding in maps.get(arm, {}).items():
                if arm == "both" and key in maps["v2"]:
                    continue
                audit = finding.get("interpretation") or {}
                fidelity_counts["unique_repaired_verifications"] += 1
                fidelity_counts["semantic_repairs"] += bool(audit.get("fidelity_history"))
                fidelity_counts["persistent_fidelity_failures"] += not audit.get("fidelity_valid", True)
        missing = [arm for arm in ARMS if arm not in row["arms"]]
        if missing:
            unavailable.append({"id": uid, "raw_missing": missing})
        rows.append(row)
    summary = {"planned": len(rows), "fidelity": dict(fidelity_counts), "populations": {}, "unavailable": unavailable,
               "run_status": load(out / "run_status.json") if (out / "run_status.json").exists() else {"finished": False},
               "usage": load(out / "usage.json") if (out / "usage.json").exists() else {},
               "review_documents": len(review), "review_new_control_documents": sum(r["population"] == "Clean" for r in review)}
    for population in ("Replace", "Insert", "Clean"):
        selected = [r for r in rows if r["population"] == population]
        entry = {"planned": len(selected), "availability": {a: sum(a in r["arms"] for r in selected) for a in ARMS}}
        entry["per_arm"] = {}
        for arm in ARMS:
            entry["per_arm"][arm] = {}
            for level in ("raw", "mapped"):
                available = [r for r in selected if arm in r["arms"] and r["arms"][arm][level] is not None]
                entry["per_arm"][arm][level] = {"n": len(available)}
                for policy in POLICIES:
                    hits = sum(r["arms"][arm][level][policy]["detected_target" if level == "raw" else "target"] for r in available)
                    entry["per_arm"][arm][level][policy] = {"hits": hits, "full_population_bounds": [
                        hits / len(selected), (hits + len(selected) - len(available)) / len(selected)]}
        for level in ("raw", "mapped"):
            common = [r for r in selected if all(a in r["arms"] and r["arms"][a][level] is not None for a in ARMS)]
            section = {"n": len(common), "groups": len({r["group"] for r in common}), "arms": {}}
            section["coverage"] = {}
            for arm in ARMS:
                section["coverage"][arm] = {
                    "candidate_target": sum(r["arms"][arm]["raw"]["combined"]["candidate_target"] for r in common),
                    "candidate_reference": sum(r["arms"][arm]["candidate_reference"] for r in common),
                    "reference_n": sum(r["arms"][arm]["raw"]["combined"]["reference_evaluable"] for r in common),
                    "candidate_count": sum(r["arms"][arm]["candidate_count"] for r in common),
                    "within_node_accepted_documents": sum(r["arms"][arm]["within_node_accepted"] > 0 for r in common),
                    "within_node_accepted_findings": sum(r["arms"][arm]["within_node_accepted"] for r in common),
                }
                if level == "mapped":
                    section["coverage"][arm]["projection_statuses"] = dict(sum((Counter(
                        r["arms"][arm]["mapped"]["combined"]["statuses"]) for r in common), Counter()))
                stats = {}
                for policy in POLICIES:
                    def hit(r, arm=arm):
                        return r["arms"][arm][level][policy]["detected_target" if level == "raw" else "target"]
                    base_hit = lambda r: hit(r, "v2")
                    refs = [r for r in common if r["arms"][arm]["raw"][policy]["reference_evaluable"]]
                    stats[policy] = {"hits": sum(hit(r) for r in common),
                        "new": sum(hit(r) and not base_hit(r) for r in common),
                        "lost": sum(base_hit(r) and not hit(r) for r in common),
                        "difference_ci95": interval(common, lambda r: int(hit(r)) - int(base_hit(r))),
                        "reference_n": len(refs), "reference_hits": sum(r["arms"][arm][level][policy][
                            "detected_reference" if level == "raw" else "reference"] for r in refs)}
                section["arms"][arm] = stats
            entry[level] = section
        summary["populations"][population] = entry
    save(out / "analysis_items.json", rows)
    save(out / "evidence_review.json", review)
    save(out / "comparison.json", summary)
    lines = ["# ContraDoc repair comparison", "",
             "Status: " + ("run finished" if summary["run_status"]["finished"] else "INTERIM — run still in progress; ordered subset, not a final estimate") + ".", "",
             "See the [final interpretation and recommendations](INTERPRETATION.md) for the",
             "verdict, mapped gains, qualitative evidence, limitations and validation.", "",
             "Counts use the same available documents in all four arms within each table.",
             "Positive hits touch the annotated edit; clean hits are document alarms.", "",
             "Strict and contextual findings are kept separate. These are detection results, not LCS changes.", ""]
    for level in ("raw", "mapped"):
        lines.extend(["## " + level.capitalize() + " detections", "", "| Population | Common n | Arm | Strict | Combined | New / lost combined vs v2 | Difference, 95% clustered interval |",
                      "|---|---:|---|---:|---:|---:|---|"])
        for pop, entry in summary["populations"].items():
            n = entry[level]["n"]
            for arm, stats in entry[level]["arms"].items():
                s, c = stats["strict"], stats["combined"]
                base = entry[level]["arms"]["v2"]["combined"]["hits"]
                delta = (c["hits"] - base) / n * 100 if n else 0
                ci = c["difference_ci95"]
                ci_text = f"{delta:+.1f} pp [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]" if ci else "unavailable"
                lines.append(f"| {pop} | {n} | {arm} | {s['hits']} | {c['hits']} | {c['new']} / {c['lost']} | {ci_text} |")
        lines.append("")
    lines.extend(["## Availability and provenance", "", f"Planned: {len(rows)}. Raw availability by population:", "",
                  "```json", json.dumps({p: e['availability'] for p,e in summary['populations'].items()},indent=2), "```", "",
                  f"Evidence review ledger: {len(review)} documents, including {summary['review_new_control_documents']} newly alerted controls.",
                  "The ledger is not an independent semantic adjudication. Full source text and all decisions are retained.", "",
                  "See [protocol](PLAN.md), [metrics](comparison.json), [item results](analysis_items.json), and [review ledger](evidence_review.json).", "",
                  "Fidelity checks: " + json.dumps(dict(fidelity_counts)) + ".", "",
                  "Usage: " + json.dumps(summary['usage']) + ".", ""])
    (out / "README.md").write_text("\n".join(lines))
    if plots:
        plot(summary, out)
    print(json.dumps({"common_raw": {p:e['raw']['n'] for p,e in summary['populations'].items()},
                      "common_mapped": {p:e['mapped']['n'] for p,e in summary['populations'].items()},
                      "review_documents":len(review), "fidelity":dict(fidelity_counts)}, indent=2))
    return summary


def plot(summary, out):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/contradoc-repair-matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/contradoc-repair-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    names = ["Frozen v2", "Verify repair", "Proposal repair", "Both repairs"]
    for ax, (pop, entry) in zip(axes, summary["populations"].items()):
        section = entry["raw"]
        n = section["n"]
        for i, arm in enumerate(ARMS):
            s = section["arms"][arm]
            strict = s["strict"]["hits"] / n * 100 if n else 0
            combined = s["combined"]["hits"] / n * 100 if n else 0
            ax.barh(i, strict, color="#296a91", label="Strict" if i == 0 else None)
            ax.barh(i, combined-strict, left=strict, color="#96bfd4", label="Additional contextual" if i == 0 else None)
            ax.text(combined+1.5, i, f"{s['combined']['hits']}/{n}", va="center", fontsize=9)
        ax.set_yticks(range(4), names if pop == "Replace" else [""]*4)
        ax.invert_yaxis()
        ax.set_xlim(0, 115)
        ax.set_xticks([0,25,50,75,100])
        ax.set_title({"Replace":"Replacement recovery", "Insert":"Insertion recovery", "Clean":"Clean-document alarms"}[pop])
        ax.set_xlabel("Raw target hits (%)" if pop != "Clean" else "Documents alerted (%)")
        ax.spines[["top","right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0,0.09,1,1))
    for suffix in ("pdf", "png"):
        fig.savefig(out / ("repair_comparison." + suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    analyze()
