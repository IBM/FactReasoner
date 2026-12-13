"""Paired, complete-case summaries of the frozen v2 experiments (no model calls)."""

from collections import Counter
import json

from run_incompatibility import ROOT, cluster_interval, load, save


OUT = ROOT / "results/incompatibility_v2_20261212"
OLD = ROOT / "results/incompatibility_v1_20261212"


def records(path):
    result, missing = {}, []
    for selected in load(path / "manifest.json")["items"]:
        file = path / "records" / (selected["id"] + ".json")
        if not file.exists():
            missing.append({"id": selected["id"], "error": "pending"})
            continue
        row = load(file)
        if row.get("error"):
            missing.append({"id": selected["id"], "error": row["error"]})
            continue
        if row["input_sha256"] != selected["input_sha256"]:
            raise ValueError("Input fingerprint changed")
        result[row["id"]] = row
    return result, missing


def found(row, mode="strict", unit="target"):
    key = "contextual_metrics" if mode == "contextual" else "metrics"
    return row.get(key, row["metrics"])["detected_" + unit]


def paired(name, paths):
    loaded = {arm: records(path) for arm, path in paths.items()}
    common = set.intersection(*(set(rows) for rows, _ in loaded.values()))
    entries, transitions = {}, []
    old = loaded["v1"][0]
    for ds in ("chatprotect", "contradoc"):
        entry = {}
        for label in (True, False):
            ids = sorted(uid for uid in common if old[uid]["dataset"] == ds and old[uid]["label"] == label)
            baseline_rows = [old[uid] for uid in ids]
            counts = {"n": len(ids), "groups": len({r["group"] for r in baseline_rows}),
                      "graph_k1": sum(r["fresh_graph_k1_found"] for r in baseline_rows),
                      "v1": sum(found(r) for r in baseline_rows)}
            for arm, (rows, _) in loaded.items():
                if arm == "v1":
                    continue
                for mode in ("strict", "contextual"):
                    key = arm + "_" + mode
                    counts[key] = sum(found(rows[uid], mode) for uid in ids)
                    counts[key + "_difference_ci95"] = cluster_interval(baseline_rows,
                        lambda r: int(found(rows[r["id"]], mode)) - int(found(r)))
                counts[arm + "_candidate_target"] = sum(rows[uid]["metrics"]["candidate_target"] for uid in ids)
                counts[arm + "_contextual_document"] = sum(found(rows[uid], "contextual", "document") for uid in ids)
                refs = [uid for uid in ids if rows[uid]["metrics"]["reference_evaluable"]]
                counts[arm + "_reference"] = {"n": len(refs), "strict": sum(found(rows[uid], "strict", "reference") for uid in refs),
                                               "contextual": sum(found(rows[uid], "contextual", "reference") for uid in refs)}
            entry["positive" if label else "control"] = counts
            if "v2" in loaded:
                for uid in ids:
                    r = loaded["v2"][0][uid]
                    transitions.append({"id": uid, "dataset": ds, "label": label,
                                        "old": found(old[uid]), "strict": found(r),
                                        "contextual": found(r, "contextual"),
                                        "candidate": r["metrics"]["candidate_target"],
                                        "verdicts": r["detector"]["verdict_counts"]})
        entries[ds] = entry
    save(OUT / (name + "_transitions.json"), transitions)
    return {"common_completed": len(common), "arms": {
        arm: {"completed": len(rows), "unavailable": missing,
              "candidate_verdicts": dict(sum((Counter(r["detector"]["verdict_counts"]) for r in rows.values()), Counter()))}
        for arm, (rows, missing) in loaded.items()}, "datasets": entries}


def main():
    result = {
        "revisit": paired("revisit", {"v1": OLD, "fixed": OUT / "revisit_fixed_candidates", "v2": OUT / "revisit_v2"}),
        "confirmation": paired("confirmation", {"v1": OUT / "confirmation_v1", "v2": OUT / "confirmation_v2"}),
    }
    save(OUT / "comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
