"""Offline baseline reproduction, scoring and paired Figure 3a analyses."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import ext_eval as X  # noqa: E402
from arr_natural_figure import load_macros  # noqa: E402
from figure3a_experiment import OUT, digest, load, save  # noqa: E402
from fact_reasoner.exteval.augmentation import CONFLICTS, fixed_background, integrate  # noqa: E402
from fact_reasoner.exteval.incompatibility import detection_metrics, matches_target, matches_reference  # noqa: E402

ARMS = ("original", "augment_strict", "augment_combined", "replace_strict", "replace_combined")
TAU, SEED = 0.01, 20261216


def score(out, n, relations):
    key = digest([n, relations, "sign_definite_maxwidth22_v1"])
    path = out / "score_cache" / (key + ".json")
    if path.exists():
        return load(path)
    result = {"clause": X.lin_sum(n, relations), "indep": X.indep_sum(n, relations),
              "signed": X.signed_sum(n, relations)}
    try:
        from fact_reasoner.exteval.exact import lambda_exact
        from arr_coherence_eval import lcs_flat
        exact = lambda_exact(n, relations, max_width=22)
        result.update(lcs=lcs_flat(exact["lambda"], n), **exact)
    except ValueError as error:
        if "induced width" not in str(error):
            raise
        result["exact_error"] = str(error)
    save(path, result)
    return result


def sign(delta, threshold=TAU):
    return "fall" if delta < -threshold else "rise" if delta > threshold else "tie"


def found(member, graph):
    e = member["expected"]
    conflicts = [r for r in graph if r[2] in CONFLICTS]
    if member["dataset"] == "chatprotect":
        targets = {int(e[k][1:]) for k in ("s_atom", "s2_atom")}
        return any(set(r[:2]) == targets for r in conflicts)
    if e["check"] == "contradoc_neg":
        return bool(conflicts)
    targets = {int(a[1:]) for a in e.get("evidence_atoms", [])}
    return any(set(r[:2]) & targets for r in conflicts)


def baseline(out):
    macros, summary = load_macros(str(ROOT / "docs/arr2027/coherence")), {}
    for ds, prefix, variants in (("contradoc", "Cd", ("a", "b")), ("chatprotect", "Cp", ("d0", "d1"))):
        items = X.items(ds)
        records, errors = X.records(ds, "graph_gpt6")
        assert errors == 0
        families = defaultdict(dict)
        for item in items.values():
            if item["expected"]["check"] in ("contradoc", "chatprotect"):
                families[item["expected"]["family_id"]][item["expected"]["variant"]] = item
        groups = defaultdict(list)
        for family in families.values():
            if not all(v in family for v in variants):
                continue
            a, b = (family[v] for v in variants)
            before, after = (score(out, i["num_atoms"], X.rels_of(records[i["id"]])) for i in (a, b))
            if "lcs" not in before or "lcs" not in after:
                raise ValueError("Historical exact score unavailable")
            f = found({"dataset": ds, "expected": b["expected"]}, X.rels_of(records[b["id"]]))
            outcome = sign(after["lcs"] - before["lcs"])
            if ds == "chatprotect" and b["expected"]["label"] != "strong":
                groups["Ctl"].append(outcome)
            else:
                groups["All"].append(outcome)
                groups["Found" if f else "Missed"].append(outcome)
        for group, outcomes in groups.items():
            expected = {"n": int(macros[f"ae{prefix}{group}NGpt"]),
                        "fall": int(macros[f"ae{prefix}{group}LcsTauDecGpt"]),
                        "rise": int(macros[f"ae{prefix}{group}LcsTauIncGpt"])}
            actual = {"n": len(outcomes), "fall": outcomes.count("fall"), "rise": outcomes.count("rise")}
            assert actual == expected, (ds, group, actual, expected)
            summary[f"{ds}:{group}"] = {**actual, "tie": outcomes.count("tie")}
    save(out / "baseline_validation.json", {"passed": True, "historical_figure": summary,
          "scorer_sha256": digest([Path(X.__file__).read_text(), (ROOT / "src/fact_reasoner/exteval/exact.py").read_text()])})
    print(json.dumps(summary, indent=2), flush=True)


def score_members(out):
    config = load(out / "run_config.json")
    members = load(out / "inputs/members.json")
    counts = Counter()
    for uid, member in sorted(members.items()):
        p = out / "projections" / (uid + ".json")
        projection = load(p) if p.exists() else {"error": "pending"}
        fingerprint = digest([member["sha256"], projection, config["weight"], config["sensitivity_weights"], "scoring-v1"])
        dest = out / "scored" / (uid + ".json")
        if dest.exists() and load(dest)["fingerprint"] == fingerprint:
            counts["cached"] += 1
            continue
        record = {"id": uid, "fingerprint": fingerprint, "weights": {}, "projection_error": projection.get("error")}
        if not projection.get("error"):
            assert projection["member_sha256"] == member["sha256"]
        for weight in [config["weight"], *config["sensitivity_weights"]]:
            arm_results = {}
            for arm in ARMS:
                if arm != "original" and projection.get("error"):
                    continue
                graph = integrate(member["original"], projection.get("edges", []), arm, weight)
                assert all(0 <= r[0] < member["n"] and 0 <= r[1] < member["n"] and r[0] != r[1] for r in graph)
                if arm.startswith("augment"):
                    assert graph[:len(member["original"])] == member["original"]
                arm_results[arm] = {"graph": graph, "scores": score(out, member["n"], graph),
                                    "found": found(member, graph) if member["role"] == "after" else None}
            record["weights"][str(weight)] = arm_results
        save(dest, record)
        counts["scored"] += 1
        if sum(counts.values()) % 100 == 0:
            print(dict(counts), flush=True)
    print(dict(counts), flush=True)


def bootstrap(entries, value):
    grouped = defaultdict(list)
    for r in entries:
        grouped[r["group"]].append(value(r))
    if not grouped:
        return None
    totals = [(sum(v), len(v)) for _, v in sorted(grouped.items())]
    rng, estimates = random.Random(SEED), []
    for _ in range(2000):
        sample = rng.choices(totals, k=len(totals))
        estimates.append(sum(s for s, n in sample) / sum(n for s, n in sample))
    estimates.sort()
    return [estimates[49], estimates[1949]]


def outcome_summary(records, metric):
    changes = [r["delta"][metric] for r in records if metric in r["delta"]]
    counts = dict(Counter(sign(d) for d in changes))
    exact = dict(Counter(sign(d, 1e-9) for d in changes))
    return {"n": len(changes), **{k: counts.get(k, 0) for k in ("fall", "tie", "rise")},
            "exact": {k: exact.get(k, 0) for k in ("fall", "tie", "rise")},
            "mean_delta": statistics.mean(changes) if changes else None,
            "median_delta": statistics.median(changes) if changes else None}


def paired_scores(out, members, scored):
    manifest = load(out / "manifest.json")
    results, unavailable = [], []
    for pair in manifest["pairs"]:
        a, b = pair["a"], pair["b"]
        before, after = scored[a], scored[b]
        for weight in ("0.72", "0.5", "0.9"):
            for arm in ARMS:
                ra, rb = before["weights"][weight].get(arm), after["weights"][weight].get(arm)
                if ra is None or rb is None:
                    if weight == "0.72":
                        unavailable.append({"id": pair["id"], "arm": arm, "reason":
                            before.get("projection_error") or after.get("projection_error")})
                    continue
                mapping = {int(k): v for k, v in pair["mapping"].items()}
                for design in ("independent_background", "fixed_background"):
                    if design == "fixed_background":
                        graph = fixed_background(ra["graph"], rb["graph"], mapping, pair["inserted"])
                        bscore = score(out, members[b]["n"], graph)
                        f = found(members[b], graph)
                    else:
                        bscore, f = rb["scores"], rb["found"]
                    delta = {key: bscore[key] - ra["scores"][key] for key in
                             ("lcs", "lambda", "clause", "indep", "signed")
                             if key in bscore and key in ra["scores"]}
                    results.append({"id": pair["id"], "dataset": pair["dataset"], "label": pair["label"],
                        "group": pair["group"], "arm": arm, "weight": weight, "design": design,
                        "found": f, "delta": delta,
                        "exact_error": bscore.get("exact_error") or ra["scores"].get("exact_error")})
    save(out / "paired_scores.json", results)
    save(out / "score_unavailable.json", unavailable)
    summary = {}
    for weight in ("0.72", "0.5", "0.9"):
        for design in ("independent_background", "fixed_background"):
            for ds in ("chatprotect", "contradoc"):
                planned = [p for p in manifest["pairs"] if p["dataset"] == ds]
                for label in ([True, False] if ds == "chatprotect" else [True]):
                    planned_n = sum(p["label"] == label for p in planned)
                    arms = {}
                    by_arm = {arm: [r for r in results if r["weight"] == weight and r["design"] == design
                              and r["dataset"] == ds and r["label"] == label and r["arm"] == arm] for arm in ARMS}
                    common = set.intersection(*(set(r["id"] for r in by_arm[a] if "lcs" in r["delta"]) for a in ARMS))
                    original = {r["id"]: r for r in by_arm["original"]}
                    for arm, entries in by_arm.items():
                        paired = [r for r in entries if r["id"] in common]
                        subsets = {"all": entries, "found": [r for r in entries if r["found"]],
                                   "missed": [r for r in entries if not r["found"]]}
                        result = {"planned_n": planned_n, "graph_available": len(entries),
                                  "found": sum(r["found"] for r in entries),
                                  "subsets": {key: {metric: outcome_summary(value, metric) for metric in
                                     ("lcs", "lambda", "clause", "indep", "signed")} for key, value in subsets.items()},
                                  "common_n": len(common), "common_lcs": outcome_summary(paired, "lcs")}
                        result["paired_outcome_transitions"] = dict(Counter(
                            f"{sign(original[r['id']]['delta']['lcs'])}->{sign(r['delta']['lcs'])}" for r in paired))
                        known = result["subsets"]["all"]["lcs"]
                        result["full_sample_fall_bounds"] = [known["fall"] / planned_n,
                            (known["fall"] + planned_n - known["n"]) / planned_n]
                        if weight == "0.72":
                            def difference(r):
                                return int(r["delta"]["lcs"] < -TAU) - int(original[r["id"]]["delta"]["lcs"] < -TAU)
                            result["paired_fall_difference"] = statistics.mean(map(difference, paired)) if paired else None
                            result["paired_fall_difference_ci95"] = bootstrap(paired, difference)
                            result["clusters"] = len({r["group"] for r in paired})
                        arms[arm] = result
                    key = f"{weight}:{design}:{ds}:{'positive' if label else 'control'}"
                    summary[key] = arms
    return results, summary


def detection_report(out, members, scored):
    data, audits, control_audits, statuses = [], [], [], Counter()
    for uid, member in sorted(members.items()):
        if member["role"] != "after":
            continue
        raw = member["evaluation"]
        detection_path = out / "detections" / (member["job"] + ".json")
        detection = load(detection_path) if detection_path.exists() else {"error": "pending"}
        projection_path = out / "projections" / (uid + ".json")
        projection = load(projection_path) if projection_path.exists() else {"error": "pending"}
        item = {"id": uid, "dataset": member["dataset"], "label": raw["label"], "group": raw["group"],
                "previously_used": member["previously_used"], "edit": raw["metadata"].get("edit", ""),
                "scopes": raw["metadata"].get("scopes", []),
                "original": found(member, member["original"]),
                "detection_error": detection.get("error"), "projection_error": projection.get("error")}
        if not detection.get("error"):
            result = detection["detector"]
            for mode, contextual in (("strict", False), ("combined", True)):
                item["raw_" + mode] = detection_metrics(raw, result, include_contextual=contextual)
            # Every model-provided witness must be exactly grounded in the input.
            text = (raw["first"] + "\n\n" + raw["second"]) if member["dataset"] == "chatprotect" else raw["text"]
            for f in result["findings"]:
                for s in (f["candidate"]["left"], f["candidate"]["right"]):
                    assert text[s["start"]:s["end"]] == s["quote"], uid
            if not raw["label"] and item["raw_combined"]["detected_document"]:
                control_audits.append({"id": uid, "dataset": member["dataset"], "group": raw["group"],
                    "original_flag": item["original"], "projection_error": projection.get("error"),
                    "raw_findings": [f for f in result["findings"] if f["verdict"] in
                                     ("logical_incompatibility", "contextual_incompatibility")],
                    "ledger": projection.get("ledger", [])})
        if not projection.get("error"):
            statuses.update(e["status"] for e in projection["ledger"])
            for mode in ("strict", "combined"):
                allowed = [e for e in projection["edges"] if mode == "combined" or e["verdict"] == "logical_incompatibility"]
                item["mapped_" + mode] = found(member, [[e["source"], e["target"], "contradiction", 0.72] for e in allowed])
                witness_indices = {i for e in allowed for i in e["witness_indices"]}
                # Strict edges can retain rejected/conditional witness provenance;
                # require the actual qualifying witness for strict endpoint metrics.
                ledger = [projection["ledger"][i] for i in witness_indices
                          if mode == "combined" or projection["ledger"][i]["verdict"] == "logical_incompatibility"]
                item["mapped_reference_" + mode] = any(matches_reference(raw, e["span_finding"]["candidate"]) is True for e in ledger)
                item["mapped_span_target_" + mode] = any(matches_target(raw, e["span_finding"]["candidate"],
                    mode="pair" if member["dataset"] == "chatprotect" else "document") for e in ledger)
            for arm in ARMS:
                item[arm] = scored[uid]["weights"]["0.72"][arm]["found"]
            if (not item["original"] and item.get("augment_combined")):
                audits.append({"id": uid, "dataset": member["dataset"], "label": raw["label"],
                               "group": raw["group"], "ledger": projection["ledger"]})
        data.append(item)
    save(out / "detection_items.json", data)
    negatives = [r for r in audits if not r["label"]]
    positives = sorted((r for r in audits if r["label"]), key=lambda r: r["id"])
    selected = random.Random(SEED).sample(positives, min(50, len(positives)))
    save(out / "evidence_audit.json", {"new_control_flags": negatives, "sampled_new_positive_flags": selected,
        "all_detector_control_flags": control_audits,
        "selection_seed": SEED, "interpretation": "Exploratory evidence ledger, not independent human labels"})
    write_evidence_audit(out, control_audits, selected)
    summary = {}
    for ds in ("chatprotect", "contradoc"):
        for label in (True, False):
            group = [r for r in data if r["dataset"] == ds and r["label"] == label]
            partitions = {"all": group, "previously_used": [r for r in group if r["previously_used"]],
                          "newly_processed": [r for r in group if not r["previously_used"]]}
            if ds == "contradoc" and label:
                partitions.update({edit: [r for r in group if r["edit"] == edit] for edit in ("Insert", "Replace")})
                partitions.update({"scope:" + scope: [r for r in group if scope in r["scopes"]]
                                   for scope in sorted({s for r in group for s in r["scopes"]})})
            for partition, group in partitions.items():
                available = [r for r in group if not r.get("detection_error") and not r.get("projection_error")]
                raw_available = [r for r in group if not r.get("detection_error")]
                entry = {"planned": len(group), "complete": len(available), "original_full": sum(r["original"] for r in group),
                         "raw_available": len(raw_available),
                         "raw_counts": {mode: sum(r["raw_" + mode]["detected_target"] for r in raw_available)
                                        for mode in ("strict", "combined")},
                         "original_matched": sum(r["original"] for r in available),
                         "unavailable": [{"id": r["id"], "error": r.get("detection_error") or r.get("projection_error")}
                                         for r in group if r not in available]}
                for mode in ("strict", "combined"):
                    entry[mode] = {"proposed_target": sum(r["raw_" + mode]["candidate_target"] for r in available),
                        "raw_target": sum(r["raw_" + mode]["detected_target"] for r in available),
                        "raw_document": sum(r["raw_" + mode]["detected_document"] for r in available),
                        "mapped_target": sum(r["mapped_" + mode] for r in available),
                        "mapped_span_target": sum(r["mapped_span_target_" + mode] for r in available),
                        "reference_n": sum(r["raw_" + mode]["reference_evaluable"] for r in available),
                        "raw_reference": sum(r["raw_" + mode]["detected_reference"] for r in available),
                        "mapped_reference": sum(r["mapped_reference_" + mode] for r in available),
                        "augmented_target": sum(r["augment_" + mode] for r in available),
                        "transitions": dict(Counter(f"original:{int(r['original'])},v2:{int(r['mapped_' + mode])}" for r in available))}
                    if partition == "all":
                        entry[mode]["mapped_difference_ci95"] = bootstrap(available,
                            lambda r: int(r["mapped_" + mode]) - int(r["original"]))
                        entry[mode]["augmented_difference_ci95"] = bootstrap(available,
                            lambda r: int(r["augment_" + mode]) - int(r["original"]))
                summary[f"{ds}:{'positive' if label else 'control'}:{partition}"] = entry
    return {"groups": summary, "projection_statuses": dict(statuses), "audit_control_flags": len(negatives),
            "audit_all_detector_controls": len(control_audits),
            "audit_positive_sample": len(selected)}


def write_evidence_audit(out, controls, positives):
    lines = ["# Exploratory evidence audit", "",
             "This ledger includes every detector-flagged control, including findings lost in graph projection, "
             "and 50 seeded newly recovered positives (or all if fewer). It is review material, not independent "
             "semantic adjudication; dataset labels are unchanged.", ""]
    for title, records in (("Detector-flagged controls", controls), ("Sampled newly recovered positives", positives)):
        lines.extend([f"## {title}", ""])
        for row in records:
            lines.extend([f"### {row['id']}", "", f"Dataset: {row['dataset']}; source/topic: {row['group']}.", ""])
            if "original_flag" in row:
                lines.extend([f"Original graph flagged: {row['original_flag']}. "
                              f"Projection unavailable: {row['projection_error'] or 'no'}.", ""])
            ledger = row["ledger"]
            findings = row.get("raw_findings", [e["span_finding"] for e in ledger])
            for index, finding in enumerate(findings, 1):
                left, right = (finding["candidate"][side]["quote"] for side in ("left", "right"))
                entry = next((e for e in ledger if e["span_finding"] == finding), {})
                lines.extend([f"**Finding {index}: {finding['verdict']}**", "",
                              "> " + left.replace("\n", "\n> "), "", "> " + right.replace("\n", "\n> "), "",
                              finding["explanation"], "",
                              f"Projection: {entry.get('status', 'unavailable')}; joint verdict: {entry.get('verdict') or 'none'}.", ""])
                assumptions = finding["interpretation"].get("assumptions", [])
                if assumptions:
                    lines.extend(["Span assumptions: " + "; ".join(assumptions), ""])
                if entry.get("bridge") and not entry["reused_complete_verification"]:
                    bridge = entry["bridge"]
                    lines.extend([f"Full-sentence verification: **{bridge['verdict']}**. {bridge['explanation']}", ""])
                    assumptions = bridge["interpretation"].get("assumptions", [])
                    if assumptions:
                        lines.extend(["Sentence assumptions: " + "; ".join(assumptions), ""])
    (out / "EVIDENCE_AUDIT.md").write_text("\n".join(lines))


def plot(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ("#2a78d6", "#d9d8d1", "#eb6834")
    arms = ARMS[:3]
    titles = ("Original graph", "Original + v2 strict", "Original + v2 combined")
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.2), sharey=True)
    specs = [("contradoc", True, "all", "ContraDoc: all positive pairs"),
             ("chatprotect", True, "all", "ChatProtect: all positive pairs"),
             ("contradoc", True, "found", "ContraDoc: found"),
             ("chatprotect", True, "found", "ChatProtect: found"),
             ("contradoc", True, "missed", "ContraDoc: missed"),
             ("chatprotect", True, "missed", "ChatProtect: missed"),
             ("chatprotect", False, "all", "ChatProtect: consistent controls")]
    for ax, arm, title in zip(axes, arms, titles):
        for y, (ds, label, subset, _) in enumerate(specs):
            entry = summary[f"0.72:independent_background:{ds}:{'positive' if label else 'control'}"][arm]
            result = entry["subsets"][subset]["lcs"]
            n = result["n"]
            left = 0
            for kind, color in zip(("fall", "tie", "rise"), colors):
                width = 100 * result[kind] / n if n else 0
                ax.barh(y, width, left=left, color=color, height=0.7, edgecolor="white")
                left += width
            ax.text(102, y, f"n={n}; ↓{100*result['fall']/n:.0f}%" if n else "unavailable", va="center", fontsize=8)
        cp = summary["0.72:independent_background:chatprotect:positive"][arm]
        cd = summary["0.72:independent_background:contradoc:positive"][arm]
        def recovery(entry):
            n = entry["graph_available"]
            return f"{entry['found']}/{n} ({100 * entry['found'] / n:.0f}%)" if n else "unavailable"
        ax.set_title(title + f"\nFound: CD {recovery(cd)}; CP {recovery(cp)}", fontsize=9)
        ax.set_xlim(0, 142)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_xlabel("Share of available pairs")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(specs)), [s[3] for s in specs])
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in colors], ["LCS falls", "|ΔLCS| ≤ 0.01", "LCS rises"],
               loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Figure 3a follow-up: adding verified incompatibilities to saved graphs", fontsize=13)
    fig.text(0.5, 0.052, "All claims true; original sentence nodes and supports retained. Contextual conflicts require recorded assumptions.\nDifferent n reflect unavailable calls or exact scores; paired common-case contrasts are reported separately.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.105, 1, 0.94])
    fig.savefig(out / "figure3a_comparison.pdf", bbox_inches="tight")
    fig.savefig(out / "figure3a_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def report(out):
    members = load(out / "inputs/members.json")
    scored = {uid: load(out / "scored" / (uid + ".json")) for uid in members}
    pairs, summary = paired_scores(out, members, scored)
    detection = detection_report(out, members, scored)
    result = {"scores": summary, "detection": detection, "budget": load(out / "budget.json"),
              "pair_record_count": len(pairs), "analysis_sha256": digest(Path(__file__).read_text()),
              "budget_authorization": load(out / "budget_authorization.json")}
    save(out / "comparison.json", result)
    plot(out, summary)
    write_report(out, result)
    write_companion(out, result, members, scored)
    print(json.dumps({"detection": detection["groups"], "budget": result["budget"]}, indent=2))


def write_report(out, result):
    lines = ["# Figure 3a: v2 incompatibility augmentation", "",
             "Full-corpus follow-up using the approved protocol, unchanged v2 prompts and saved GPT-6 five-sample graphs. "
             "The user subsequently removed call/token caps; usage remains metered. Original paper files are unchanged.", "",
             "[Verdict and interpretation](INTERPRETATION.md) · "
             "[Comparison figure (PDF)](figure3a_comparison.pdf) · [PNG](figure3a_comparison.png) · "
             "[Companion tables](COMPANION.md) · [Evidence audit](EVIDENCE_AUDIT.md)", "",
             "## Paired score sensitivity", "",
             "Counts below use the same available pairs across all graph arms. A fall means ΔLCS < −0.01, "
             "at the all-true world with flat priors. Controls are consistent ChatProtect sentence additions.", "",
             "| Population | Paired n | Original falls | + strict falls | + combined falls | Combined difference, 95% clustered interval |",
             "|---|---:|---:|---:|---:|---|"]
    for ds, label in (("contradoc", "positive"), ("chatprotect", "positive"), ("chatprotect", "control")):
        arms = result["scores"][f"0.72:independent_background:{ds}:{label}"]
        combined = arms["augment_combined"]
        ci = combined["paired_fall_difference_ci95"]
        interval = f"{combined['paired_fall_difference']*100:+.1f} pp [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]" if ci else "unavailable"
        counts = [arms[a]["common_lcs"]["fall"] for a in ARMS[:3]]
        lines.append(f"| {ds} {label} | {combined['common_n']} | {counts[0]} | {counts[1]} | {counts[2]} | {interval} |")
    lines.extend(["", "## Detection and projection", "",
                  "Raw results are v2 span findings. Projected results require an accepted full-sentence check; "
                  "augmentation retains the original graph's findings too. The table uses matched complete detection/projection items.", "",
                  "| Population | Complete / planned | Original | Raw combined | Projected combined | Augmented combined |",
                  "|---|---:|---:|---:|---:|---:|"])
    for ds, label, part in (("chatprotect", "positive", "all"), ("chatprotect", "control", "all"),
                           ("contradoc", "positive", "all"), ("contradoc", "positive", "Insert"),
                           ("contradoc", "positive", "Replace"), ("contradoc", "control", "all")):
        r = result["detection"]["groups"][f"{ds}:{label}:{part}"]
        c = r["combined"]
        lines.append(f"| {ds} {label} {part} | {r['complete']}/{r['planned']} | {r['original_matched']} | "
                     f"{c['raw_target']} | {c['mapped_target']} | {c['augmented_target']} |")
    lines.extend(["", "## What the comparison means", "",
        "The primary intervention preserves the paper's sentence nodes, priors, supports and existing conflict weights. "
        "New factors have fixed uncalibrated weight 0.72 and separate incompatibility provenance. "
        "A pair already connected by contradiction/exclusion gets no duplicate factor. Contextual factors depend on their recorded assumptions.", "",
        "Augmentation cannot lose an original detected edge. Its union recall is therefore not a standalone measure of detector quality. "
        "Inspect detector-only recovery, new control alarms, and replacement arms alongside the paired score change. "
        "ContraDoc's pre-insertion document is also augmented, so stronger penalties in both members need not produce a more negative paired difference.", "",
        "The figure reports per-arm available populations; the table above reports the shared paired population. "
        "All failed/filter-blocked calls and exact-inference failures are unavailable, not negative outcomes. "
        "Missing-outcome bounds, complete sample sizes, exact ties and changes in Lambda/clause evidence are in comparison.json.", "",
        "ChatProtect excludes the bogus demonstration pair: 716 positives and 113 controls. ContraDoc contributes "
        "178 insertion pairs to the figure; the 271 replacements are detection-only cases, and the 442 clean documents "
        "are document-alarm controls. These full datasets include prior development examples and are not a new held-out test.", "",
        "## Offline sensitivity and reproducibility", "",
        "`comparison.json` reports fixed-background ablations, replacement of old conflict factors, weights 0.5/0.72/0.9, "
        "prior-use and edit/scope strata, target/reference localization, and source/topic-clustered intervals (2,000 draws, seed 20261216). "
        "The historical Figure 3a counts were reproduced exactly before launch in `baseline_validation.json`.", "",
        "`manifest.json` and `run_config.json` freeze inputs and detection code. `paired_scores.json` and `detection_items.json` "
        "record item transitions. `evidence_audit.json` contains all new control flags and a seeded sample of 50 newly recovered positives "
        "(or all if fewer), including quoted witnesses and assumptions; this is exploratory review material, not independent human labels.", "",
        f"New API attempts: **{result['budget']['attempts']}**. Reported input+output tokens: **{result['budget']['reported_tokens']:,}**. "
        "Unknown/interrupted usage retains a conservative reservation in the metering ledger. Cached responses do not count as new calls.", "",
        "```sh", ".venv/bin/python scripts/figure3a_analysis.py baseline",
        ".venv/bin/python scripts/figure3a_analysis.py score", ".venv/bin/python scripts/figure3a_analysis.py report",
        ".venv/bin/python scripts/figure3a_analysis.py validate", "```", "",
        "These four commands are offline. The model run is `scripts/run_incompatibility.py run --figure3a --variant v2 --workers 12` "
        "with this directory supplied as `--out`. Calls, raw inputs, projection ledgers and individual scored graphs remain local; "
        "summaries and figures are separate from the paper's existing artifacts.", ""])
    (out / "README.md").write_text("\n".join(lines))


def write_companion(out, result, members, scored):
    """Expose every planned offline comparison without selecting favorable arms."""
    def fraction(count, n):
        return f"{count}/{n} ({100 * count / n:.1f}%)" if n else "unavailable"

    def interval(value, ci):
        return f"{100 * value:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if ci else "unavailable"

    lines = ["# Companion analyses", "",
             "All comparisons use the frozen detector outputs. These analyses add no API calls. "
             "Strict accepts logical incompatibilities; combined also accepts explicitly conditional ones.", "",
             "## Detector-only recovery and control alarms", "",
             "The matched denominator includes successful detection and projection. Raw findings can be lost "
             "when both clauses belong to one sentence, a span crosses sentences, or full-sentence verification rejects the conflict. "
             "Positive counts are target-localization proxies; control counts are document/pair alarms, not measured semantic error rates.", "",
             "| Population | Matched n | Original | Raw strict | Raw combined | Mapped strict | Mapped combined |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, entry in result["detection"]["groups"].items():
        if not key.endswith((":all", ":Insert", ":Replace", ":previously_used", ":newly_processed")):
            continue
        n = entry["complete"]
        counts = [entry["original_matched"], *[entry[m]["raw_target"] for m in ("strict", "combined")],
                  *[entry[m]["mapped_target"] for m in ("strict", "combined")]]
        lines.append(f"| {key} | {n} | " + " | ".join(fraction(c, n) for c in counts) + " |")
    lines.extend(["", "### Mapping outcomes", "",
                  "These are finding counts on evaluated after/clean members, not counts of unique documents; "
                  "the same exact text may have multiple annotation memberships.", "",
                  "| Outcome | Findings |", "|---|---:|"])
    lines.extend(f"| {status} | {n} |" for status, n in sorted(result["detection"]["projection_statuses"].items()))
    lines.extend(["", "## Paired changes, all arms", "",
                  "All rows use the common available pairs across the five arms for the specified population/design/weight. "
                  "Intervals at the declared main weight 0.72 resample source documents or topics, not individual pairs. "
                  "Replacement removes original conflict factors, including their old weights, and retains support factors.", "",
                  "| Design | Population | Weight | Arm | n | Clusters | Falls | Ties | Rises | Difference from original, 95% interval |",
                  "|---|---|---:|---|---:|---:|---:|---:|---:|---|"])
    for key, arms in result["scores"].items():
        weight, design, ds, label = key.split(":")
        for arm, entry in arms.items():
            s = entry["common_lcs"]
            ci = entry.get("paired_fall_difference_ci95")
            lines.append(f"| {design} | {ds} {label} | {weight} | {arm} | {s['n']} | "
                         f"{entry.get('clusters', '—')} | {s['fall']} | {s['tie']} | {s['rise']} | "
                         f"{interval(entry.get('paired_fall_difference'), ci)} |")
    lines.extend(["", "## Companion readouts at weight 0.72", "",
                  "Fall/tie/rise counts below use each score's own scale with a 0.01 threshold and its available cases. "
                  "Lambda and clause evidence are invariant to adding an unlinked claim; LCS can change with claim count.", "",
                  "| Population | Arm | Readout | n | Falls | Ties | Rises | Mean change | Median change |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for ds, label in (("contradoc", "positive"), ("chatprotect", "positive"), ("chatprotect", "control")):
        for arm, entry in result["scores"][f"0.72:independent_background:{ds}:{label}"].items():
            for metric, values in entry["subsets"]["all"].items():
                if values["n"]:
                    lines.append(f"| {ds} {label} | {arm} | {metric} | {values['n']} | {values['fall']} | "
                                 f"{values['tie']} | {values['rise']} | {values['mean_delta']:.4f} | {values['median_delta']:.4f} |")
    lines.extend(["", "## Coverage and missing-outcome bounds", "",
                  "Bounds count every unavailable positive/control pair once as a possible non-fall or fall. "
                  "They describe missing outcomes and are not confidence intervals.", "",
                  "| Population | Arm | Available / planned | Full-population fall-rate bounds |",
                  "|---|---|---:|---|"])
    for ds, label in (("contradoc", "positive"), ("chatprotect", "positive"), ("chatprotect", "control")):
        for arm, entry in result["scores"][f"0.72:independent_background:{ds}:{label}"].items():
            low, high = entry["full_sample_fall_bounds"]
            lines.append(f"| {ds} {label} | {arm} | {entry['subsets']['all']['lcs']['n']}/{entry['planned_n']} | "
                         f"{100 * low:.1f}%–{100 * high:.1f}% |")
    lines.extend(["", "## ContraDoc clean-document score levels", "",
                  "These documents are not insertion controls. The table reports absolute score levels and changes "
                  "on the common available clean documents; any added accepted conflict lowers an individual graph's score.", "",
                  "| Arm | Common n | Mean LCS | Median LCS | Mean change from original | Documents lower by >0.01 |",
                  "|---|---:|---:|---:|---:|---:|"])
    clean = [scored[uid]["weights"]["0.72"] for uid, m in members.items()
             if m["dataset"] == "contradoc" and m["role"] == "after" and not m["evaluation"]["label"]]
    clean = [r for r in clean if all(a in r and "lcs" in r[a]["scores"] for a in ARMS)]
    levels = {}
    for arm in ARMS:
        values = [r[arm]["scores"]["lcs"] for r in clean]
        changes = [r[arm]["scores"]["lcs"] - r["original"]["scores"]["lcs"] for r in clean]
        if values:
            levels[arm] = {"n": len(values), "mean_lcs": statistics.mean(values), "median_lcs": statistics.median(values),
                           "mean_change": statistics.mean(changes), "lower_beyond_tau": sum(d < -TAU for d in changes)}
            s = levels[arm]
            lines.append(f"| {arm} | {s['n']} | {s['mean_lcs']:.4f} | {s['median_lcs']:.4f} | "
                         f"{s['mean_change']:+.4f} | {s['lower_beyond_tau']} |")
    save(out / "clean_score_levels.json", levels)
    lines.extend(["", "[Main report](README.md) · [Full numeric results](comparison.json)", ""])
    (out / "COMPANION.md").write_text("\n".join(lines))


def validate(out):
    from fact_reasoner.lcs.incompatibility import Candidate, EvidenceSpan, parse_verification_v2
    config, members, jobs = (load(out / name) for name in ("run_config.json", "inputs/members.json", "inputs/jobs.json"))
    fingerprint, counts = digest(config), Counter()
    manifest = load(out / "manifest.json")
    assert manifest["config_sha256"] == fingerprint
    assert sorted(jobs) == manifest["jobs"]
    for meta in manifest["members"]:
        member = members[meta["id"]]
        assert digest({k: v for k, v in member.items() if k != "sha256"}) == meta["sha256"] == member["sha256"]
    for key, job in jobs.items():
        assert digest({k: v for k, v in job.items() if k != "key"}) == key == job["key"]
    detections = {}

    def verify_finding(f, text, context):
        c = f["candidate"]
        candidate = Candidate(EvidenceSpan(**c["left"]), EvidenceSpan(**c["right"]), tuple(c["proposal_samples"]))
        for span in (candidate.left, candidate.right):
            assert text[span.start:span.end] == span.quote
        result = parse_verification_v2(json.dumps(f), candidate, text, context)
        assert result.verdict == f["verdict"]
        counts["grounded_findings"] += 1

    for key, job in jobs.items():
        path = out / "detections" / (key + ".json")
        if not path.exists():
            counts["pending_jobs"] += 1
            continue
        row = load(path)
        assert row["fingerprint"] == fingerprint and row["key"] == key
        detections[key] = row
        if row.get("error"):
            counts["failed_jobs"] += 1
            continue
        text, context = ((job["first"] + "\n\n" + job["second"], job["context"]) if job["mode"] == "pair"
                         else (job["text"], ""))
        assert row["detector"]["model"] == config["model_key"]
        for f in row["detector"]["findings"]:
            verify_finding(f, text, context)
        counts["audited_jobs"] += 1
    for uid, member in members.items():
        path = out / "projections" / (uid + ".json")
        if not path.exists():
            counts["pending_members"] += 1
            continue
        projection = load(path)
        source = detections.get(member["job"]) if member["job"] else None
        assert projection["fingerprint"] == digest([fingerprint, member["sha256"], source])
        if projection.get("error"):
            counts["failed_members"] += 1
            continue
        for entry in projection["ledger"]:
            assert entry["span_finding"] == source["detector"]["findings"][entry["finding_index"]]
            if entry.get("bridge") and not entry["reused_complete_verification"]:
                verify_finding(entry["bridge"], member["text"], "")
            if entry["status"] == "accepted":
                from fact_reasoner.exteval.augmentation import joint_verdict
                assert entry["verdict"] == joint_verdict(entry["span_finding"]["verdict"], entry["bridge"]["verdict"])
        for edge in projection["edges"]:
            witness = [projection["ledger"][i] for i in edge["witness_indices"]]
            assert witness and all(e["status"] == "accepted" for e in witness)
            expected = "logical_incompatibility" if any(e["verdict"] == "logical_incompatibility" for e in witness) else "contextual_incompatibility"
            assert edge["verdict"] == expected
        scored_path = out / "scored" / (uid + ".json")
        if scored_path.exists():
            scored = load(scored_path)
            assert scored["fingerprint"] == digest([member["sha256"], projection, config["weight"], config["sensitivity_weights"], "scoring-v1"])
            for weight, arms in scored["weights"].items():
                for arm, row in arms.items():
                    expected = integrate(member["original"], projection["edges"], arm, float(weight))
                    assert row["graph"] == expected
                    assert row["scores"] == score(out, member["n"], expected)
                for metric in ("lcs", "lambda", "clause"):
                    if all(metric in arms[a]["scores"] for a in ARMS[:3]):
                        assert arms["augment_combined"]["scores"][metric] <= arms["augment_strict"]["scores"][metric] + 1e-8
                        assert arms["augment_strict"]["scores"][metric] <= arms["original"]["scores"][metric] + 1e-8
            counts["audited_scored_members"] += 1
        counts["audited_projections"] += 1
    assert not counts["pending_jobs"] and not counts["pending_members"], "Run is incomplete"
    assert all((out / "scored" / (uid + ".json")).exists() for uid in members), "Scoring is incomplete"
    budget = load(out / "budget.json")
    assert not budget["inflight"], "Model calls remain in flight"
    usage = Counter()
    receipts = list((out / "receipts").glob("*.json"))
    for p in receipts:
        usage.update({k: v for k, v in load(p)["completion"]["usage"].items() if k in ("prompt_tokens", "completion_tokens")})
    assert sum(usage.values()) == budget["reported_tokens"]
    assert len(receipts) <= budget["attempts"]
    save(out / "validation.json", {"passed": True, "counts": dict(counts), "returned_calls": len(receipts),
        "new_usage": dict(usage), "budget": budget})
    print(json.dumps(dict(counts), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("baseline", "score", "report", "validate"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    {"baseline": baseline, "score": score_members, "report": report, "validate": validate}[args.command](args.out)


if __name__ == "__main__":
    main()
