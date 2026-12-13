"""Prepare corrected inputs, evaluate the incompatibility detector, and report.

    .venv/bin/python scripts/run_incompatibility.py prepare
    .venv/bin/python -u scripts/run_incompatibility.py run --workers 16
    .venv/bin/python scripts/run_incompatibility.py report

Default evaluation excludes the earlier diagnostic pilot's topics/source groups
and near-duplicate ContraDoc texts. It keeps all remaining ChatProtect pairs and
samples 60 ContraDoc positives and 60 negatives before inspecting new predictions.
The comparison includes historical k=5 graphs and a fresh single-sample graph
prompt, plus proposal/verification ablations. Only ``run`` calls the model API.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results/incompatibility_v1_20261212"
PILOT = ROOT / "results/ext_contradiction_debug_20261212/pilot_manifest.json"
SEED = 20261213


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def historical_items():
    return {x["id"]: x for ds in ("chatprotect", "contradoc") for x in map(
        json.loads, (ROOT / f"data/ext/{ds}/items.jsonl").read_text().splitlines())}


def shingles(text):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 5]) for i in range(max(0, len(words) - 4))}


def prepare(args):
    from fact_reasoner.exteval.incompatibility import DATA_VERSION, contradoc_group, load_chatprotect, load_contradoc

    pools, corrections = {}, {}
    pools["chatprotect"], corrections["chatprotect"] = load_chatprotect(ROOT / "data/ext/chatprotect/raw")
    pools["contradoc"], corrections["contradoc"] = load_contradoc(ROOT / "data/ext/contradoc/raw")
    original = historical_items()
    pilot = load(PILOT)["items"]
    excluded = {
        "chatprotect": {r["topic"] for r in pilot if r["dataset"] == "chatprotect"},
        "contradoc": {contradoc_group(r["group"].removeprefix("neg-"))
                      for r in pilot if r["dataset"] == "contradoc"},
    }
    pilot_shingles = [shingles(original[r["id"]]["response"]) for r in pilot if r["dataset"] == "contradoc"]
    rng, chosen, pool_stats = random.Random(SEED), [], {}
    for ds, rows in pools.items():
        eligible = [r for r in rows if r["group"] not in excluded[ds]]
        near_duplicates = []
        if ds == "contradoc":
            for r in eligible:
                words = shingles(r["text"])
                if any(len(words & prior) / max(1, len(words | prior)) >= 0.6 for prior in pilot_shingles):
                    near_duplicates.append(r["id"])
            eligible = [r for r in eligible if r["id"] not in set(near_duplicates)]
        pool_stats[ds] = {"corrected_pool": len(rows), "eligible": len(eligible),
                          "near_duplicates_excluded": near_duplicates,
                          "excluded_groups": sorted(excluded[ds]),
                          "eligible_labels": dict(Counter(str(r["label"]) for r in eligible))}
        if ds == "contradoc":
            for label in (False, True):
                candidates = sorted((r for r in eligible if r["label"] == label), key=lambda r: r["id"])
                chosen.extend(rng.sample(candidates, min(args.per_label, len(candidates))))
        else:
            chosen.extend(sorted(eligible, key=lambda r: r["id"]))
        # Corrected full inputs are a separate versioned copy; original files stay intact.
        path = args.out / "data" / ds / "items.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    manifest = {"data_version": DATA_VERSION, "seed": SEED, "pilot_excluded": str(PILOT.relative_to(ROOT)),
                "selection": "All held-out ChatProtect topics; random ContraDoc sample within positive/negative labels; source groups and near-duplicate pilot texts excluded.",
                "corrections": corrections, "pools": pool_stats,
                "items": [{"id": r["id"], "dataset": r["dataset"], "group": r["group"],
                           "label": r["label"], "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest(),
                           "input_sha256": digest(r)}
                          for r in sorted(chosen, key=lambda r: (r["dataset"], r["id"]))]}
    path = args.out / "manifest.json"
    if path.exists() and load(path) != manifest:
        raise ValueError("Selection is frozen; use another output directory for a different sample")
    save(path, manifest)
    print("Frozen evaluation:", dict(Counter((r["dataset"], r["label"]) for r in chosen)))
    print("Corrections:", corrections)


def saved_found(item, relations):
    expected = item["expected"]
    conflicts = [r for r in relations if r["type"] in ("contradiction", "exclusive")]
    if expected["dataset"] == "chatprotect":
        pair = {expected["s_atom"], expected["s2_atom"]}
        return any({r["source"], r["target"]} == pair for r in conflicts)
    if expected["check"] == "contradoc_neg":
        return bool(conflicts)
    return any({r["source"], r["target"]} & set(expected["evidence_atoms"]) for r in conflicts)


def run_config(args, spec):
    from fact_reasoner.lcs.incompatibility import PROPOSE, VERIFY, VERSION
    from fact_reasoner.locoeval.graph_miner import PROMPT_GRAPH_V2
    config = {"version": VERSION, "model": {k: getattr(spec, k, None) for k in (
        "name", "model_id", "backend", "base_url", "temperature", "params")},
        "detector_samples": args.samples, "max_candidates": 12, "detector_max_tokens": 4096,
        "fresh_graph_baseline_samples": 1, "baseline_max_tokens": 16000,
        "prompt_sha256": hashlib.sha256((PROPOSE + VERIFY).encode()).hexdigest(),
        "baseline_prompt_sha256": hashlib.sha256(PROMPT_GRAPH_V2.encode()).hexdigest(),
        "fixed_conflict_weight": 0.72}
    if args.variant == "v2":
        from fact_reasoner.lcs.incompatibility_prompts import PROPOSE_V2, VERIFY_V2, VERSION_V2, SEARCH_FOCI
        config.update(version=VERSION_V2, direct_pair_verification=True,
                      prompt_sha256=digest([PROPOSE_V2, VERIFY_V2, SEARCH_FOCI]))
    if args.variant == "v3":
        from fact_reasoner.lcs.incompatibility_prompts import PROPOSE_V2, SEARCH_FOCI
        from fact_reasoner.lcs.scope_resolution import REPAIR_SCOPE_V3, RESOLVE_V3, VERIFY_SCOPED_V3, VERSION_V3
        config.update(version=VERSION_V3, direct_pair_verification=True,
                      prompt_sha256=digest([PROPOSE_V2, RESOLVE_V3, VERIFY_SCOPED_V3, REPAIR_SCOPE_V3, SEARCH_FOCI]),
                      scope_repair_attempts=1,
                      detector_code_sha256=hashlib.sha256((ROOT / "src/fact_reasoner/lcs/incompatibility.py").read_bytes()).hexdigest(),
                      scope_policy_sha256=hashlib.sha256((ROOT / "src/fact_reasoner/lcs/scope_resolution.py").read_bytes()).hexdigest())
    if args.compare_out:
        config["baseline_reuse"] = str(args.compare_out.resolve())
    if args.candidate_source:
        config["candidate_source"] = str(args.candidate_source.resolve())
    return config


async def run(args):
    from fact_reasoner.env import load_dotenv
    from fact_reasoner.exteval.incompatibility import detection_metrics
    from fact_reasoner.lcs.incompatibility import Candidate, EvidenceSpan, IncompatibilityDetector, IncompatibilityError
    from fact_reasoner.locoeval.graph_miner import ChatClient, build_prompt, parse_graph_output, vote
    from fact_reasoner.locoeval.models import load_model_specs
    import os

    load_dotenv()
    os.environ["LOCOBENCH_NO_CACHE"] = "1"
    spec = load_model_specs(str(ROOT / "configs/rits_models.json"))[args.model]
    config = run_config(args, spec)
    config_path = args.out / "run_config.json"
    if config_path.exists() and load(config_path) != config:
        raise ValueError("Run configuration changed; use a new output directory")
    save(config_path, config)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    clients = [ChatClient(spec), ChatClient(spec)]
    clients[0].max_tokens, clients[1].max_tokens = 4096, 16000
    throttle = asyncio.Semaphore(args.workers)

    class ThrottledClient:
        def __init__(self, client):
            self.client = client

        async def complete(self, prompt):
            async with throttle:
                return await self.client.complete(prompt)

    model_key = json.dumps({**config["model"], "max_tokens": 4096}, sort_keys=True)
    detector = IncompatibilityDetector(ThrottledClient(clients[0]), model_key=model_key,
        cache_dir=args.out / "calls", samples=args.samples, workers=2, variant=args.variant)
    baseline = IncompatibilityDetector(ThrottledClient(clients[1]),
        model_key=json.dumps({**config["model"], "max_tokens": 16000}, sort_keys=True),
        cache_dir=args.out / "calls")
    original = historical_items()
    rows = {r["id"]: r for ds in ("chatprotect", "contradoc") for r in map(
        json.loads, (args.out / "data" / ds / "items.jsonl").read_text().splitlines())}
    manifest = load(args.out / "manifest.json")["items"]
    if args.limit:
        manifest = manifest[:args.limit]
    queue, counts = asyncio.Semaphore(args.workers), Counter()

    async def one(selected):
        row = rows[selected["id"]]
        if digest(row) != selected["input_sha256"]:
            raise ValueError("Input differs from the frozen manifest")
        baseline_prompt = build_prompt(original[row["id"]], "graph", taxonomy="v2")
        baseline_hash = hashlib.sha256(baseline_prompt.encode()).hexdigest()
        supplied = load(args.candidate_source / "records" / (row["id"] + ".json")) if args.candidate_source else None
        supplied_hash = digest(supplied) if supplied is not None else None
        path = args.out / "records" / (row["id"] + ".json")
        if path.exists():
            previous = load(path)
            if (previous.get("fingerprint") == fingerprint and
                    previous.get("input_sha256") == selected["input_sha256"] and
                    previous.get("candidate_input_sha256") == supplied_hash and
                    previous.get("baseline_input_sha256") == baseline_hash and not previous.get("error")):
                counts["cached"] += 1
                return
        async with queue:
            start = time.monotonic()
            record = {**selected, "fingerprint": fingerprint, "baseline_input_sha256": baseline_hash}
            if supplied is not None:
                record["candidate_input_sha256"] = supplied_hash
            try:
                if supplied is not None:
                    if supplied.get("error") or supplied.get("input_sha256") != selected["input_sha256"]:
                        raise IncompatibilityError("Candidate source is failed or has different input")
                    candidates = [Candidate(EvidenceSpan(**f["candidate"]["left"]),
                                            EvidenceSpan(**f["candidate"]["right"]),
                                            tuple(f["candidate"]["proposal_samples"]))
                                  for f in supplied["detector"]["findings"]]
                    text, context, ranges = row["text"], "", None
                    if row["dataset"] == "chatprotect":
                        text, context = row["first"] + "\n\n" + row["second"], row["context"]
                        ranges = ((0, len(row["first"])), (len(row["first"]) + 2, len(text)))
                    result = await detector.averify_candidates(text, candidates, context=context, pair_ranges=ranges)
                elif row["dataset"] == "chatprotect":
                    result = await detector.adetect_pair(row["first"], row["second"], context=row["context"])
                else:
                    result = await detector.adetect(row["text"])
                record["detector"] = result.to_json()
                record["metrics"] = detection_metrics(row, record["detector"])
                if args.variant != "v1":
                    record["contextual_metrics"] = detection_metrics(row, record["detector"], include_contextual=True)
                graph = result.to_mining_result(weight=0.72)
                record["conflict_graph"] = graph.to_json()
                # A changing claim set has no effect on the additive clause evidence.
                record["conflict_clause_evidence"] = 0.75 * math.log1p(-0.72) * len(graph.relations)
                original_item = original[row["id"]]
                old_paths = list((ROOT / f"results/ext/{row['dataset']}/arms/graph_gpt6/records").glob(row["id"] + "__*.json"))
                if len(old_paths) != 1:
                    raise ValueError("Expected one historical graph record")
                record["historical_graph_k5_found"] = saved_found(original_item, load(old_paths[0])["relations"])
                baseline_stats = Counter()

                def parse(text):
                    relations, error = parse_graph_output(text)
                    if error or any(r["source"] > len(original_item["atoms"]) or r["target"] > len(original_item["atoms"]) for r in relations or []):
                        raise IncompatibilityError("Invalid graph baseline response")
                    return relations

                reuse_path = args.compare_out / "records" / (row["id"] + ".json") if args.compare_out else None
                reuse = load(reuse_path) if reuse_path and reuse_path.exists() else None
                if (reuse and not reuse.get("error") and reuse.get("input_sha256") == selected["input_sha256"]
                        and reuse.get("baseline_input_sha256") == baseline_hash):
                    record["fresh_graph_k1_found"] = reuse["fresh_graph_k1_found"]
                    record["baseline_reused_from"] = str(reuse_path)
                    baseline_stats["reused_records"] = 1
                    record["comparison_detector_metrics"] = reuse["metrics"]
                else:
                    relations = await baseline._call(baseline_prompt, "graph_baseline:0", parse, baseline_stats)
                    edges = vote([{"relations": relations}], {i + 1: a["id"] for i, a in enumerate(original_item["atoms"])}, "v2")
                    record["fresh_graph_k1_found"] = saved_found(original_item, [
                        {"source": e["source_id"], "target": e["target_id"], "type": e["coupling"]} for e in edges])
                record["baseline_stats"] = dict(baseline_stats)
            except IncompatibilityError as error:
                if "unavailable" in str(error):
                    raise
                record["error"] = str(error)
            record["elapsed_s"] = time.monotonic() - start
            save(path, record)
            counts["failed" if record.get("error") else "completed"] += 1
            print(dict(counts), row["id"], record.get("metrics", {}).get("detected_target", record.get("error")), flush=True)
    try:
        await asyncio.gather(*(one(r) for r in manifest))
    finally:
        await asyncio.gather(*(c.aclose() for c in clients))
    print(dict(counts))


def cluster_interval(rows, value):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(value(r))
    rng, estimates, keys = random.Random(SEED), [], sorted(groups)
    if not keys:
        return None
    for _ in range(2000):
        draw = [v for key in rng.choices(keys, k=len(keys)) for v in groups[key]]
        estimates.append(sum(draw) / len(draw))
    estimates.sort()
    return [estimates[49], estimates[1949]]


def report(args):
    manifest = load(args.out / "manifest.json")["items"]
    inputs = {r["id"]: r for ds in ("chatprotect", "contradoc") for r in map(
        json.loads, (args.out / "data" / ds / "items.jsonl").read_text().splitlines())}
    rows, unavailable = [], []
    config = load(args.out / "run_config.json")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    for selected in manifest:
        path = args.out / "records" / (selected["id"] + ".json")
        if not path.exists():
            unavailable.append({"id": selected["id"], "status": "pending"})
            continue
        r = load(path)
        if r.get("fingerprint") != fingerprint:
            raise ValueError("Results include a different run configuration")
        if r.get("error"):
            unavailable.append({"id": selected["id"], "status": "error", "error": r["error"]})
            continue
        rows.append(r)
    stats = {"completed": len(rows), "planned": len(manifest), "unavailable": unavailable, "datasets": {}}
    for ds in ("chatprotect", "contradoc"):
        data = [r for r in rows if r["dataset"] == ds]
        entry = {}
        for label in (True, False):
            group = [r for r in data if r["label"] == label]
            values = {"historical_graph_k5": lambda r: r["historical_graph_k5_found"],
                      "fresh_graph_k1": lambda r: r["fresh_graph_k1_found"],
                      "proposed_target": lambda r: r["metrics"]["candidate_target"],
                      "verified_target": lambda r: r["metrics"]["detected_target"],
                      "verified_document": lambda r: r["metrics"]["detected_document"]}
            if config["version"] in ("incompatibility-v2", "incompatibility-v3"):
                values.update(contextual_target=lambda r: r["contextual_metrics"]["detected_target"],
                              contextual_document=lambda r: r["contextual_metrics"]["detected_document"])
            planned = sum(r["dataset"] == ds and r["label"] == label for r in manifest)
            found = sum(values["verified_target"](r) for r in group)
            entry["positive" if label else "control"] = {
                "n": len(group), "planned_n": planned, "unavailable": planned - len(group),
                "clusters": len({r["group"] for r in group}),
                "counts": {name: sum(fn(r) for r in group) for name, fn in values.items()},
                "verified_target_full_sample_bounds":
                    [found / planned, (found + planned - len(group)) / planned] if planned else None,
                "verified_target_cluster_ci95": cluster_interval(group, values["verified_target"]),
                "paired_difference_vs_fresh_cluster_ci95": cluster_interval(group,
                    lambda r: int(r["metrics"]["detected_target"]) - int(r["fresh_graph_k1_found"])),
            }
        refs = [r for r in data if r["label"] and r["metrics"]["reference_evaluable"]]
        entry["reference_check"] = {"n": len(refs), "found": sum(r["metrics"]["detected_reference"] for r in refs)}
        if ds == "contradoc":
            breakdown = defaultdict(list)
            for r in data:
                if r["label"]:
                    meta = inputs[r["id"]]["metadata"]
                    breakdown["edit:" + meta["edit"]].append(r)
                    for scope in meta["scopes"]:
                        breakdown["scope:" + scope].append(r)
            entry["positive_breakdown"] = {key: {
                "n": len(group), "historical_graph_k5": sum(r["historical_graph_k5_found"] for r in group),
                "fresh_graph_k1": sum(r["fresh_graph_k1_found"] for r in group),
                "proposed_target": sum(r["metrics"]["candidate_target"] for r in group),
                "verified_target": sum(r["metrics"]["detected_target"] for r in group),
            } for key, group in sorted(breakdown.items())}
        stats["datasets"][ds] = entry
    usage, verdicts = Counter(), Counter()
    for row in rows:
        usage.update({k: v for k, v in row["detector"]["stats"].items() if isinstance(v, (int, float))})
        verdicts.update(row["detector"]["verdict_counts"])
    stats["detector_recorded_usage"] = dict(usage)
    stats["candidate_verdicts"] = dict(verdicts)
    # Include unsuccessful returned completions, whose items have no DetectionResult.
    call_usage, finish_counts = defaultdict(Counter), Counter()
    for path in (args.out / "calls").glob("*.json"):
        call = load(path)
        stage = call["stage"].split(":")[0]
        for attempt in call.get("attempts", []):
            call_usage[stage]["returned_completions"] += 1
            finish_counts[str(attempt.get("finish_reason"))] += 1
            call_usage[stage].update({k: v for k, v in (attempt.get("usage") or {}).items()
                                      if isinstance(v, (int, float))})
    stats["call_cache_usage_by_stage"] = {k: dict(v) for k, v in call_usage.items()}
    stats["call_cache_finish_reasons"] = dict(finish_counts)
    save(args.out / "summary.json", stats)
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-label", type=int, default=60)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--variant", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--compare-out", type=Path, help="Reuse matching fresh graph baselines from this run")
    parser.add_argument("--candidate-source", type=Path, help="Verify this run's candidates instead of searching (ablation)")
    parser.add_argument("--scope-checks", action="store_true", help="Run the synthetic scope checks instead of a dataset manifest")
    parser.add_argument("--figure3a", action="store_true", help="Run the approved full-dataset Figure 3a intervention")
    parser.add_argument("--repair-study", action="store_true", help="Run the frozen four-arm ContraDoc repair study")
    parser.add_argument("--repair-review", action="store_true", help="Audit changed repair-study findings without changing verdicts")
    args = parser.parse_args()
    if min(args.per_label, args.samples, args.workers) < 1 or args.limit < 0:
        parser.error("counts must be positive; limit must be nonnegative")
    if args.command == "run":
        if args.repair_review:
            from review_contradoc_repairs import run as run_review
            asyncio.run(run_review(args))
        elif args.repair_study:
            from contradoc_repair_experiment import run as run_repairs
            asyncio.run(run_repairs(args))
        elif args.figure3a:
            from figure3a_experiment import run as run_figure3a
            asyncio.run(run_figure3a(args))
        elif args.scope_checks:
            from run_scope_checks import run_checks
            asyncio.run(run_checks(args))
        else:
            asyncio.run(run(args))
    else:
        {"prepare": prepare, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
