"""Frozen four-arm repair study. Prepare/report offline; run via run_incompatibility.

  python scripts/contradoc_repair_experiment.py prepare --out RESULTS
  python scripts/run_incompatibility.py run --repair-study --workers 24 --out RESULTS
"""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_incompatibility import digest, load, save
from figure3a_experiment import project
from fact_reasoner.lcs.incompatibility import Candidate, EvidenceSpan, IncompatibilityDetector, IncompatibilityError
from fact_reasoner.lcs.fidelity_resolution import FidelityDetector, VERSION

SOURCE = ROOT / "results/incompatibility_v2_figure3a_20261212"
OUT = ROOT / "results/contradoc_repairs_20261212"
ARMS = ("v2", "verification", "proposal", "both")
CODE = ("src/fact_reasoner/lcs/fidelity_resolution.py", "src/fact_reasoner/lcs/incompatibility.py",
        "src/fact_reasoner/lcs/incompatibility_prompts.py", "src/fact_reasoner/exteval/augmentation.py",
        "src/fact_reasoner/exteval/incompatibility.py", "scripts/contradoc_repair_experiment.py",
        "scripts/figure3a_experiment.py")


def code_hashes():
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in CODE}


def candidate(obj):
    return Candidate(EvidenceSpan(**obj["left"]), EvidenceSpan(**obj["right"]), tuple(obj.get("proposal_samples", [])))


def combined(base, extra):
    result = {**base, "findings": base["findings"] + extra["findings"], "stats": {}}
    keys = [candidate(f["candidate"]).key for f in result["findings"]]
    assert len(keys) == len(set(keys))
    result["config"] = {**base["config"], "candidate_source": "frozen_plus_repair"}
    result["verdict_counts"] = dict(Counter(f["verdict"] for f in result["findings"]))
    result["has_incompatibility"] = bool(result["verdict_counts"].get("logical_incompatibility"))
    result["has_contextual_incompatibility"] = bool(result["verdict_counts"].get("contextual_incompatibility"))
    return result


def prepare(out):
    selected = [r for r in load(SOURCE / "detection_items.json") if r["dataset"] == "contradoc"
                and not r["detection_error"] and not r["projection_error"]]
    members = load(SOURCE / "inputs/members.json")
    original_config = load(SOURCE / "run_config.json")
    items = {}
    for row in selected:
        uid = row["id"]
        member = members[uid]
        items[uid] = {"member": member, "baseline": load(SOURCE / "detections" / (member["job"] + ".json"))["detector"],
                      "baseline_projection": load(SOURCE / "projections" / (uid + ".json")), "baseline_metrics": row}
    config = {"version": VERSION, "code_sha256": code_hashes(), "model": original_config["model"],
              "v2_model_key": original_config["model_key"], "repair_max_tokens": 8192,
              "max_new_candidates": 12, "semantic_repair_attempts": 1,
              "arms": ARMS, "source": str(SOURCE.relative_to(ROOT)), "workers": 24,
              "aggregate_call_cap": None, "aggregate_token_cap": None,
              "items_sha256": digest(items), "bootstrap_seed": 20261218}
    # JSON canonicalization keeps tuple/list representations consistent on resume.
    config = json.loads(json.dumps(config))
    for name, value in (("run_config.json", config), ("inputs.json", items)):
        path = out / name
        if path.exists() and load(path) != value:
            raise ValueError("Frozen experiment differs: " + name)
        save(path, value)
    (out / ".gitignore").write_text("calls/\n*.log\n.run.lock\n")
    print(json.dumps({"documents": len(items), "populations": dict(Counter(
        r["baseline_metrics"]["edit"] if r["baseline_metrics"]["label"] else "Clean" for r in items.values())),
        "configuration": digest(config)}, indent=2))


class CachedCalls:
    """Read historical matching calls without writing into the frozen run."""

    async def _call(self, prompt, stage, parse, stats):
        key = digest({"version": self.version, "model": self.model_key, "stage": stage, "prompt": prompt})
        for base in (self.cache_dir, SOURCE / "calls"):
            path = base / (key + ".json")
            if not path.exists():
                continue
            old = load(path)
            if old["key"] != key:
                raise IncompatibilityError("Cache fingerprint mismatch")
            if any(a.get("finish_reason") == "content_filter" for a in old.get("attempts", [])):
                raise IncompatibilityError("Prior content_filter; preserved without resubmission")
            if not old.get("error"):
                if old["completion"]["finish_reason"] != "stop":
                    raise IncompatibilityError("Incomplete cached answer")
                stats["cached_calls"] += 1
                return parse(old["completion"]["text"])
        return await super()._call(prompt, stage, parse, stats)


class OldDetector(CachedCalls, IncompatibilityDetector):
    pass


class NewDetector(CachedCalls, FidelityDetector):
    pass


async def run(args):
    from fact_reasoner.env import load_dotenv
    from fact_reasoner.locoeval.graph_miner import ChatClient
    from fact_reasoner.locoeval.models import load_model_specs

    out = args.out
    config, items = load(out / "run_config.json"), load(out / "inputs.json")
    if config["code_sha256"] != code_hashes() or config["items_sha256"] != digest(items):
        raise ValueError("Frozen inputs or implementation changed")
    if args.workers != config["workers"] or args.model != config["model"]["name"]:
        raise ValueError("Use frozen worker count and model")
    lockfile = (out / ".run.lock").open("w")
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    load_dotenv()
    os.environ["LOCOBENCH_NO_CACHE"] = "1"
    spec = load_model_specs(str(ROOT / "configs/rits_models.json"))[args.model]
    assert {k: getattr(spec, k, None) for k in config["model"]} == config["model"]
    clients = [ChatClient(spec), ChatClient(spec)]
    clients[0].max_tokens, clients[1].max_tokens = 4096, config["repair_max_tokens"]
    throttle = asyncio.Semaphore(args.workers)
    usage_path = out / "usage.json"
    usage = load(usage_path) if usage_path.exists() else {
        "attempts": 0, "returned": 0, "errors": {}, "prompt_tokens": 0,
        "completion_tokens": 0, "reasoning_tokens": 0, "inflight": {}, "no_aggregate_caps": True}

    class Metered:
        def __init__(self, client):
            self.client = client

        async def complete(self, prompt):
            async with throttle:
                usage["attempts"] += 1
                uid = str(usage["attempts"])
                usage["inflight"][uid] = hashlib.sha256(prompt.encode()).hexdigest()
                save(usage_path, usage)
                try:
                    answer = await self.client.complete(prompt)
                    usage["returned"] += 1
                    for name in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                        usage[name] += answer.get("usage", {}).get(name, 0)
                    return answer
                except Exception as error:
                    name = type(error).__name__
                    usage["errors"][name] = usage["errors"].get(name, 0) + 1
                    raise
                finally:
                    usage["inflight"].pop(uid, None)
                    save(usage_path, usage)

    old = OldDetector(Metered(clients[0]), model_key=config["v2_model_key"], variant="v2",
                      cache_dir=out / "calls", workers=2)
    new = NewDetector(Metered(clients[1]), model_key=json.dumps(
        {**config["model"], "max_tokens": config["repair_max_tokens"]}, sort_keys=True),
        cache_dir=out / "calls", workers=2, max_candidates=config["max_new_candidates"])
    fingerprint, counts = digest(config), Counter()

    async def stage(uid, name, inputs, fn):
        path = out / name / (uid + ".json")
        stamp = digest([fingerprint, inputs])
        if path.exists():
            record = load(path)
            if record["fingerprint"] != stamp:
                raise ValueError("Stage inputs changed: " + str(path))
            counts["cached_stages"] += 1
            return record
        start = time.monotonic()
        record = {"id": uid, "fingerprint": stamp}
        try:
            record["result"] = await fn()
        except IncompatibilityError as error:
            if "Model service unavailable" in str(error):
                raise
            record["error"] = str(error)
        record["seconds"] = time.monotonic() - start
        save(path, record)
        counts["failed_stages" if "error" in record else "completed_stages"] += 1
        return record

    async def verify(engine, text, pairs):
        return (await engine.averify_candidates(text, pairs)).to_json()

    async def one(uid):
        item = items[uid]
        member, baseline = item["member"], item["baseline"]
        text = member["text"]
        frozen = [candidate(f["candidate"]) for f in baseline["findings"]]
        fixed, proposals = await asyncio.gather(
            stage(uid, "fixed_verified", [text, baseline], lambda: verify(new, text, frozen)),
            stage(uid, "proposals", [text, [asdict(c) for c in frozen]], lambda: new.propose_repairs(text, frozen)))
        arms = {"v2": baseline}
        if "result" in fixed:
            arms["verification"] = fixed["result"]
        if "result" in proposals:
            keys = {c.key for c in frozen}
            added = [candidate(c) for c in proposals["result"]["candidates"] if candidate(c).key not in keys]
            v2_added, new_added = await asyncio.gather(
                stage(uid, "added_v2", [text, [asdict(c) for c in added]], lambda: verify(old, text, added)),
                stage(uid, "added_verified", [text, [asdict(c) for c in added]], lambda: verify(new, text, added)))
            if "result" in v2_added:
                arms["proposal"] = combined(baseline, v2_added["result"])
            if "result" in fixed and "result" in new_added:
                arms["both"] = combined(fixed["result"], new_added["result"])
        for arm, detected in arms.items():
            save(out / "arms" / arm / (uid + ".json"), {"id": uid, "fingerprint": fingerprint, "detector": detected})
        for arm in ("verification", "proposal", "both"):
            if arm in arms:
                await stage(uid, "projection_" + arm, [member, arms[arm]],
                            lambda arm=arm: project(member, arms[arm], old if arm == "proposal" else new))
        counts["documents"] += 1
        if counts["documents"] % 10 == 0:
            print(json.dumps({"progress": dict(counts), "attempts": usage["attempts"],
                              "tokens": usage["prompt_tokens"] + usage["completion_tokens"]}), flush=True)
        save(out / "run_status.json", {"finished": False, "counts": dict(counts), "planned": len(items)})

    queue = asyncio.Queue()
    for uid in sorted(items):
        queue.put_nowait(uid)

    async def worker():
        while not queue.empty():
            await one(queue.get_nowait())

    try:
        await asyncio.gather(*(worker() for _ in range(args.workers)))
        save(out / "run_status.json", {"finished": True, "counts": dict(counts), "planned": len(items)})
    finally:
        await asyncio.gather(*(client.aclose() for client in clients))
        fcntl.flock(lockfile, fcntl.LOCK_UN)
        lockfile.close()
    print(json.dumps(load(out / "run_status.json"), indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("prepare",))
    ap.add_argument("--out", type=Path, default=OUT)
    prepare(ap.parse_args().out)
