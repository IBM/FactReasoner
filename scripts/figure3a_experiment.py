"""Approved Figure 3a intervention. CLI commands are offline; API entry is delegated."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_incompatibility import digest, load, save  # noqa: E402
from fact_reasoner.exteval.augmentation import (  # noqa: E402
    ACCEPTED, BudgetStop, RunBudget, atom_spans, embedding, joint_verdict, map_candidate, normalize,
)
from fact_reasoner.lcs.incompatibility import (  # noqa: E402
    Candidate, EvidenceSpan, IncompatibilityDetector, IncompatibilityError,
)

OUT = ROOT / "results/incompatibility_v2_figure3a_20261212"
SOURCES = [ROOT / p for p in (
    "results/incompatibility_v2_20261212/revisit_v2",
    "results/incompatibility_v2_20261212/confirmation_v2",
    "results/incompatibility_v3_20261212/confirmation_v2",
)]


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def freeze(path, value):
    if path.exists() and load(path) != value:
        raise ValueError(f"Frozen artifact differs: {path}")
    save(path, value)


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration():
    from fact_reasoner.locoeval.models import load_model_specs
    from fact_reasoner.lcs.incompatibility_prompts import PROPOSE_V2, VERIFY_V2, SEARCH_FOCI
    spec = load_model_specs(str(ROOT / "configs/rits_models.json"))["gpt-6-sol"]
    model = {k: getattr(spec, k, None) for k in ("name", "model_id", "backend", "base_url", "temperature", "params")}
    files = [Path(__file__), ROOT / "src/fact_reasoner/exteval/augmentation.py",
             ROOT / "src/fact_reasoner/lcs/incompatibility.py"]
    return {"version": "figure3a-v2-1", "model": model,
            "model_key": json.dumps({**model, "max_tokens": 4096}, sort_keys=True),
            "prompt_sha256": digest([PROPOSE_V2, VERIFY_V2, SEARCH_FOCI]),
            "implementation_sha256": {str(p.relative_to(ROOT)): source_hash(p) for p in files},
            "samples": 2, "attempts": 3, "max_tokens": 4096, "workers": 12,
            "call_cap": 6000, "token_cap": 15_000_000,
            "weight": 0.72, "sensitivity_weights": [0.5, 0.9], "tau": 0.01,
            "bootstrap_seed": 20261216, "bootstrap_samples": 2000, "max_width": 22}


def prepare(out, refresh_unlaunched=False):
    config = configuration()
    corrected = {ds: rows(ROOT / f"results/incompatibility_v1_20261212/data/{ds}/items.jsonl")
                 for ds in ("chatprotect", "contradoc")}
    historical = {r["id"]: r for ds in corrected for r in rows(ROOT / f"data/ext/{ds}/items.jsonl")}
    graphs = {}
    for ds in corrected:
        for p in (ROOT / f"results/ext/{ds}/arms/graph_gpt6/records").glob("*.json"):
            r = load(p)
            if r.get("error"):
                raise ValueError("Historical graph has an error")
            if r["item_id"] in graphs:
                raise ValueError("Duplicate original graph")
            graphs[r["item_id"]] = (r, source_hash(p))
    used_ids = set()
    for base in (ROOT / "results/incompatibility_v1_20261212", *SOURCES,
                 ROOT / "results/incompatibility_v3_20261212/development_v3_repaired"):
        used_ids.update(r["id"] for r in load(base / "manifest.json")["items"])
    used_ids.update(r["id"] for r in load(ROOT / "results/ext_contradiction_debug_20261212/pilot_manifest.json")["items"])
    jobs, members, pairs = {}, {}, []

    def add(uid, raw, job=None, role="after"):
        old = historical[uid]
        text = job["text"] if job and job["mode"] == "document" else old["response"]
        assert normalize(text) == normalize(old["response"])
        if job:
            key = digest(job)
            jobs[key] = {"key": key, **job}
        else:
            key = None
        graph, graph_hash = graphs[uid]
        relations = [[int(r["source"][1:]), int(r["target"][1:]), r["type"], r["probability"]]
                     for r in graph["relations"] if r["type"] in
                     ("contradiction", "exclusive", "equivalence", "entailment", "co_necessity")]
        mapping_error = None
        try:
            spans = atom_spans(text, old["atoms"])
        except ValueError as error:
            spans, mapping_error = [], str(error)
        member = {"id": uid, "dataset": old["expected"]["dataset"], "role": role, "job": key,
                  "atoms": old["atoms"], "n": old["num_atoms"], "text": text,
                  "historical_text_sha256": hashlib.sha256(old["response"].encode()).hexdigest(),
                  "whitespace_revision": text != old["response"],
                  "atom_spans": spans, "mapping_error": mapping_error, "expected": old["expected"],
                  "evaluation": raw, "original": relations, "historical_sha256": graph_hash,
                  "previously_used": uid in used_ids}
        member["sha256"] = digest(member)
        members[uid] = member
        return member

    for raw in corrected["chatprotect"]:
        uid, before = raw["id"], raw["id"].removesuffix("d1") + "d0"
        b = add(uid, raw, {"mode": "pair", "first": raw["first"], "second": raw["second"], "context": raw["context"]})
        a = add(before, None, role="before")
        inserted = [b["expected"]["s2_atom"]]
        mapping = embedding(a["atoms"], b["atoms"], inserted)
        by_id = {a["id"]: a["text"] for a in b["atoms"]}
        assert normalize(by_id[b["expected"]["s_atom"]]) == normalize(raw["first"])
        assert normalize(by_id[b["expected"]["s2_atom"]]) == normalize(raw["second"])
        pairs.append({"id": uid, "dataset": "chatprotect", "a": before, "b": uid,
                      "label": raw["label"], "group": raw["group"], "mapping": mapping,
                      "inserted": [int(inserted[0][1:])]})
    for raw in corrected["contradoc"]:
        uid = raw["id"]
        assert normalize(raw["text"]) == normalize(historical[uid]["response"])
        b = add(uid, raw, {"mode": "document", "text": raw["text"]})
        if raw["metadata"].get("edit") == "Insert":
            before = uid.removesuffix("-b") + "-a"
            a = add(before, None, {"mode": "document", "text": historical[before]["response"]}, role="before")
            inserted = b["expected"]["evidence_atoms"]
            mapping = embedding(a["atoms"], b["atoms"], inserted)
            pairs.append({"id": uid, "dataset": "contradoc", "a": before, "b": uid,
                          "label": True, "group": raw["group"], "mapping": mapping,
                          "inserted": [int(inserted[0][1:])]})
    manifest = {"config_sha256": digest(config), "members": [
        {k: r[k] for k in ("id", "dataset", "role", "job", "sha256", "previously_used", "mapping_error")}
        for r in sorted(members.values(), key=lambda r: r["id"])],
        "jobs": sorted(jobs), "pairs": pairs, "input_data_sha256": {
            ds: source_hash(ROOT / f"results/incompatibility_v1_20261212/data/{ds}/items.jsonl") for ds in corrected}}
    writer = freeze
    if refresh_unlaunched:
        if (out / "budget.json").exists() or list((out / "detections").glob("*.json")):
            raise ValueError("Cannot refresh after any run dispatch")
        if (out / "run_config.json").exists():
            prior = load(out / "run_config.json")
            freeze(out / "preflight_revisions" / (digest(prior) + ".json"), prior)
        writer = save
    writer(out / "run_config.json", config)
    writer(out / "manifest.json", manifest)
    writer(out / "inputs/members.json", members)
    writer(out / "inputs/jobs.json", jobs)
    # Copy exact prompt caches; successful responses take precedence over a failure.
    cache_provenance = {}
    for base in SOURCES:
        old = load(base / "run_config.json")
        assert old["prompt_sha256"] == config["prompt_sha256"] and old["model"] == config["model"]
        for p in (base / "calls").glob("*.json"):
            call = load(p)
            if call["stage"].split(":")[0] not in ("propose", "verify") or call["model"] != config["model_key"]:
                continue
            key = digest({"version": "incompatibility-v2", "model": call["model"], "stage": call["stage"], "prompt": call["prompt"]})
            assert key == call["key"] == p.stem
            target = out / "calls" / p.name
            if not target.exists() or (load(target).get("error") and not call.get("error")):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
                cache_provenance[key] = str(p.relative_to(ROOT))
    if not (out / "cache_sources.json").exists():
        save(out / "cache_sources.json", cache_provenance)
    (out / ".gitignore").write_text("inputs/\ncalls/\ndetections/\nprojections/\nscored/\nscore_cache/\nreceipts/\n*.log\n")
    print(json.dumps({"members": len(members), "jobs": len(jobs), "pairs": len(pairs),
                      "mapping_failures": [r["id"] for r in members.values() if r["mapping_error"]],
                      "imported_calls": len(cache_provenance)}, indent=2))


class BudgetDetector(IncompatibilityDetector):
    """Same v2 cache keys/parsers, with bounded API dispatch and refusal retention."""

    async def _call(self, prompt, stage, parse, stats):
        key = digest({"version": self.version, "model": self.model_key, "stage": stage, "prompt": prompt})
        path = self.cache_dir / (key + ".json")
        async with self._locks.setdefault(key, asyncio.Lock()):
            if path.exists():
                cached = load(path)
                if cached.get("key") != key:
                    raise IncompatibilityError("Cache fingerprint mismatch")
                if not cached.get("error"):
                    if cached["completion"]["finish_reason"] != "stop":
                        raise IncompatibilityError("Incomplete cached answer")
                    parsed = parse(cached["completion"]["text"])
                    stats["cached_calls"] += 1
                    return parsed
                if any(a.get("finish_reason") == "content_filter" for a in cached.get("attempts", [])):
                    raise IncompatibilityError("Prior content_filter; preserved without resubmission")
            attempts, reason = [], "unknown failure"
            for attempt in range(self.attempts):
                try:
                    out = await self.client.complete(prompt)
                    stats["fresh_calls"] += 1
                    attempts.append(out)
                    stats.update({k: v for k, v in out.get("usage", {}).items() if isinstance(v, (int, float))})
                    if out["finish_reason"] != "stop":
                        raise IncompatibilityError(f"Incomplete completion: {out['finish_reason']}")
                    parsed = parse(out["text"])
                except BudgetStop:
                    raise
                except Exception as error:
                    reason = str(error) if isinstance(error, IncompatibilityError) else type(error).__name__
                    stats["failed_attempts"] += 1
                    if type(error).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                        raise BudgetStop("Model authentication failed; stopped") from None
                    if attempts and attempts[-1].get("finish_reason") == "content_filter":
                        break
                    if attempt + 1 < self.attempts:
                        await asyncio.sleep(min(2 ** attempt, 4))
                    continue
                save(path, {"key": key, "model": self.model_key, "stage": stage, "prompt": prompt,
                            "completion": out, "attempts": attempts})
                return parsed
            save(path, {"key": key, "model": self.model_key, "stage": stage, "prompt": prompt,
                        "error": "IncompatibilityError", "error_reason": reason, "attempts": attempts})
            raise IncompatibilityError(f"{stage} failed: {reason}")


async def project(member, detected, detector):
    """Keep all raw witnesses and independent whole-atom decisions in a ledger."""
    ledger, combined = [], {}
    if member["mapping_error"]:
        return {"edges": [], "ledger": [], "mapping_error": member["mapping_error"]}
    findings = detected["findings"]
    for index, finding in enumerate(findings):
        if finding["verdict"] not in ACCEPTED:
            continue
        entry = {"finding_index": index, "span_finding": finding}
        if member["dataset"] == "chatprotect":
            ids = [member["expected"]["s_atom"], member["expected"]["s2_atom"]]
            endpoints = [next(s for s in member["atom_spans"] if s["id"] == uid) for uid in ids]
            bridge, reused = finding, True  # prepare verified these are complete atoms.
        else:
            endpoints, error = map_candidate(finding["candidate"], member["atom_spans"])
            if error:
                ledger.append({**entry, "status": error})
                continue
            left, right = endpoints
            complete = all(finding["candidate"][side]["start"] == s["start"] and
                           finding["candidate"][side]["end"] == s["end"]
                           for side, s in zip(("left", "right"), endpoints))
            if complete:
                bridge, reused = finding, True
            else:
                candidate = Candidate(EvidenceSpan(left["quote"], left["start"], left["end"]),
                                      EvidenceSpan(right["quote"], right["start"], right["end"]))
                result = await detector.averify_candidates(member["text"], [candidate])
                bridge, reused = asdict(result.findings[0]), False
        verdict = joint_verdict(finding["verdict"], bridge["verdict"])
        pair = tuple(sorted(int(s["id"][1:]) for s in endpoints))
        entry.update(bridge=bridge, reused_complete_verification=reused, endpoints=list(pair),
                     status="accepted" if verdict else "bridge_rejected", verdict=verdict)
        ledger.append(entry)
        if not verdict:
            continue
        edge = combined.setdefault(pair, {"source": pair[0], "target": pair[1], "verdict": verdict,
                                         "origin": "detected_incompatibility", "witness_indices": [], "assumptions": []})
        edge["witness_indices"].append(len(ledger) - 1)
        if verdict == "logical_incompatibility":
            edge["verdict"] = verdict
        for f in (finding, bridge):
            for assumption in f["interpretation"].get("assumptions", []):
                if assumption not in edge["assumptions"]:
                    edge["assumptions"].append(assumption)
    return {"edges": list(combined.values()), "ledger": ledger}


async def run(args):
    """Invoked only by run_incompatibility.py run --figure3a."""
    from fact_reasoner.env import load_dotenv
    from fact_reasoner.locoeval.models import load_model_specs
    from fact_reasoner.locoeval.graph_miner import ChatClient
    import fcntl

    out = args.out
    config = load(out / "run_config.json")
    if configuration() != config:
        raise ValueError("Frozen implementation/model configuration changed")
    if args.workers != config["workers"] or args.variant != "v2":
        raise ValueError("Use --workers 12 --variant v2")
    if not (out / "baseline_validation.json").exists() or not load(out / "baseline_validation.json")["passed"]:
        raise ValueError("Historical baseline must validate before model calls")
    lockfile = (out / "run.lock").open("w")
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    load_dotenv()
    os.environ["LOCOBENCH_NO_CACHE"] = "1"
    client = ChatClient(load_model_specs(str(ROOT / "configs/rits_models.json"))["gpt-6-sol"])
    client.max_tokens = 4096
    throttle = asyncio.Semaphore(12)
    budget = RunBudget(out / "budget.json")
    stopped = asyncio.Event()
    reasons = []

    class MeteredClient:
        async def complete(self, prompt):
            async with throttle:
                if stopped.is_set():
                    raise BudgetStop("Dispatch stopped")
                uid = await budget.reserve(prompt)
                answer = None
                try:
                    answer = await client.complete(prompt)
                    save(out / "receipts" / f"{int(uid):05d}.json", {
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "completion": answer})
                    return answer
                finally:
                    try:
                        await budget.finish(uid, answer.get("usage") if answer else None)
                    except IncompatibilityError as error:
                        stopped.set()
                        raise BudgetStop(str(error)) from error

    detector = BudgetDetector(MeteredClient(), model_key=config["model_key"], cache_dir=out / "calls",
                              variant="v2", samples=2, workers=2, attempts=3)
    jobs, members = load(out / "inputs/jobs.json"), load(out / "inputs/members.json")
    manifest = load(out / "manifest.json")
    assert sorted(jobs) == manifest["jobs"]
    for meta in manifest["members"]:
        member = members[meta["id"]]
        assert digest({k: v for k, v in member.items() if k != "sha256"}) == meta["sha256"] == member["sha256"]
    fingerprint = digest(config)
    counts = Counter()

    async def bounded(items, fn):
        iterator = iter(items)

        async def worker():
            while not stopped.is_set():
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                try:
                    await fn(item)
                except BudgetStop as error:
                    reasons.append(str(error))
                    stopped.set()
                    return
        await asyncio.gather(*(worker() for _ in range(12)))

    async def detect(job):
        key = job["key"]
        assert digest({k: v for k, v in job.items() if k != "key"}) == key
        path = out / "detections" / (key + ".json")
        if path.exists():
            old = load(path)
            if old["fingerprint"] != fingerprint:
                raise ValueError("Detection fingerprint changed")
            if not old.get("error") or "content_filter" in old.get("error", ""):
                counts["cached_jobs"] += 1
                return
        record = {"key": key, "fingerprint": fingerprint}
        try:
            if job["mode"] == "pair":
                result = await detector.adetect_pair(job["first"], job["second"], context=job["context"])
            else:
                result = await detector.adetect(job["text"])
            record["detector"] = result.to_json()
        except (IncompatibilityError, ValueError) as error:
            record["error"] = str(error)
        save(path, record)
        counts["failed_jobs" if record.get("error") else "completed_jobs"] += 1
        if sum(counts.values()) % 20 == 0:
            print(dict(counts), "budget", budget.state["attempts"], budget.state["accounted_tokens"], flush=True)

    async def projection(member):
        uid, key = member["id"], member["job"]
        source = load(out / "detections" / (key + ".json")) if key else None
        stamp = digest([fingerprint, member["sha256"], source])
        path = out / "projections" / (uid + ".json")
        if path.exists():
            old = load(path)
            if old["fingerprint"] == stamp and (not old.get("error") or "content_filter" in old.get("error", "")):
                counts["cached_projections"] += 1
                return
        record = {"id": uid, "fingerprint": stamp, "member_sha256": member["sha256"]}
        try:
            if source and source.get("error"):
                record["error"] = source["error"]
            elif key:
                record.update(await project(member, source["detector"], detector))
            else:
                record.update(edges=[], ledger=[])
        except (IncompatibilityError, ValueError) as error:
            record["error"] = str(error)
        save(path, record)
        counts["failed_projections" if record.get("error") else "completed_projections"] += 1
        if sum(counts.values()) % 40 == 0:
            print(dict(counts), "budget", budget.state["attempts"], budget.state["accounted_tokens"], flush=True)

    try:
        # Stable order; matching caches are re-parsed, never trusted as negative outcomes.
        await bounded([jobs[k] for k in sorted(jobs)], detect)
        if not stopped.is_set():
            await bounded([members[k] for k in sorted(members)], projection)
    finally:
        await client.aclose()
        save(out / "run_status.json", {"counts": dict(counts), "stopped": stopped.is_set(),
                                      "reasons": reasons, "budget": budget.state})
        fcntl.flock(lockfile, fcntl.LOCK_UN)
        lockfile.close()
    print(json.dumps(load(out / "run_status.json"), indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("prepare",))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--refresh-unlaunched", action="store_true")
    args = ap.parse_args()
    prepare(args.out, args.refresh_unlaunched)


if __name__ == "__main__":
    main()
