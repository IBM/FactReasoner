"""Live semantic scope checks invoked by run_incompatibility.py run --scope-checks."""

import asyncio
from collections import Counter
import json
import os

from run_incompatibility import ROOT, digest, load, run_config, save


async def run_checks(args):
    from fact_reasoner.env import load_dotenv
    from fact_reasoner.lcs.incompatibility import IncompatibilityDetector, IncompatibilityError
    from fact_reasoner.locoeval.graph_miner import ChatClient
    from fact_reasoner.locoeval.models import load_model_specs

    load_dotenv()
    os.environ["LOCOBENCH_NO_CACHE"] = "1"
    cases = load(ROOT / "tests/fixtures/scope_resolution_cases.json")
    spec = load_model_specs(str(ROOT / "configs/rits_models.json"))[args.model]
    config = {**run_config(args, spec), "scope_cases_sha256": digest(cases)}
    path = args.out / "run_config.json"
    if path.exists() and load(path) != config:
        raise ValueError("Scope-check configuration changed")
    save(path, config)
    fingerprint = digest(config)
    client = ChatClient(spec)
    client.max_tokens = 4096
    detector = IncompatibilityDetector(client, model_key=json.dumps({**config["model"], "max_tokens": 4096}, sort_keys=True),
                                      variant=args.variant, cache_dir=args.out / "calls", samples=args.samples)
    semaphore = asyncio.Semaphore(args.workers)

    async def one(case):
        target = args.out / "records" / (case["id"] + ".json")
        if target.exists():
            old = load(target)
            if old.get("fingerprint") == fingerprint and not old.get("error"):
                return old
        record = {"id": case["id"], "axis": case["axis"], "expected": case["expected"], "fingerprint": fingerprint}
        async with semaphore:
            try:
                result = await detector.adetect_pair(case["first"], case["second"], context=case.get("context", ""))
                record["detector"] = result.to_json()
                record["passed"] = bool(result.findings) and all(f.verdict in case["expected"] for f in result.findings)
            except IncompatibilityError as error:
                record["error"] = str(error)
            save(target, record)
            print(case["id"], record.get("passed", record.get("error")), flush=True)
            return record

    try:
        records = await asyncio.gather(*(one(c) for c in cases))
    finally:
        await client.aclose()
    summary = {"planned": len(cases), "completed": sum(not r.get("error") for r in records),
               "passed": sum(r.get("passed", False) for r in records),
               "failures": [{"id": r["id"], "error": r.get("error"), "expected": r["expected"],
                             "verdicts": r.get("detector", {}).get("verdict_counts", {})}
                            for r in records if not r.get("passed")],
               "by_axis": dict(Counter(r["axis"] for r in records if r.get("passed")))}
    save(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
