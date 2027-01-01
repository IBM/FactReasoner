"""Review 8, item T2.21: how stable is the graph-level miner's LCS in K and temperature?

The graph miner (PROMPT_GRAPH_V2, recipe ``-tv2``) draws K samples per response and keeps a pair
by strict majority (``graph_miner.vote``); ``build_graph_result`` turns the vote into the weighted
graph the paper scores. This script re-runs that exact pipeline on more samples, on a stratified
subset of LoCoBench test families, and scores every aggregate with ``arr_slot3_eval.score_item``
and the paper's evaluation rules (``assess``: exact rule REL_TIE, tolerant rule TOL = 0.01).

Subcommands::

    subset   choose the families (seeded, stratified by primary ladder type) -> subset.json
    sample   draw samples into results/arr2027_review8/stability/samples_<cfg>/ (cache layout of
             graph_miner.SampleCache; the arms' own caches are copied, never written)
    eval     K = 5 / 10 / 20 metrics, test-retest, temperature comparison -> eval.json, macros;
             also the three members CS, LCS and CES side by side (``members*`` keys, macros
             ``\rsm...``): CS and LCS decided on themselves, CES on Lambda_0 (same relative tie),
             tau on every score's (0, 1) scale; the LCS columns must reproduce the LCS-only ones

Sample configurations (``--cfg``):

    gpt6     azure/gpt-6-sol, provider-default reasoning and temperature, LOCOBENCH_NO_CACHE=1;
             starts from the 5 cached samples of arms/graph_gpt6 (paid: every call is counted in
             calls_gpt6.jsonl and the run stops before --budget is exceeded)
    oss07    RITS gpt-oss-120b at temperature 0.7 (the arm's setting); starts from arms/graph_gptoss
    oss0     RITS gpt-oss-120b at temperature 0

Run::

    .venv/bin/python scripts/arr_review8_stability.py subset
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/arr_review8_stability.py sample --cfg gpt6 \\
        --k 10 --which all --budget 3000
    .venv/bin/python scripts/arr_review8_stability.py eval \\
        --macros docs/arr2027/coherence/numbers_r8_stab.tex
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import shutil
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_slot3_eval as E  # noqa: E402
from fact_reasoner.locoeval import graph_miner as G  # noqa: E402
from fact_reasoner.locoeval.gold_graph import DEFAULT_CONCESSION_DISCOUNT  # noqa: E402
from fact_reasoner.locoeval.models import load_model_specs  # noqa: E402

DATA = os.path.join(REPO, "data", "locobench-slot3-test")
ARMS = os.path.join(REPO, "results", "arr2027_slot3_test")
OUT = os.path.join(REPO, "results", "arr2027_review8", "stability")
SEED = 20261226
PER_STRATUM = 12  # families per primary ladder type (CONFLICT, CHAIN, SIGN, ORDER)
RECIPE = G.parse_recipe("k5-tv2")
MODE = "graph"
#: cfg -> (model name in configs/rits_models.json, temperature passed to ChatClient, source cache)
CFGS = {
    "gpt6": ("gpt-6-sol", None, "gpt-6-sol"),
    "oss07": ("gpt-oss-120b", 0.7, "gpt-oss-120b"),
    "oss0": ("gpt-oss-120b", 0.0, None),
    # ContraDoc section-order set (App. C.4, data/ext/contradoc-sections): one cache file per
    # text (orig, p1, p2), keyed by its r1 item id, seeded with the r1 mine's 5 samples and then
    # the r2 mine's 5 (same prompt), so samples 0-4 / 5-9 are the paper's two K = 5 mines.
    "cd": ("gpt-6-sol", None, None),
}
CD_DATA = os.path.join(REPO, "data", "ext", "contradoc-sections", "items.jsonl")
CD_SAMPLES = os.path.join(REPO, "results", "ext", "contradoc-sections", "samples", "graph_gpt6",
                          "gpt-6-sol", "graph")
#: The arm directory whose records the K = 5 aggregate must reproduce.
ARM_OF = {"gpt6": "graph_gpt6", "oss07": "graph_gptoss"}


def _load():
    E.DATA = DATA
    E.ROOT = ARMS
    return E.load()


def _score(item, rels):
    """``arr_slot3_eval.score_item`` without its mean-marginal readout (brute force, unused)."""
    orig = E.A.old_readouts
    E.A.old_readouts = lambda *a, **k: {"mean_marginal": float("nan")}
    try:
        return E.score_item(item, rels)
    finally:
        E.A.old_readouts = orig


# ---------------------------------------------------------------------------
# Subset.
# ---------------------------------------------------------------------------


def cmd_subset(args):
    _, fams, _ = _load()
    rng = random.Random(SEED)
    chosen = []
    for prim in ("CONFLICT", "CHAIN", "SIGN", "ORDER"):
        pool = sorted(f["family_id"] for f in fams if f["primary"] == prim
                      and any(l["type"] == "CONTROL" for l in f["ladders"]))
        chosen += sorted(rng.sample(pool, PER_STRATUM))
    chosen_set = set(chosen)
    inv, inc = set(), set()
    for f in fams:
        if f["family_id"] not in chosen_set:
            continue
        for lad in f["ladders"]:
            (inv if lad["type"] in E.INVARIANCE else inc).update(lad["item_ids"])
    out = {"seed": SEED, "per_stratum": PER_STRATUM, "families": chosen,
           "invariance_items": sorted(inv), "increase_only_items": sorted(inc - inv)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "subset.json"), "w"), indent=1)
    print(f"{len(chosen)} families, {len(inv)} invariance items, {len(inc - inv)} increase-only")


def _full_inv_items(ladders):
    """Every response of an Invariance ladder on the whole test split (the paper's 888 pairs)."""
    return sorted({i for l in ladders if l["type"] in E.INVARIANCE for i in l["item_ids"]})


def _subset():
    return json.load(open(os.path.join(OUT, "subset.json")))


# ---------------------------------------------------------------------------
# Sampling.
# ---------------------------------------------------------------------------


def _cache_root(cfg):
    return os.path.join(OUT, f"samples_{cfg}")


def _seed_cache(cfg, item_ids):
    """Copy the arm's cached samples (the first 5) into this configuration's cache, once."""
    src_model = CFGS[cfg][2]
    if src_model is None:
        return
    src = os.path.join(ARMS, "samples", src_model, MODE)
    dst = os.path.join(_cache_root(cfg), CFGS[cfg][0], MODE)
    os.makedirs(dst, exist_ok=True)
    for iid in item_ids:
        fn = f"{iid}.json"
        if not os.path.exists(os.path.join(dst, fn)):
            shutil.copyfile(os.path.join(src, fn), os.path.join(dst, fn))


def _cd_items():
    """ContraDoc texts: r1 item id -> item (the r2 copy has the same response and atoms)."""
    its = [json.loads(l) for l in open(CD_DATA) if l.strip()]
    return {it["id"]: it for it in its if it["expected"]["repeat"] == "r1"}


def _seed_cd(item_ids):
    dst = os.path.join(_cache_root("cd"), "gpt-6-sol", MODE)
    os.makedirs(dst, exist_ok=True)
    for iid in item_ids:
        out = os.path.join(dst, f"{iid}.json")
        if os.path.exists(out):
            continue
        r1 = json.load(open(os.path.join(CD_SAMPLES, f"{iid}.json")))["samples"]
        r2 = json.load(open(os.path.join(CD_SAMPLES, f"{iid.replace('__r1', '__r2')}.json")))["samples"]
        assert {x["prompt_hash"] for x in r1} == {x["prompt_hash"] for x in r2}
        json.dump({"samples": r1[:5] + r2[:5]}, open(out, "w"), indent=1)


def _ledger_total(path):
    if not os.path.exists(path):
        return 0
    return sum(json.loads(l)["calls"] for l in open(path) if l.strip())


def cmd_sample(args):
    cfg = args.cfg
    model, temp, _ = CFGS[cfg]
    spec = load_model_specs(os.path.join(REPO, "configs", "rits_models.json"))[model]
    if spec.backend != "rits" and os.environ.get("ANTHROPIC_BASE_URL"):
        # The gateway moved (2026-12): configs/rits_models.json still names the old host, and
        # the current token is valid only on the host .env names. Same model id.
        import dataclasses

        spec = dataclasses.replace(
            spec, base_url=os.environ["ANTHROPIC_BASE_URL"].rstrip("/") + "/v1")
    if spec.backend != "rits" and not os.environ.get("LOCOBENCH_NO_CACHE"):
        sys.exit("Set LOCOBENCH_NO_CACHE=1: the gateway would serve one cached completion.")
    items, _, ladders = _load()
    sub = _subset()
    if cfg == "cd":
        items = _cd_items()
        ids = sorted(items)
        _seed_cd(ids)
    else:
        ids = {"inv": sub["invariance_items"], "inc": sub["increase_only_items"],
               "all": sub["invariance_items"] + sub["increase_only_items"],
               "fullinv": _full_inv_items(ladders)}[args.which]
        _seed_cache(cfg, ids)
    cache = G.SampleCache(_cache_root(cfg))
    client = G.ChatClient(spec, temperature=temp)
    ledger = os.path.join(OUT, f"calls_{cfg}.jsonl")
    paid = spec.backend != "rits"
    state = {"used": _ledger_total(ledger), "reserved": 0, "stopped": False, "dead": 0}
    print(f"{cfg}: {len(ids)} items to K={args.k}; calls so far {state['used']}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(iid):
        item = items[iid]
        prompt = G.build_prompt(item, MODE, taxonomy=RECIPE.taxonomy)
        have = len(cache.load(model, MODE, iid, G.prompt_hash(prompt)))
        need = max(0, args.k - have)
        if not need:
            return
        async with sem:
            if state["dead"] >= 2:  # two items in a row with every call failing: stop
                state["stopped"] = True
                return
            # Reserve the item's calls (plus one retry) before drawing, so concurrent items
            # cannot jointly overshoot the budget.
            if paid and state["used"] + state["reserved"] + need + 1 > args.budget:
                state["stopped"] = True
                return
            state["reserved"] += need + 1
            t0 = time.time()
            try:
                _, stats = await G.collect_samples(client, cache, model=model, mode=MODE,
                                                   item=item, prompt=prompt, k=args.k)
            finally:
                state["reserved"] -= need + 1
            state["used"] += stats["calls"]
            state["dead"] = state["dead"] + 1 if stats["fresh"] == 0 else 0
            with open(ledger, "a") as f:
                f.write(json.dumps({"item": iid, "k": args.k, "need": need,
                                    "calls": stats["calls"], "errors": stats["errors"],
                                    "parse_failures": stats["parse_failures"],
                                    "failed_samples": stats["failed_samples"],
                                    "usage": stats["fresh_usage"],
                                    "elapsed_s": round(time.time() - t0, 1),
                                    "ts": time.time()}) + "\n")
            print(f"{iid}: +{stats['fresh']} ({stats['calls']} calls, {stats['errors']} err) "
                  f"total {state['used']}" + (f" last error: {stats['last_error'][:200]}"
                                              if stats["errors"] and stats.get("last_error")
                                              else ""), flush=True)

    async def main():
        try:
            await asyncio.gather(*[one(i) for i in ids])
        finally:
            await client.aclose()

    asyncio.run(main())
    print(f"done: {cfg} calls {state['used']}" + (" (STOPPED at budget)" if state["stopped"]
                                                    else ""), flush=True)


# ---------------------------------------------------------------------------
# Aggregation and evaluation.
# ---------------------------------------------------------------------------


def _samples(cfg, item):
    model = CFGS[cfg][0]
    prompt = G.build_prompt(item, MODE, taxonomy=RECIPE.taxonomy)
    ss = G.SampleCache(_cache_root(cfg)).load(model, MODE, item["id"], G.prompt_hash(prompt))
    for s in ss:
        s["relations"] = G.parse_graph_output(s["text"])[0] or []
    return ss


BAND = G.parse_recipe("k5-band-tv2")  # diagnostic: c_r = 1, so only the edge set can move


def aggregate(item, samples, recipe=RECIPE):
    """The paper's graph: majority vote, c_r = vote share, g_r = band midpoint (runner path)."""
    _, pos_to_id = G._atoms_arg(item)
    edges = G.vote(samples, pos_to_id, taxonomy=RECIPE.taxonomy)
    res = G.build_graph_result(item, edges, recipe,
                               concession_discount=DEFAULT_CONCESSION_DISCOUNT)
    return [{"source": r.source_id, "target": r.target_id, "type": r.level1_type,
             "probability": r.probability} for r in res.relations
            if r.level1_type in E.A.VIOLATED]


def _metrics(ladders, lcs):
    """Invariance kept (exact, within TOL) and Increase rise (strict, resolved) on ``lcs``."""
    val = lambda i: lcs.get(i)  # noqa: E731
    c = E.assess(ladders, val, E.REL_TIE, rel=True, tol_value=val)
    rows = E.pair_rows(ladders, val, E.REL_TIE, val, rel=True)
    get = lambda k: list(c.get(k, (0, 0)))  # noqa: E731
    return {"inv": get("inv"), "inv_tol": get("inv_tol"), "inc": get("inc"),
            "inc_tol": get("inc_tol"), "lad_inv": get("lad_inv"),
            "order": get("pair_ORDER"), "control": get("pair_CONTROL"),
            "inv_abs_median": float(np.median([abs(lcs[l["item_ids"][j]] - lcs[l["item_ids"][i]])
                                               for l in ladders if l["type"] in E.INVARIANCE
                                               and all(x in lcs for x in l["item_ids"])
                                               for i, j in itertools.combinations(range(3), 2)])),
            "rows": rows}


def _boot(rows, key, kind, n=2000, seed=0):
    """95% percentile interval of a pair share, resampling families."""
    fams = sorted({r["family"] for r in rows})
    by = {f: [r[key] for r in rows if r["family"] == f and
              (r["type"] in E.INVARIANCE) == (kind == "inv")] for f in fams}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.choice(fams, len(fams))
        v = [x for f in pick for x in by[f]]
        out.append(np.mean(v) if v else np.nan)
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def icc21(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single rater (Shrout-Fleiss)."""
    m = np.column_stack([x, y]).astype(float)
    n, k = m.shape
    gm = m.mean()
    msr = k * ((m.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(axis=0) - gm) ** 2).sum() / (k - 1)
    sse = ((m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def retest(a, b):
    from scipy.stats import pearsonr, spearmanr

    ids = sorted(set(a) & set(b))
    x = np.array([a[i] for i in ids])
    y = np.array([b[i] for i in ids])
    d = np.abs(x - y)
    return {"n": len(ids), "icc21": icc21(x, y), "pearson": float(pearsonr(x, y)[0]),
            "spearman": float(spearmanr(x, y)[0]), "moved": int((d > E.TOL).sum()),
            "moved_share": float((d > E.TOL).mean()), "exact": int((d <= E.REL_TIE *
                                                                    np.maximum(x, y)).sum()),
            "median_abs": float(np.median(d)), "mean_abs": float(d.mean())}


def cmd_eval(args):
    items, fams, ladders = _load()
    sub = _subset()
    fset = set(sub["families"])
    lads = [l for l in ladders if l["family_id"] in fset]
    inv_ids = sub["invariance_items"]
    all_ids = inv_ids + sub["increase_only_items"]
    res = {"subset": {"families": sub["families"], "seed": sub["seed"],
                      "n_families": len(sub["families"]), "n_items": len(all_ids),
                      "n_inv_items": len(inv_ids),
                      "n_inv_pairs": 3 * sum(l["type"] in E.INVARIANCE for l in lads),
                      "n_inc_pairs": 3 * sum(l["type"] in E.INCREASE for l in lads)}}
    samples = {cfg: {i: _samples(cfg, items[i]) for i in all_ids} for cfg in CFGS
               if cfg != "cd" and os.path.isdir(_cache_root(cfg))}
    res["n_samples"] = {cfg: {str(k): sum(len(v) >= k for v in s.values()) for k in (5, 10, 20)}
                        for cfg, s in samples.items()}

    def lcs_of(cfg, sl, ids):
        out = {}
        for i in ids:
            ss = samples[cfg][i][sl]
            n_need = sl.stop - (sl.start or 0)
            if len(ss) < n_need:
                continue
            out[i] = _score(items[i], aggregate(items[i], ss))["lcs"]
        return out

    # (0) Reproduction: the K = 5 aggregate of the first five cached samples vs the arm's records.
    repro = {}
    for cfg, arm in ARM_OF.items():
        if cfg not in samples:
            continue
        mine = lcs_of(cfg, slice(0, 5), all_ids)
        recs = E.mined_relations(arm)
        theirs = {i: _score(items[i], recs[i])["lcs"] for i in mine if i in recs}
        diff = [abs(mine[i] - theirs[i]) for i in theirs]
        repro[cfg] = {"n": len(diff), "max_abs_diff": float(max(diff)),
                      "identical": int(sum(d <= 1e-12 for d in diff))}
    res["reproduction"] = repro
    led = os.path.join(OUT, "calls_gpt6.jsonl")
    if os.path.exists(led):
        rows = [json.loads(l) for l in open(led) if l.strip()]
        res["paid_calls"] = sum(r["calls"] for r in rows)
        res["paid_errors"] = sum(r["errors"] for r in rows)
        res["paid_parse_failures"] = sum(r["parse_failures"] for r in rows)

    # (1) Metrics vs K (first K samples).
    res["by_k"] = {}
    for cfg in samples:
        res["by_k"][cfg] = {}
        for k in (5, 10, 20):
            lcs = lcs_of(cfg, slice(0, k), all_ids)
            if not lcs:
                continue
            m = _metrics(lads, lcs)
            rows = m.pop("rows")
            m["inv_ci"] = _boot(rows, "ok", "inv")
            m["inv_tol_ci"] = _boot(rows, "ok_tol", "inv")
            m["n_items_scored"] = len(lcs)
            res["by_k"][cfg][str(k)] = m
            print(cfg, k, {x: m[x] for x in ("inv", "inv_tol", "inc", "inc_tol")}, flush=True)

    # (2) Test-retest: disjoint aggregates.
    res["retest"] = {}
    for cfg in samples:
        res["retest"][cfg] = {}
        for k in (5, 10):
            a = lcs_of(cfg, slice(0, k), all_ids)
            b = lcs_of(cfg, slice(k, 2 * k), all_ids)
            if len(set(a) & set(b)) < 10:
                continue
            r = retest(a, b)
            # Same on the invariance items only (the subset every configuration covers).
            r["inv_items"] = retest({i: a[i] for i in inv_ids if i in a},
                                    {i: b[i] for i in inv_ids if i in b})
            # Invariance of each disjoint half on its own (two independent K-sample arms).
            r["half_b_metrics"] = {x: v for x, v in _metrics(lads, b).items() if x != "rows"}
            res["retest"][cfg][str(k)] = r
            print(cfg, "retest", k, {x: r[x] for x in ("n", "icc21", "spearman", "moved_share")},
                  flush=True)

    # Where the retest noise comes from. (a) The same weighted graph, and the same edge set
    # (pairs and couplings, weights ignored), in both halves. (b) Re-test with c_r = 1 (band
    # weights only): what remains is edge-set noise; the rest is vote-share noise in c_r.
    res["graph_agree"], res["edge_agree"], res["retest_band"] = {}, {}, {}
    for cfg in samples:
        res["graph_agree"][cfg], res["edge_agree"][cfg], res["retest_band"][cfg] = {}, {}, {}
        for k in (5, 10):
            same = same_e = n = 0
            ba, bb = {}, {}
            for i in all_ids:
                ss = samples[cfg][i]
                if len(ss) < 2 * k:
                    continue
                ra, rb = aggregate(items[i], ss[:k]), aggregate(items[i], ss[k:2 * k])
                ga = {(r["source"], r["target"], r["type"], round(r["probability"], 9)) for r in ra}
                gb = {(r["source"], r["target"], r["type"], round(r["probability"], 9)) for r in rb}
                same += ga == gb
                same_e += {x[:3] for x in ga} == {x[:3] for x in gb}
                n += 1
                ba[i] = _score(items[i], aggregate(items[i], ss[:k], BAND))["lcs"]
                bb[i] = _score(items[i], aggregate(items[i], ss[k:2 * k], BAND))["lcs"]
            if n:
                res["graph_agree"][cfg][str(k)] = [same, n]
                res["edge_agree"][cfg][str(k)] = [same_e, n]
                res["retest_band"][cfg][str(k)] = retest(ba, bb) if n >= 10 else None
    # (d) The first difference between the two halves' votes, for every response and for the
    # responses whose LCS moves beyond TOL: the related pairs, then a pair's sense or direction,
    # then a strength band, then a resolved flag, then only the vote shares c_r.
    res["moved_cause"] = {}
    for cfg in samples:
        res["moved_cause"][cfg] = {}
        for k in (5, 10):
            allc, moved = {}, {}
            for i in all_ids:
                ss = samples[cfg][i]
                if len(ss) < 2 * k:
                    continue
                _, p2i = G._atoms_arg(items[i])
                ea = G.vote(ss[:k], p2i, taxonomy=RECIPE.taxonomy)
                eb = G.vote(ss[k:2 * k], p2i, taxonomy=RECIPE.taxonomy)
                ka = {(e["source_id"], e["target_id"], e["sense"]): e for e in ea}
                kb = {(e["source_id"], e["target_id"], e["sense"]): e for e in eb}
                pa = {frozenset((e["source_id"], e["target_id"])) for e in ea}
                pb = {frozenset((e["source_id"], e["target_id"])) for e in eb}
                if pa != pb:
                    c = "pairs"
                elif set(ka) != set(kb):
                    c = "sense"
                elif any(ka[x]["band"] != kb[x]["band"] for x in ka):
                    c = "band"
                elif any(ka[x]["resolved"] != kb[x]["resolved"] for x in ka):
                    c = "resolved"
                elif any(ka[x]["vote_share"] != kb[x]["vote_share"] for x in ka):
                    c = "share"
                else:
                    c = "same"
                allc[c] = allc.get(c, 0) + 1
                la = _score(items[i], aggregate(items[i], ss[:k]))["lcs"]
                lb = _score(items[i], aggregate(items[i], ss[k:2 * k]))["lcs"]
                if abs(la - lb) > E.TOL:
                    moved[c] = moved.get(c, 0) + 1
            if allc:
                res["moved_cause"][cfg][str(k)] = {"all": allc, "moved": moved}
    # (c) Borderline pairs: of the related pairs a response's samples propose, how many does a
    # share of samples near one half propose (the majority vote flips on them by chance).
    res["prevalence"] = {}
    for cfg in samples:
        kmax = max(len(v) for v in samples[cfg].values())
        prev, border = [], {}
        for i in all_ids:
            ss = samples[cfg][i][:kmax]
            if len(ss) < kmax:
                continue
            _, pos_to_id = G._atoms_arg(items[i])
            cnt = {}
            for smp in ss:
                seen = set()
                for r in smp.get("relations") or []:
                    try:
                        if G.coupling_for_sense(str(r["sense"]), RECIPE.taxonomy) == G.LEVEL1_NONE:
                            continue
                    except ValueError:
                        continue
                    a, b = int(r["source"]), int(r["target"])
                    if a != b and a in pos_to_id and b in pos_to_id:
                        seen.add((min(a, b), max(a, b)))
                for key in seen:
                    cnt[key] = cnt.get(key, 0) + 1
            prev += [c / len(ss) for c in cnt.values()]
            border[i] = any(0.3 <= c / len(ss) <= 0.7 for c in cnt.values())
        prev = np.array(prev)
        res["prevalence"][cfg] = {
            "k": kmax, "pairs": int(len(prev)),
            "borderline_30_70": float(np.mean((prev >= 0.3) & (prev <= 0.7))),
            "unanimous": float(np.mean(prev == 1.0)),
            "majority": float(np.mean(prev > 0.5)),
            "responses": len(border), "responses_borderline": int(sum(border.values()))}
        # Retest movement (first two disjoint K = 5 aggregates) with and without a borderline pair.
        a = lcs_of(cfg, slice(0, 5), list(border))
        b = lcs_of(cfg, slice(5, 10), list(border))
        for flag, tag in ((True, "with"), (False, "without")):
            ids = [i for i in border if border[i] == flag and i in a and i in b]
            mv = sum(abs(a[i] - b[i]) > E.TOL for i in ids)
            res["prevalence"][cfg][f"moved_k5_{tag}_borderline"] = [int(mv), len(ids)]

    res["full"] = eval_full(items, ladders)
    res["cd"] = eval_cd()
    res["members"] = eval_members(items, lads, samples, all_ids)
    res["members_full"] = eval_members_full(items, ladders)
    res["members_cd"] = eval_members_cd()
    _check_members(res)

    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    json.dump(res, open(args.json, "w"), indent=1)
    if args.macros:
        write_macros(res, args.macros)
    return 0


def eval_full(items, ladders):
    """GPT-6 on every Invariance ladder of the test split (the paper's 888 pairs), K = 5 and 10."""
    ids = _full_inv_items(ladders)
    lads = [l for l in ladders if l["type"] in E.INVARIANCE]
    ss = {i: _samples("gpt6", items[i]) for i in ids}
    out = {"n_items": len(ids), "n_with": {str(k): sum(len(v) >= k for v in ss.values())
                                           for k in (5, 10, 20)}}
    lcs = {}
    for k in (5, 10, 20):
        if out["n_with"][str(k)] < len(ids):
            continue
        lcs[k] = {i: _score(items[i], aggregate(items[i], ss[i][:k]))["lcs"] for i in ids}
        m = _metrics(lads, lcs[k])
        rows = m.pop("rows")
        m["inv_ci"] = _boot(rows, "ok", "inv")
        m["inv_tol_ci"] = _boot(rows, "ok_tol", "inv")
        out[str(k)] = m
        print("full", k, {x: m[x] for x in ("inv", "inv_tol")}, flush=True)
    if out["n_with"]["10"] == len(ids):
        b = {i: _score(items[i], aggregate(items[i], ss[i][5:10]))["lcs"] for i in ids}
        out["retest5"] = retest(lcs[5], b)
    if out["n_with"]["20"] == len(ids):
        a = {i: _score(items[i], aggregate(items[i], ss[i][:10]))["lcs"] for i in ids}
        b = {i: _score(items[i], aggregate(items[i], ss[i][10:20]))["lcs"] for i in ids}
        out["retest10"] = retest(a, b)
    return out


def eval_cd():
    """ContraDoc section order at K = 5 / 10 / 20 with the readouts of scripts/ext_eval.py (1f).

    Noise floor: two disjoint K-sample aggregates of the same text. Permutation: a permuted
    text's aggregate against the original's OTHER aggregate (independent samples), both ways.
    """
    if not os.path.isdir(_cache_root("cd")):
        return None
    import ext_eval as X

    its = _cd_items()
    ss = {i: _samples("cd", it) for i, it in its.items()}
    out = {"texts": len(its), "families": len({it["expected"]["family_id"] for it in its.values()}),
           "n_with": {str(k): sum(len(v) >= 2 * k for v in ss.values()) for k in (5, 10, 20)}}

    def lcs(it, smp):
        rels = [(int(r["source"][1:]), int(r["target"][1:]), r["type"], float(r["probability"]))
                for r in aggregate(it, smp)]
        return X.lcs_at(it["num_atoms"], rels)[0]

    for k in (5, 10, 20):
        if out["n_with"][str(k)] < len(its):
            continue
        V = {}
        for i, it in its.items():
            fam, v = it["expected"]["family_id"], it["expected"]["variant"]
            V[(fam, v, "a")] = lcs(it, ss[i][:k])
            V[(fam, v, "b")] = lcs(it, ss[i][k:2 * k])
        fams = sorted({f for f, _, _ in V})
        noise, perm = [], []
        for f in fams:
            for v in ("orig", "p1", "p2"):
                if (f, v, "a") in V:
                    noise.append({"group": f, "lcs": V[(f, v, "b")], "lcs_orig": V[(f, v, "a")]})
            for v in ("p1", "p2"):
                for hp, ho in (("a", "b"), ("b", "a")):
                    if (f, v, hp) in V and (f, "orig", ho) in V:
                        perm.append({"group": f, "lcs": V[(f, v, hp)],
                                     "lcs_orig": V[(f, "orig", ho)]})
        nb = X.invariance_block(noise, ["lcs"])["lcs"]
        pb = X.invariance_block(perm, ["lcs"])["lcs"]
        rt = retest({j: r["lcs_orig"] for j, r in enumerate(noise)},
                    {j: r["lcs"] for j, r in enumerate(noise)})
        out[str(k)] = {"noise": {x: nb[x] for x in ("n", "invariant", "invariant_ci", "mean_abs")},
                       "perm": {x: pb[x] for x in ("n", "invariant", "invariant_ci", "mean_abs")},
                       "retest": rt}
        print("cd", k, "noise kept", round(nb["invariant"], 3), "perm kept", round(pb["invariant"], 3),
              "moved", round(rt["moved_share"], 3), flush=True)
    return out


# ---------------------------------------------------------------------------
# The three members side by side (CS, LCS, CES).
# ---------------------------------------------------------------------------

#: member tag -> (decision readout, tau readout): CES is decided on Lambda_0 ("lin"), its tau on
#: CES = sigma(Lambda_0) on (0, 1), as in arr_cs_locobench_supp (tab:ladders).
MEMBERS = {"Cs": ("cs", "cs"), "Lcs": ("lcs", "lcs"), "Ces": ("lin", "ces")}


def _members_of(item, rels):
    import arr_cs_locobench_supp as C
    from fact_reasoner.lcs.variants import ces_from_l0
    s = C.item_scores(item, rels)
    return {"cs": s["cs_v"], "lcs": s["lcs_v"], "lin": s["lin_v"], "ces": ces_from_l0(s["lin_v"])}


def _member_metrics(ladders, sc):
    out = {}
    for tag, (dec, tol) in MEMBERS.items():
        c = E.assess(ladders, lambda i, dec=dec: sc[i][dec] if i in sc else None, E.REL_TIE,
                     rel=True, tol_value=lambda i, tol=tol: sc[i][tol] if i in sc else None)
        out[tag] = {k: list(c.get(k, (0, 0))) for k in ("inv", "inv_tol", "inc", "inc_tol")}
    return out


def _member_moved(a, b):
    ids = sorted(set(a) & set(b))
    return {tag: [int(sum(abs(a[i][tol] - b[i][tol]) > E.TOL for i in ids)), len(ids)]
            for tag, (_dec, tol) in MEMBERS.items()}


def eval_members(items, lads, samples, all_ids):
    """By K (first K samples) and test-retest (disjoint halves), for every member."""
    cache = {}

    def sc_of(cfg, lo, hi):
        out = {}
        for i in all_ids:
            ss = samples[cfg][i][lo:hi]
            if len(ss) < hi - lo:
                continue
            key = (cfg, i, lo, hi)
            if key not in cache:
                cache[key] = _members_of(items[i], aggregate(items[i], ss))
            out[i] = cache[key]
        return out

    res = {"by_k": {}, "retest": {}}
    for cfg in samples:
        res["by_k"][cfg], res["retest"][cfg] = {}, {}
        for k in (5, 10, 20):
            sc = sc_of(cfg, 0, k)
            if sc:
                res["by_k"][cfg][str(k)] = _member_metrics(lads, sc)
        for k in (5, 10):
            a, b = sc_of(cfg, 0, k), sc_of(cfg, k, 2 * k)
            if len(set(a) & set(b)) >= 10:
                res["retest"][cfg][str(k)] = _member_moved(a, b)
        print("members", cfg, {k: {t: v["inv_tol"] for t, v in m.items()}
                               for k, m in res["by_k"][cfg].items()}, flush=True)
    return res


def eval_members_full(items, ladders):
    """GPT-6 on every Invariance ladder of the test split, as ``eval_full``, for every member."""
    ids = _full_inv_items(ladders)
    lads = [l for l in ladders if l["type"] in E.INVARIANCE]
    ss = {i: _samples("gpt6", items[i]) for i in ids}
    out = {}
    sc = {}
    for lo, hi in ((0, 5), (0, 10), (5, 10), (0, 20), (10, 20)):
        if all(len(ss[i]) >= hi for i in ids):
            sc[(lo, hi)] = {i: _members_of(items[i], aggregate(items[i], ss[i][lo:hi])) for i in ids}
    for k in (5, 10, 20):
        if (0, k) in sc:
            out[str(k)] = _member_metrics(lads, sc[(0, k)])
    if (5, 10) in sc:
        out["retest5"] = _member_moved(sc[(0, 5)], sc[(5, 10)])
    if (10, 20) in sc:
        out["retest10"] = _member_moved(sc[(0, 10)], sc[(10, 20)])
    return out


def eval_members_cd():
    """ContraDoc section order as ``eval_cd``, for every member (all-true world; CS and CES from
    ``arr_review9_natural``, the scorers of the supplement's order tables)."""
    if not os.path.isdir(_cache_root("cd")):
        return None
    import arr_review9_natural as N
    import ext_eval as X

    its = _cd_items()
    ss = {i: _samples("cd", it) for i, it in its.items()}
    n_with = {str(k): sum(len(v) >= 2 * k for v in ss.values()) for k in (5, 10, 20)}

    def members(it, smp):
        rels = [(int(r["source"][1:]), int(r["target"][1:]), r["type"], float(r["probability"]))
                for r in aggregate(it, smp)]
        n = it["num_atoms"]
        return {"lcs": X.lcs_at(n, rels)[0], "cs": N.cs(n, rels), "ces": N.cl(n, rels)}

    out = {}
    names = {"Cs": "cs", "Lcs": "lcs", "Ces": "ces"}
    for k in (5, 10, 20):
        if n_with[str(k)] < len(its):
            continue
        V = {}
        for i, it in its.items():
            fam, v = it["expected"]["family_id"], it["expected"]["variant"]
            V[(fam, v, "a")] = members(it, ss[i][:k])
            V[(fam, v, "b")] = members(it, ss[i][k:2 * k])
        fams = sorted({f for f, _, _ in V})
        noise, perm = [], []

        def row(f, x, y):
            r = {"group": f}
            for m in names.values():
                r[m], r[m + "_orig"] = x[m], y[m]
            return r

        for f in fams:
            for v in ("orig", "p1", "p2"):
                if (f, v, "a") in V:
                    noise.append(row(f, V[(f, v, "b")], V[(f, v, "a")]))
            for v in ("p1", "p2"):
                for hp, ho in (("a", "b"), ("b", "a")):
                    if (f, v, hp) in V and (f, "orig", ho) in V:
                        perm.append(row(f, V[(f, v, hp)], V[(f, "orig", ho)]))
        nb = X.invariance_block(noise, list(names.values()))
        pb = X.invariance_block(perm, list(names.values()))
        out[str(k)] = {}
        for tag, m in names.items():
            moved = sum(abs(r[m] - r[m + "_orig"]) > E.TOL for r in noise)
            out[str(k)][tag] = {"noise": [nb[m]["invariant"], nb[m]["n"]],
                                "perm": [pb[m]["invariant"], pb[m]["n"]],
                                "moved": [int(moved), len(noise)]}
    return out


def _check_members(res):
    """The LCS member columns must reproduce the LCS-only results they extend."""
    bad = []
    for cfg, byk in res["members"]["by_k"].items():
        for k, m in byk.items():
            for key in ("inv", "inv_tol", "inc", "inc_tol"):
                if m["Lcs"][key] != res["by_k"][cfg][k][key]:
                    bad.append(("by_k", cfg, k, key))
    for cfg, byk in res["members"]["retest"].items():
        for k, m in byk.items():
            r = res["retest"][cfg][k]
            if m["Lcs"] != [r["moved"], r["n"]]:
                bad.append(("retest", cfg, k))
    full = res.get("full") or {}
    for k, m in res["members_full"].items():
        if k.startswith("retest"):
            r = full[k]
            if m["Lcs"] != [r["moved"], r["n"]]:
                bad.append(("full", k))
        else:
            for key in ("inv", "inv_tol"):
                if m["Lcs"][key] != full[k][key]:
                    bad.append(("full", k, key))
    cd = res.get("cd") or {}
    for k, m in (res.get("members_cd") or {}).items():
        for blk in ("noise", "perm"):
            if (m["Lcs"][blk][0], m["Lcs"][blk][1]) != (cd[k][blk]["invariant"], cd[k][blk]["n"]):
                bad.append(("cd", k, blk))
        if m["Lcs"]["moved"] != [cd[k]["retest"]["moved"], cd[k]["retest"]["n"]]:
            bad.append(("cd", k, "moved"))
    if bad:
        raise SystemExit(f"member LCS columns do not reproduce the LCS-only results: {bad}")
    print("members: LCS columns reproduce the LCS-only results", flush=True)


# ---------------------------------------------------------------------------
# Macros.
# ---------------------------------------------------------------------------

_NUM = {5: "Five", 10: "Ten", 20: "Twenty"}
_CFG = {"gpt6": "Gpt", "oss07": "OssWarm", "oss0": "OssZero"}
_CFG_TXT = {"gpt6": "gpt-6-sol graph miner", "oss07": "gpt-oss-120b graph miner at temperature 0.7",
            "oss0": "gpt-oss-120b graph miner at temperature 0"}


def _pct(a, b):
    return f"{round(100 * a / b)}" if b else "--"


def write_macros(res, path):
    L = ["% Review 8, T2.21: graph-miner stability in K and temperature on a stratified subset of",
         "% LoCoBench test families. Generated by scripts/arr_review8_stability.py eval; do not edit.",
         "% Data: results/arr2027_review8/stability/eval.json."]

    def m(name, val, comment):
        L.append(f"% {comment}")
        L.append(f"\\newcommand{{\\rs{name}}}{{{val}}}")

    s = res["subset"]
    m("Families", s["n_families"], "families in the stability subset (seeded, stratified by primary type)")
    m("PerStratum", s["n_families"] // 4, "families per primary ladder type in the subset")
    m("Items", s["n_items"], "responses in the subset")
    m("InvItems", s["n_inv_items"], "responses that belong to an Invariance ladder")
    m("InvPairs", s["n_inv_pairs"], "Invariance rung pairs in the subset")
    m("IncPairs", s["n_inc_pairs"], "Increase rung pairs in the subset")
    m("Seed", s["seed"], "random seed of the subset")
    if "paid_calls" in res:
        m("PaidCalls", f"{res['paid_calls']:,}".replace(",", "{,}"),
          "new paid gpt-6-sol calls drawn for this study")
    for cfg, rep in res.get("reproduction", {}).items():
        m(f"{_CFG[cfg]}ReproN", rep["n"], f"{_CFG_TXT[cfg]}: responses whose K=5 re-aggregation was compared to the arm")
        m(f"{_CFG[cfg]}ReproSame", rep["identical"], f"{_CFG_TXT[cfg]}: of these, LCS identical to the arm's record")
    for cfg, byk in res["by_k"].items():
        for k, v in byk.items():
            t = f"{_CFG[cfg]}K{_NUM[int(k)]}"
            d = f"{_CFG_TXT[cfg]}, K={k}"
            for key, tag, txt in (("inv", "Inv", "Invariance pairs kept exactly"),
                                  ("inv_tol", "InvTol", "Invariance pairs kept within tau"),
                                  ("inc", "Inc", "Increase pairs with a strict rise"),
                                  ("inc_tol", "IncTol", "Increase pairs with a resolved rise (> tau)")):
                a, b = v[key]
                if not b:
                    continue
                m(f"{t}{tag}", f"{a}/{b}", f"{d}: {txt}")
                m(f"{t}{tag}Pct", _pct(a, b), f"{d}: {txt}, percent")
            for key, tag in (("inv_ci", "Inv"), ("inv_tol_ci", "InvTol")):
                lo, hi = v[key]
                m(f"{t}{tag}Lo", round(100 * lo), f"{d}: {tag} 95% family-bootstrap interval, lower, percent")
                m(f"{t}{tag}Hi", round(100 * hi), f"{d}: {tag} 95% family-bootstrap interval, upper, percent")
            m(f"{t}InvMedAbs", f"{v['inv_abs_median']:.3f}", f"{d}: median |LCS difference| over Invariance pairs")
    for cfg, byk in res["retest"].items():
        for k, r in byk.items():
            t = f"{_CFG[cfg]}Rt{_NUM[int(k)]}"
            d = f"{_CFG_TXT[cfg]}, two disjoint K={k} aggregates"
            m(f"{t}N", r["n"], f"{d}: responses")
            m(f"{t}Icc", f"{r['icc21']:.2f}", f"{d}: ICC(2,1) of LCS across responses")
            m(f"{t}Pearson", f"{r['pearson']:.2f}", f"{d}: Pearson r of LCS")
            m(f"{t}Spearman", f"{r['spearman']:.2f}", f"{d}: Spearman rho of LCS")
            m(f"{t}Moved", f"{r['moved']}/{r['n']}", f"{d}: responses whose LCS moves beyond tau")
            m(f"{t}MovedPct", _pct(r["moved"], r["n"]), f"{d}: responses whose LCS moves beyond tau, percent")
            m(f"{t}Exact", _pct(r["exact"], r["n"]), f"{d}: responses with identical LCS, percent")
            m(f"{t}MedAbs", f"{r['median_abs']:.3f}", f"{d}: median |LCS difference|")
    for cfg, byk in res.get("graph_agree", {}).items():
        for k, (a, b) in byk.items():
            m(f"{_CFG[cfg]}Rt{_NUM[int(k)]}SameGraph", _pct(a, b),
              f"{_CFG_TXT[cfg]}, two disjoint K={k} aggregates: responses with the same weighted graph, percent")
    for cfg, byk in res.get("edge_agree", {}).items():
        for k, (a, b) in byk.items():
            m(f"{_CFG[cfg]}Rt{_NUM[int(k)]}SameEdges", _pct(a, b),
              f"{_CFG_TXT[cfg]}, two disjoint K={k} aggregates: responses with the same related pairs and couplings, percent")
    for cfg, byk in res.get("retest_band", {}).items():
        for k, r in byk.items():
            if r:
                m(f"{_CFG[cfg]}Rt{_NUM[int(k)]}BandMovedPct", _pct(r["moved"], r["n"]),
                  f"{_CFG_TXT[cfg]}, two disjoint K={k} aggregates with c_r = 1 (band weights only): LCS moves beyond tau, percent")
    names = {"pairs": "Pairs", "sense": "Sense", "band": "Band", "resolved": "Resolved",
             "share": "Share"}
    for cfg, byk in res.get("moved_cause", {}).items():
        for k, v in byk.items():
            for c, tag in names.items():
                m(f"{_CFG[cfg]}Rt{_NUM[int(k)]}Cause{tag}", v["moved"].get(c, 0),
                  f"{_CFG_TXT[cfg]}, K={k} retest: responses moved beyond tau whose first vote difference is {c}")
    for cfg, v in res.get("prevalence", {}).items():
        t, d = f"{_CFG[cfg]}Prev", f"{_CFG_TXT[cfg]}, over {v['k']} samples per response"
        m(f"{t}K", v["k"], f"{d}: samples per response")
        m(f"{t}Unanimous", round(100 * v["unanimous"]), f"{d}: proposed related pairs that every sample proposes, percent")
        m(f"{t}Borderline", round(100 * v["borderline_30_70"]), f"{d}: proposed related pairs proposed by 30-70% of samples, percent")
        m(f"{t}RespBorderline", _pct(v["responses_borderline"], v["responses"]), f"{d}: responses with at least one such borderline pair, percent")
    full = res.get("full") or {}
    for k in ("5", "10", "20"):
        if k not in full:
            continue
        v, t, d = full[k], f"FullK{_NUM[int(k)]}", f"gpt-6-sol graph miner, full test split, K={k}"
        for key, tag, txt in (("inv", "Inv", "Invariance pairs kept exactly"),
                              ("inv_tol", "InvTol", "Invariance pairs kept within tau")):
            a, b = v[key]
            m(f"{t}{tag}", f"{a}/{b}", f"{d}: {txt}")
            m(f"{t}{tag}Pct", _pct(a, b), f"{d}: {txt}, percent")
            lo, hi = v[key + "_ci"]
            m(f"{t}{tag}Lo", round(100 * lo), f"{d}: {txt}, 95% family-bootstrap interval, lower, percent")
            m(f"{t}{tag}Hi", round(100 * hi), f"{d}: {txt}, 95% family-bootstrap interval, upper, percent")
    for key, kk in (("retest5", 5), ("retest10", 10)):
        if key in full:
            r, t = full[key], f"FullRt{_NUM[kk]}"
            d = f"gpt-6-sol graph miner, full-split Invariance responses, two disjoint K={kk} aggregates"
            m(f"{t}N", r["n"], f"{d}: responses")
            m(f"{t}Icc", f"{r['icc21']:.2f}", f"{d}: ICC(2,1) of LCS")
            m(f"{t}Spearman", f"{r['spearman']:.2f}", f"{d}: Spearman rho of LCS")
            m(f"{t}MovedPct", _pct(r["moved"], r["n"]), f"{d}: responses whose LCS moves beyond tau, percent")
    cd = res.get("cd") or {}
    if cd:
        m("CdTexts", cd["texts"], "ContraDoc section-order set: texts (originals and two section permutations)")
        m("CdFamilies", cd["families"], "ContraDoc section-order set: source documents")
    for k in ("5", "10", "20"):
        if k not in cd:
            continue
        v, t = cd[k], f"CdK{_NUM[int(k)]}"
        d = f"ContraDoc sections, gpt-6-sol graph miner, two disjoint K={k} aggregates per text"
        for blk, tag, txt in (("noise", "Noise", "unchanged texts re-mined"),
                              ("perm", "Perm", "section permutation against the original")):
            b = v[blk]
            m(f"{t}{tag}N", b["n"], f"{d}: {txt}, comparisons")
            m(f"{t}{tag}InvPct", round(100 * b["invariant"]), f"{d}: {txt}, LCS kept within tau, percent")
            m(f"{t}{tag}InvLo", round(100 * b["invariant_ci"][0]), f"{d}: {txt}, kept within tau, 95% interval, lower, percent")
            m(f"{t}{tag}InvHi", round(100 * b["invariant_ci"][1]), f"{d}: {txt}, kept within tau, 95% interval, upper, percent")
            m(f"{t}{tag}MeanAbs", f"{b['mean_abs']:.3f}", f"{d}: {txt}, mean |LCS difference|")
        r = v["retest"]
        m(f"{t}RtIcc", f"{r['icc21']:.2f}", f"{d}: ICC(2,1) of LCS between the two aggregates")
        m(f"{t}RtSpearman", f"{r['spearman']:.2f}", f"{d}: Spearman rho of LCS between the two aggregates")
        m(f"{t}RtMovedPct", _pct(r["moved"], r["n"]), f"{d}: texts whose LCS moves beyond tau, percent")
    _member_macros(res, m)
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {path} ({sum(l.startswith(chr(92)) for l in L)} macros)")


def _member_macros(res, m):
    """The three members side by side (prefix rsm: rsm<Cfg>K<k><Member><Metric>Pct and
    rsm<Cfg>Rt<k><Member>MovedPct; Full... for the full split; Cd... for ContraDoc)."""
    txt = {"Cs": "CS", "Lcs": "LCS", "Ces": "CES (decided on Lambda_0, tau on CES)"}
    what = (("inv", "InvPct", "Invariance pairs kept exactly"),
            ("inv_tol", "InvTolPct", "Invariance pairs kept within tau"),
            ("inc", "IncPct", "Increase pairs with a strict rise"),
            ("inc_tol", "IncTolPct", "Increase pairs with a resolved rise (> tau)"))
    mem = res.get("members") or {}
    for cfg, byk in mem.get("by_k", {}).items():
        for k, per in byk.items():
            for tag, v in per.items():
                d = f"{_CFG_TXT[cfg]}, K={k}, {txt[tag]}"
                for key, suf, t in what:
                    a, b = v[key]
                    if b:
                        m(f"m{_CFG[cfg]}K{_NUM[int(k)]}{tag}{suf}", _pct(a, b), f"{d}: {t}, percent")
    for cfg, byk in mem.get("retest", {}).items():
        for k, per in byk.items():
            for tag, (a, b) in per.items():
                m(f"m{_CFG[cfg]}Rt{_NUM[int(k)]}{tag}MovedPct", _pct(a, b),
                  f"{_CFG_TXT[cfg]}, two disjoint K={k} aggregates: responses whose {txt[tag]} moves beyond tau, percent")
    for k, per in (res.get("members_full") or {}).items():
        if k.startswith("retest"):
            kk = int(k[len("retest"):])
            for tag, (a, b) in per.items():
                m(f"mFullRt{_NUM[kk]}{tag}MovedPct", _pct(a, b),
                  f"gpt-6-sol graph miner, full-split Invariance responses, two disjoint K={kk} aggregates: {txt[tag]} moves beyond tau, percent")
            continue
        for tag, v in per.items():
            for key, suf, t in what[:2]:
                a, b = v[key]
                m(f"mFullK{_NUM[int(k)]}{tag}{suf}", _pct(a, b),
                  f"gpt-6-sol graph miner, full test split, K={k}, {txt[tag]}: {t}, percent")
    for k, per in (res.get("members_cd") or {}).items():
        for tag, v in per.items():
            d = f"ContraDoc sections, gpt-6-sol graph miner, two disjoint K={k} aggregates per text, {txt[tag]}"
            m(f"mCdK{_NUM[int(k)]}{tag}NoiseInvPct", round(100 * v["noise"][0]),
              f"{d}: unchanged texts re-mined, kept within tau, percent")
            m(f"mCdK{_NUM[int(k)]}{tag}PermInvPct", round(100 * v["perm"][0]),
              f"{d}: section permutation against the original, kept within tau, percent")
            m(f"mCdK{_NUM[int(k)]}{tag}RtMovedPct", _pct(*v["moved"]),
              f"{d}: texts whose score moves beyond tau, percent")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("subset")
    s = sp.add_parser("sample")
    s.add_argument("--cfg", choices=sorted(CFGS), required=True)
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--which", choices=("inv", "inc", "all", "fullinv"), default="all")
    s.add_argument("--budget", type=int, default=3000, help="Cap on paid calls (gpt6 ledger).")
    s.add_argument("--concurrency", type=int, default=4, help="Items in flight.")
    e = sp.add_parser("eval")
    e.add_argument("--json", default=os.path.join(OUT, "eval.json"))
    e.add_argument("--macros", default=None)
    args = ap.parse_args()
    {"subset": cmd_subset, "sample": cmd_sample, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
