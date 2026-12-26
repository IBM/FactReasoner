"""Cue-free graph-miner check (Phase 6a of the review plan).

Protocol: docs/arr2027/locobench/CUEFREE_PROTOCOL_20261225.md (frozen before any call).

The graph miner's prompt lists example connectives for each relation sense, much as the
generation prompt does. This run removes those example phrases and re-mines the 48 families of
the diagnostic selection with GPT-6 and gpt-oss, at the settings of the equal-call run (E6), and
compares the resulting LCS with E6's graphs of the same responses. A second independent draw with
the cue-listing prompt (the reference run's graphs) gives the size of pure resampling noise.

Usage:
    python scripts/locobench_cuefree.py collect   # model calls (resumable)
    python scripts/locobench_cuefree.py analyze   # no calls; writes results and paper macros
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from itertools import combinations
from pathlib import Path

import numpy as np

import locobench_next_common as C

ROOT = C.ROOT
OUT = ROOT / "results/locobench_cuefree_20261225"
# Phase R4c (R4_PROTOCOL_20261225.md): the rest of the release, new calls in their own directory;
# the 48-family calls above are reused unchanged.
OUT_FULL = ROOT / "results/locobench_cuefree_full_20261225"
FULL = False
E6 = ROOT / "results/locobench_arr_next_package_20261210"
REF = ROOT / "results/arr2027_slot3_test/arms"
REF_ARMS = {"gpt6": "graph_gpt6", "gptoss": "graph_gptoss"}
SELECTION = ROOT / "docs/arr2027/locobench/next_experiments_selection.json"
PAPER = ROOT / "docs/arr2027/locobench"
MODELS = ("gpt6", "gptoss")
SAMPLES = 5
SEED = 20261225
DRAWS = 5000
TYPES = ("CONFLICT", "CHAIN", "SIGN")

from fact_reasoner.locoeval.graph_miner import PROMPT_GRAPH_V2  # noqa: E402

# Every parenthesised list of quoted example phrases in the sense definitions, e.g.
# ("caused", "led to", "resulted in", "because"). Nothing else in the prompt changes.
_CUE_LIST = re.compile(r'\s*\(\s*"[^()]*"\s*\)')
PROMPT_CUEFREE = _CUE_LIST.sub("", PROMPT_GRAPH_V2)


def check_prompt():
    removed = _CUE_LIST.findall(PROMPT_GRAPH_V2)
    # Six senses carry example phrases: Cause-Effect, Evidence, Restatement, Refutation,
    # Contrast and Concession. The output schema and the call line must survive intact.
    assert len(removed) == 6, removed
    assert "[RESPONSE_PLACEHOLDER]" in PROMPT_CUEFREE and "[ATOMS_PLACEHOLDER]" in PROMPT_CUEFREE
    for cue in ('"led to"', '"by contrast"', '"although"', '"rules out"', '"shows"', '"that is"'):
        assert cue not in PROMPT_CUEFREE, cue
    return removed


def render(item):
    atoms = json.dumps({str(i + 1): a["text"] for i, a in enumerate(item.get("atoms", []))})
    return PROMPT_CUEFREE.replace("[RESPONSE_PLACEHOLDER]", str(item.get("response") or "")).replace(
        "[ATOMS_PLACEHOLDER]", atoms)


def population(full=None):
    full = FULL if full is None else full
    items, families, _ = C.source()
    chosen = {x["family_id"]: x for x in C.read(SELECTION)["selected_families"]}
    ladders = []
    for f in families:
        if not full and f["family_id"] not in chosen:
            continue
        for lad in f["ladders"]:
            if lad["type"] in TYPES + ("CONTROL",):
                ladders.append(dict(family_id=f["family_id"], type=lad["type"], declared=lad["declared"],
                                    item_ids=lad["item_ids"],
                                    question=items[lad["item_ids"][0]]["meta"]["framing"]))
    ids = sorted({i for lad in ladders for i in lad["item_ids"]})
    return {i: items[i] for i in ids}, ladders


def setup():
    """Point the shared runner at this run's own directory and limits."""
    out = OUT_FULL if FULL else OUT
    out.mkdir(parents=True, exist_ok=True)
    C.OUT = out
    cfg = out / "runtime_config.json"
    if FULL and not cfg.exists():
        base = C.read(OUT / "runtime_config.json")
        C.dump(cfg, dict(models=base["models"], proposed_limits=dict(
            priced_gateway_total_usd=80, all_endpoint_total_tokens=40_000_000,
            construction_generation_requests_max=0, construction_validation_requests_max=0,
            neutral_probes_max=4, note="Technical ceilings for the full-release cue-free check (R4c).")))
    if not cfg.exists():
        base = C.read(E6 / "runtime_config.json")
        models = [m for m in base["models"] if m["key"] in MODELS]
        C.dump(cfg, dict(models=models, proposed_limits=dict(
            priced_gateway_total_usd=60, all_endpoint_total_tokens=40_000_000,
            construction_generation_requests_max=0, construction_validation_requests_max=0,
            neutral_probes_max=4, note="Technical ceilings for the cue-free check; stop at the ceiling.")))
    return C.read(cfg)


def jobs(items):
    cfg = C.read(C.OUT / "runtime_config.json")
    for m in cfg["models"]:
        spec = C.model_spec(m)
        for iid, it in sorted(items.items()):
            prompt = render(it)
            for s in range(SAMPLES):
                yield C.job(spec, "graph", ["cuefree", iid, 0, s], prompt, population="cuefree", item_id=iid,
                            family_id=it["expected"]["family_id"], repeat=0, sample=s,
                            claim_positions=[a["pos"] for a in it["atoms"]])


def collect(workers):
    removed = check_prompt()
    setup()
    items, ladders = population()
    if FULL:  # the 48-family responses already have their cue-free calls
        done = set(population(full=False)[0])
        items = {i: it for i, it in items.items() if i not in done}
    meta = C.OUT / "manifest.json"
    js = list(jobs(items))
    proto = "R4_PROTOCOL_20261225.md" if FULL else "CUEFREE_PROTOCOL_20261225.md"
    info = dict(created_utc=C.utc(), protocol=f"docs/arr2027/locobench/{proto}",
                protocol_sha256=C.sha(PAPER / proto),
                prompt_sha256=hashlib.sha256(PROMPT_CUEFREE.encode()).hexdigest(),
                baseline_prompt_sha256=hashlib.sha256(PROMPT_GRAPH_V2.encode()).hexdigest(),
                removed_cue_lists=removed, families=sorted({x["family_id"] for x in ladders}),
                n_items=len(items), n_ladders=len(ladders), n_jobs=len(js))
    if meta.exists():
        old = C.read(meta)
        assert old["prompt_sha256"] == info["prompt_sha256"], "Prompt drift"
        assert old["families"] == info["families"], "Population drift"
    else:
        C.dump(meta, info)
        (C.OUT / "prompt_cuefree.txt").write_text(PROMPT_CUEFREE)
    print(json.dumps({k: v for k, v in info.items() if k != "families"}, indent=1), flush=True)
    runner = C.Runner(workers)
    try:
        runner.run(js)
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# Analysis (no model calls)
# ---------------------------------------------------------------------------

def cuefree_scores(items):
    rows = C.lines(OUT / "calls.jsonl")
    if FULL and (OUT_FULL / "calls.jsonl").exists():
        rows = rows + C.lines(OUT_FULL / "calls.jsonl")
    good = {tuple(r["key"]): r for r in rows if r.get("ok")}
    out = {}
    for m in MODELS:
        for iid, it in items.items():
            smp = [good.get(("graph", m, "cuefree", iid, 0, s)) for s in range(SAMPLES)]
            if all(smp):
                out[(m, iid)] = C.aggregate(it, [x["value"] for x in smp])["lcs"]
    return out


def e6_scores(items):
    agg = C.read(E6 / "aggregate_scores.json")
    return {(m, iid): agg[f"{m}/full/{iid}/0/5"]["lcs"] for m in MODELS for iid in items
            if "lcs" in agg.get(f"{m}/full/{iid}/0/5", {})}


def ref_scores(items):
    out = {}
    for m, arm in REF_ARMS.items():
        for path in glob.glob(str(REF / arm / "records" / "*.json")):
            r = json.load(open(path))
            iid = r["item_id"]
            if iid not in items or r.get("error"):
                continue
            rels = [dict(source=x["source"], target=x["target"], type=x["type"],
                         probability=min(max(float(x["probability"]), 0.0), 1 - 1e-9))
                    for x in r.get("relations") or [] if x["type"] in C.VIOLATED]
            out[(m, iid)] = C.score(items[iid], rels)["lcs"]
    return out


def ladder_stats(vals, lad):
    out = [C.outcome(vals[i], vals[j]) for i, j in combinations(range(len(vals)), 2)]
    want = "rise" if lad["declared"] == "increase" else "tie"
    return dict(joint=float(all(o == want for o in out)), good=sum(o == want for o in out), n=len(out))


def table(scores, ladders, model):
    rows = []
    for lad in ladders:
        vals = [scores.get((model, i)) for i in lad["item_ids"]]
        if any(v is None for v in vals):
            continue
        rows.append(dict(lad, **ladder_stats(vals, lad)))
    return rows


def boot(questions):
    keys = sorted(set(questions))
    rng = np.random.default_rng(SEED)
    return keys, rng.integers(len(keys), size=(DRAWS, len(keys)))


def paired(a_rows, b_rows, metric, select):
    """Difference a-b in a pooled rate (%), on the ladders both arms cover, question-clustered."""
    A = {(r["family_id"], r["type"]): r for r in a_rows if select(r)}
    B = {(r["family_id"], r["type"]): r for r in b_rows if select(r)}
    common = sorted(set(A) & set(B))
    qs = sorted({A[k]["question"] for k in common})
    qi = {q: j for j, q in enumerate(qs)}
    na, nb, d = np.zeros(len(qs)), np.zeros(len(qs)), np.zeros(len(qs))
    for k in common:
        j = qi[A[k]["question"]]
        if metric == "joint":
            na[j] += A[k]["joint"]; nb[j] += B[k]["joint"]; d[j] += 1
        else:
            na[j] += A[k]["good"]; nb[j] += B[k]["good"]; d[j] += A[k]["n"]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(qs), size=(DRAWS, len(qs)))
    W = np.stack([np.bincount(x, minlength=len(qs)) for x in idx])
    diff = 100 * (W @ na - W @ nb) / (W @ d)
    # Paired sign-flip permutation over question clusters for the difference.
    flips = rng.choice([-1, 1], size=(10000, len(qs)))
    obs = (na - nb).sum()
    perm = np.abs(flips @ (na - nb)) >= abs(obs) - 1e-12
    return dict(a=100 * na.sum() / d.sum(), b=100 * nb.sum() / d.sum(), diff=100 * obs / d.sum(),
                lo=float(np.quantile(diff, .025)), hi=float(np.quantile(diff, .975)),
                p=float((perm.sum() + 1) / (len(perm) + 1)), ladders=len(common), clusters=len(qs))


def analyze():
    items, ladders = population()
    S = dict(cuefree=cuefree_scores(items), e6=e6_scores(items), ref=ref_scores(items))
    coverage = {k: {m: sum(1 for (mm, _i) in v if mm == m) for m in MODELS} for k, v in S.items()}
    inc = lambda r: r["declared"] == "increase"
    ctl = lambda r: r["type"] == "CONTROL"
    res = dict(coverage=coverage, n_items=len(items), models={},
               n_families=len({x["family_id"] for x in ladders}), full=FULL)
    for m in MODELS:
        T = {k: table(v, ladders, m) for k, v in S.items()}
        R = {}
        for name, a, b in (("cue_effect", "cuefree", "e6"), ("noise", "e6", "ref"), ("cuefree_vs_ref", "cuefree", "ref")):
            R[name] = dict(joint=paired(T[a], T[b], "joint", inc), rise=paired(T[a], T[b], "rise", inc),
                           control_kept=paired(T[a], T[b], "rise", ctl),
                           **{f"rise_{t}": paired(T[a], T[b], "rise", lambda r, t=t: r["type"] == t) for t in TYPES})
        res["models"][m] = R
    ps = {m: res["models"][m]["cue_effect"]["joint"]["p"] for m in MODELS}
    order = sorted(ps, key=ps.get); adj = {}; last = 0
    for j, m in enumerate(order):
        last = max(last, min(1, (len(order) - j) * ps[m])); adj[m] = last
    for m in MODELS:
        res["models"][m]["cue_effect"]["joint"]["p_holm"] = adj[m]
    C.dump((OUT_FULL if FULL else OUT) / "analysis.json", res)
    macros(res)
    report(res)
    return res


def macros(res):
    tag = {"gpt6": "Gpt", "gptoss": "Oss"}
    L = ["% Generated by scripts/locobench_cuefree.py -- do not edit."]
    def m(name, v):
        L.append(f"\\newcommand{{\\cf{name}}}{{{v}}}")
    m("Families", res["n_families"])
    m("Responses", res["n_items"])
    for mod, t in tag.items():
        R = res["models"][mod]
        e, n = R["cue_effect"], R["noise"]
        m(f"{t}JointFree", f"{e['joint']['a']:.0f}"); m(f"{t}JointCue", f"{e['joint']['b']:.0f}")
        m(f"{t}JointRef", f"{n['joint']['b']:.0f}")
        m(f"{t}JointDiff", f"{e['joint']['diff']:+.0f}")
        m(f"{t}JointDiffLo", f"{e['joint']['lo']:+.0f}"); m(f"{t}JointDiffHi", f"{e['joint']['hi']:+.0f}")
        m(f"{t}JointDropMax", f"{-e['joint']['lo']:.0f}")
        m(f"{t}JointP", f"{e['joint']['p_holm']:.2f}")
        m(f"{t}NoiseJointDiff", f"{n['joint']['diff']:+.0f}")
        m(f"{t}NoiseJointDiffLo", f"{n['joint']['lo']:+.0f}"); m(f"{t}NoiseJointDiffHi", f"{n['joint']['hi']:+.0f}")
        m(f"{t}RiseFree", f"{e['rise']['a']:.0f}"); m(f"{t}RiseCue", f"{e['rise']['b']:.0f}")
        m(f"{t}KeptFree", f"{e['control_kept']['a']:.0f}"); m(f"{t}KeptCue", f"{e['control_kept']['b']:.0f}")
        k = e["control_kept"]
        m(f"{t}KeptDiff", f"{k['diff']:+.0f}")
        m(f"{t}KeptDiffLo", f"{k['lo']:+.0f}"); m(f"{t}KeptDiffHi", f"{k['hi']:+.0f}")
        m(f"{t}KeptP", f"{k['p']:.3f}")
        m(f"{t}KeptDrop", f"{-k['diff']:.0f}")
        m(f"{t}NoiseKeptDiff", f"{n['control_kept']['diff']:+.0f}")
        for ty in TYPES:
            w = ty.title()
            m(f"{t}Rise{w}Free", f"{e['rise_' + ty]['a']:.0f}"); m(f"{t}Rise{w}Cue", f"{e['rise_' + ty]['b']:.0f}")
    (PAPER / "numbers_cuefree.tex").write_text("\n".join(L) + "\n")


def report(res):
    lines = ["# Cue-free graph-miner check: results" + (" (full release, R4c)" if FULL else ""), "",
             "Protocol: docs/arr2027/locobench/"
             + ("R4_PROTOCOL_20261225.md" if FULL else "CUEFREE_PROTOCOL_20261225.md"), "",
             f"Coverage (responses with five valid samples): {json.dumps(res['coverage'])}", ""]
    for mod in MODELS:
        lines.append(f"## {mod}")
        for name in ("cue_effect", "noise", "cuefree_vs_ref"):
            lines.append(f"### {name}")
            for k, v in res["models"][mod][name].items():
                lines.append(f"- {k}: a {v['a']:.1f}, b {v['b']:.1f}, diff {v['diff']:+.1f} "
                             f"[{v['lo']:+.1f}, {v['hi']:+.1f}], p {v['p']:.4f}"
                             + (f", Holm {v['p_holm']:.4f}" if 'p_holm' in v else "")
                             + f" ({v['ladders']} ladders, {v['clusters']} questions)")
        lines.append("")
    (OUT_FULL if FULL else OUT).joinpath("REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "collect", "analyze"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--full", action="store_true", help="the full release (R4c)")
    a = ap.parse_args()
    global FULL
    FULL = a.full
    if a.stage == "check":
        print("\n".join(check_prompt())); print(PROMPT_CUEFREE); return
    if a.stage == "collect":
        collect(a.workers)
    else:
        C.OUT = OUT_FULL if FULL else OUT
        analyze()


if __name__ == "__main__":
    main()
