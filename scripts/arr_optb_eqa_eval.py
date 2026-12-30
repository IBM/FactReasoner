"""Option B, part 2 (review 9): analysis of data/ext/eqa-verdict. No model calls.

Plan and predictions: docs/arr2027/coherence/OPTION_B_PLAN.md (B2), fixed before any result.
Inputs: the GPT-6 graph-level records (results/ext/eqa-verdict/arms/graph_gpt6), the verifier and the
judges (scripts/arr_optb_eqa_calls.py).

Worlds: ``expert`` (true iff Definitely/Probably correct), ``alltrue`` (x* = 1), ``pipeline`` (the
GPT-6 verifier: TRUE -> 1, FALSE / UNSURE -> 0), ``unsure_true`` (sensitivity: expert, with unsure and
unlabelled claims counted as true). Pair outcomes compare an edit with its ``orig`` at tau = 0.01 on
[0, 1] scales (CS, LCS) and exactly for the conflict count.

A ``dfalse`` pair is *found* when the edited graph has a relation between T and F that forbids
(T true, F false), i.e. the inserted derivation as a constraint.

    .venv/bin/python scripts/arr_optb_eqa_eval.py --macros docs/arr2027/coherence/numbers_optb_eqa.tex
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_review8_family as F  # noqa: E402
from fact_reasoner.lcs.variants import ces_from_l0  # noqa: E402
from fact_reasoner.exteval import adapters as AD  # noqa: E402

A, E = F.A, F.E
DATA = os.path.join(REPO, "data", "ext", "eqa-verdict")
ROOT = os.path.join(REPO, "results", "ext", "eqa-verdict")
OUT = os.path.join(REPO, "results", "arr2027_review9", "optb_eqa")
TAU, BOOT, SEED = 0.01, 2000, 20261227
PREFIX = "rb"


def jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def load():
    items = {r["id"]: r for r in jsonl(os.path.join(DATA, "items.jsonl"))}
    recs, err = {}, 0
    for p in glob.glob(os.path.join(ROOT, "arms", "graph_gpt6", "records", "*.json")):
        r = json.load(open(p))
        if r.get("error"):
            err += 1
            continue
        recs[r["item_id"]] = r
    ver = {}
    for r in jsonl(os.path.join(ROOT, "verify__gpt-6-sol.jsonl")):
        if r.get("ok"):
            ver[r["key"][0]] = r
    absj = defaultdict(list)
    for r in jsonl(os.path.join(ROOT, "absolute_verdicts__gpt-6-sol.jsonl")):
        if r.get("ok"):
            absj[r["key"][0]].append(r["rating"])
    pair = defaultdict(list)
    for r in jsonl(os.path.join(ROOT, "pairwise_verdicts__gpt-6-sol.jsonl")):
        if r.get("ok"):
            iid, order = r["key"]
            orig_side = "A" if order == "oe" else "B"
            pair[iid].append(1 if r["choice"] == orig_side else (0 if r["choice"] == "=" else -1))
    return items, recs, err, ver, absj, pair


def tup(rels):
    return [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"])) for r in rels]


def worlds(it, ver):
    atoms = sorted(it["atoms"], key=lambda a: a["pos"])
    labels = it["expected"]["labels"]
    out = {"expert": np.array([1 if a["factual"] else 0 for a in atoms]),
           "alltrue": np.ones(len(atoms), dtype=int),
           "unsure_true": np.array([0 if l in AD.EQA_FALSE else 1 for l in labels])}
    v = ver.get("orig-" + it["expected"]["orig_item"])
    if v:
        out["pipeline"] = np.array([1 if x == "TRUE" else 0 for x in v["verdicts"]])
    return out


def scores(g, x, n):
    fam, U, Cx, _ = F.family(n, g, x, alphas=(0.0, 1.0, math.inf))
    return {"cs": math.exp(fam[math.inf]), "lcs": A.lcs_flat(fam[1.0], n), "cl": ces_from_l0(fam[0.0]),
            "ccount": -float(sum(not A.is_support(r, x) for r in g)), "U": U}


def found(g, s, t):
    for a, b, ty, p in g:
        cells = A.VIOLATED[ty]
        if (a, b) == (s, t) and (1, 0) in cells:
            return True
        if (a, b) == (t, s) and (0, 1) in cells:
            return True
    return False


def boot(vals, rng):
    v = np.asarray(vals, float)
    if not len(v):
        return (float("nan"),) * 3
    idx = rng.integers(0, len(v), size=(BOOT, len(v)))
    b = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default=None)
    args = ap.parse_args()
    items, recs, err, ver, absj, pair = load()
    rng = np.random.default_rng(SEED)
    orig = {it["expected"]["orig_item"]: it for it in items.values() if it["expected"]["check"] == "orig"}
    S = {}  # item id -> world -> scores
    for iid, it in items.items():
        if iid not in recs:
            continue
        g = tup(recs[iid]["relations"])
        S[iid] = {w: scores(g, x, it["num_atoms"]) for w, x in worlds(it, ver).items()}
        S[iid]["_g"] = g
    res = {"n_answers": len(orig), "n_records": len(recs), "n_errors": err}
    rows = defaultdict(list)  # (kind, world, score, subset) -> [outcome in {-1,0,1}]
    judge = defaultdict(list)
    for oid, o in orig.items():
        for kind in ("dfalse", "dtrue"):
            eid = f"{kind}-{oid}"
            if eid not in S or o["id"] not in S:
                continue
            ex = items[eid]["expected"]
            s, t = E._idx(ex["premise_atom"]), E._idx(ex["conclusion_atom"])
            fnd = found(S[eid]["_g"], s, t) if kind == "dfalse" else None
            for w in S[eid]:
                if w == "_g" or w not in S[o["id"]]:
                    continue
                for sc in ("cs", "lcs", "cl", "ccount"):
                    d = S[eid][w][sc] - S[o["id"]][w][sc]
                    # clause evidence is reported as CES = sigma(Lambda_0): tau on (0, 1), as CS and LCS
                    thr = TAU if sc in ("cs", "lcs", "cl") else 1e-12
                    out = 1 if d > thr else (-1 if d < -thr else 0)
                    rows[(kind, w, sc, "all")].append(out)
                    if kind == "dfalse":
                        rows[(kind, w, sc, "found" if fnd else "missed")].append(out)
            if kind == "dfalse":
                rows[("dfalse", "-", "found", "all")].append(1 if fnd else 0)
                v = ver.get(o["id"])
                if v:
                    rows[("dfalse", "-", "verifier_flags_F", "all")].append(
                        0 if v["verdicts"][t] == "TRUE" else 1)
            if absj.get(eid) and absj.get(o["id"]):
                d = np.mean(absj[eid]) - np.mean(absj[o["id"]])
                judge[(kind, "absolute")].append(1 if d > 0 else (-1 if d < 0 else 0))
            if pair.get(eid):
                m = np.mean(pair[eid])  # >0: prefers orig
                judge[(kind, "pairwise")].append(-1 if m > 0 else (1 if m < 0 else 0))
    out = {}
    # Clause evidence was added later (Sec. 3.4): its own RNG keeps the other intervals unchanged.
    rng_cl = np.random.default_rng(SEED + 1)
    for key, v in rows.items():
        kind, w, sc, sub = key
        if sc == "cl":
            out["|".join(key)] = {"n": len(v), "fall": boot([x < 0 for x in v], rng_cl),
                                  "tie": boot([x == 0 for x in v], rng_cl),
                                  "rise": boot([x > 0 for x in v], rng_cl)}
            continue
        if sc in ("found", "verifier_flags_F"):
            out["|".join(key)] = {"n": len(v), "share": boot(v, rng)}
            continue
        out["|".join(key)] = {"n": len(v), "fall": boot([x < 0 for x in v], rng),
                              "tie": boot([x == 0 for x in v], rng), "rise": boot([x > 0 for x in v], rng)}
    for key, v in judge.items():
        out["judge|" + "|".join(key)] = {"n": len(v), "fall": boot([x < 0 for x in v], rng),
                                         "tie": boot([x == 0 for x in v], rng),
                                         "rise": boot([x > 0 for x in v], rng)}
    res["pairs"] = out
    # natural (orig) descriptives
    nat = defaultdict(list)
    cs_e, cs_p = [], []
    acc = []
    for oid, o in orig.items():
        if o["id"] not in S:
            continue
        g = S[o["id"]]["_g"]
        xe = worlds(o, ver)["expert"]
        nat["relations"].append(len(g))
        nat["rel_false_end"] += [int(xe[a] == 0 or xe[b] == 0) for a, b, _, _ in g]
        nat["has_conflict_expert"].append(int(S[o["id"]]["expert"]["ccount"] < 0))
        nat["has_conflict_alltrue"].append(int(S[o["id"]]["alltrue"]["ccount"] < 0))
        nat["cs_differs"].append(int(abs(S[o["id"]]["expert"]["cs"] - S[o["id"]]["alltrue"]["cs"]) > TAU))
        nat["U_pos"].append(int(S[o["id"]]["expert"]["U"] > 1e-12))
        if "pipeline" in S[o["id"]]:
            cs_e.append(S[o["id"]]["expert"]["cs"])
            cs_p.append(S[o["id"]]["pipeline"]["cs"])
            nat["cs_lt1_agree"].append(int((cs_e[-1] < 1 - 1e-12) == (cs_p[-1] < 1 - 1e-12)))
            v = ver[o["id"]]["verdicts"]
            acc += [int((x == "TRUE") == bool(y)) for x, y in zip(v, xe)]
            nat["ver_false_recall"] += [int(x != "TRUE") for x, y in zip(v, o["expected"]["labels"])
                                        if y in AD.EQA_FALSE]
            nat["ver_true_recall"] += [int(x == "TRUE") for x, y in zip(v, xe) if y]
    res["natural"] = {k: {"n": len(v), "mean": boot(v, rng)} for k, v in nat.items()}
    res["natural"]["verifier_acc"] = {"n": len(acc), "mean": boot(acc, rng)}
    if len(cs_e) > 5:
        res["natural"]["cs_expert_pipeline_spearman"] = spearman(cs_e, cs_p)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "eqa.json"), "w"), indent=1)
    for k in sorted(out):
        v = out[k]
        print(k, v["n"], {m: round(100 * v[m][0], 1) for m in v if m != "n"})
    print(json.dumps({k: (v if not isinstance(v, dict) else {"n": v["n"], "mean": round(v["mean"][0], 3)})
                      for k, v in res["natural"].items()}, indent=1))
    if args.macros:
        write_macros(args.macros, res)
    return 0


TAG = {"dfalse": "Df", "dtrue": "Dt", "expert": "Exp", "alltrue": "All", "pipeline": "Pipe",
       "unsure_true": "Uns", "cs": "Cs", "lcs": "Lcs", "cl": "Cl", "ccount": "Cc", "all": "", "found": "Found",
       "missed": "Missed", "absolute": "Abs", "pairwise": "Pair"}


def write_macros(path, res):
    L = ["% Generated by scripts/arr_optb_eqa_eval.py -- do not edit by hand."]
    m = lambda k, v: L.append(f"\\newcommand{{\\{PREFIX}{k}}}{{{v}}}")  # noqa: E731
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    m("NAnswers", res["n_answers"])
    for key, v in res["pairs"].items():
        parts = key.split("|")
        if parts[0] == "judge":
            tag = "Judge" + TAG[parts[2]] + TAG[parts[1]]
        elif parts[2] in ("found", "verifier_flags_F"):
            tag = {"found": "DfFound", "verifier_flags_F": "DfVerFlagsF"}[parts[2]]
            m(tag + "N", v["n"])
            m(tag + "Pct", pct(v["share"][0]))
            continue
        else:
            tag = TAG[parts[0]] + TAG[parts[1]] + TAG[parts[2]] + TAG[parts[3]]
        m(tag + "N", v["n"])
        for k in ("fall", "tie", "rise"):
            mean, lo, hi = v[k]
            K = k.capitalize()
            m(tag + K, pct(mean))
            m(tag + K + "Lo", pct(lo))
            m(tag + K + "Hi", pct(hi))
    for k, v in res["natural"].items():
        name = "Nat" + "".join(w.capitalize() for w in k.replace("lt1", "ltone").split("_"))
        if isinstance(v, dict):
            m(name, pct(v["mean"][0]) if k != "relations" else f"{v['mean'][0]:.1f}")
            m(name + "N", v["n"])
        else:
            m(name, f"{v:+.2f}")
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {len(L) - 1} macros -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
