"""Re-analyses for the coherence paper's seventh review (REVIEW.md §28, Phase B). Offline.

* SIGN by rung step (N73): r0->r1 (derive F vs no link; F's stance is constant) and r1->r2 (no link
  vs refute; F's stance changes), for LCS, the clause evidence, the signed sum and stance-aware
  factual precision, on gold and GPT-6 graphs.
* Equivalence of the family's members on mined graphs (N71): per arm, the paired family-bootstrap
  difference in half-credit increase rate (rise 1, tie 1/2, fall 0) between LCS and each simpler
  member, with 90% intervals; equivalent within a margin of 3 points when the 90% interval lies
  inside (-3, +3) (two one-sided tests at 5%).
* ChatProtect and ContraDoc at the materiality threshold tau (N75, N86): falls / rises of LCS on
  all, found and not-found contradictory pairs and on the consistent control, at 1e-9 and at tau.
* ASAP 2.0, reweighted to the prompt's natural score distribution (N76): inverse-probability
  weighted Spearman partial correlations with the score, length removed.

    .venv/bin/python scripts/arr_review7.py --macros docs/arr2027/coherence/numbers_review7.tex
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
from fact_reasoner.exteval.exact import VIOLATED, lambda_exact  # noqa: E402

EVAL = os.path.join(REPO, "results", "arr2027_slot3_test", "eval.json")
TAU = 0.01
MARGIN = 3.0
BOOT = 4000
SEED = 20261128
CONF = {"contradiction", "exclusive"}
ARMS = {"graph_gpt6": "Gpt", "graph_gptoss": "Oss", "pair_gptoss": "PairOss", "pair_llama": "PairLlama"}
MEMBERS = {"wsum": "Wsum", "lin": "Lin", "indep": "Indep"}


def jl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def sign_p(a, b):
    return 1.0 if a + b == 0 else float(stats.binomtest(max(a, b), a + b, 0.5).pvalue)


def fmt_p(p):
    """p itself when p >= 1e-3, otherwise an upper bound 10^k (read as "p < 10^k")."""
    return f"{p:.2g}" if p >= 1e-3 else f"10^{{{math.floor(math.log10(p)) + 1}}}"


# --------------------------------------------------------------------------- LoCoBench
def half(r):
    return 1.0 if r["ok"] else (0.5 if r["tie"] else 0.0)


def sign_steps(ev, M):
    """SIGN pairs by step, for each score on gold and GPT-6 graphs and for precision."""
    steps = {(0, 1): "Derive", (1, 2): "Refute", (0, 2): "Span"}
    rows = {("gold", "lambda"): "GoldLcs", ("graph_gpt6", "lambda"): "GptLcs",
            ("graph_gpt6", "lin"): "GptLin", ("graph_gpt6", "wsum"): "GptWsum",
            ("gold", "lin"): "GoldLin", ("gold", "wsum"): "GoldWsum"}
    for (arm, key), tag in rows.items():
        P = [r for r in ev["pairs"][arm][key] if r["type"] == "SIGN"]
        for st, nm in steps.items():
            S = [r for r in P if tuple(r["pair"]) == st]
            M[f"rvSign{nm}{tag}"] = sum(r["ok"] for r in S)
            M[f"rvSign{nm}{tag}Fall"] = sum((not r["ok"]) and (not r["tie"]) for r in S)
            M[f"rvSign{nm}N"] = len(S)
    P = [r for r in ev["pairs_baseline"].get("control_precision", []) if r["type"] == "SIGN"]
    for st, nm in steps.items():
        S = [r for r in P if tuple(r["pair"]) == st]
        M[f"rvSign{nm}Prec"] = sum(r["ok"] for r in S)
        M[f"rvSign{nm}PrecFall"] = sum((not r["ok"]) and (not r["tie"]) for r in S)
    for name, tag in (("control_precision", "Prec"), ("control_markers_full", "MarkFull"),
                      ("control_markers", "Mark")):
        P = ev["pairs_baseline"].get(name, [])
        for t in ("CONFLICT", "CHAIN", "SIGN"):
            S = [r for r in P if r["type"] == t]
            M[f"rv{tag}{t.title()}"] = f"{sum(r['ok'] for r in S)}/{len(S)}"


def equivalence(ev, M):
    rng = random.Random(SEED)
    for arm, at in ARMS.items():
        base = {(r["ladder"], tuple(r["pair"])): (r["family"], half(r))
                for r in ev["pairs"][arm]["lambda"] if r["type"] in ("CONFLICT", "CHAIN", "SIGN")}
        for key, kt in MEMBERS.items():
            other = {(r["ladder"], tuple(r["pair"])): half(r)
                     for r in ev["pairs"][arm][key] if r["type"] in ("CONFLICT", "CHAIN", "SIGN")}
            by = defaultdict(list)
            for k, (fam, h) in base.items():
                by[fam].append(h - other[k])
            fams = sorted(by)
            point = 100 * np.mean([d for f in fams for d in by[f]])
            vals = []
            for _ in range(BOOT):
                S = [d for f in (rng.choice(fams) for _ in fams) for d in by[f]]
                vals.append(100 * np.mean(S))
            lo, hi = np.percentile(vals, [5, 95])
            lo95, hi95 = np.percentile(vals, [2.5, 97.5])
            M[f"rvEq{at}{kt}"] = f"\\ensuremath{{{point:+.1f}}}"
            M[f"rvEq{at}{kt}Lo"] = f"\\ensuremath{{{lo:+.1f}}}"
            M[f"rvEq{at}{kt}Hi"] = f"\\ensuremath{{{hi:+.1f}}}"
            M[f"rvEq{at}{kt}LoNf"] = f"\\ensuremath{{{lo95:+.1f}}}"
            M[f"rvEq{at}{kt}HiNf"] = f"\\ensuremath{{{hi95:+.1f}}}"
            M[f"rvEq{at}{kt}Equiv"] = "yes" if (-MARGIN < lo and hi < MARGIN) else "no"
    M["rvEqMargin"] = f"{MARGIN:.0f}"


# --------------------------------------------------------------------------- natural text
def items(ds):
    return {x["id"]: x for x in jl(os.path.join(REPO, "data", "ext", ds, "items.jsonl"))}


def recs(ds, arm="graph_gpt6"):
    out = {}
    for p in glob.glob(os.path.join(REPO, "results", "ext", ds, "arms", arm, "records", "*.json")):
        r = json.load(open(p))
        if not r.get("error"):
            out[r["item_id"]] = r
    return out


def rels(rec):
    return [(int(x["source"][1:]), int(x["target"][1:]), x["type"], float(x["probability"]))
            for x in rec.get("relations") or [] if x["type"] in VIOLATED]


def lcs(n, R, x=None):
    x = [1] * n if x is None else x
    lam = lambda_exact(n, R, x)["lambda"] if R else 0.0
    lp = -n * math.log(2)
    logit = lambda l: l - math.log1p(-math.exp(l))  # noqa: E731
    return 1 / (1 + math.exp(-(logit(lp + lam) - logit(lp))))


def fr(a, b, tie=1e-9):
    return sum(y < x - tie for x, y in zip(a, b)), sum(y > x + tie for x, y in zip(a, b))


def chatprotect(M):
    it, R_ = items("chatprotect"), recs("chatprotect")
    senses = Counter()
    by = defaultdict(dict)
    for x in it.values():
        by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
    rows = []
    for V in by.values():
        d0, d1 = V.get("d0"), V.get("d1")
        if not d0 or not d1 or d0["id"] not in R_ or d1["id"] not in R_:
            continue
        s, s2 = int(d1["expected"]["s_atom"][1:]), int(d1["expected"]["s2_atom"][1:])
        R1, R0 = rels(R_[d1["id"]]), rels(R_[d0["id"]])
        found = any(r[2] in CONF and {r[0], r[1]} == {s, s2} for r in R1)
        for x in R_[d1["id"]]["relations"] or []:
            if x["type"] in CONF and {int(x["source"][1:]), int(x["target"][1:])} == {s, s2}:
                senses[x.get("sense")] += 1
        nf = d1["expected"].get("nonfactual")
        rows.append(dict(strong=d1["expected"]["label"] == "strong", found=found, nf=nf,
                         l0=lcs(d0["num_atoms"], R0), l1=lcs(d1["num_atoms"], R1)))
    M["rvCpRefutation"] = senses.get("Refutation", 0)
    M["rvCpFoundRel"] = sum(senses.values())
    vw = [r for r in rows if r["found"] and r["nf"] in ("1", "2", "both")]
    M["rvCpVwFoundBothFalse"] = sum(r["nf"] == "both" for r in vw)
    M["rvCpVwFoundN"] = len(vw)
    S = [r for r in rows if r["strong"]]
    groups = {"All": S, "Found": [r for r in S if r["found"]], "NotFound": [r for r in S if not r["found"]],
              "Ctl": [r for r in rows if not r["strong"]]}
    for g, X in groups.items():
        M[f"rvCp{g}N"] = len(X)
        for tie, tt in ((1e-9, ""), (TAU, "Tau")):
            d, i = fr([r["l0"] for r in X], [r["l1"] for r in X], tie)
            M[f"rvCp{g}{tt}Dec"], M[f"rvCp{g}{tt}Inc"] = d, i
            M[f"rvCp{g}{tt}P"] = fmt_p(sign_p(d, i))


def contradoc(M):
    it, R_ = items("contradoc"), recs("contradoc")
    senses = Counter()
    by = defaultdict(dict)
    for x in it.values():
        if x["expected"].get("check") == "contradoc":
            by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
    rows = []
    for V in by.values():
        a, b = V.get("a"), V.get("b")
        if not a or not b or a["id"] not in R_ or b["id"] not in R_:
            continue
        evi = {int(e[1:]) for e in b["expected"]["evidence_atoms"]}
        rb, ra = rels(R_[b["id"]]), rels(R_[a["id"]])
        found = any(r[2] in CONF and (r[0] in evi or r[1] in evi) for r in rb)
        for x in R_[b["id"]]["relations"] or []:
            if x["type"] in CONF and (int(x["source"][1:]) in evi or int(x["target"][1:]) in evi):
                senses[x.get("sense")] += 1
        rows.append(dict(found=found, la=lcs(a["num_atoms"], ra), lb=lcs(b["num_atoms"], rb)))
    M["rvCdRefutation"] = senses.get("Refutation", 0)
    M["rvCdFoundRel"] = sum(senses.values())
    groups = {"All": rows, "Found": [r for r in rows if r["found"]], "NotFound": [r for r in rows if not r["found"]]}
    for g, X in groups.items():
        M[f"rvCd{g}N"] = len(X)
        for tie, tt in ((1e-9, ""), (TAU, "Tau")):
            d, i = fr([r["la"] for r in X], [r["lb"] for r in X], tie)
            M[f"rvCd{g}{tt}Dec"], M[f"rvCd{g}{tt}Inc"] = d, i
            M[f"rvCd{g}{tt}P"] = fmt_p(sign_p(d, i))


def wrank(v, wt):
    v = np.asarray(v, float)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    cw = np.cumsum(wt[o])
    vs = v[o]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and vs[j + 1] == vs[i]:
            j += 1
        lo, hi = cw[i] - wt[o][i], cw[j]
        r[o[i:j + 1]] = (lo + hi) / 2
        i = j + 1
    return r


def wpartial(x, y, Z, wt):
    rx, ry = wrank(x, wt), wrank(y, wt)
    A = np.column_stack([wrank(z, wt) for z in Z] + [np.ones(len(x))])
    W = np.sqrt(wt)
    ex = rx - A @ np.linalg.lstsq(A * W[:, None], rx * W, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A * W[:, None], ry * W, rcond=None)[0]
    m = lambda a: (wt * a).sum() / wt.sum()  # noqa: E731
    ex, ey = ex - m(ex), ey - m(ey)
    return m(ex * ey) / math.sqrt(m(ex * ex) * m(ey * ey))


def asap(M):
    D = os.path.join(REPO, "data", "ext", "asap-120")
    RT = os.path.join(REPO, "results", "ext", "asap_120")
    it = {x["id"]: x for x in jl(os.path.join(D, "items.jsonl"))}
    base = defaultdict(dict)
    for p in glob.glob(os.path.join(RT, "baselines", "*.jsonl")):
        for r in jl(p):
            if r.get("score") is not None:
                base[r["name"]][r["item_id"]] = r["score"]
    rows = []
    for p in glob.glob(os.path.join(RT, "arms", "graph_gpt6", "records", "*.json")):
        rec = json.load(open(p))
        x = it.get(rec["item_id"])
        if x is None or rec.get("error"):
            continue
        n, R = x["num_atoms"], rels(rec)
        rows.append(dict(score=x["expected"]["score"], words=x["meta"]["words"], nrel=len(R), lcs=lcs(n, R),
                         ss=sum(p_ * (-1 if (1, 1) in VIOLATED[ty] else 1) for _s, _t, ty, p_ in R),
                         geval=base["judge_geval@gpt-6-sol"].get(x["id"])))
    # the prompt's score distribution in the full ASAP 2.0 release (essays per level 1-6)
    pop = {1: 220, 2: 1253, 3: 1905, 4: 1120, 5: 305, 6: 80}
    per = Counter(r["score"] for r in rows)
    wt = np.array([pop[r["score"]] / per[r["score"]] for r in rows])
    col = lambda k, S=rows: [r[k] for r in S]  # noqa: E731
    for k, tg in (("lcs", "Lcs"), ("nrel", "Rel"), ("ss", "Wsum"), ("geval", "Geval")):
        M[f"rvAsapIpw{tg}"] = f"{wpartial(col(k), col('score'), [col('words')], wt):.2f}"
    rng = random.Random(SEED)
    lv = defaultdict(list)
    for i, r in enumerate(rows):
        lv[r["score"]].append(i)
    bs = []
    for _ in range(1000):
        idx = [rng.choice(lv[s]) for s in sorted(lv) for _ in lv[s]]
        S = [rows[i] for i in idx]
        ww = np.array([pop[r["score"]] / per[r["score"]] for r in S])
        bs.append(wpartial(col("lcs", S), col("score", S), [col("words", S)], ww))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    M["rvAsapIpwLcsLo"], M["rvAsapIpwLcsHi"] = f"{lo:.2f}", f"{hi:.2f}"
    M["rvAsapRhoLcsRel"] = f"{stats.spearmanr(col('lcs'), col('nrel'))[0]:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default=None)
    args = ap.parse_args()
    M = {"rvTau": TAU}
    ev = json.load(open(EVAL))
    sign_steps(ev, M)
    equivalence(ev, M)
    chatprotect(M)
    contradoc(M)
    asap(M)
    for k, v in M.items():
        print(k, v)
    if args.macros:
        with open(args.macros, "w") as f:
            f.write("% Generated by scripts/arr_review7.py -- do not edit by hand.\n")
            for k, v in M.items():
                f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
