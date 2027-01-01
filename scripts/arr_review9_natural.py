"""Review 9, Option A: the consistency score CS = exp(Lambda_inf) on the natural-text tests.

No model calls; every graph is the saved GPT-6 graph-level miner output, read at the all-true world
with flat priors, exactly as Sec. 3.2 of the coherence paper reads LCS. For each test LCS is
recomputed beside CS and must reproduce the published number (a check on the pairing).

* Contradiction insertions (Fig. 3a): ContraDoc (found / all) and ChatProtect (found / all /
  consistent control); a pair falls when CS(modified) < CS(original) - tau, rises when it exceeds
  it by tau (tau = 0.01), as scripts/arr_review8_contra.py decides LCS.
* SummEval: Spearman rho of CS with the expert coherence rating, family bootstrap.
* ASAP 2.0 (120 essays): partial Spearman rho with the human score after word count.

The clause evidence score CES = sigma(Lambda_0) (``cl``; tau = 0.01 on (0, 1), as CS) is reported beside
CS and LCS for the side-by-side table of Sec. 3.4.

    .venv/bin/python scripts/arr_review9_natural.py
"""

from __future__ import annotations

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
import ext_eval as X  # noqa: E402

A = F.A
ARM = "graph_gpt6"
CONF = {"contradiction", "exclusive"}
TAU = 0.01
BOOT, SEED = 2000, 20261226
SAT = 0.01  # CES saturated: outside [SAT, 1 - SAT], as in scripts/arr_ces_saturation_locobench.py
OUT = os.path.join(REPO, "results", "arr2027_review9", "natural")
MACROS = os.path.join(REPO, "docs", "arr2027", "coherence", "numbers_r9_natural.tex")
PREFIX = "rn"


def nn(n, rels):
    return max([n] + [max(r[0], r[1]) + 1 for r in rels])


def linf(n, rels, x=None):
    """Lambda_inf = U(R) - C(x*) at x (default: the all-true world)."""
    if not rels:
        return 0.0, 0.0, 0.0
    m = nn(n, rels)
    x = list(x) if x is not None else [1] * m
    x = x + [1] * (m - len(x))
    C = sum(F.weight(r[3]) for r in rels if not A.is_support(r, x))
    U = F.intrinsic_inconsistency(m, rels) if C > 0 or len(rels) > 1 else 0.0
    return U - C, U, C


def cs(n, rels, x=None):
    return math.exp(linf(n, rels, x)[0])


def lambda0(n, rels, x=None):
    """Clause evidence Lambda_0 (nats), flat priors, at x (default: the all-true world)."""
    return X.lin_sum(n, rels, x) if rels else 0.0


def cl(n, rels, x=None):
    """The clause evidence score CES = sigma(Lambda_0) on (0, 1) (Def. def:ces); tau applies on it,
    as for CS and LCS."""
    return ces_from_l0(lambda0(n, rels, x))


def outcome(a, b):
    return -1 if b < a - TAU else (1 if b > a + TAU else 0)


def summarize(o, rng):
    o = np.array(o)
    n = len(o)
    res = {"n": int(n)}
    idx = rng.integers(0, n, size=(BOOT, n))
    for k, v in (("fall", -1), ("tie", 0), ("rise", 1)):
        c = int((o == v).sum())
        bs = (o[idx] == v).mean(axis=1) * 100
        res[k], res[k + "_pct"] = c, 100 * c / n
        res[k + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


def contradictions():
    pairs = []
    cd = X.items("contradoc")
    recs, _ = X.records("contradoc", ARM)
    by = defaultdict(dict)
    for x in cd.values():
        if x["expected"]["check"] == "contradoc":
            by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
    for fam, V in sorted(by.items()):
        a, b = V.get("a"), V.get("b")
        if not a or not b or a["id"] not in recs or b["id"] not in recs:
            continue
        evi = {int(e[1:]) for e in b["expected"]["evidence_atoms"]}
        ra, rb = X.rels_of(recs[a["id"]]), X.rels_of(recs[b["id"]])
        found = any(r[2] in CONF and (r[0] in evi or r[1] in evi) for r in rb)
        pairs.append({"ds": "Cd", "group": "Found" if found else "Missed",
                      "lcs": (X.lcs_at(a["num_atoms"], ra)[0], X.lcs_at(b["num_atoms"], rb)[0]),
                      "cs": (cs(a["num_atoms"], ra), cs(b["num_atoms"], rb)),
                      "cl": (cl(a["num_atoms"], ra), cl(b["num_atoms"], rb)),
                      "u": (linf(a["num_atoms"], ra)[1], linf(b["num_atoms"], rb)[1])})
    cp = X.items("chatprotect")
    recs, _ = X.records("chatprotect", ARM)
    by = defaultdict(dict)
    for x in cp.values():
        by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
    for fam, V in sorted(by.items()):
        d0, d1 = V.get("d0"), V.get("d1")
        if not d0 or not d1 or d0["id"] not in recs or d1["id"] not in recs:
            continue
        s, s2 = int(d1["expected"]["s_atom"][1:]), int(d1["expected"]["s2_atom"][1:])
        R0, R1 = X.rels_of(recs[d0["id"]]), X.rels_of(recs[d1["id"]])
        found = any(r[2] in CONF and {r[0], r[1]} == {s, s2} for r in R1)
        strong = d1["expected"]["label"] == "strong"
        pairs.append({"ds": "Cp", "group": ("Found" if found else "Missed") if strong else "Ctl",
                      "lcs": (X.lcs_at(d0["num_atoms"], R0)[0], X.lcs_at(d1["num_atoms"], R1)[0]),
                      "cs": (cs(d0["num_atoms"], R0), cs(d1["num_atoms"], R1)),
                      "cl": (cl(d0["num_atoms"], R0), cl(d1["num_atoms"], R1)),
                      "u": (linf(d0["num_atoms"], R0)[1], linf(d1["num_atoms"], R1)[1])})
    rng = np.random.default_rng(SEED)
    rng_cl = np.random.default_rng(SEED + 1)  # clause evidence added later; keeps CS/LCS intervals
    out = {}
    for ds, groups in (("Cd", ("All", "Found", "Missed")), ("Cp", ("All", "Found", "Missed", "Ctl"))):
        for g in groups:
            P = [p for p in pairs if p["ds"] == ds and (p["group"] == g or (g == "All" and p["group"] != "Ctl"))]
            for sc in ("lcs", "cs", "cl"):
                out[f"{sc}:{ds}:{g}"] = summarize([outcome(*p[sc]) for p in P], rng_cl if sc == "cl" else rng)
            out[f"upos:{ds}:{g}"] = sum(p["u"][1] > 1e-12 for p in P)
    # CES saturation on ContraDoc (the "saturate" remark of App. C.2): originals whose CES is above
    # 1 - 0.01, the bound of App. ces-sat, and found pairs whose CES ties at tau from such an original.
    Cd = [p for p in pairs if p["ds"] == "Cd"]
    CdF = [p for p in Cd if p["group"] == "Found"]
    out["clsat:Cd"] = {"orig_sat": sum(p["cl"][0] > 1 - SAT for p in Cd), "n": len(Cd),
                       "found_tie": sum(outcome(*p["cl"]) == 0 for p in CdF),
                       "found_tie_sat": sum(outcome(*p["cl"]) == 0 and p["cl"][0] > 1 - SAT for p in CdF),
                       "found_n": len(CdF)}
    return out


def summeval():
    it = X.items("summeval")
    recs, _ = X.records("summeval", ARM)
    judge = X.baselines("summeval").get("judge_geval@gpt-6-sol", {})
    rows = []
    for iid, x in it.items():
        if iid not in recs:
            continue
        r = X.rels_of(recs[iid])
        rows.append({"group": x["expected"]["family_id"], "lcs": X.lcs_at(x["num_atoms"], r)[0],
                     "cs": cs(x["num_atoms"], r), "cl": cl(x["num_atoms"], r), "coherence": x["expected"]["expert"]["coherence"],
                     "nconf": sum(q[2] in CONF for q in r), "U": linf(x["num_atoms"], r)[1],
                     "judge": judge.get(iid)})
    out = {"n": len(rows), "with_conflict": sum(r["nconf"] > 0 for r in rows),
           "U_pos": sum(r["U"] > 1e-12 for r in rows)}
    G = X.grouped(rows, "group")
    for k in ("lcs", "cs", "cl"):
        f = lambda S, k=k: X.spearman([r[k] for r in S], [r["coherence"] for r in S])  # noqa: E731
        out[f"rho_{k}"], out[f"rho_{k}_ci"] = f(rows), X.boot(f, G)
    # G-Eval (GPT-6) as in scripts/ext_eval.py (extSeJudgeRhoCoh), with the same family bootstrap.
    J = [r for r in rows if r["judge"] is not None]
    fj = lambda S: X.spearman([r["judge"] for r in S], [r["coherence"] for r in S])  # noqa: E731
    out["judge_n"], out["rho_judge"], out["rho_judge_ci"] = len(J), fj(J), X.boot(fj, X.grouped(J, "group"))
    WC = [r for r in rows if r["nconf"] > 0]
    out["mean_coh_conflict"] = float(np.mean([r["coherence"] for r in WC])) if WC else float("nan")
    out["mean_coh_noconflict"] = float(np.mean([r["coherence"] for r in rows if r["nconf"] == 0]))
    return out


def asap():
    import asap_lcs as AS
    rows = AS.score_rows("120", ARM)
    data, root = AS.paths("120")
    recs, _ = X.records(None, ARM, root=root)
    for row in rows:
        rec = recs[row["id"]]
        rels = [(int(x["source"][1:]), int(x["target"][1:]), x["type"], float(x["probability"]))
                for x in rec.get("relations") or [] if x["type"] in X.VIOLATED]
        row["cs"] = cs(row["claims"], rels)
        row["nconf"] = sum(r[2] in CONF for r in rels)
    sc = [r["score"] for r in rows]
    W = [r["words"] for r in rows]
    out = {"n": len(rows), "with_conflict": sum(r["nconf"] > 0 for r in rows)}
    for k, f in (("lcs", lambda r: r["asserted"]["lcs"]), ("cs", lambda r: r["cs"]),
                 ("cl", lambda r: r["asserted"]["lin"])):
        out[f"partial_{k}"] = AS.partial_spearman([f(r) for r in rows], sc, W)
        lo, hi = AS.boot_ci(lambda S, f=f: AS.partial_spearman([f(r) for r in S], [r["score"] for r in S],
                                                               [r["words"] for r in S]), rows)
        out[f"partial_{k}_ci"] = (lo, hi)
        out[f"rho_{k}"] = AS.spearman([f(r) for r in rows], sc)
    return out


def fmt(v, signed=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    s = f"{v:+.2f}" if signed else f"{v:.2f}"
    s = "+0.00" if s == "-0.00" else s
    return f"\\ensuremath{{{s}}}"


def main() -> int:
    res = {"contra": contradictions(), "summeval": summeval(), "asap": asap()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "natural.json"), "w"), indent=1, default=float)
    L = ["% Generated by scripts/arr_review9_natural.py -- do not edit by hand.",
         "% Option A: CS = exp(Lambda_inf) on the natural-text tests (GPT-6 graphs, all-true world)."]

    def m(name, val, doc):
        L.append(f"% {doc}")
        L.append(f"\\newcommand{{\\{PREFIX}{name}}}{{{val}}}")

    for key, r in res["contra"].items():
        if key == "clsat:Cd":
            m("ClSatHi", f"{1 - SAT:.2f}", "CES saturation bound (upper)")
            m("ClCdOrigSat", r["orig_sat"], "ContraDoc pairs whose original has CES > 1 - 0.01")
            # the found ties themselves are rnClCdFoundTie (the Found group above)
            assert r["found_tie"] == res["contra"]["cl:Cd:Found"]["tie"], r
            m("ClCdFoundTieOrigSat", r["found_tie_sat"],
              "ContraDoc found pairs on which CES ties at tau and the original has CES > 1 - 0.01")
            continue
        if key.startswith("upos:"):
            _, ds, g = key.split(":")
            m(f"{ds}{g}UPos", r, f"{ds} {g}: modified texts with U > 0")
            continue
        sc, ds, g = key.split(":")
        t = f"{ {'lcs': 'Lcs', 'cs': 'Cs', 'cl': 'Cl'}[sc]}{ds}{g}"
        m(f"{t}N", r["n"], f"{key}: pairs")
        for k in ("fall", "tie", "rise"):
            m(f"{t}{k.capitalize()}", r[k], f"{key}: {k} beyond tau, pairs")
            m(f"{t}{k.capitalize()}Pct", f"{r[k + '_pct']:.0f}", f"{key}: {k} beyond tau, %")
    se = res["summeval"]
    m("SeN", se["n"], "SummEval summaries")
    m("SeWithConflict", se["with_conflict"], "SummEval summaries with a mined conflict")
    for k, t in (("lcs", "Lcs"), ("cs", "Cs"), ("cl", "Cl")):
        m(f"Se{t}Rho", fmt(se[f"rho_{k}"]), f"SummEval rho({k}, expert coherence)")
        m(f"Se{t}RhoLo", fmt(se[f"rho_{k}_ci"][0]), "  lower")
        m(f"Se{t}RhoHi", fmt(se[f"rho_{k}_ci"][1]), "  upper")
    m("SeJudgeN", se["judge_n"], "SummEval summaries with a G-Eval (GPT-6) score")
    m("SeJudgeRho", fmt(se["rho_judge"]), "SummEval rho(G-Eval, expert coherence)")
    m("SeJudgeRhoLo", fmt(se["rho_judge_ci"][0]), "  lower")
    m("SeJudgeRhoHi", fmt(se["rho_judge_ci"][1]), "  upper")
    a = res["asap"]
    m("AsN", a["n"], "ASAP essays")
    m("AsWithConflict", a["with_conflict"], "ASAP essays with a mined conflict")
    for k, t in (("lcs", "Lcs"), ("cs", "Cs"), ("cl", "Cl")):
        m(f"As{t}Par", fmt(a[f"partial_{k}"]), f"ASAP partial rho({k}, score | words)")
        m(f"As{t}ParLo", fmt(a[f"partial_{k}_ci"][0]), "  lower")
        m(f"As{t}ParHi", fmt(a[f"partial_{k}_ci"][1]), "  upper")
    open(MACROS, "w").write("\n".join(L) + "\n")
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                              if not kk.endswith('_ci')})
                      for k, v in res.items()}, indent=1, default=float)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
