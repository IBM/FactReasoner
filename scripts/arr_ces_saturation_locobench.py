"""Saturation of CES = sigma(Lambda^cl) on LoCoBench (gold + mined arms), and why its tau stays on
Lambda^cl (docs/arr2027/coherence/CES_SCORE_PLAN_20261230.md, decision D5).

For each arm: Lambda^cl quantiles, the share of items with CES > 0.99 / < 0.01 (and LCS > 0.99 for
comparison), and the tau metrics (rise/kept within tau = E.TOL) when tau is applied to Lambda^cl in
nats (as reported), to CES on (0, 1), and to LCS. Sign and tie decisions are on Lambda^cl in both
CES readings, so they must agree exactly (asserted).

Writes results/ces/saturation_locobench.json and docs/arr2027/coherence/numbers_ces.tex (prefix ces).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_review9_consistency as Q  # noqa: E402
from fact_reasoner.lcs.variants import ces_from_l0  # noqa: E402

E, J = Q.E, Q.J
OUT = os.path.join(REPO, "results", "ces", "saturation_locobench.json")
MACROS = os.path.join(REPO, "docs", "arr2027", "coherence", "numbers_ces.tex")
TABLE = os.path.join(REPO, "docs", "arr2027", "coherence", "tab_supp_ces_tau.tex")
NAMES = {"gold": "Gold graphs", "graph_gpt6": "GPT-6", "graph_gptoss": "gpt-oss", "graph_llama": "Llama 3.3",
         "graph_deepseek": "DeepSeek", "graph_muse": "Muse", "pair_gptoss": "gpt-oss", "pair_llama": "Llama 3.3",
         "pair_glm": "GLM", "pair_deepseek": "DeepSeek", "pair_muse": "Muse"}
#: Arms recorded but not in the paper (pairwise Nemotron dropped 2027-01-01): the paper's ten mined
#: arms are the ones in NAMES.
DROPPED = {"pair_nemotron"}


def pct(x: float) -> float:
    return round(100.0 * float(x), 1)


def main() -> int:
    E.DATA, E.ROOT = J.DATA, J.ROOT
    items, _fams, ladders = E.load()
    arms = {"gold": {iid: E.gold_relations(it) for iid, it in items.items()}}
    for arm in E.MINED:
        if arm in DROPPED:
            continue
        m = E.mined_relations(arm)
        if m:
            arms[arm] = m
    res = {}
    for arm, rels in arms.items():
        sc = Q.arm_scores(items, rels)
        l0 = {i: s["L0"] for i, s in sc.items()}
        lc = {i: s["lcs"] for i, s in sc.items()}
        ces = {i: ces_from_l0(v) for i, v in l0.items()}
        rows = {
            "L0": E.pair_rows(ladders, l0.get, E.REL_TIE, None, rel=True),
            "CES": E.pair_rows(ladders, l0.get, E.REL_TIE, ces.get, rel=True),
            "LCS": E.pair_rows(ladders, lc.get, E.REL_TIE, lc.get, rel=True),
        }
        assert all(a["ok"] == b["ok"] and a["tie"] == b["tie"]
                   for a, b in zip(rows["L0"], rows["CES"])), arm
        tau_flips = sum(a["ok_tol"] != b["ok_tol"] for a, b in zip(rows["L0"], rows["CES"]))
        met = {k: Q.split_metrics(r, True) for k, r in rows.items()}
        v = np.array(list(l0.values()))
        c = np.array(list(ces.values()))
        res[arm] = {
            "n": len(v), "pairs": len(rows["L0"]), "tau_flips": tau_flips,
            "l0_median": float(np.median(v)), "l0_p10": float(np.percentile(v, 10)),
            "l0_p90": float(np.percentile(v, 90)), "ces_median": float(np.median(c)),
            "ces_hi_pct": pct(np.mean(c > 0.99)), "ces_lo_pct": pct(np.mean(c < 0.01)),
            "lcs_hi_pct": pct(np.mean(np.array(list(lc.values())) > 0.99)),
            "lcs_lo_pct": pct(np.mean(np.array(list(lc.values())) < 0.01)),
            "ces_out_pct": pct(np.mean((c > 0.99) | (c < 0.01))),
            "lcs_out_pct": pct(np.mean((np.array(list(lc.values())) > 0.99) | (np.array(list(lc.values())) < 0.01))),
            "tau": {k: {g: {"rise_tol": pct(m[g]["rise_tol"][0]), "kept_tol": pct(m[g]["kept_tol"][0])}
                        for g in ("viol", "supp")} for k, m in met.items()},
        }
        r = res[arm]
        print(f"{arm:16s} L0 med {r['l0_median']:6.2f}  CES>.99 {r['ces_hi_pct']:5.1f}%  "
              f"LCS>.99 {r['lcs_hi_pct']:4.1f}%  sat CES {r['ces_out_pct']:5.1f} LCS {r['lcs_out_pct']:5.1f}  tau flips {tau_flips}/{r['pairs']}  supp rise "
              + " ".join(f"{k} {r['tau'][k]['supp']['rise_tol']:5.1f}" for k in rows), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)

    graph = [a for a in res if a.startswith("graph_")]
    pair = [a for a in res if a.startswith("pair_")]
    out = lambda k, arms_: [res[a][f"{k}_out_pct"] for a in arms_]  # noqa: E731
    sup = lambda k, arms_: [res[a]["tau"][k]["supp"]["rise_tol"] for a in arms_]  # noqa: E731
    g = res["gold"]
    macros = [
        # Saturated = outside [0.01, 0.99] (CES saturates near 1, LCS near 0 on the pairwise arms).
        ("SatGoldPct", g["ces_out_pct"], "gold rungs with CES outside [0.01, 0.99], %"),
        ("SatGraphMinPct", min(out("ces", graph)), "graph-level mined arms: min share, CES saturated, %"),
        ("SatGraphMaxPct", max(out("ces", graph)), "graph-level mined arms: max share, CES saturated, %"),
        ("SatPairMinPct", min(out("ces", pair)), "pairwise mined arms: min share, CES saturated, %"),
        ("SatPairMaxPct", max(out("ces", pair)), "pairwise mined arms: max share, CES saturated, %"),
        ("SatLcsGoldPct", g["lcs_out_pct"], "gold rungs with LCS outside [0.01, 0.99], %"),
        ("SatLcsGraphMaxPct", max(out("lcs", graph)), "graph-level mined arms: max share, LCS saturated, %"),
        ("SatLcsPairMinPct", min(out("lcs", pair)), "pairwise mined arms: min share, LCS saturated, %"),
        ("SatLcsPairMaxPct", max(out("lcs", pair)), "pairwise mined arms: max share, LCS saturated, %"),
        ("GoldMedianLz", f"{g['l0_median']:.2f}", "gold: median Lambda^cl, nats"),
        ("GoldMedian", f"{g['ces_median']:.2f}", "gold: median CES"),
        ("TauGoldSuppRiseCes", g["tau"]["CES"]["supp"]["rise_tol"], "gold support steps rising by > tau on CES, %"),
        ("TauGoldSuppRiseLz", g["tau"]["L0"]["supp"]["rise_tol"], "gold support steps rising by > tau nats on Lambda^cl, %"),
        ("TauGoldSuppRiseLcs", g["tau"]["LCS"]["supp"]["rise_tol"], "gold support steps rising by > tau on LCS, %"),
        ("TauPairSuppRiseCesMin", min(sup("CES", pair)), "pairwise arms: min support rise > tau on CES, %"),
        ("TauPairSuppRiseCesMax", max(sup("CES", pair)), "pairwise arms: max support rise > tau on CES, %"),
        ("NArms", len(res) - 1, "mined arms"),
    ]
    with open(MACROS, "w") as f:
        f.write("% Generated by scripts/arr_ces_saturation_locobench.py; do not edit.\n")
        for name, val, doc in macros:
            f.write(f"\\newcommand{{\\ces{name}}}{{{val}}}% {doc}\n")
    write_table(res)
    print(f"wrote {OUT}, {MACROS} and {TABLE}")
    return 0


def write_table(res):
    """Supplement table: tau read in nats on Lambda_0 (old reading) against tau on CES and LCS."""
    f1 = lambda x: f"{x:.1f}"  # noqa: E731
    L = ["% Generated by scripts/arr_ces_saturation_locobench.py -- do not edit by hand.",
         r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{saturated} & \multicolumn{3}{c}{conflict removed $>\tau$}"
         r" & \multicolumn{3}{c}{support only $>\tau$} & \multicolumn{3}{c}{invariances $\le\tau$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}",
         r"Arm & $\CES$ & $\LCS$ & $\Llin$ & $\CES$ & $\LCS$ & $\Llin$ & $\CES$ & $\LCS$"
         r" & $\Llin$ & $\CES$ & $\LCS$ \\", r"\midrule"]
    groups = [("", ["gold"]), ("Graph-level miners", [a for a in NAMES if a.startswith("graph_")]),
              ("Pairwise miners", [a for a in NAMES if a.startswith("pair_")])]
    for head, arms in groups:
        if head:
            L.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\emph{{{head}}}}} \\")
        for a in arms:
            if a not in res:
                continue
            r, t = res[a], res[a]["tau"]
            cells = [f1(r["ces_out_pct"]), f1(r["lcs_out_pct"])]
            for g, k in (("viol", "rise_tol"), ("supp", "rise_tol"), ("viol", "kept_tol")):
                cells += [f1(t[m][g][k]) for m in ("L0", "CES", "LCS")]
            L.append(rf"{NAMES[a]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(TABLE, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
