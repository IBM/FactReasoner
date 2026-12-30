"""Review 9, Option A: the consistency score CS = exp(Lambda_inf) as the primary score on LoCoBench.

No model calls. Every score is decided as in ``scripts/arr_slot3_eval.py`` (``pair_rows`` with the
relative tie ``REL_TIE``; tau = ``TOL`` on [0, 1] scales); intervals are the figures' family
bootstrap, reused from ``arr_review8_judges``.

The 540 Increase pairs are split by what the step does to the gold graphs:

* *violation* increases (CONFLICT, and the SIGN steps 0->1 and 0->2): the gold violation cost
  C(x*) falls -- a conflict is removed;
* *support* increases (CHAIN, and the SIGN step 1->2): C(x*) is unchanged and only support is
  added, which the consistency limit Lambda_inf does not credit by design.

The script checks that this type split coincides with the gold C(x*) change on every pair.

Rows: on every arm (gold + all mined arms) LCS, Lambda_0 (clause evidence), Lambda_inf (= U - C(x*);
CS = exp(Lambda_inf) is its [0, 1] reading), the negated violation cost -C(x*), the unweighted
conflict count (minus the number of conflicts), the signed count and the signed weight sum;
plus every single-response baseline and judge of ``arr_review8_judges.score_sources`` and the
pairwise control.

    .venv/bin/python scripts/arr_review9_consistency.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_review8_family as F  # noqa: E402
import arr_review8_judges as J  # noqa: E402
from fact_reasoner.lcs.variants import ces_from_l0  # noqa: E402

E = J.E
A = F.A
OUT = os.path.join(REPO, "results", "arr2027_review9", "consistency")
MACROS = os.path.join(REPO, "docs", "arr2027", "coherence", "numbers_r9_consistency.tex")
PREFIX = "rq"

ARM_TAG = {"gold": "Gold", **{a: v[0] for a, v in E.MINED.items()}}
READ = {  # key -> (tag, label, unit?)
    "lcs": ("Lcs", "LCS", True),
    "L0": ("Cl", "clause evidence", False),
    "Linf": ("Cs", "consistency score CS = exp(Lambda_inf)", True),
    "negcost": ("Cost", "minus the violation cost C(x*)", False),
    "ccount": ("Ccount", "conflict count (minus the number of conflicts)", False),
    "count": ("Count", "signed count", False),
    "wsum": ("Wsum", "signed weight sum", False),
}
#: Readings that are not on [0, 1] but still get the tau columns. Clause evidence is reported as
#: CES = sigma(Lambda_0) (Def. def:ces): signs and ties are decided on Lambda_0, tau = TOL on CES.
TOL_ON_CES = {"L0"}


def is_viol_step(r):
    return r["type"] == "CONFLICT" or (r["type"] == "SIGN" and tuple(r["pair"]) in ((0, 1), (0, 2)))


def is_supp_step(r):
    return r["type"] == "CHAIN" or (r["type"] == "SIGN" and tuple(r["pair"]) == (1, 2))


def arm_scores(items, rels_by_item):
    out = {}
    for iid, rels in rels_by_item.items():
        it = items[iid]
        atoms = sorted(it["atoms"], key=lambda a: a["pos"])
        n = len(atoms)
        xv = np.array([1 if a["factual"] else 0 for a in atoms])
        tup = [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
               for r in rels]
        fam, U, C, _ = F.family(n, tup, xv, alphas=(0.0, 1.0, math.inf))
        nconf = sum(not A.is_support(r, xv) for r in tup)
        out[iid] = {"lcs": A.lcs_flat(fam[1.0], n), "L0": fam[0.0], "Linf": fam[math.inf],
                    "cs": math.exp(fam[math.inf]), "negcost": -C, "U": U, "C": C,
                    "ccount": -float(nconf), "nconf": nconf,
                    "count": float(sum(1 if A.is_support(r, xv) else -1 for r in tup)),
                    "wsum": float(sum(r[3] * (1 if A.is_support(r, xv) else -1) for r in tup))}
    return out


def split_metrics(rows, tol):
    inv = [r for r in rows if r["type"] in E.INVARIANCE]
    viol = [r for r in rows if is_viol_step(r)]
    supp = [r for r in rows if is_supp_step(r)]
    allr = [r for r in rows if r["type"] in E.INCREASE]
    mv = J.metrics(viol + inv, tol)
    ms = J.metrics(supp + inv, tol)
    ma = J.metrics(allr + inv, tol)
    return {"viol": mv, "supp": ms, "all": ma}


def check_split(items, ladders, gold):
    """The type split must equal the gold C(x*) change: falls on violation steps, equal on support."""
    bad = []
    for lad in ladders:
        if lad["type"] not in E.INCREASE:
            continue
        ids = lad["item_ids"]
        for i, j in ((0, 1), (1, 2), (0, 2)):
            dc = gold[ids[j]]["C"] - gold[ids[i]]["C"]
            r = {"type": lad["type"], "pair": [i, j]}
            if is_viol_step(r) and not dc < -1e-9:
                bad.append((lad["ladder_id"], i, j, dc))
            if is_supp_step(r) and abs(dc) > 1e-9:
                bad.append((lad["ladder_id"], i, j, dc))
    return bad


def pct(x):
    return f"{100 * x:.1f}"


def main() -> int:
    E.DATA, E.ROOT = J.DATA, J.ROOT
    items, _fams, ladders = E.load()
    arms = {"gold": {iid: E.gold_relations(it) for iid, it in items.items()}}
    for arm in E.MINED:
        m = E.mined_relations(arm)
        if m:
            arms[arm] = m
    res, scores, pair_rows = {}, {}, {}
    for arm, rels in arms.items():
        sc = arm_scores(items, rels)
        scores[arm] = sc
        for key, (rtag, rlab, unit) in READ.items():
            vkey = "cs" if key == "Linf" else key
            val = {i: s[vkey] for i, s in sc.items()}
            if key in TOL_ON_CES:
                tolv = {i: ces_from_l0(v) for i, v in val.items()}
                tol_fn = tolv.get
            else:
                tol_fn = (lambda i: val.get(i)) if unit else None
            rows = E.pair_rows(ladders, lambda i: val.get(i), E.REL_TIE, tol_fn, rel=True)
            res[f"arm:{arm}:{key}"] = dict(tag=ARM_TAG[arm] + rtag, label=f"{rlab}, {arm}",
                                           group="ours",
                                           metrics=split_metrics(rows, unit or key in TOL_ON_CES))
            pair_rows[f"arm:{arm}:{key}"] = rows
        u = [s["U"] for s in sc.values()]
        res[f"arm:{arm}:Linf"]["U_pos"] = int(sum(x > 1e-12 for x in u))
        res[f"arm:{arm}:Linf"]["n_items"] = len(u)
        m = res[f"arm:{arm}:Linf"]["metrics"]
        print(f"[{arm:16s}] CS viol {pct(m['viol']['rise'][0])} supp {pct(m['supp']['rise'][0])} "
              f"inv {pct(m['viol']['kept'][0])}  U>0 {res[f'arm:{arm}:Linf']['U_pos']}", flush=True)
    bad = check_split(items, ladders, scores["gold"])
    print(f"split check: {len(bad)} mismatches {bad[:5]}")
    src = J.score_sources(items, ladders)
    for name, s in src.items():
        if not (name.startswith("base:") or name.startswith("fair:") or name.startswith("e6:")
                or name.startswith("r4a:")):
            continue
        rows = J.rows_of(s, ladders)
        res[name] = dict(tag=s["tag"], label=s["label"], group=s["group"],
                         metrics=split_metrics(rows, s["unit"] is not None))
        pair_rows[name] = rows
    for name, s in J.fair_pair_rows().items():
        res[name] = dict(tag=s["tag"], label=s["label"], group=s["group"],
                         metrics=split_metrics(s["rows"], False))
        pair_rows[name] = s["rows"]
    os.makedirs(OUT, exist_ok=True)
    json.dump(pair_rows, open(os.path.join(OUT, "pair_rows.json"), "w"))
    json.dump({"split_mismatches": bad, "rows": res}, open(os.path.join(OUT, "metrics.json"), "w"),
              indent=1)
    write_macros(res, scores, ladders)
    # A readable table.
    L = ["| row | viol rise | viol fall | supp rise | kept | joint(viol,kept) | joint(all,kept) |",
         "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        m = r["metrics"]
        L.append(f"| {r['label']} | {pct(m['viol']['rise'][0])} | {pct(m['viol']['fall'][0])} | "
                 f"{pct(m['supp']['rise'][0])} | {pct(m['viol']['kept'][0])} | "
                 f"{pct(m['viol']['joint'][0])} | {pct(m['all']['joint'][0])} |")
    open(os.path.join(OUT, "metrics.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def write_macros(res, scores, ladders):
    lines = ["% Generated by scripts/arr_review9_consistency.py -- do not edit by hand.",
             "% Option A: consistency score CS = exp(Lambda_inf); LoCoBench split into violation",
             "% increases (CONFLICT, SIGN 0->1 and 0->2) and support increases (CHAIN, SIGN 1->2)."]

    def m(name, val, doc):
        lines.append(f"% {doc}")
        lines.append(f"\\newcommand{{\\{PREFIX}{name}}}{{{val}}}")

    any_row = next(iter(res.values()))["metrics"]
    m("NViol", any_row["viol"]["counts"]["inc"], "violation increases (pairs)")
    m("NSupp", any_row["supp"]["counts"]["inc"], "support increases (pairs)")
    m("NInv", any_row["viol"]["counts"]["inv"], "invariance pairs")
    for name, r in res.items():
        t, mt = r["tag"], r["metrics"]
        for grp, gt in (("viol", "Viol"), ("supp", "Supp")):
            c = mt[grp]
            m(f"{t}{gt}Rise", pct(c["rise"][0]), f"{r['label']}: rise on {grp} increases, %")
            m(f"{t}{gt}RiseLo", pct(c["rise"][1]), "  95% family-bootstrap lower")
            m(f"{t}{gt}RiseHi", pct(c["rise"][2]), "  upper")
            m(f"{t}{gt}Fall", pct(c["fall"][0]), f"{r['label']}: fall on {grp} increases, %")
            m(f"{t}{gt}Tie", pct(c["tie"][0]), f"{r['label']}: tie on {grp} increases, %")
            m(f"{t}{gt}Counts", f"{c['counts']['rise']}/{c['counts']['fall']}/{c['counts']['tie']}",
              f"{r['label']}: rise/fall/tie counts on {grp} increases")
            if "rise_tol" in c:
                m(f"{t}{gt}RiseTol", pct(c["rise_tol"][0]), f"{r['label']}: rise beyond tau on {grp}, %")
        v = mt["viol"]
        m(f"{t}Kept", pct(v["kept"][0]), f"{r['label']}: invariances kept (relative tie), %")
        m(f"{t}KeptLo", pct(v["kept"][1]), "  lower")
        m(f"{t}KeptHi", pct(v["kept"][2]), "  upper")
        if "kept_tol" in v:
            m(f"{t}KeptTol", pct(v["kept_tol"][0]), f"{r['label']}: invariances kept within tau, %")
        m(f"{t}JointViol", pct(v["joint"][0]), f"{r['label']}: mean of violation rise and kept, %")
        m(f"{t}JointViolLo", pct(v["joint"][1]), "  lower")
        m(f"{t}JointViolHi", pct(v["joint"][2]), "  upper")
        m(f"{t}JointAll", pct(mt["all"]["joint"][0]), f"{r['label']}: mean of all-increase rise and kept, %")
        m(f"{t}RiseAll", pct(mt["all"]["rise"][0]), f"{r['label']}: rise on all 540 increases, %")
        if "U_pos" in r:
            m(f"{t}UPos", r["U_pos"], f"{r['label']}: graphs with U(R) > 0")
    # The two Voyager responses (Figure 1): CS of A and B.
    import arr_coherence_eval as AC  # noqa: E402
    for tag, (n, rels, x) in voyager().items():
        fam, U, C, _ = F.family(n, rels, np.array(x), alphas=(1.0, math.inf))
        m(f"Voy{tag}Cs", f"{math.exp(fam[math.inf]):.3f}", f"Voyager {tag}: CS")
        m(f"Voy{tag}Linf", f"{fam[math.inf]:.2f}", f"Voyager {tag}: Lambda_inf (nats)")
        m(f"Voy{tag}Lcs", f"{AC.lcs_flat(fam[1.0], n):.3f}", f"Voyager {tag}: LCS (check)")
    open(MACROS, "w").write("\n".join(lines) + "\n")
    print(f"wrote {sum(l.startswith(chr(92)) for l in lines)} macros to {os.path.relpath(MACROS, REPO)}")


def voyager():
    import arr_coherence_eval as AC
    return {tag: (5, AC.VOYAGER[tag], (1, 1, 1, 0, 0)) for tag in ("A", "B")}


if __name__ == "__main__":
    raise SystemExit(main())
