"""Review 10, items 10 and 12: the consistency score CS in the human-study agreement tables.

No model calls; only aggregates are written (no item-level answer).

* ``gold``   Agreement with the item majorities on the gold graphs (Block A confirmatory types
             and Block A0), strict rule, for LCS, clause evidence, Lambda_inf (CS), precision and
             the pairwise judge: all annotators of the registered view, and without the registered
             annotators whose Block A answers are mostly "about equal" (annotators 3 and 4 once all
             five exports are in). Uses ``arr_review8_stats.human`` with ``drop``.
* ``mined``  Agreement on the GPT-6 graph mines (the registered analysis scores LCS, clause
             evidence and the signed sum there): adds Lambda_inf, and checks LCS against the
             registered values.

    .venv/bin/python scripts/arr_review10_human.py

Writes ``results/arr2027_review10/human.json`` and ``docs/arr2027/coherence/numbers_r10_human.tex``
(prefix ``\\rh``).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import arr_review8_family as F  # noqa: E402
import arr_review8_stats as S  # noqa: E402
import coherence_study_analyze as A  # noqa: E402

B = A.B
X = A.X
OUT = ROOT / "results/arr2027_review10"
MACROS = ROOT / "docs/arr2027/coherence/numbers_r10_human.tex"
HYP = {"repetition": "H1", "premise": "H2", "padding": "H3", "sign_derive": "H4", "selfcon": "H5"}
A0 = [t for t, _ in B.TYPES_A0]
CAMEL = {"repetition": "Repetition", "premise": "Premise", "padding": "Padding",
         "sign_derive": "SignDerive", "selfcon": "Selfcon", "nonseq": "Nonseq"}
# Block A types whose edit adds or restates a support between claims, without a violation (Sec. 3.4).
SUPP = ("padding", "chain", "valid", "nonseq", "ff_derive")
METHODS = {"lcs": "Lcs", "lin": "Lin", "laminf": "Linf", "precision": "Prec", "judge": "Judge"}


def view():
    key = A.load_key()
    E = A.read_all(str(os.path.join(B.OUT, "exports")), key["annotators"])
    fails = A.attention_fails(key, E)
    excluded = {a for a, (f, n) in fails.items() if f > 2}
    Ep, _ = A.registered_view(key, E, excluded)
    who = [a for a in key["annotators"] if a not in excluded]
    return key, E, Ep, who


def tie_share(key, Ep, a):
    """Share of an annotator's Block A answers that are "about equal" (identifies annotators)."""
    jud = A.judgments(key, Ep, "blockA", [a])
    vals = [v for t in jud for v in jud[t].values() if key["blockA"][t]["type"] != "attention"]
    return 100 * sum(v == "tie" for v in vals) / len(vals) if vals else float("nan")


def gold(drop):
    out = {}
    for label, d in (("all", ()), ("drop34", drop)):
        with contextlib.redirect_stdout(io.StringIO()):
            res, _ = S.human(drop=d)
        out[label] = {k: {m: r["strict"].get(m) for m in METHODS}
                      | {"items": r["items"], "with_majority": r["with_majority"]}
                      for k, r in res["types"].items()}
        hyp = [f"blockA:{t}" for t in HYP]
        out[label]["mean_hyp"] = {m: float(np.mean([out[label][k][m] for k in hyp])) for m in METHODS}
        sup = [f"blockA:{t}" for t in SUPP]
        out[label]["mean_supp"] = {m: float(np.mean([out[label][k][m] for k in sup])) for m in METHODS}
    return out


def mined_cs():
    """Lambda_inf on the GPT-6 graph mines of the study items, at the verdict world."""
    its = X.items("coh-blocka")
    recs, _ = X.records("coh-blocka", "graph_gpt6")
    out = {}
    for iid, it in its.items():
        if iid not in recs:
            continue
        n = it["num_atoms"]
        r = X.rels_of(recs[iid])
        x = np.array([1 if a["factual"] else 0 for a in sorted(it["atoms"], key=lambda a: a["pos"])])
        fam = F.family(n, r, x, alphas=(F.INF,))[0] if r else {F.INF: 0.0}
        out[iid] = {"laminf": fam[F.INF], "lcs": X.lcs_at(n, r, list(x))[0]}
    return out


def mined(key, Ep, who):
    scores = mined_cs()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        A.cmd_analyze(argparse.Namespace(exports=os.path.join(B.OUT, "exports"), macros=None))
    R = json.loads(buf.getvalue())
    out, worst = {}, 0.0
    for blk, types in (("blockA", B.TYPE_NAMES), ("blockA0", A0)):
        jud = A.judgments(key, Ep, blk, who)
        for typ in types:
            if typ == "attention":
                continue
            agree = {"lcs": [], "laminf": []}
            for t, v in key[blk].items():
                if v["type"] != typ or not jud.get(t):
                    continue
                mj = A.majority(list(jud[t].values()))
                ma, mb = scores.get(v["mined_items"]["A"]), scores.get(v["mined_items"]["B"])
                if mj is None or not ma or not mb:
                    continue
                for m in agree:
                    agree[m].append(A.agreement(B.prefers(ma[m], mb[m], v["A"], v["B"]), mj))
            if not agree["lcs"]:
                continue
            row = {m: float(np.mean(x)) for m, x in agree.items()}
            ref = R[blk].get(typ, {}).get("agree", {}).get("lcs_mined")
            if ref is not None:
                worst = max(worst, abs(ref - row["lcs"]))
            out[f"{blk}:{typ}"] = row
    assert worst < 1e-12, f"mined LCS agreement differs from the registered analysis ({worst})"
    return out


def predictions(key):
    """Per edit type: on how many items CS (Lambda_inf) prefers the version LCS prefers, ties, or
    prefers the other one (gold graphs, strict rule). Fig. 7 orients every share to LCS."""
    graphs, _ = S._rebuild_graphs(key)
    out = {}
    for blk in ("blockA", "blockA0"):
        for t, v in key[blk].items():
            if v["type"] == "attention" or (blk, t) not in graphs:
                continue
            sa = S._version_scores(*graphs[(blk, t)]["A"])
            sb = S._version_scores(*graphs[(blk, t)]["B"])
            pl = S._pref(sa["lcs"], sb["lcs"], v["A"], v["B"])
            pc = S._pref(sa["laminf"], sb["laminf"], v["A"], v["B"])
            c = out.setdefault(f"{blk}:{v['type']}", Counter())
            c["tie" if pc == "tie" else "same" if pc == pl else "opposite"] += 1
    return {k: dict(c) for k, c in out.items()}


def main():
    key, E, Ep, who = view()
    # The QC table (tab_supp_human_qc.tex) numbers the annotators with exports in folder order.
    order = [a for a in sorted(a for a in E if any(E[a][b] for b in A.BLOCKS)) if a in who]
    ties = {f"R{i + 1}": tie_share(key, Ep, a) for i, a in enumerate(order)}
    # Left out of every majority: registered annotators answering "about equal" on most Block A pairs.
    drop = tuple(a for i, a in enumerate(order) if a in key["registered"] and ties[f"R{i + 1}"] > 50)
    assert len(drop) == 2, drop  # the macros below are named NoThreeFour
    data = {"block_a_about_equal_pct": ties, "dropped": [f"R{order.index(a) + 1}" for a in drop],
            "gold": gold(drop), "mined": mined(key, Ep, who), "cs_predicts": predictions(key)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "human.json").write_text(json.dumps(data, indent=1, default=float) + "\n")

    def pct(v):
        return "--" if v is None or v != v else f"{100 * v:.0f}"

    lines = ["% Generated by scripts/arr_review10_human.py -- do not edit by hand.",
             "% Human-study agreement (%) with the item majorities, strict rule; exploratory."]
    for label, tag in (("all", ""), ("drop34", "NoThreeFour")):
        g = data["gold"][label]
        for m, mt in METHODS.items():
            lines.append(rf"\newcommand{{\rh{tag}MeanHyp{mt}}}{{{pct(g['mean_hyp'][m])}}}")
            lines.append(rf"\newcommand{{\rh{tag}MeanSupp{mt}}}{{{pct(g['mean_supp'][m])}}}")
        for k, r in g.items():
            if k in ("mean_hyp", "mean_supp"):
                continue
            blk, typ = k.split(":")
            if typ not in CAMEL or (blk == "blockA" and typ not in HYP) or (blk == "blockA0" and typ not in A0):
                continue
            pre = "Naive" if blk == "blockA0" else ""
            for m, mt in METHODS.items():
                lines.append(rf"\newcommand{{\rh{tag}{pre}{CAMEL[typ]}{mt}}}{{{pct(r[m])}}}")
            lines.append(rf"\newcommand{{\rh{tag}{pre}{CAMEL[typ]}Maj}}{{{r['with_majority']}}}")
    for k, r in data["mined"].items():
        blk, typ = k.split(":")
        name = "".join(w.capitalize() for w in typ.split("_"))
        pre = "Naive" if blk == "blockA0" else ""
        lines.append(rf"\newcommand{{\rhMined{pre}{name}Linf}}{{{pct(r['laminf'])}}}")
    MACROS.write_text("\n".join(lines) + "\n")
    for k, c in sorted(data["cs_predicts"].items()):
        print("CS vs LCS", k, c)
    print("Block A about-equal share per annotator:", {k: (None if v != v else round(v)) for k, v in ties.items()})
    for label in ("all", "drop34"):
        print(label, {m: round(100 * v) for m, v in data["gold"][label]["mean_hyp"].items()})


if __name__ == "__main__":
    main()
