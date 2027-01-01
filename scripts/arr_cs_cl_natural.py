"""CS and clause evidence on the order tests of the coherence paper (supplement, order tables). Offline.

The order tables of the supplement (tab:ext-order-matched, tab:ext-order) report LCS only. This
script adds the other two members of the family, CS = exp(Lambda_inf) (on [0, 1], tau = 0.01) and
the clause evidence score CES = sigma(Lambda_0) (Lambda_0 with flat priors; tau = 0.01 on its (0, 1)
scale, as for CS and LCS), on exactly the comparisons of scripts/ext_eval.py check1, from the saved
graphs at the all-true world, with the scorers of scripts/arr_review9_natural.py. LCS is recomputed beside them and must reproduce
results/ext/eval.json (a check on the pairing); no model calls.

* 1a  LoCoBench paragraph permutations, sentence shuffles and re-mining (original design);
* 1c  ContraDoc permutations and re-mining (original design);
* 1f  ContraDoc whole-section permutations, matched design (each text mined twice in one run);
* 1g  LoCoBench paragraph permutations, matched design.

Per member: share kept within tau (%), mean absolute change, and (matched designs) ICC(A,1) of the
two mines of each text, the 90% paired family-bootstrap interval of mean |change| under permutation
minus under re-mining, and the by-document sign test of the permutation changes. The last two use
ext_eval.order_equivalence and ext_eval.cluster_sign (its seed and draws), and their LCS values must
reproduce eval.json.

    .venv/bin/python scripts/arr_cs_cl_natural.py   # writes docs/arr2027/coherence/numbers_cs_natural.tex
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_review9_natural as N  # noqa: E402
import ext_eval as X  # noqa: E402

TOL = X.TOL
PREFIX = "orm"
MACROS = os.path.join(REPO, "docs", "arr2027", "coherence", "numbers_cs_natural.tex")
EVAL = os.path.join(REPO, "results", "ext", "eval.json")
MEMBERS = {"lcs": lambda n, R: X.lcs_at(n, R)[0], "cs": N.cs, "cl": N.cl}
TAGS = {"lcs": "Lcs", "cs": "Cs", "cl": "Cl"}
ARMS = {"graph_gpt6": "Gpt", "graph_gptoss": "Oss"}


def sc(n, R):
    return {k: f(n, R) for k, f in MEMBERS.items()}


def block(rows):
    """rows: [(orig scores, other scores)]; per member: share within TOL, mean |change|, n."""
    out = {}
    for k in MEMBERS:
        d = [abs(b[k] - a[k]) for a, b in rows]
        out[k] = {"n": len(d), "invariant": sum(v <= TOL for v in d) / len(d), "mean_abs": st.mean(d)}
    return out


def original_design():
    res = {}
    it = X.items("loco-shuffle")
    for arm in ARMS:
        recs, _ = X.records("loco-shuffle", arm)
        test_recs, _ = X.records("", arm, root=os.path.join(REPO, "results", "arr2027_slot3_test"))
        by_fam = defaultdict(dict)
        for x in it.values():
            by_fam[x["expected"]["family_id"]][x["expected"]["variant"]] = x
        perm, sent, noise = [], [], []
        for V in by_fam.values():
            o = V["orig"]
            if o["id"] not in recs:
                continue
            n = o["num_atoms"]
            so = sc(n, X.rels_of(recs[o["id"]]))
            tr = test_recs.get(o["expected"]["orig_item"])
            if tr is not None:
                noise.append((sc(n, X.rels_of(tr)), so))
            for v in ("p1", "p2", "sent"):
                x = V.get(v)
                if x is None or x["id"] not in recs:
                    continue
                (sent if v == "sent" else perm).append((so, sc(n, X.rels_of(recs[x["id"]]))))
        res[f"1a:{arm}"] = {"perm": block(perm), "sent": block(sent), "noise_floor": block(noise)}
    it = X.items("contradoc")
    for arm in ARMS:
        recs, _ = X.records("contradoc", arm)
        by = defaultdict(dict)
        for x in it.values():
            if x["expected"]["check"] in ("shuffle", "contradoc_neg") and \
                    x["expected"]["family_id"].startswith("neg-"):
                by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
        rows = []
        for V in by.values():
            o = V.get("orig")
            if not o or o["id"] not in recs or not o["expected"].get("shuffled"):
                continue
            so = sc(o["num_atoms"], X.rels_of(recs[o["id"]]))
            for v in ("p1", "p2"):
                x = V.get(v)
                if x is None or x["id"] not in recs:
                    continue
                rows.append((so, sc(x["num_atoms"], X.rels_of(recs[x["id"]]))))
        rr, _ = X.records("contradoc-rerun", arm)
        noise = []
        for V in by.values():
            o = V.get("orig")
            if o and o.get("expected", {}).get("shuffled") and o["id"] in recs and o["id"] in rr:
                noise.append((sc(o["num_atoms"], X.rels_of(recs[o["id"]])),
                              sc(o["num_atoms"], X.rels_of(rr[o["id"]]))))
        res[f"1c:{arm}"] = {"perm": block(rows), "noise_floor": block(noise)}
    return res


def matched_designs():
    res = {}
    for key, ds in (("1f", "contradoc-sections"), ("1g", "loco-matched")):
        mi = X.items(ds)
        for arm in ARMS:
            recs, _ = X.records(ds, arm)
            if not recs:
                continue
            L = defaultdict(dict)
            for iid, x in mi.items():
                if iid in recs:
                    L[x["expected"]["family_id"]][(x["expected"]["variant"], x["expected"]["repeat"])] = \
                        sc(x["num_atoms"], X.rels_of(recs[iid]))
            gnoise, gperm = [], []  # (family, first, second)
            for fam, V in L.items():
                for v in ("orig", "p1", "p2"):
                    if (v, "r1") in V and (v, "r2") in V:
                        gnoise.append((fam, V[(v, "r1")], V[(v, "r2")]))
                for v in ("p1", "p2"):
                    for rp, ro in (("r1", "r2"), ("r2", "r1")):
                        if (v, rp) in V and ("orig", ro) in V:
                            gperm.append((fam, V[("orig", ro)], V[(v, rp)]))
            noise, perm = [(a, b) for _, a, b in gnoise], [(a, b) for _, a, b in gperm]
            out = {"perm": block(perm), "noise_floor": block(noise), "icc": {}, "equivalence": {},
                   "cluster_perm": {}}
            for k in MEMBERS:
                out["icc"][k] = X.icc_a1([a[k] for a, _ in noise], [b[k] for _, b in noise])
                rows = lambda P, k=k: [{"group": f, "lcs": b[k], "lcs_orig": a[k]} for f, a, b in P]  # noqa: E731
                out["equivalence"][k] = X.order_equivalence(rows(gperm, k), rows(gnoise, k))
                out["cluster_perm"][k] = X.cluster_sign(rows(gperm, k), lambda r: r["group"],
                                                        lambda r: r["lcs"] - r["lcs_orig"])
            res[f"{key}:{arm}"] = out
    return res


def check_lcs(res):
    """LCS recomputed here must reproduce scripts/ext_eval.py check1 exactly."""
    ev = json.load(open(EVAL))["check1"]
    bad = []
    for key, r in res.items():
        if key not in ev:
            continue
        for part in ("perm", "sent", "noise_floor"):
            if part not in r:
                continue
            mine, theirs = r[part]["lcs"], ev[key][part]["lcs"]
            for f in ("n", "invariant", "mean_abs"):
                if abs(mine[f] - theirs[f]) > 1e-12:
                    bad.append((key, part, f, mine[f], theirs[f]))
        if "icc" in r:
            theirs = ev[key]["reliability"]["lcs"]["all"]
            if abs(r["icc"]["lcs"] - theirs) > 1e-12:
                bad.append((key, "icc", r["icc"]["lcs"], theirs))
        if "equivalence" in r:
            mine, theirs = r["equivalence"]["lcs"], ev[key]["equivalence"]
            got = [mine["diff"], *mine["ci90"]]
            want = [theirs["diff"], *theirs["ci90"]]
            if max(abs(x - y) for x, y in zip(got, want)) > 1e-12:
                bad.append((key, "equivalence", got, want))
            mine, theirs = r["cluster_perm"]["lcs"], ev[key]["cluster_perm"]
            for f in ("clusters", "decrease", "increase", "p_sign"):
                if abs(mine[f] - theirs[f]) > 1e-12:
                    bad.append((key, "cluster_perm", f, mine[f], theirs[f]))
    assert not bad, bad
    return len(res)


def main() -> int:
    res = {**original_design(), **matched_designs()}
    print(f"LCS reproduces eval.json on {check_lcs(res)} designs")
    L = ["% Generated by scripts/arr_cs_cl_natural.py -- do not edit by hand.",
         "% CS and clause evidence on the order tests (as ext_eval.py check1; all-true world, tau = 0.01)."]

    def m(name, val, doc):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        L.append(f"% {doc}")
        L.append(f"\\newcommand{{\\{PREFIX}{name}}}{{{val}}}")

    def pct(x):
        return f"{100 * x:.0f}"

    def num(x):
        return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"

    def f3(v):  # as ext_eval.py (extLmEqLoGpt, ...)
        return f"\\ensuremath{{{v:+.3f}}}"

    def pval(p):  # as ext_eval.py
        if p < 1e-3:
            return f"\\ensuremath{{10^{{{int(math.floor(math.log10(p))) + 1}}}}}"
        return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"

    for key, kt in (("1a", "Loco"), ("1c", "Cd"), ("1f", "Sec"), ("1g", "Lm")):
        for arm, at in ARMS.items():
            r = res.get(f"{key}:{arm}")
            if not r:
                continue
            for k in ("cs", "cl"):
                t = TAGS[k]
                for part, pt in (("perm", "Perm"), ("sent", "Sent"), ("noise_floor", "Noise")):
                    if part in r:
                        m(f"{kt}{pt}Inv{t}{at}", pct(r[part][k]["invariant"]),
                          f"{key}:{arm} {part} {k}: share within tau, %")
                        m(f"{kt}{pt}Mean{t}{at}", num(r[part][k]["mean_abs"]),
                          f"{key}:{arm} {part} {k}: mean |change|")
                if "icc" in r:
                    v = r["icc"][k]
                    m(f"{kt}Icc{t}{at}", "--" if math.isnan(v) else f"{v:.2f}",
                      f"{key}:{arm} {k}: ICC(A,1) of the two mines")
                if "equivalence" in r:
                    e, c = r["equivalence"][k], r["cluster_perm"][k]
                    m(f"{kt}EqDiff{t}{at}", f3(e["diff"]), f"{key}:{arm} {k}: mean |change|, perm minus re-mining")
                    m(f"{kt}EqLo{t}{at}", f3(e["ci90"][0]), f"{key}:{arm} {k}: its 90% paired bootstrap, low")
                    m(f"{kt}EqHi{t}{at}", f3(e["ci90"][1]), f"{key}:{arm} {k}: its 90% paired bootstrap, high")
                    m(f"{kt}DocPermDec{t}{at}", c["decrease"], f"{key}:{arm} {k}: documents whose mean perm change falls")
                    m(f"{kt}DocPermInc{t}{at}", c["increase"], f"{key}:{arm} {k}: documents whose mean perm change rises")
                    m(f"{kt}DocPermP{t}{at}", pval(c["p_sign"]), f"{key}:{arm} {k}: their two-sided sign test")
    names = [l.split("}")[0].split("{\\")[1] for l in L if l.startswith("\\newcommand")]
    assert len(names) == len(set(names))
    others = set()
    for p in glob.glob(os.path.join(REPO, "docs", "arr2027", "**", "*.tex"), recursive=True):
        if os.path.abspath(p) != os.path.abspath(MACROS):
            others |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(p, errors="ignore").read()))
    assert not set(names) & others, set(names) & others
    open(MACROS, "w").write("\n".join(L) + "\n")
    os.makedirs(os.path.join(REPO, "results", "ext"), exist_ok=True)
    json.dump(res, open(os.path.join(REPO, "results", "ext", "cs_cl_order.json"), "w"), indent=1)
    print(f"wrote {len(names)} macros to {MACROS}")
    for key, r in res.items():
        for part in ("perm", "sent", "noise_floor"):
            if part in r:
                print(key, part, {k: (round(100 * v["invariant"]), round(v["mean_abs"], 3)) for k, v in r[part].items()})
        if "icc" in r:
            print(key, "icc", {k: round(v, 2) for k, v in r["icc"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
