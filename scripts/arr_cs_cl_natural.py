"""CS and clause evidence on the order tests of the coherence paper (supplement, order tables). Offline.

The order tables of the supplement (tab:ext-order-matched, tab:ext-order) report LCS only. This
script adds the other two members of the family, CS = exp(Lambda_inf) (on [0, 1], tau = 0.01) and
the clause evidence Lambda_0 (nats, flat priors; tau = 0.01 on its own scale, as App. K), on exactly
the comparisons of scripts/ext_eval.py check1, from the saved graphs at the all-true world, with the
scorers of scripts/arr_review9_natural.py. LCS is recomputed beside them and must reproduce
results/ext/eval.json (a check on the pairing); no model calls.

* 1a  LoCoBench paragraph permutations, sentence shuffles and re-mining (original design);
* 1c  ContraDoc permutations and re-mining (original design);
* 1f  ContraDoc whole-section permutations, matched design (each text mined twice in one run);
* 1g  LoCoBench paragraph permutations, matched design.

Per member: share kept within tau (%), mean absolute change, and (matched designs) ICC(A,1) of the
two mines of each text. No resampling, so no random stream.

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
            noise, perm, pairs = [], [], []
            for V in L.values():
                for v in ("orig", "p1", "p2"):
                    if (v, "r1") in V and (v, "r2") in V:
                        noise.append((V[(v, "r1")], V[(v, "r2")]))
                for v in ("p1", "p2"):
                    for rp, ro in (("r1", "r2"), ("r2", "r1")):
                        if (v, rp) in V and ("orig", ro) in V:
                            perm.append((V[("orig", ro)], V[(v, rp)]))
            out = {"perm": block(perm), "noise_floor": block(noise), "icc": {}}
            for k in MEMBERS:
                out["icc"][k] = X.icc_a1([a[k] for a, _ in noise], [b[k] for _, b in noise])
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
