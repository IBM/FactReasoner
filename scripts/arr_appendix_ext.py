"""Numbers for the coherence paper's natural-text appendix (App. "Natural Text in Detail"). Offline.

Writes the macros with prefix \\ae (no digits in names) and a small JSON of counts that
scripts/ext_figures.py draws in Figure fig:external (a).

* Contradiction tables (ContraDoc insertion pairs, ChatProtect pairs): falls / rises of LCS, the
  independent evidence, the clause evidence and the signed weight sum, every claim true, on all,
  found and missed contradictions and on ChatProtect's consistent control (and CS = exp(Lambda_inf),
  added later with macros ...Cs..., computed with scripts/arr_review9_natural.py), with exact ties
  (1e-9) and at tau = 0.01 on each score's own scale; cluster rows (each source document or topic
  counted once); both graph miners. G-Eval on ContraDoc.
* The verdict world on ChatProtect: the two populations (pairs with a recorded false side; pairs
  labelled both factual) and the signs of the contradictions found in each.
* Order: median claims of the ContraDoc and LoCoBench documents that were permuted.
* ASAP 2.0: the reweighted (inverse-probability) partial correlations for every row of the
  correlation table, the LCS - signed-sum difference of partial correlations, and the variants
  with length and the G-Eval judge removed.
* ExpertQA: the pool before and after the locating filter, and its labels.
* Data table: item counts per dataset.

    .venv/bin/python scripts/arr_appendix_ext.py \\
        --macros docs/arr2027/coherence/numbers_appext.tex --json results/ext/appendix_ext.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_review7 as R7  # noqa: E402
from fact_reasoner.lcs.variants import ces_from_l0  # noqa: E402
import arr_review9_natural as N  # noqa: E402  (CS = exp(Lambda_inf), as Sec. 3.2)
import asap_lcs as AS  # noqa: E402
import ext_eval as X  # noqa: E402
from fact_reasoner.exteval.adapters import EQA_FALSE, EQA_TRUE  # noqa: E402

TIE, TAU = 1e-9, 0.01
CONF = {"contradiction", "exclusive"}
ARMS = {"graph_gpt6": "Gpt", "graph_gptoss": "Oss"}
SCORES = {"lcs": "Lcs", "indep": "Indep", "lin": "Lin", "wsum": "Wsum", "cs": "Cs"}
DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def pval(p):
    """As scripts/ext_eval.py: a power of ten is an upper bound (read "p < ...")."""
    if p < 1e-3:
        return f"\\ensuremath{{10^{{{int(math.floor(math.log10(p))) + 1}}}}}"
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def f2(x):
    """A signed value in math mode; a value that rounds to zero is printed without a sign."""
    v = f"{x:+.2f}"
    return "\\ensuremath{0.00}" if v in ("+0.00", "-0.00") else f"\\ensuremath{{{v}}}"


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def scores(n, R):
    lin = X.lin_sum(n, R)
    return {"lcs": X.lcs_at(n, R)[0], "indep": X.indep_sum(n, R), "lin": lin, "ces": ces_from_l0(lin),
            "wsum": X.signed_sum(n, R), "cs": N.cs(n, R)}


def tau_key(k, tt):
    """Clause evidence: exact ties on Lambda_0, tau on CES = sigma(Lambda_0) (Def. def:ces)."""
    return "ces" if (k == "lin" and tt == "Tau") else k


def split(rows, k, tie):
    d = sum(r["b"][k] < r["a"][k] - tie for r in rows)
    i = sum(r["b"][k] > r["a"][k] + tie for r in rows)
    return d, i, X.sign_test(d, i)


def cluster(rows, k, tie, key):
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r["b"][k] - r["a"][k])
    means = [st.mean(v) for v in by.values()]
    d, i = sum(m < -tie for m in means), sum(m > tie for m in means)
    return d, i, X.sign_test(d, i), len(means)


def cell(d, i, p):
    return f"{d}\\,/\\,{i}" + ("$^{*}$" if p < 0.05 else "")


def contradiction_tables(M, J):
    """ContraDoc insertion pairs and ChatProtect pairs, every claim true."""
    cd_items = X.items("contradoc")
    cp_items = X.items("chatprotect")
    gev = X.baselines("contradoc").get("judge_geval@gpt-6-sol", {})
    for arm, at in ARMS.items():
        groups = {}
        # ContraDoc
        recs, _ = X.records("contradoc", arm)
        by = defaultdict(dict)
        for x in cd_items.values():
            if x["expected"]["check"] == "contradoc":
                by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
        rows = []
        for fam, V in by.items():
            a, b = V.get("a"), V.get("b")
            if not a or not b or a["id"] not in recs or b["id"] not in recs:
                continue
            evi = {int(e[1:]) for e in b["expected"]["evidence_atoms"]}
            rb, ra = X.rels_of(recs[b["id"]]), X.rels_of(recs[a["id"]])
            found = any(r[2] in CONF and (r[0] in evi or r[1] in evi) for r in rb)
            row = {"a": scores(a["num_atoms"], ra), "b": scores(b["num_atoms"], rb), "found": found,
                   "cl": fam.split("_")[0]}
            if a["id"] in gev and b["id"] in gev:
                row["a"]["geval"], row["b"]["geval"] = gev[a["id"]], gev[b["id"]]
            rows.append(row)
        groups["Cd"] = {"All": rows, "Found": [r for r in rows if r["found"]],
                        "Missed": [r for r in rows if not r["found"]]}
        # ChatProtect
        recs, _ = X.records("chatprotect", arm)
        by = defaultdict(dict)
        for x in cp_items.values():
            by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
        rows, vw = [], []
        for V in by.values():
            d0, d1 = V.get("d0"), V.get("d1")
            if not d0 or not d1 or d0["id"] not in recs or d1["id"] not in recs:
                continue
            s, s2 = int(d1["expected"]["s_atom"][1:]), int(d1["expected"]["s2_atom"][1:])
            R1, R0 = X.rels_of(recs[d1["id"]]), X.rels_of(recs[d0["id"]])
            between = [r for r in R1 if r[2] in CONF and {r[0], r[1]} == {s, s2}]
            row = {"a": scores(d0["num_atoms"], R0), "b": scores(d1["num_atoms"], R1),
                   "found": bool(between), "strong": d1["expected"]["label"] == "strong",
                   "cl": d1["expected"].get("target"), "nf": d1["expected"].get("nonfactual")}
            rows.append(row)
            if row["nf"] in ("none", "1", "2", "both"):
                xs, xs2 = {"none": (1, 1), "1": (0, 1), "2": (1, 0), "both": (0, 0)}[row["nf"]]
                x = [1] * d1["num_atoms"]
                x[s], x[s2] = xs, xs2
                sup = sum((x[r[0]], x[r[1]]) not in X.VIOLATED[r[2]] for r in between)
                vw.append({"nf": row["nf"], "found": bool(between), "sup": sup, "con": len(between) - sup})
        S = [r for r in rows if r["strong"]]
        groups["Cp"] = {"All": S, "Found": [r for r in S if r["found"]],
                        "Missed": [r for r in S if not r["found"]],
                        "Ctl": [r for r in rows if not r["strong"]]}
        # cells
        for ds, G in groups.items():
            for g, R in G.items():
                M[f"ae{ds}{g}N{at}"] = len(R)
                for k, kt in SCORES.items():
                    for tie, tt in ((TIE, "Ex"), (TAU, "Tau")):
                        d, i, p = split(R, tau_key(k, tt), tie)
                        base = f"ae{ds}{g}{kt}{tt}"
                        M[f"{base}Dec{at}"], M[f"{base}Inc{at}"] = d, i
                        M[f"{base}P{at}"] = pval(p)
                        M[f"{base}{at}"] = cell(d, i, p)
                        J[f"{ds}:{g}:{k}:{tt}:{arm}"] = {"n": len(R), "dec": d, "inc": i, "tie": len(R) - d - i, "p": p}
            for g in [g for g in ("All", "Ctl") if g in G]:
                for k, kt in SCORES.items():
                    for tie, tt in ((TIE, "Ex"), (TAU, "Tau")):
                        d, i, p, n = cluster(G[g], tau_key(k, tt), tie, "cl")
                        base = f"ae{ds}Cl{g}{kt}{tt}"
                        M[f"{base}Dec{at}"], M[f"{base}Inc{at}"] = d, i
                        M[f"{base}P{at}"] = pval(p)
                        M[f"{base}{at}"] = cell(d, i, p)
                        M[f"ae{ds}Cl{g}N{at}"] = n
        if arm == "graph_gpt6":
            R = [r for r in groups["Cd"]["All"] if "geval" in r["a"]]
            M["aeCdGevalN"] = len(R)
            for tie, tt in ((TIE, "Ex"), (TAU, "Tau")):
                d, i, p = split(R, "geval", tie)
                M[f"aeCdAllGeval{tt}Dec"], M[f"aeCdAllGeval{tt}Inc"] = d, i
                M[f"aeCdAllGeval{tt}"] = cell(d, i, p)
        # ChatProtect at the verdict world: the two populations
        F = [r for r in vw if r["nf"] != "none"]
        B = [r for r in vw if r["nf"] == "none"]
        M[f"aeCpVwFalseN{at}"] = len(F)
        M[f"aeCpVwFalseFoundN{at}"] = sum(r["found"] for r in F)
        M[f"aeCpVwFalseSup{at}"] = sum(r["sup"] for r in F)
        M[f"aeCpVwFalseCon{at}"] = sum(r["con"] for r in F)
        M[f"aeCpVwBothTrueN{at}"] = len(B)
        M[f"aeCpVwBothTrueFoundN{at}"] = sum(r["found"] for r in B)
        M[f"aeCpVwBothTrueSup{at}"] = sum(r["sup"] for r in B)
        M[f"aeCpVwBothTrueCon{at}"] = sum(r["con"] for r in B)
        M[f"aeCpVwUnk{at}"] = sum(1 for r in rows if r["nf"] == "unk")


def order(M):
    cd = X.items("contradoc")
    perm = [x for x in cd.values() if x["expected"]["check"] == "shuffle" and x["expected"]["variant"] == "p1"]
    clean = [x for x in cd.values() if x["expected"]["check"] == "contradoc_neg"]
    M["aeCdPermDocs"] = len(perm)
    M["aeCdPermWiki"] = sum(x["expected"].get("doc_type") == "wiki" for x in perm)
    M["aeCdPermClaimsMedian"] = f"{st.median(x['num_atoms'] for x in perm):g}"
    M["aeCdCleanClaimsMedian"] = f"{st.median(x['num_atoms'] for x in clean):g}"
    sec = X.items("contradoc-sections")
    o = [x for x in sec.values() if x["expected"]["variant"] == "orig" and x["expected"]["repeat"] == "r1"]
    M["aeSecDocs"] = len(o)
    M["aeSecClaimsMedian"] = f"{st.median(x['num_atoms'] for x in o):g}"
    lo = X.items("loco-shuffle")
    o = [x for x in lo.values() if x["expected"]["variant"] == "orig"]
    M["aeLocoPermDocs"] = len(o)
    M["aeLocoClaimsMedian"] = f"{st.median(x['num_atoms'] for x in o):g}"


def data_table(M):
    n = lambda ds: len(X.items(ds))  # noqa: E731
    cd = X.items("contradoc")
    c = Counter((x["expected"]["check"], x["expected"]["variant"]) for x in cd.values())
    M["aeLocoItems"] = n("loco-shuffle")
    M["aeLocoFamilies"] = M.get("aeLocoPermDocs", 0)
    M["aeCdItems"] = thousands(len(cd))
    M["aeCdContradicted"] = c[("contradoc", "b")]
    M["aeCdInsert"] = c[("contradoc", "a")]
    M["aeCdReplace"] = c[("contradoc", "b")] - c[("contradoc", "a")]
    M["aeCdClean"] = c[("contradoc_neg", "orig")]
    M["aeCdPermItems"] = c[("shuffle", "p1")] + c[("shuffle", "p2")]
    M["aeSeItems"] = thousands(n("summeval"))
    cp = X.items("chatprotect")
    M["aeCpItems"] = thousands(len(cp))
    M["aeCpPairs"] = len({x["expected"]["family_id"] for x in cp.values()})
    M["aeCpTopics"] = len({x["expected"].get("target") for x in cp.values()})
    qt = X.items("qt30")
    M["aeQtItems"] = n("qt30")
    M["aeQtMin"] = min(x["num_atoms"] for x in qt.values())
    M["aeQtMax"] = max(x["num_atoms"] for x in qt.values())


def summeval(M):
    """Between and within summarizers: the mean number of restatements per system against its
    mean rated coherence (Spearman over systems), and the sign of LCS's correlation with rated
    coherence within each system (summaries with a relation)."""
    it = X.items("summeval")
    recs, _ = X.records("summeval", "graph_gpt6")
    by = defaultdict(list)
    for iid, x in it.items():
        if iid not in recs:
            continue
        R = X.rels_of(recs[iid])
        by[x["expected"].get("model_id")].append(
            {"eqv": sum(r[2] == "equivalence" for r in R), "coh": x["expected"]["expert"]["coherence"],
             "lcs": X.lcs_at(x["num_atoms"], R)[0], "empty": not R})
    sy = sorted(by)
    M["aeSeSentMedian"] = f"{st.median(x['num_atoms'] for x in it.values()):g}"
    M["aeSeSystems"] = len(sy)
    M["aeSeBetweenRestateRho"] = f2(X.spearman([st.mean(r["eqv"] for r in by[s]) for s in sy],
                                               [st.mean(r["coh"] for r in by[s]) for s in sy]))
    signs = []
    for s in sy:
        NE = [r for r in by[s] if not r["empty"]]
        signs.append(X.spearman([r["lcs"] for r in NE], [r["coh"] for r in NE]))
    M["aeSePerSysNeg"] = sum(v < 0 for v in signs)
    M["aeSePerSysPos"] = sum(v > 0 for v in signs)


def expertqa(M):
    it = X.items("expertqa")
    M["aeEqaN"] = len(it)
    M["aeEqaFields"] = len({x["expected"].get("field") for x in it.values()})
    k = [x["num_atoms"] for x in it.values()]
    M["aeEqaClaimsMin"], M["aeEqaClaimsMax"] = min(k), max(k)
    M["aeEqaClaimsMedian"] = f"{st.median(k):g}"
    M["aeEqaClaims"] = thousands(sum(k))
    lab = Counter(l for x in it.values() for l in x["expected"]["labels"])
    M["aeEqaLabTrue"] = sum(lab[l] for l in EQA_TRUE)
    M["aeEqaLabFalse"] = sum(lab[l] for l in EQA_FALSE)
    M["aeEqaLabUnsure"] = lab["Unsure"]
    M["aeEqaLabNone"] = lab[None]
    raw = os.path.join(REPO, "data", "ext", "expertqa", "raw", "r2_compiled_anon.jsonl")
    if os.path.exists(raw):  # the pool before the locating filter (adapters.expertqa)
        pool = 0
        for line in open(raw):
            if not line.strip():
                continue
            for a in json.loads(line)["answers"].values():
                cl = a.get("claims") or []
                if (len((a.get("answer_string") or "").split()) >= 150 and len(cl) >= 6
                        and any(c.get("correctness") in EQA_FALSE for c in cl)):
                    pool += 1
        M["aeEqaPool"] = pool
        M["aeEqaDropped"] = pool - len(it)


def asap(M, JS):
    rows = AS.score_rows("120", "graph_gpt6")
    pop = {1: 220, 2: 1253, 3: 1905, 4: 1120, 5: 305, 6: 80}  # as scripts/arr_review7.py
    M["aeAsapPop"] = thousands(sum(pop.values()))
    for s, v in pop.items():
        M[f"aeAsapPop{DIGITS[s]}"] = thousands(v)
    M["aeAsapPopShareFourUp"] = f"{100 * (pop[4] + pop[5] + pop[6]) / sum(pop.values()):.0f}"
    per = Counter(r["score"] for r in rows)
    J, J100 = "judge_geval@gpt-6-sol", "judge_rubric100@gpt-6-sol"
    b = lambda name: (lambda r: r.get("baselines", {}).get(name))  # noqa: E731
    metrics = {"Claims": lambda r: r["claims"], "Relations": lambda r: r["relations"],
               "Connectives": lambda r: r["connectives"],
               "LcsAsserted": lambda r: r["asserted"]["lcs"], "LcsSource": lambda r: r["source"]["lcs"],
               "LcsStrict": lambda r: r["strict"]["lcs"],
               "IndepAsserted": lambda r: r["asserted"]["indep"], "LinAsserted": lambda r: r["asserted"]["lin"],
               "WsumAsserted": lambda r: r["asserted"]["wsum"],
               "LpcAsserted": lambda r: r["asserted"]["lambda"] / r["claims"],
               "LambdaAsserted": lambda r: r["asserted"]["lambda"],
               "ConflictsAsserted": lambda r: r["asserted"]["conflicts"],
               "ConflictsStrict": lambda r: r["strict"]["conflicts"],
               "DiscourseRc": b("discourse_rc"), "DiscourseLc": b("discourse_lc"),
               "DiscourseEntityGraph": b("discourse_entity_graph"), "Geval": b(J)}
    for k, f in metrics.items():
        R = [r for r in rows if f(r) is not None]
        w = np.array([pop[r["score"]] / per[r["score"]] for r in R])
        v = [f(r) for r in R]
        if len(set(v)) < 2:
            M[f"aeAsapIpw{k}"] = "--"
            continue
        M[f"aeAsapIpw{k}"] = f2(R7.wpartial(v, [r['score'] for r in R], [[r['words'] for r in R]], w))
    sc = lambda S: [r["score"] for r in S]  # noqa: E731
    W = lambda S: [r["words"] for r in S]  # noqa: E731
    par = lambda S, f: AS.partial_spearman([f(r) for r in S], sc(S), W(S))  # noqa: E731
    lcs, ws = metrics["LcsAsserted"], metrics["WsumAsserted"]
    for other, tag in ((ws, "Wsum"), (metrics["LinAsserted"], "Lin"), (metrics["IndepAsserted"], "Indep")):
        dif = lambda S, o=other: par(S, lcs) - par(S, o)  # noqa: E731
        lo, hi = AS.boot_ci(dif, rows)
        M[f"aeAsapDiff{tag}"] = f2(dif(rows))
        M[f"aeAsapDiff{tag}Lo"], M[f"aeAsapDiff{tag}Hi"] = f2(lo), f2(hi)
    # Variants with length and the G-Eval judge removed (the LCS rows are in asap_numbers.tex)
    RJ = [r for r in rows if J in r.get("baselines", {})]
    ctl = lambda S: [W(S), [r["baselines"][J] for r in S]]  # noqa: E731
    for k in ("IndepAsserted", "LinAsserted", "WsumAsserted", "LcsAsserted"):
        f = metrics[k]
        v = AS.partial_spearman([f(r) for r in RJ], sc(RJ), ctl(RJ))
        lo, hi = AS.boot_ci(lambda S, f=f: AS.partial_spearman([f(r) for r in S], sc(S), ctl(S)), RJ)
        M[f"aeAsapPwj{k}"] = f2(v)
        M[f"aeAsapPwj{k}Lo"], M[f"aeAsapPwj{k}Hi"] = f2(lo), f2(hi)
    # rho of the variants and of Lambda with the score, for "the same correlations" checks
    for k in ("LambdaAsserted", "LcsAsserted"):
        f = metrics[k]
        M[f"aeAsapRho{k}"] = f2(AS.spearman([f(r) for r in rows], sc(rows)))
        M[f"aeAsapPar{k}"] = f2(par(rows, f))
    # The six-point rubric grader's compressed scale (three runs averaged)
    rub = [b("judge_rubric@gpt-6-sol")(r) for r in rows if b("judge_rubric@gpt-6-sol")(r) is not None]
    JS["asap_rubric_values"] = sorted(Counter(round(v, 3) for v in rub).items())
    M["aeAsapRubricMax"] = f"{max(rub):g}"
    M["aeAsapRubricFour"] = sum(abs(v - 4) < 1e-9 for v in rub)
    M["aeAsapRubricN"] = len(rub)
    del J100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    M, J = {"aeTau": TAU}, {}
    contradiction_tables(M, J)
    order(M)
    data_table(M)
    summeval(M)
    expertqa(M)
    asap(M, J)
    for k, v in M.items():
        print(k, v)
    if args.macros:
        with open(args.macros, "w") as f:
            f.write("% Generated by scripts/arr_appendix_ext.py -- do not edit by hand.\n")
            for k, v in M.items():
                assert not any(c.isdigit() for c in k), k
                f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
        print(f"wrote {args.macros}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(J, f, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
