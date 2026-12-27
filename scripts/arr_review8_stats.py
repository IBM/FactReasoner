"""Statistics for the coherence paper's eighth review (plan items T1.12, T1.15, T1.16). Offline.

No model calls. Every part reads stored data and writes into ``results/arr2027_review8/stats/``
(``stats.json`` and a plain-text ``report.txt``); ``--macros`` writes the LaTeX macros (prefix
``\\rt``, letters only, one comment line per macro).

Parts:

* ``human``      T1.16. Agreement of each score with the annotator majority per item type (the
                 table of App. D), under the strict rule of the registered analysis (relative tie
                 1e-10, ``coherence_study_build.prefers``) and under a tau-tie rule, so that a
                 score can predict "about equal": LCS |dLCS| <= 0.01; the clause evidence
                 |dLambda^cl| <= 0.04 nats (tau near LCS = 1/2) and, separately, <= the item's own
                 0.01 / (L (1 - L)), L the mean LCS of the two versions; factual precision <= 0.01;
                 the pairwise judge (a net vote of 0 is its tie under both rules). Also two scores
                 on the items' gold graphs: Lambda_inf = U(R) - C(x*) (tie <= 0.04 nats) and the
                 premise-gated LCS (every support whose source claim is false at x* dropped; tie
                 <= 0.01). The gold graphs are rebuilt with the registered builder
                 (``coherence_study_build.build_block_a``, the key's seed and draw order) and
                 checked against the key's stored gold scores. Item-level data come only through
                 the analyzer's functions (``coherence_study_analyze``); nothing item-level is
                 written.
* ``accounting`` T1.16. Readings per item and type in the primary rater set (why the judgment
                 counts fall below 3 x items), substitutions, and the companion-family flags.
* ``loco``       T1.15. 95% intervals for the Figure 2 rows (``arr_slot3_figures.ROWS``) with the
                 figure's family bootstrap and with a bootstrap over question clusters (families
                 that share a verbatim question form one cluster).
* ``planned``    T1.15. The twelve natural-text tests of ``results/ext/PREREG.md``: statistic,
                 value, p (as the plan specifies, else derived and marked), Holm over the twelve
                 (missing p counted at the end, so m = 12), pass/fail per miner.
* ``dev``        T1.15. The development split (pilot) against the test split: families,
                 questions, responses and claims shared; the tie rules each experiment's code uses.
* ``claims``     T1.12. LCS depends on the claim count n where Lambda does not: the natural-text
                 headline statistics recomputed with Lambda, and max |LCS - sigmoid(Lambda)|.
* ``f1``         Extraction P/R/F1 per miner, at pair and coupling level (test split).

    .venv/bin/python scripts/arr_review8_stats.py \\
        --macros docs/arr2027/coherence/numbers_r8_stats.tex
"""

from __future__ import annotations

import argparse
import contextlib
import io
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

import arr_coherence_eval as AC  # noqa: E402

OUT = os.path.join(REPO, "results", "arr2027_review8", "stats")
TAU = 0.01  # LCS scale (the paper's tau)
TAU_NATS = 0.04  # 0.01 / (1/2 * 1/2): tau in nats near LCS = 1/2
REPORT: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    REPORT.append(s)
    print(s)


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


# =============================================================================================
# human (T1.16): tau-tie agreement
# =============================================================================================
def _rebuild_graphs(key):
    """{(block, task id): {"A": (item, rels), "B": (item, rels)}} from the registered builder."""
    import coherence_study_build as B
    with contextlib.redirect_stdout(io.StringIO()):
        B.configure(len(key["registered"]))
        rng = random.Random(key["seed"])
        t1, t2 = B.companion_families()
        exc = B.exclusive_pairs(B.TEST, B.DEV)
        spec = {t[0]: t for t in B.TYPES}
        used = set()
        pairs, _ = B.build_block_a(rng, B.TEST, [(t, spec[t][1], spec[t][2]) for t in B.DRAW_ORDER],
                                   used=used, t1=t1, t2=t2, exc=exc)
        naive, _ = B.build_block_a(rng, B.TEST, [(t, n, spec[t][2]) for t, n in B.TYPES_A0],
                                   used=used, t1=t1, t2=t2, exc=exc)
    out, checked, worst = {}, 0, 0.0
    for blk, prs in (("blockA", pairs), ("blockA0", naive)):
        idx = {(r["family_id"], r["type"]): r for r in prs}
        assert len(idx) == len(prs) == len(key[blk])
        for tid, v in key[blk].items():
            r = idx[(v["family_id"], v["type"])]
            out[(blk, tid)] = {}
            for side in "AB":
                ver = v[side]
                it = r.get("items", {}).get(ver, r["base"])
                rels = r["graphs"][ver]
                sc = B.scores(it, rels)
                for k in ("lcs_gold", "lin_gold", "wsum_gold", "precision"):
                    worst = max(worst, abs(sc[k] - v["gold_scores"][side][k]))
                out[(blk, tid)][side] = (it, rels)
            checked += 1
    assert worst < 1e-12, f"rebuilt gold graphs differ from the key ({worst})"
    return out, checked


def _version_scores(it, rels):
    """Every score of one version on its gold graph, at the verdict world, flat priors."""
    import arr_review8_family as F
    import coherence_study_build as B
    at = B.atoms_of(it)
    n = len(at)
    x = np.array([1 if a["factual"] else 0 for a in at])
    pri = np.full(n, 0.5)
    lam = AC.confirmation(pri, rels, x) if rels else 0.0
    fam, U, C, _ = F.family(n, rels, x, alphas=(F.INF,)) if rels else ({F.INF: 0.0}, 0.0, 0.0, None)
    g = F.gate(rels, x)
    lg = AC.confirmation(pri, g, x) if g else 0.0
    return {"lcs": AC.lcs_flat(lam, n), "lam": lam,
            "lin": AC.linear_evidence(pri, rels, x) if rels else 0.0,
            "precision": B.precision(it), "laminf": fam[F.INF], "U": U, "C": C,
            "gated_lcs": AC.lcs_flat(lg, n), "gated_lam": lg, "gated_drop": len(rels) - len(g),
            "n": n}


def _pref(a, b, va, vb, tol=None):
    """The version a score prefers: strict (relative 1e-10, as the registered analysis) when
    ``tol`` is None, else a tie when |a - b| <= tol."""
    if tol is None:
        t = max(1e-12, 1e-10 * max(abs(a), abs(b)))
    else:
        t = tol
    return va if a > b + t else vb if b > a + t else "tie"


#: (method key, label, score key, tau-tie tolerance; "item" = the item-specific nats tolerance)
HUMAN_METHODS = [
    ("lcs", "LCS", "lcs", TAU),
    ("lin", "clause evidence (0.04 nats)", "lin", TAU_NATS),
    ("lin_item", "clause evidence (item tau)", "lin", "item"),
    ("precision", "factual precision", "precision", TAU),
    ("judge", "pairwise judge (verdicts)", None, None),
    ("laminf", "Lambda_inf = U - C", "laminf", TAU_NATS),
    ("gated", "premise-gated LCS", "gated_lcs", TAU),
]


def human(drop=()):
    """``drop``: annotators left out of every majority (review 10 sensitivity check); the default
    is the registered view, which the cross-check against the registered analysis requires."""
    import coherence_study_analyze as A
    import coherence_study_build as B
    key = A.load_key()
    E = A.read_all(str(os.path.join(B.OUT, "exports")), key["annotators"])
    fails = A.attention_fails(key, E)
    excluded = {a for a, (f, n) in fails.items() if f > 2}
    who = [a for a in key["annotators"] if a not in excluded and a not in drop]
    Ep, n_sub = A.registered_view(key, E, excluded)
    graphs, checked = _rebuild_graphs(key)
    jv = A.judge_votes()
    # the registered analysis, for the cross-check of the strict table
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        A.cmd_analyze(argparse.Namespace(exports=os.path.join(B.OUT, "exports"), macros=None))
    R = json.loads(buf.getvalue())
    HYP = {"repetition": "H1", "premise": "H2", "padding": "H3", "selfcon": "H5",
           "sign_derive": "H4"}
    res = {"rebuilt_items": checked, "excluded": sorted(excluded), "types": {}}
    xcheck = []
    tie_counts = defaultdict(Counter)
    for blk, types in (("blockA", B.TYPE_NAMES), ("blockA0", [t for t, _ in B.TYPES_A0])):
        jud = A.judgments(key, Ep, blk, who)
        for typ in types:
            if typ == "attention":
                continue
            tids = sorted(t for t in key[blk] if key[blk][t]["type"] == typ and jud.get(t))
            if not tids:
                continue
            agree = {rule: defaultdict(list) for rule in ("strict", "tau")}
            predtie = {rule: Counter() for rule in ("strict", "tau")}
            gains = defaultdict(list)
            for t in tids:
                mj = A.majority(list(jud[t].values()))
                v = key[blk][t]
                va, vb = v["A"], v["B"]
                sa = _version_scores(*graphs[(blk, t)]["A"])
                sb = _version_scores(*graphs[(blk, t)]["B"])
                for k in ("lcs", "lin", "laminf", "gated_lcs", "lam"):
                    gains[k].append(abs(sa[k] - sb[k]))
                gains["gated_drop"].append(sa["gated_drop"] + sb["gated_drop"])
                L = (sa["lcs"] + sb["lcs"]) / 2
                item_tol = TAU / max(1e-12, L * (1 - L))
                for m, _lab, sk, tol in HUMAN_METHODS:
                    for rule in ("strict", "tau"):
                        if m == "judge":
                            if t not in jv:
                                continue
                            p = va if jv[t] > 0 else vb if jv[t] < 0 else "tie"
                        else:
                            tt = None if rule == "strict" else (item_tol if tol == "item" else tol)
                            p = _pref(sa[sk], sb[sk], va, vb, tt)
                        predtie[rule][m] += p == "tie"
                        if mj is not None:
                            agree[rule][m].append(A.agreement(p, mj))
            row = {"items": len(tids), "with_majority": sum(
                A.majority(list(jud[t].values())) is not None for t in tids),
                "hyp": HYP.get(typ) if blk == "blockA" else None,
                "median_gain": {k: float(np.median(v)) for k, v in gains.items()},
                "max_gain": {k: float(np.max(v)) for k, v in gains.items()}}
            for rule in ("strict", "tau"):
                row[rule] = {m: float(np.mean(x)) for m, x in agree[rule].items() if x}
                row[rule + "_n"] = {m: len(x) for m, x in agree[rule].items()}
                row[rule + "_predicted_ties"] = dict(predtie[rule])
            res["types"][f"{blk}:{typ}"] = row
            # cross-check against the registered analysis (strict)
            ref = R[blk].get(typ, {}).get("agree", {})
            for m, rk in (("lcs", "lcs_gold"), ("lin", "lin_gold"), ("precision", "precision"),
                          ("judge", "judge")):
                if rk in ref and m in row["strict"]:
                    xcheck.append(abs(ref[rk] - row["strict"][m]))
    res["xcheck_max_abs_diff"] = max(xcheck) if xcheck else None
    if not drop:
        assert res["xcheck_max_abs_diff"] is not None and res["xcheck_max_abs_diff"] < 1e-12, xcheck
    # summaries: the table-10 rows (H1-H5 + Block A0), and every Block A type
    t10 = [k for k, r in res["types"].items() if r["hyp"] or k.startswith("blockA0:")]
    alla = [k for k in res["types"] if k.startswith("blockA:")]
    for name, ks in (("table10_rows", t10), ("blockA_all_types", alla),
                     ("hypotheses_only", [k for k in t10 if k.startswith("blockA:")])):
        res[name] = {rule: {m: float(np.mean([res["types"][k][rule][m] for k in ks
                                               if m in res["types"][k][rule]]))
                            for m, *_ in HUMAN_METHODS}
                     for rule in ("strict", "tau")}
        res[name]["rows"] = ks
    res["substituted"] = n_sub
    return res, (key, E, Ep, who, fails)


def accounting(ctx):
    import coherence_study_analyze as A
    import coherence_study_build as B
    key, E, Ep, who, fails = ctx
    out = {"registered": key["registered"], "annotators": key["annotators"],
           "with_exports": sorted(a for a in E if any(E[a][b] for b in A.BLOCKS)),
           "attention_fails": {str(a): list(v) for a, v in fails.items()}}
    for blk in ("blockA", "blockA0"):
        jud = A.judgments(key, Ep, blk, who)
        per = defaultdict(Counter)
        for t, v in key[blk].items():
            per[v["type"]][len(jud.get(t, {}))] += 1
        assigned = Counter(len(v["annotators"]) for v in key[blk].values())
        out[blk] = {"items": len(key[blk]), "assigned_readings_per_item": dict(assigned),
                    "judgments": sum(len(v) for v in jud.values()),
                    "readings_per_item": {k: dict(c) for k, c in per.items()},
                    "companion_task1": dict(Counter(v["type"] for v in key[blk].values()
                                                    if v["companion_task1_family"])),
                    "companion_task2": dict(Counter(v["type"] for v in key[blk].values()
                                                    if v["companion_task2_family"])),
                    "fallback": sum(bool(v.get("fallback")) for v in key[blk].values())}
        # every registered reader's assigned screens: present / missing
        miss = Counter()
        for t, v in key[blk].items():
            for a in v["annotators"]:
                if a in key["registered"] and A.VALID[blk] not in E.get(a, {}).get(blk, {}).get(t, {}):
                    miss[a] += 1
        out[blk]["missing_registered_readings"] = {str(a): c for a, c in miss.items()}
    for blk in ("blockB1", "blockB2"):
        out[blk] = {"items": len(key[blk])}
    # per reader (R1.. in annotator order, as the paper), the support-edit types: judgments for
    # the version LCS prefers / about equal / the other version (all of each reader's readings)
    names = {a: f"R{i + 1}" for i, a in enumerate(out["with_exports"])}
    per = {}
    for a, nm in names.items():
        jud = A.judgments(key, E, "blockA", [a])
        per[nm] = {}
        for typ in ("repetition", "valid", "chain", "padding", "nonseq", "sign_derive"):
            want = key["types"][typ]["lcs_predicts"]
            c = Counter()
            for t, v in jud.items():
                if key["blockA"][t]["type"] == typ:
                    x = v[a]
                    c["tie" if x == "tie" else "lcs" if x == want else "other"] += 1
            per[nm][typ] = dict(c)
    out["per_reader_blockA"] = {"names": {str(a): n for a, n in names.items()}, "counts": per}
    return out


# =============================================================================================
# loco (T1.15): question-cluster bootstrap of the Figure 2 rows
# =============================================================================================
FIG2 = [
    ("arm:gold:lambda", "LCS, gold graphs"),
    ("arm:graph_gpt6:lambda", "LCS, graph-level GPT-6"),
    ("arm:graph_gptoss:lambda", "LCS, graph-level gpt-oss"),
    ("arm:pair_gptoss:lambda", "LCS, pairwise gpt-oss"),
    ("arm:pair_llama:lambda", "LCS, pairwise Llama 3.3"),
    ("arm:graph_gpt6:indep", "Lambda_perp, GPT-6 graphs"),
    ("arm:graph_gpt6:lin", "clause evidence, GPT-6 graphs"),
    ("arm:graph_gpt6:wsum", "signed sum, GPT-6 graphs"),
    ("base:judge_geval@gpt-6-sol", "G-Eval, GPT-6"),
    ("base:judge_direct@gpt-6-sol", "1-5 rating, GPT-6"),
    ("fair:absolute__gpt-6-sol", "1-5 rating with verdicts, GPT-6"),
    ("base:discourse_rc", "RC proxy"),
    ("base:control_markers_full", "marker count"),
    ("base:control_precision", "factual precision"),
    ("base:discourse_entity_graph", "entity proxy"),
    ("base:control_length", "length"),
    ("fair:pairwise_verdicts__gpt-6-sol", "pairwise judge with verdicts, GPT-6 (control)"),
]


def _flag(r, k):
    return (not r["ok"] and not r["tie"]) if k == "falls" else bool(r[k])


def boot_share(rows, k, cluster, n=2000, seed=0):
    """As ``arr_slot3_figures.boot_share`` (same resampling and percentiles), clustered by
    ``cluster(row)``."""
    by = {}
    for r in rows:
        by.setdefault(cluster(r), []).append(_flag(r, k))
    cl = list(by)
    point = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        ok = tot = 0
        for _c in range(len(cl)):
            v = by[cl[rng.randrange(len(cl))]]
            ok += sum(v)
            tot += len(v)
        stats.append(ok / tot)
    stats.sort()
    return point, stats[int(0.025 * n)], stats[int(0.975 * n) - 1], len(cl)


def loco():
    d = json.load(open(os.path.join(REPO, "results", "arr2027_slot3_test", "eval.json")))
    fair = json.load(open(os.path.join(REPO, "results", "arr2027_slot3_test", "fair_judges",
                                       "eval.json")))["pairs"]
    fams = json.load(open(os.path.join(REPO, "data", "locobench-slot3-test", "families.json")))["families"]
    q = {f["family_id"]: " ".join(f["framing"].split()).lower() for f in fams}
    qid = {s: k for k, s in enumerate(sorted(set(q.values())))}
    fq = {f: qid[s] for f, s in q.items()}
    sizes = Counter(Counter(fq.values()).values())
    out = {"families": len(fams), "question_clusters": len(qid),
           "cluster_sizes": dict(sizes),
           "families_in_shared_clusters": sum(c for c in Counter(fq.values()).values() if c > 1),
           "shared_clusters": sum(1 for c in Counter(fq.values()).values() if c > 1),
           "source": "results/arr2027_slot3_test/eval.json (+ fair_judges/eval.json)", "rows": {}}
    inc = ("CONFLICT", "CHAIN", "SIGN")
    for k, lab in FIG2:
        src, *rest = k.split(":")
        rows = (d["pairs"][rest[0]][rest[1]] if src == "arm" else fair[rest[0]] if src == "fair"
                else d["pairs_baseline"][rest[0]])
        res = {"label": lab}
        for g, flag, name in (("inc", "ok", "rise"), ("inc", "falls", "fall"),
                              ("inc", "ok_tol", "rise_tau"), ("inv", "ok", "kept"),
                              ("inv", "ok_tol", "kept_tau")):
            rr = [r for r in rows if (r["type"] in inc) == (g == "inc")]
            if flag == "ok_tol" and src != "arm":
                continue
            pf = boot_share(rr, flag, lambda r: r["family"])
            pq = boot_share(rr, flag, lambda r: fq[r["family"]])
            res[name] = {"n": len(rr), "point": pf[0], "family_ci": [pf[1], pf[2]],
                         "question_ci": [pq[1], pq[2]], "clusters": [pf[3], pq[3]]}
        out["rows"][k] = res
    return out


# =============================================================================================
# planned (T1.15): the twelve tests of results/ext/PREREG.md
# =============================================================================================
def _z_greater(k1, n1, k2, n2):
    """One-sided two-proportion z test of p1 > p2 (pooled variance)."""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0 if p1 <= p2 else 0.0
    return norm_sf((p1 - p2) / se)


def _fisher_greater(k1, n1, k2, n2):
    from scipy.stats import fisher_exact  # noqa: PLC0415
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater").pvalue)


def _holm(ps, m):
    """Holm-adjusted p for {name: p}; tests without a p count at the end of the step-down, so
    every adjustment uses the full family size ``m``."""
    items = sorted((p, k) for k, p in ps.items() if p is not None)
    out, run = {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def planned():
    ev = json.load(open(os.path.join(REPO, "results", "ext", "eval.json")))
    out = {}
    for arm in ("graph_gpt6", "graph_gptoss"):
        c1a, c1c = ev["check1"][f"1a:{arm}"], ev["check1"][f"1c:{arm}"]
        c1d = ev["check1"][f"1d:{arm}"]
        c2, c3 = ev["check2"][f"2:{arm}"], ev["check3"][f"3:{arm}"]
        c4b = ev["check4"][f"4b:{arm}"]
        T = []

        def add(tid, name, ds, stat, value, p, p_kind, passed, note=""):
            T.append({"id": tid, "name": name, "dataset": ds, "statistic": stat, "value": value,
                      "p": p, "p_kind": p_kind, "pass": bool(passed), "note": note})
        g = c1a["perm"]["gold"]
        add("H1a-gold", "order-gold", "LoCoBench (permuted)", "share of permutations with gold LCS unchanged",
            f"{g['invariant']:.3f} of {g['n']}", None, "deterministic (sanity check)", g["invariant"] == 1.0)
        for tid, name, ds, c in (("H1a", "order-LoCoBench", "LoCoBench (permuted)", c1a),
                                 ("H1c", "order-ContraDoc", "ContraDoc (clean, permuted)", c1c)):
            P = c["perm"]
            lcs = P["lcs"]
            others = {k: v for k, v in P.items() if k not in ("lcs", "gold")}
            best = max(others, key=lambda k: others[k]["invariant"])
            b = others[best]
            k1, k2 = round(lcs["invariant"] * lcs["n"]), round(b["invariant"] * b["n"])
            p = max(_z_greater(k1, lcs["n"], round(v["invariant"] * v["n"]), v["n"])
                    for v in others.values())
            add(tid, name, ds, "share within tau: LCS > every baseline (incl. RC/LC; D1)",
                f"LCS {lcs['invariant']:.3f} vs best {best} {b['invariant']:.3f} (n={lcs['n']})",
                p, "derived: one-sided two-proportion z, max over baselines (IUT); plan has no test",
                c["H_pass"], f"without RC/LC (D1): {'pass' if c['H_pass_excl_order_free'] else 'fail'}")
        rho, (lo, hi) = c1d["rho_coherence"], c1d["rho_coherence_ci"]
        se = (hi - lo) / (2 * 1.959964)
        p_tost = max(norm_sf((rho + 0.1) / se), 1 - norm_sf((rho - 0.1) / se))
        add("H1d", "SummEval", "SummEval", "|Spearman rho(LCS, coherence)| < 0.1 (point estimate)",
            f"rho = {rho:+.3f} [{lo:+.3f}, {hi:+.3f}], n={c1d['n']}", p_tost,
            "derived: TOST on +-0.1 with the bootstrap s.e.; plan judges the point estimate",
            c1d["H1d_pass"], f"TOST at 0.05: {'equivalent' if p_tost < 0.05 else 'not established'}")
        a = c2["asserted"]
        add("H2a-asserted", "contradiction-ContraDoc", "ContraDoc (insertion pairs)",
            "falls vs rises of LCS, every claim true", f"{a['decrease']} / {a['increase']} (tie {a['tie']})",
            a["p_sign"], "exact two-sided sign test (plan)", c2["H2a_asserted_pass"])
        v = c2["verdict_edge"]
        add("H2a-verdict", "verdict-world-ContraDoc", "ContraDoc (pairs with a found conflict)",
            "rises vs falls at the verdict world", f"{v['increase']} / {v['decrease']} (n={v['n']})",
            v["p_sign"], "exact two-sided sign test (plan)", c2["H2a_verdict_pass"])
        r = c2["recall"]
        ks = {s: (round(r[f"scope={s}"]["recall"] * r[f"scope={s}"]["n"]), r[f"scope={s}"]["n"])
              for s in ("intra", "local", "global")}
        p = max(_z_greater(*ks["intra"], *ks["global"]), _z_greater(*ks["local"], *ks["global"]))
        add("H2b", "recall-by-scope", "ContraDoc (all contradicted)", "recall intra, local > global",
            " / ".join(f"{s} {ks[s][0]}/{ks[s][1]}" for s in ("intra", "local", "global")), p,
            "derived: one-sided two-proportion z, max of the two (IUT); plan reports intervals",
            c2["H2b_pass"])
        add("H3a", "sign-sweep", "ChatProtect", "sign of Delta_r matches the violated cells",
            f"{c3['sweep_agree']:.3f} of {c3['sweep_cases']}", None,
            "deterministic (implementation check)", c3["H3a_pass"])
        ns, nn = c3["asserted"]["n"], c3["pairs"] - c3["asserted"]["n"]
        k1, k2 = round(c3["p_conflict_strong"] * ns), round(c3["p_conflict_none"] * nn)
        add("H3-miner", "miner-ChatProtect", "ChatProtect", "P(conflict mined | strong) > P(... | none)",
            f"{k1}/{ns} vs {k2}/{nn}", _fisher_greater(k1, ns, k2, nn),
            "derived: one-sided Fisher exact; plan has no test", c3["H3_miner_pass"])
        a = c3["asserted"]
        add("H3c", "contradiction-ChatProtect", "ChatProtect (label strong)",
            "falls vs rises of LCS, every claim true", f"{a['decrease']} / {a['increase']} (n={a['n']})",
            a["p_sign"], "exact two-sided sign test (plan)", c3["H3c_pass"])
        cat = c4b["by_category"]
        none = ("Concession", "Contrast", "Temporal", "EntRel/NoRel")
        nN = sum(cat[c]["n"] for c in none)
        kN = round(sum(cat[c]["any"] * cat[c]["n"] for c in none))
        nC = sum(v["n"] for c, v in cat.items() if c not in none)
        kC = round(sum(v["correct"] * v["n"] for c, v in cat.items() if c not in none))
        add("H4b-none", "GDTB none vs coupling", "GDTB",
            "share of coupling items with gold coupling > share of none items with any coupling",
            f"{kC}/{nC} vs {kN}/{nN}; diff {c4b['diff']:+.3f} [{c4b['diff_ci'][0]:+.3f}, {c4b['diff_ci'][1]:+.3f}]",
            _z_greater(kC, nC, kN, nN),
            "two-proportion z (one-sided); the plan's decision is the bootstrap interval", c4b["H4b_none_pass"])
        ke, ki = round(c4b["explicit_recall"] * c4b["n_explicit"]), round(c4b["implicit_recall"] * c4b["n_implicit"])
        add("H4b-explicit", "GDTB explicit vs implicit", "GDTB", "recall explicit > implicit",
            f"{ke}/{c4b['n_explicit']} vs {ki}/{c4b['n_implicit']}",
            _z_greater(ke, c4b["n_explicit"], ki, c4b["n_implicit"]),
            "derived: one-sided two-proportion z; plan has no test", c4b["H4b_explicit_pass"])
        assert len(T) == 12
        adj = _holm({t["id"]: t["p"] for t in T}, 12)
        for t in T:
            t["p_holm"] = adj.get(t["id"])
            t["pass_holm"] = (t["pass"] if t["p"] is None else
                              bool(t["pass"] and t["p_holm"] is not None and t["p_holm"] < 0.05))
        out[arm] = T
    return out


# =============================================================================================
# dev (T1.15): development split vs test split; tie rules
# =============================================================================================
def dev():
    def load(d):
        fam = json.load(open(os.path.join(REPO, "data", d, "families.json")))["families"]
        its = [json.loads(l) for l in open(os.path.join(REPO, "data", d, "items.jsonl")) if l.strip()]
        return fam, its
    pf, pi = load("locobench-slot3-pilot")
    tf, ti = load("locobench-slot3-test")
    nq = lambda s: " ".join(s.split()).lower()  # noqa: E731
    sharedq = {nq(f["framing"]) for f in pf} & {nq(f["framing"]) for f in tf}
    resp = {nq(i["response"]) for i in pi} & {nq(i["response"]) for i in ti}
    cl_p = {nq(a["text"]) for i in pi for a in i["atoms"]}
    cl_t = {nq(a["text"]) for i in ti for a in i["atoms"]}
    pairs = []
    for s in sharedq:
        a = [f for f in pf if nq(f["framing"]) == s]
        b = [f for f in tf if nq(f["framing"]) == s]
        ca = {nq(x["text"]) for i in pi if i["expected"]["family_id"] in {f["family_id"] for f in a}
              for x in i["atoms"]}
        cb = {nq(x["text"]) for i in ti if i["expected"]["family_id"] in {f["family_id"] for f in b}
              for x in i["atoms"]}
        pairs.append({"pilot": [f["family_id"] for f in a], "test": [f["family_id"] for f in b],
                      "primary": [f["primary"] for f in a + b], "shared_claims": len(ca & cb)})
    shared_cl = cl_p & cl_t
    fam_t = sorted({i["expected"]["family_id"] for i in ti for a in i["atoms"] if nq(a["text"]) in shared_cl})
    fam_p = sorted({i["expected"]["family_id"] for i in pi for a in i["atoms"] if nq(a["text"]) in shared_cl})
    false_shared = len({nq(a["text"]) for i in ti for a in i["atoms"]
                        if nq(a["text"]) in shared_cl and not a["factual"]})
    import arr_slot3_eval as E
    import ext_eval as X
    import coherence_study_build as B
    tie_rules = {
        "LoCoBench ladders (arr_slot3_eval.DECIDE, every score incl. baselines)":
            f"relative {E.REL_TIE:g}: |a-b| <= {E.REL_TIE:g} max(|a|,|b|); resolved/tolerant: TOL={E.TOL} absolute on the [0,1] scale",
        "LoCoBench lcs_rule check (supp. 'Robustness of the tie rule')":
            f"Lambda at absolute {E.TIE:g} vs LCS at relative {E.REL_TIE:g}",
        "LoCoBench fair judges (run_fair_judges.py eval)":
            "absolute 1e-9 on the mean rating (the comment says relative); pairwise: net vote 0",
        "Natural text (ext_eval.py, arr_appendix_ext.py, arr_review7.py)":
            f"absolute {X.TIE:g}; 'at tau': absolute {X.TOL} on each score's own scale",
        "Human study agreement (coherence_study_build.prefers)":
            "relative: max(1e-12, 1e-10 max(|a|,|b|))",
        "Human study simulate (tests only)": "absolute 1e-9",
    }
    # the rule the human study uses, checked on two values (the function is the registered one)
    assert B.prefers(1.0, 1.0 + 5e-11, "a", "b") == "tie"
    return {"pilot_families": len(pf), "test_families": len(tf),
            "family_id_overlap_by_name": len({f["family_id"] for f in pf} & {f["family_id"] for f in tf}),
            "shared_questions": len(sharedq), "shared_question_pairs": pairs,
            "shared_responses": len(resp), "pilot_claims": len(cl_p), "test_claims": len(cl_t),
            "shared_claim_texts": len(cl_p & cl_t), "test_families_sharing_claims": fam_t,
            "pilot_families_sharing_claims": fam_p, "shared_false_claims": false_shared,
            "pilot_generator": sorted({f["generator"] for f in pf}),
            "test_generator": sorted({f["generator"] for f in tf}),
            "tie_rules": tie_rules}


# =============================================================================================
# claims (T1.12): Lambda instead of LCS on natural text
# =============================================================================================
def _gap(pairs):
    return max((abs(l - sigmoid(lam)) for l, lam in pairs), default=0.0)


def claims():
    import ext_eval as X
    out = {}
    CONF = {"contradiction", "exclusive"}
    for arm in ("graph_gpt6", "graph_gptoss"):
        o = {}
        # --- SummEval: rho with expert coherence (all, and with a relation)
        it = X.items("summeval")
        recs, _ = X.records("summeval", arm)
        rows, gp = [], []
        for iid, x in it.items():
            if iid not in recs:
                continue
            R = X.rels_of(recs[iid])
            l, lam = X.lcs_at(x["num_atoms"], R)
            gp.append((l, lam))
            rows.append({"group": x["expected"]["family_id"], "lcs": l, "lam": lam,
                         "coh": x["expected"]["expert"]["coherence"], "empty": not R})
        se = {"n": len(rows), "max_gap": _gap(gp)}
        for sub, S in (("all", rows), ("nonempty", [r for r in rows if not r["empty"]])):
            for k in ("lcs", "lam"):
                f = lambda T, k=k: X.spearman([r[k] for r in T], [r["coh"] for r in T])  # noqa: E731
                se[f"{sub}_{k}"] = {"rho": f(S), "ci": list(X.boot(f, X.grouped(S, "group")))}
        o["summeval"] = se
        # --- ContraDoc insertion pairs and ChatProtect pairs: falls / rises, every claim true
        cd = X.items("contradoc")
        recs, _ = X.records("contradoc", arm)
        by = defaultdict(dict)
        for x in cd.values():
            if x["expected"]["check"] == "contradoc":
                by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
        rows, gp = [], []
        for fam, V in by.items():
            a, b = V.get("a"), V.get("b")
            if not a or not b or a["id"] not in recs or b["id"] not in recs:
                continue
            evi = {int(e[1:]) for e in b["expected"]["evidence_atoms"]}
            ra, rb = X.rels_of(recs[a["id"]]), X.rels_of(recs[b["id"]])
            la, lama = X.lcs_at(a["num_atoms"], ra)
            lb, lamb = X.lcs_at(b["num_atoms"], rb)
            xb = [0 if k in evi else 1 for k in range(b["num_atoms"])]
            lbv, lambv = X.lcs_at(b["num_atoms"], rb, xb)
            gp += [(la, lama), (lb, lamb), (lbv, lambv)]
            rows.append({"a": {"lcs": la, "lam": lama}, "b": {"lcs": lb, "lam": lamb},
                         "bv": {"lcs": lbv, "lam": lambv}, "na": a["num_atoms"], "nb": b["num_atoms"],
                         "found": any(r[2] in CONF and (r[0] in evi or r[1] in evi) for r in rb)})
        o["contradoc"] = _pair_block(rows, X, {"All": rows, "Found": [r for r in rows if r["found"]],
                                               "Missed": [r for r in rows if not r["found"]]})
        o["contradoc"]["verdict_found"] = {
            k: _split([dict(r, b=r["bv"]) for r in rows if r["found"]], k, 1e-9, X)
            for k in ("lcs", "lam")}
        o["contradoc"]["max_gap"] = _gap(gp)
        o["contradoc"]["claims_added"] = dict(Counter(r["nb"] - r["na"] for r in rows))
        cp = X.items("chatprotect")
        recs, _ = X.records("chatprotect", arm)
        by = defaultdict(dict)
        for x in cp.values():
            by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
        rows, gp = [], []
        for V in by.values():
            d0, d1 = V.get("d0"), V.get("d1")
            if not d0 or not d1 or d0["id"] not in recs or d1["id"] not in recs:
                continue
            s, s2 = int(d1["expected"]["s_atom"][1:]), int(d1["expected"]["s2_atom"][1:])
            R1, R0 = X.rels_of(recs[d1["id"]]), X.rels_of(recs[d0["id"]])
            l0, lam0 = X.lcs_at(d0["num_atoms"], R0)
            l1, lam1 = X.lcs_at(d1["num_atoms"], R1)
            gp += [(l0, lam0), (l1, lam1)]
            rows.append({"a": {"lcs": l0, "lam": lam0}, "b": {"lcs": l1, "lam": lam1},
                         "na": d0["num_atoms"], "nb": d1["num_atoms"],
                         "found": any(r[2] in CONF and {r[0], r[1]} == {s, s2} for r in R1),
                         "strong": d1["expected"]["label"] == "strong"})
        S = [r for r in rows if r["strong"]]
        o["chatprotect"] = _pair_block(rows, X, {"All": S, "Found": [r for r in S if r["found"]],
                                                 "Missed": [r for r in S if not r["found"]],
                                                 "Ctl": [r for r in rows if not r["strong"]]})
        o["chatprotect"]["max_gap"] = _gap(gp)
        o["chatprotect"]["claims_added"] = dict(Counter(r["nb"] - r["na"] for r in rows))
        out[arm] = o
    # --- ASAP 2.0 (rows stored by scripts/asap_lcs.py, asserted world)
    import asap_lcs as AS
    ev = json.load(open(os.path.join(REPO, "results", "ext", "asap_120", "eval.json")))
    for arm, v in ev["arms"].items():
        rows = v["rows"]
        sc = [r["score"] for r in rows]
        W = [r["words"] for r in rows]
        res = {"n": len(rows), "max_gap": _gap([(r["asserted"]["lcs"], r["asserted"]["lambda"]) for r in rows])}
        for k in ("lcs", "lambda"):
            f = lambda S, k=k: AS.partial_spearman([r["asserted"][k] for r in S], [r["score"] for r in S],  # noqa: E731
                                                   [r["words"] for r in S])
            g = lambda S, k=k: AS.partial_spearman([r["asserted"][k] for r in S], [r["score"] for r in S],  # noqa: E731
                                                   [[r["words"] for r in S], [r["relations"] for r in S]])
            res[k] = {"rho": AS.spearman([r["asserted"][k] for r in rows], sc),
                      "partial_words": f(rows), "partial_words_ci": list(AS.boot_ci(f, rows)),
                      "partial_words_relations": g(rows),
                      "partial_words_relations_ci": list(AS.boot_ci(g, rows))}
        del W
        out.setdefault(arm, {})["asap"] = res
    # --- Webis (logical quality; within-topic partial rho given words, pair accuracy)
    import arg_lcs as AG
    for arm in ("graph_gpt6", "graph_deepseek"):
        rows = AG.score_rows("webis", "w4", arm)
        if not rows:
            continue
        by_key = {r["id"].split("-", 1)[1]: r for r in rows}
        P = []
        for a, b, c in AG.webis_pairs("logical"):
            if a in by_key and b in by_key and c in ("A", "B"):
                P.append((by_key[a], by_key[b]) if c == "A" else (by_key[b], by_key[a]))
        matched = [p for p in P if abs(math.log(p[0]["words"] / p[1]["words"])) < 0.2]
        res = {"n_args": len(rows), "pairs": len(P), "matched": len(matched),
               "max_gap": _gap([(r["asserted"]["lcs"], r["asserted"]["lambda"]) for r in rows])}
        for k in ("lcs", "lambda"):
            f = lambda r, k=k: r["asserted"][k]  # noqa: E731
            res[k] = {"acc": AG.pair_acc(P, f), "acc_matched": AG.pair_acc(matched, f),
                      "partial": AG.topic_partial(rows, f, "logical")}
        out.setdefault(arm, {})["webis"] = res
    return out


def _split(rows, k, tie, X):
    d = sum(r["b"][k] < r["a"][k] - tie for r in rows)
    i = sum(r["b"][k] > r["a"][k] + tie for r in rows)
    return {"n": len(rows), "dec": d, "inc": i, "tie": len(rows) - d - i, "p": X.sign_test(d, i)}


def _pair_block(rows, X, groups):
    out = {}
    for g, R in groups.items():
        out[g] = {"lcs_exact": _split(R, "lcs", 1e-9, X), "lam_exact": _split(R, "lam", 1e-9, X),
                  "lcs_tau": _split(R, "lcs", TAU, X), "lam_tau": _split(R, "lam", TAU_NATS, X)}
        out[g]["disagree_exact"] = sum(
            (r["b"]["lcs"] - r["a"]["lcs"] > 1e-9) != (r["b"]["lam"] - r["a"]["lam"] > 1e-9)
            or (r["b"]["lcs"] - r["a"]["lcs"] < -1e-9) != (r["b"]["lam"] - r["a"]["lam"] < -1e-9)
            for r in R)
        # pairs the LoCoBench relative rule (1e-10) would decide differently from the absolute 1e-9
        out[g]["relative_rule_changes"] = sum(
            (abs(r["b"]["lcs"] - r["a"]["lcs"]) <= 1e-9)
            != (abs(r["b"]["lcs"] - r["a"]["lcs"]) <= max(1e-12, 1e-10 * max(abs(r["a"]["lcs"]),
                                                                              abs(r["b"]["lcs"]))))
            for r in R)
    return out


# =============================================================================================
# f1
# =============================================================================================
def f1():
    d = json.load(open(os.path.join(REPO, "results", "arr2027_slot3_test", "eval_open.json")))
    return {arm: {"pair": v["extraction"]["pair"], "coupling": v["extraction"]["coupling"],
                  "n_items": v["extraction"]["n_items"]}
            for arm, v in d["arms"].items() if "extraction" in v}


# =============================================================================================
# report, macros
# =============================================================================================
def pct(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}"


def report(J):
    H = J["human"]
    say("== 1. Human study: agreement with the annotator majority (%), strict | tau-tie")
    say(f"   (gold graphs rebuilt for {H['rebuilt_items']} items; strict table matches the registered "
        f"analysis to {H['xcheck_max_abs_diff']:.1e})")
    ms = [m for m, *_ in HUMAN_METHODS]
    say("   " + f"{'type':<24}{'n':>4}{'maj':>4}  " + "".join(f"{m:>18}" for m in ms))
    for k, r in H["types"].items():
        cells = "".join(f"{pct(r['strict'].get(m)):>8} |{pct(r['tau'].get(m)):>7} " for m in ms)
        say(f"   {(r['hyp'] or '') + ' ' + k:<24}{r['items']:>4}{r['with_majority']:>4}  {cells}")
    for name in ("table10_rows", "hypotheses_only", "blockA_all_types"):
        cells = "".join(f"{pct(H[name]['strict'][m]):>8} |{pct(H[name]['tau'][m]):>7} " for m in ms)
        say(f"   {'mean ' + name:<32}  {cells}")
    say("   predicted 'about equal' under tau (LCS / clause 0.04 / Lambda_inf / gated), per type:")
    for k, r in H["types"].items():
        pt = r["tau_predicted_ties"]
        say(f"     {k:<26} {pt.get('lcs', 0)}/{r['items']}  {pt.get('lin', 0)}  {pt.get('laminf', 0)}"
            f"  {pt.get('gated', 0)}; median |dLCS| {r['median_gain']['lcs']:.3f}, "
            f"|dLin| {r['median_gain']['lin']:.3f}, |dLinf| {r['median_gain']['laminf']:.3f}")
    A = J["accounting"]
    say("\n== 2a. Accounting")
    say(f"   registered {A['registered']}, with exports {A['with_exports']}")
    for blk in ("blockA", "blockA0"):
        b = A[blk]
        say(f"   {blk}: {b['items']} items, assigned {b['assigned_readings_per_item']}, judgments "
            f"{b['judgments']}, missing registered readings {b['missing_registered_readings']}")
        say(f"     readings per item by type: {b['readings_per_item']}")
        say(f"     companion task-1 families {b['companion_task1']}, task-2 families "
            f"{b['companion_task2']}, fallback {b['fallback']}")
    say(f"   substituted readings (annotator 5): {J['human']['substituted']}")
    L = J["loco"]
    say(f"\n== 3. LoCoBench Fig. 2 intervals: {L['families']} families in {L['question_clusters']} "
        f"question clusters ({L['families_in_shared_clusters']} families in {L['shared_clusters']} shared)")
    for k, r in L["rows"].items():
        parts = []
        for name in ("rise", "fall", "kept"):
            if name in r:
                x = r[name]
                parts.append(f"{name} {pct(x['point'])} fam [{pct(x['family_ci'][0])},{pct(x['family_ci'][1])}]"
                             f" q [{pct(x['question_ci'][0])},{pct(x['question_ci'][1])}]")
        say(f"   {r['label']:<48} " + "; ".join(parts))
    say("\n== 4. Planned tests (results/ext/PREREG.md)")
    for arm, T in J["planned"].items():
        say(f"   -- {arm}")
        for t in T:
            p = "--" if t["p"] is None else f"{t['p']:.2g}"
            ph = "--" if t["p_holm"] is None else f"{t['p_holm']:.2g}"
            say(f"   {t['id']:<13}{t['name']:<26}{t['value']:<60} p={p:<8} holm={ph:<8} "
                f"{'pass' if t['pass'] else 'FAIL'}{'' if t['pass_holm'] == t['pass'] else ' (Holm: fail)'}")
    D = J["dev"]
    say("\n== 5. Development split")
    say(f"   pilot {D['pilot_families']} / test {D['test_families']} families; shared questions "
        f"{D['shared_questions']} {D['shared_question_pairs']}; shared responses {D['shared_responses']}; "
        f"shared claim texts {D['shared_claim_texts']} of {D['pilot_claims']} (test families "
        f"{D['test_families_sharing_claims']}, pilot {D['pilot_families_sharing_claims']}, false {D['shared_false_claims']})")
    for k, v in D["tie_rules"].items():
        say(f"   {k}: {v}")
    C = J["claims"]
    say("\n== 6. LCS vs Lambda on natural text")
    for arm, o in C.items():
        say(f"   -- {arm}")
        if "summeval" in o:
            s = o["summeval"]
            say(f"   SummEval rho: LCS {s['all_lcs']['rho']:+.3f}, Lambda {s['all_lam']['rho']:+.3f};"
                f" with a relation: LCS {s['nonempty_lcs']['rho']:+.3f}, Lambda {s['nonempty_lam']['rho']:+.3f};"
                f" max gap {s['max_gap']:.2e}")
        for ds in ("contradoc", "chatprotect"):
            if ds in o:
                for g, v in o[ds].items():
                    if isinstance(v, dict) and "lcs_exact" in v:
                        say(f"   {ds} {g}: exact LCS {v['lcs_exact']['dec']}/{v['lcs_exact']['inc']} "
                            f"Lambda {v['lam_exact']['dec']}/{v['lam_exact']['inc']}; tau LCS "
                            f"{v['lcs_tau']['dec']}/{v['lcs_tau']['inc']} Lambda(0.04) "
                            f"{v['lam_tau']['dec']}/{v['lam_tau']['inc']}; disagree {v['disagree_exact']}")
                say(f"   {ds} max gap {o[ds]['max_gap']:.2e}")
        if "asap" in o:
            a = o["asap"]
            say(f"   ASAP partial|words LCS {a['lcs']['partial_words']:+.3f} Lambda {a['lambda']['partial_words']:+.3f};"
                f" |words+relations LCS {a['lcs']['partial_words_relations']:+.3f} Lambda "
                f"{a['lambda']['partial_words_relations']:+.3f}; max gap {a['max_gap']:.2e}")
        if "webis" in o:
            w = o["webis"]
            say(f"   Webis partial LCS {w['lcs']['partial']:+.3f} Lambda {w['lambda']['partial']:+.3f};"
                f" acc {w['lcs']['acc']:.3f}/{w['lambda']['acc']:.3f}; matched {w['lcs']['acc_matched']:.3f}/"
                f"{w['lambda']['acc_matched']:.3f}; max gap {w['max_gap']:.2e}")
    say("\n== 7. Extraction F1 (test split, eval_open.json): pair P/R/F | coupling P/R/F")
    for arm, v in J["f1"].items():
        say(f"   {arm:<16} {'/'.join(f'{x:.2f}' for x in v['pair'])} | {'/'.join(f'{x:.2f}' for x in v['coupling'])}")


def sci(x):
    """x as $a\\times10^{b}$ (LaTeX)."""
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"


def macros(J, path):
    L = ["% Generated by scripts/arr_review8_stats.py -- do not edit by hand."]
    names = set()

    def m(name, val, comment):
        assert name.isalpha() and name not in names, name
        names.add(name)
        L.append(f"% {comment}")
        L.append(f"\\newcommand{{\\rt{name}}}{{{val}}}")
    H = J["human"]
    tagm = {"lcs": "Lcs", "lin": "Lin", "lin_item": "LinItem", "precision": "Prec",
            "judge": "Judge", "laminf": "Linf", "gated": "Gated"}
    tagt = {"repetition": "Repetition", "premise": "Premise", "padding": "Padding",
            "selfcon": "Selfcon", "sign_derive": "SignDerive", "ff_derive": "FfDerive",
            "nonseq": "Nonseq", "valid": "Valid", "chain": "Chain", "sign_refute": "SignRefute",
            "presentation": "Presentation", "control": "Control"}
    for k, r in H["types"].items():
        blk, typ = k.split(":")
        bt = "Naive" if blk == "blockA0" else ""
        for rule, rt in (("strict", "Strict"), ("tau", "Tau")):
            for mm, mt in tagm.items():
                if mm in r[rule]:
                    m(f"Hs{bt}{tagt[typ]}{mt}{rt}", pct(r[rule][mm]),
                      f"human study {blk} {typ}: % agreement of {mm} with the majority, {rule} rule")
        m(f"Hs{bt}{tagt[typ]}LcsTauTies", r["tau_predicted_ties"].get("lcs", 0),
          f"human study {blk} {typ}: items on which LCS predicts 'about equal' at tau=0.01")
    for name, nt in (("table10_rows", "TabTen"), ("hypotheses_only", "Hyp"), ("blockA_all_types", "AllA")):
        for rule, rt in (("strict", "Strict"), ("tau", "Tau")):
            for mm, mt in tagm.items():
                m(f"HsMean{nt}{mt}{rt}", pct(H[name][rule][mm]),
                  f"human study: mean % agreement of {mm} over the {name} rows, {rule} rule")
    m("HsTauNats", f"{TAU_NATS:.2f}", "tau-tie tolerance in nats for clause evidence and Lambda_inf")
    A = J["accounting"]["blockA"]
    m("HsJudgmentsA", A["judgments"], "Block A judgments in the primary rater set")
    two = sum(c.get(2, 0) for c in A["readings_per_item"].values())
    m("HsTwoReadingItemsA", two, "Block A items with two readings in the primary set")
    m("HsMissingRThree", J["accounting"]["blockA"]["missing_registered_readings"].get("3", 0),
      "Block A readings assigned to registered annotator 3 and not returned")
    m("HsSubA", J["human"]["substituted"].get("blockA", 0), "Block A readings filled by annotator 5")
    ct2 = J["accounting"]["blockA"]["companion_task2"]
    m("HsCompanionTaskTwoA", sum(ct2.values()), "Block A items drawn from companion-study Task 2 families")
    m("HsCompanionTaskTwoChain", ct2.get("chain", 0), "Block A chain items drawn from companion Task 2 families")
    Lq = J["loco"]
    m("LocoClusters", Lq["question_clusters"], "LoCoBench test: question clusters")
    m("LocoSharedFamilies", Lq["families_in_shared_clusters"], "LoCoBench test: families in shared-question clusters")
    m("LocoSharedClusters", Lq["shared_clusters"], "LoCoBench test: questions shared by more than one family")
    rt = {"arm:gold:lambda": "Gold", "arm:graph_gpt6:lambda": "GraphGpt",
          "arm:graph_gptoss:lambda": "GraphOss", "arm:pair_gptoss:lambda": "PairOss",
          "arm:pair_llama:lambda": "PairLlama", "arm:graph_gpt6:indep": "Indep",
          "arm:graph_gpt6:lin": "Lin", "arm:graph_gpt6:wsum": "Wsum",
          "base:judge_geval@gpt-6-sol": "Geval", "base:judge_direct@gpt-6-sol": "Direct",
          "fair:absolute__gpt-6-sol": "AbsVerdicts", "fair:pairwise_verdicts__gpt-6-sol": "PairVerdicts"}
    for k, t in rt.items():
        r = Lq["rows"][k]
        for name, nt in (("rise", "Rise"), ("fall", "Fall"), ("kept", "Kept")):
            x = r[name]
            m(f"Loco{t}{nt}", pct(x["point"]), f"Fig. 2 {r['label']}: {name} %")
            for ci, ct in (("family_ci", "Fam"), ("question_ci", "Q")):
                m(f"Loco{t}{nt}{ct}Lo", pct(x[ci][0]), f"Fig. 2 {r['label']}: {name} 95% {ci} lower")
                m(f"Loco{t}{nt}{ct}Hi", pct(x[ci][1]), f"Fig. 2 {r['label']}: {name} 95% {ci} upper")
    idt = {"H1a-gold": "OrderGold", "H1a": "OrderLoco", "H1c": "OrderCd", "H1d": "SummEval",
           "H2a-asserted": "ContraCd", "H2a-verdict": "VerdictCd", "H2b": "RecallScope",
           "H3a": "SignSweep", "H3-miner": "MinerCp", "H3c": "ContraCp", "H4b-none": "GdtbNone",
           "H4b-explicit": "GdtbExplicit"}
    for arm, at in (("graph_gpt6", "Gpt"), ("graph_gptoss", "Oss")):
        T = J["planned"][arm]
        m(f"PlanFail{at}", sum(not t["pass"] for t in T), f"planned tests failed with {arm}")
        m(f"PlanFailHolm{at}", sum(not t["pass_holm"] for t in T),
          f"planned tests failed with {arm} after Holm over twelve")
        for t in T:
            pv = "--" if t["p_holm"] is None else (f"{t['p_holm']:.2f}" if t["p_holm"] >= 0.01 else
                                                   "$<$0.01" if t["p_holm"] >= 0.001 else "$<$0.001")
            m(f"Plan{idt[t['id']]}Holm{at}", pv, f"{t['id']} ({t['name']}), {arm}: Holm-adjusted p (m=12)")
            m(f"Plan{idt[t['id']]}Pass{at}", "pass" if t["pass"] else "fail", f"{t['id']}, {arm}: plan criterion")
    D = J["dev"]
    m("DevSharedQuestions", D["shared_questions"], "questions shared by pilot (dev) and test families")
    m("DevSharedClaims", D["shared_claim_texts"], "claim texts shared by pilot and test (verbatim)")
    m("DevSharedResponses", D["shared_responses"], "responses shared by pilot and test")
    m("DevSharedClaimTestFamilies", len(D["test_families_sharing_claims"]),
      "test families with a claim verbatim in a pilot family")
    m("DevSharedClaimPilotFamilies", len(D["pilot_families_sharing_claims"]),
      "pilot families with a claim verbatim in a test family")
    C = J["claims"]
    for arm, at in (("graph_gpt6", "Gpt"), ("graph_gptoss", "Oss")):
        o = C[arm]
        s = o["summeval"]
        m(f"SeRhoLcs{at}", f"{s['all_lcs']['rho']:+.2f}".replace("-", "$-$").replace("+", "$+$"),
          f"SummEval rho(LCS, coherence), {arm}")
        m(f"SeRhoLam{at}", f"{s['all_lam']['rho']:+.2f}".replace("-", "$-$").replace("+", "$+$"),
          f"SummEval rho(Lambda, coherence), {arm}")
        m(f"SeNeRhoLam{at}", f"{s['nonempty_lam']['rho']:+.2f}".replace("-", "$-$").replace("+", "$+$"),
          f"SummEval rho(Lambda, coherence) on summaries with a relation, {arm}")
        for ds, dt in (("contradoc", "Cd"), ("chatprotect", "Cp")):
            v = o[ds]["All"]
            m(f"{dt}LamDec{at}", v["lam_exact"]["dec"], f"{ds} All: Lambda falls (exact), {arm}")
            m(f"{dt}LamInc{at}", v["lam_exact"]["inc"], f"{ds} All: Lambda rises (exact), {arm}")
            m(f"{dt}Disagree{at}", v["disagree_exact"], f"{ds} All: pairs where LCS and Lambda differ in direction, {arm}")
            m(f"{dt}MaxGap{at}", sci(o[ds]['max_gap']), f"{ds}: max |LCS - sigmoid(Lambda)|, {arm}")
        m(f"SeMaxGap{at}", sci(s['max_gap']), f"SummEval: max |LCS - sigmoid(Lambda)|, {arm}")
    a = C["graph_gpt6"]["asap"]
    m("AsapParLam", f"{a['lambda']['partial_words']:+.2f}".replace("+", "$+$").replace("-", "$-$"),
      "ASAP partial rho of Lambda given words (GPT-6)")
    m("AsapRobLam", f"{a['lambda']['partial_words_relations']:+.2f}".replace("+", "$+$").replace("-", "$-$"),
      "ASAP partial rho of Lambda given words and relation count (GPT-6)")
    m("AsapMaxGap", sci(a['max_gap']), "ASAP: max |LCS - sigmoid(Lambda)| (GPT-6)")
    w = C["graph_gpt6"]["webis"]
    m("WebisParLam", f"{w['lambda']['partial']:+.2f}".replace("+", "$+$").replace("-", "$-$"),
      "Webis within-topic partial rho of Lambda given words (GPT-6)")
    m("WebisMatchedLam", f"{w['lambda']['acc_matched']:.2f}", "Webis length-matched pair accuracy of Lambda (GPT-6)")
    m("WebisMaxGap", sci(w['max_gap']), "Webis: max |LCS - sigmoid(Lambda)| (GPT-6)")
    open(path, "w").write("\n".join(L) + "\n")
    return len(names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    J = {}
    todo = args.only or ["human", "loco", "planned", "dev", "claims", "f1"]
    if "human" in todo:
        J["human"], ctx = human()
        J["accounting"] = accounting(ctx)
    for part, fn in (("loco", loco), ("planned", planned), ("dev", dev), ("claims", claims),
                     ("f1", f1)):
        if part in todo:
            J[part] = fn()
    json.dump(J, open(os.path.join(OUT, "stats.json"), "w"), indent=1, default=float)
    if set(todo) >= {"human", "loco", "planned", "dev", "claims", "f1"}:
        report(J)
        open(os.path.join(OUT, "report.txt"), "w").write("\n".join(REPORT) + "\n")
        if args.macros:
            n = macros(J, args.macros)
            print(f"wrote {n} macros to {args.macros}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
