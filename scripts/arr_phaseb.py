"""Phase B of the second review of the coherence paper: re-analyses of existing LoCoBench records.

``noise``   The increasing ladders under injected verdict noise (review N15): each claim's verdict is
            flipped with probability q, the same flips for all three rungs of a ladder (they share
            their claims), and LCS and the signed weight sum are read on the GOLD graphs at the
            noisy committed world. Reported: the share of declared increases satisfied, by type.
            Since 2026-12-27 also CS = exp(Lambda_inf) (prior-free, but it moves with x* through
            C_R(x*)); it consumes no random draws, so the other numbers are unchanged.
``paired``  Paired family-cluster bootstrap intervals (review N1, N9, N12): the difference between
            two scores' satisfaction rates on the same rung pairs, resampling families.

    .venv/bin/python scripts/arr_phaseb.py noise --macros docs/arr2027/coherence/numbers_phaseb_noise.tex
    .venv/bin/python scripts/arr_phaseb.py paired --macros docs/arr2027/coherence/numbers_phaseb_paired.tex
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import arr_coherence_eval as A  # noqa: E402
import arr_review8_family as FAM  # noqa: E402
import arr_slot3_eval as E  # noqa: E402

ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
SEED = 20261127
QS = (0.05, 0.10, 0.20)
DRAWS = 20
BOOT = 2000


def cmd_noise(args):
    E.DATA = os.path.join(REPO, "data", "locobench-slot3-test")
    items, _f, ladders = E.load()
    inc = [l for l in ladders if l["type"] in E.INCREASE]
    rng = np.random.default_rng(SEED)
    res = {}
    for q in QS:
        c = defaultdict(lambda: [0, 0])
        # type -> family -> [(lcs ok, wsum ok, indep ok)]; indep is Lambda without I_R
        fam = defaultdict(lambda: defaultdict(list))
        famh = defaultdict(lambda: defaultdict(list))
        c3 = defaultdict(lambda: defaultdict(int))
        for lad in inc:
            its = [items[i] for i in lad["item_ids"]]
            atoms = [sorted(it["atoms"], key=lambda a: a["pos"]) for it in its]
            n = len(atoms[0])
            xv = np.array([1 if a["factual"] else 0 for a in atoms[0]])
            graphs = [[(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
                       for r in E.gold_relations(it)] for it in its]
            # log Phi_R on every world, once per graph: CS = exp(-max log rho) as in
            # arr_review8_family.family (the values of arr_review9_consistency)
            lps = [FAM.log_phi(A.World.grid(n), g) for g in graphs]
            for _ in range(DRAWS):
                x = np.where(rng.random(n) < q, 1 - xv, xv)
                lcs = [A.lcs_flat(A.confirmation(np.full(n, 0.5), g, x), n) for g in graphs]
                ws = [sum(p * (1 if A.is_support((s, t, ty, p), x) else -1) for s, t, ty, p in g)
                      for g in graphs]
                ind = [A.independent_evidence(np.full(n, 0.5), g, x) for g in graphs]
                lin = [A.linear_evidence(np.full(n, 0.5), g, x) for g in graphs]
                csv = [float(np.exp(-(lp - lp[FAM.windex(x)]).max())) for lp in lps]
                for i, j in itertools.combinations(range(3), 2):
                    scores_ = (("lcs", lcs), ("wsum", ws), ("indep", ind), ("lin", lin),
                               ("cs", csv))
                    ok = {key: E.pair_ok(lad["type"], v[i], v[j], E.REL_TIE, True)
                          for key, v in scores_}
                    # fifth review N56: a tie counts as a failed increase in "ok"; also record falls
                    # and ties, and score a pair 1 / 0.5 / 0 for a rise / tie / fall ("ties as half")
                    half = {}
                    for key, v in scores_:
                        t_ = E.REL_TIE * max(abs(v[i]), abs(v[j]))
                        cls = "rise" if v[j] - v[i] > t_ else ("fall" if v[i] - v[j] > t_ else "tie")
                        half[key] = {"rise": 1.0, "tie": 0.5, "fall": 0.0}[cls]
                        for t in (lad["type"], "inc"):
                            c3[(key, t)][cls] += 1
                            c3[(key, t)]["n"] += 1
                    for t in (lad["type"], "inc"):
                        fam[t][lad["family_id"]].append((float(ok["lcs"]), float(ok["wsum"]),
                                                         float(ok["indep"]), float(ok["lin"]),
                                                         float(ok["cs"])))
                        famh[t][lad["family_id"]].append((half["lcs"], half["wsum"], half["indep"],
                                                          half["lin"], half["cs"]))
                    for key in ok:
                        c[(key, lad["type"])][0] += ok[key]
                        c[(key, lad["type"])][1] += 1
                        c[(key, "inc")][0] += ok[key]
                        c[(key, "inc")][1] += 1
        res[q] = {f"{k[0]}:{k[1]}": v[0] / v[1] for k, v in c.items()}
        for (key, t), d in c3.items():
            res[q][f"{key}fall:{t}"] = d["fall"] / d["n"]
            res[q][f"{key}tie:{t}"] = d["tie"] / d["n"]
            res[q][f"{key}half:{t}"] = (d["rise"] + 0.5 * d["tie"]) / d["n"]
        # paired interval of lin - wsum with ties as half
        brng = random.Random(SEED)
        for t, Fh in famh.items():
            Fh = list(Fh.values())
            vals = []
            for _ in range(BOOT):
                smp = [brng.choice(Fh) for _ in Fh]
                tot = sum(len(f) for f in smp)
                vals.append(sum(r[3] - r[1] for f in smp for r in f) / tot)
            vals.sort()
            res[q][f"difflwhlo:{t}"] = vals[int(0.025 * BOOT)]
            res[q][f"difflwhhi:{t}"] = vals[int(0.975 * BOOT) - 1]
        # paired family-cluster intervals: LCS - sum (as before), LCS - indep (the interaction
        # term), indep - sum (the weights)
        # ... and the three steps of the chain sum -> linear -> independent -> LCS: the asymmetry
        # (lin - sum), the curvature (indep - lin) and the interaction (LCS - indep)
        for tag, (ia, ib) in (("diff", (0, 1)), ("diffli", (0, 2)), ("diffiw", (2, 1)),
                              ("difflw", (3, 1)), ("diffil", (2, 3))):
            brng = random.Random(SEED)
            for t, F in fam.items():
                F = list(F.values())
                vals = []
                for _ in range(BOOT):
                    smp = [brng.choice(F) for _ in F]
                    tot = sum(len(f) for f in smp)
                    vals.append(sum(r[ia] - r[ib] for f in smp for r in f) / tot)
                vals.sort()
                res[q][f"{tag}lo:{t}"] = vals[int(0.025 * BOOT)]
                res[q][f"{tag}hi:{t}"] = vals[int(0.975 * BOOT) - 1]
        print(q, {k: round(v, 3) for k, v in res[q].items()})
    if args.macros:
        L = ["% Generated by scripts/arr_phaseb.py noise -- do not edit by hand."]
        for q, r in res.items():
            qt = {0.05: "Five", 0.10: "Ten", 0.20: "Twenty"}[q]
            for k, v in r.items():
                key, t = k.split(":")
                kt = {"lcs": "Lcs", "wsum": "Wsum", "indep": "Indep", "lin": "Lin", "cs": "Cs",
                      "difflo": "DiffLo", "diffhi": "DiffHi", "difflilo": "DiffLILo",
                      "difflihi": "DiffLIHi", "diffiwlo": "DiffIWLo", "diffiwhi": "DiffIWHi",
                      "difflwlo": "DiffLWLo", "difflwhi": "DiffLWHi", "diffillo": "DiffILLo",
                      "diffilhi": "DiffILHi", "difflwhlo": "DiffLWHalfLo",
                      "difflwhhi": "DiffLWHalfHi"}.get(key) or {
                      "lcsfall": "LcsFall", "wsumfall": "WsumFall", "indepfall": "IndepFall",
                      "linfall": "LinFall", "lcstie": "LcsTie", "wsumtie": "WsumTie",
                      "indeptie": "IndepTie", "lintie": "LinTie", "lcshalf": "LcsHalf",
                      "wsumhalf": "WsumHalf", "indephalf": "IndepHalf", "linhalf": "LinHalf",
                      "csfall": "CsFall", "cstie": "CsTie", "cshalf": "CsHalf"}[key]
                val = f"{100 * v:+.1f}" if key.startswith("diff") else f"{100 * v:.0f}"
                L.append(f"\\newcommand{{\\vn{kt}{t.title()}{qt}}}{{{val}}}")
        open(args.macros, "w").write("\n".join(L) + "\n")
        print(f"wrote {args.macros}")
    return 0


def _rows(d, arm, ro):
    return {(r["ladder"], tuple(r["pair"])): r for r in d["pairs"].get(arm, {}).get(ro, [])}


def paired_ci(A_, B_, group, key_a="ok", key_b="ok", n=BOOT, seed=SEED):
    """Difference of satisfaction rates (A - B) on shared pairs, family-cluster bootstrap."""
    keys = [k for k in A_ if k in B_ and (group is None or A_[k]["type"] in group)]
    fam = defaultdict(list)
    for k in keys:
        fam[A_[k]["family"]].append((float(A_[k][key_a]), float(B_[k][key_b])))
    F = list(fam.values())
    point = sum(a - b for f in F for a, b in f) / sum(len(f) for f in F)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [rng.choice(F) for _ in F]
        tot = sum(len(f) for f in s)
        vals.append(sum(a - b for f in s for a, b in f) / tot)
    vals.sort()
    return point, vals[int(0.025 * n)], vals[int(0.975 * n) - 1], len(keys)


def mcnemar_exact(A_, B_, group):
    """Discordant pairs (A right and B wrong, B right and A wrong) and the exact two-sided p."""
    import math
    keys = [k for k in A_ if k in B_ and (group is None or A_[k]["type"] in group)]
    b = sum(bool(A_[k]["ok"]) and not B_[k]["ok"] for k in keys)
    c = sum(bool(B_[k]["ok"]) and not A_[k]["ok"] for k in keys)
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def family_sign(A_, B_, group):
    """Family-clustered sign test: families whose net discordance favours A, favours B, exact p."""
    import math
    from collections import defaultdict as dd
    keys = [k for k in A_ if k in B_ and (group is None or A_[k]["type"] in group)]
    net = dd(int)
    for k in keys:
        net[A_[k]["family"]] += int(bool(A_[k]["ok"]) and not B_[k]["ok"]) - int(bool(B_[k]["ok"]) and not A_[k]["ok"])
    b = sum(v > 0 for v in net.values())
    c = sum(v < 0 for v in net.values())
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def pfmt(p):
    """A p-value for running text and tables: three decimals, or m x 10^-k below 0.001."""
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


def cmd_paired(args):
    d = json.load(open(os.path.join(ROOT, "eval.json")))
    fair = json.load(open(os.path.join(ROOT, "fair_judges", "eval.json")))
    inc, inv = set(E.INCREASE), set(E.INVARIANCE)
    out = {}
    mc = {}
    fs = {}
    for arm, tag in (("graph_gpt6", "Gpt"), ("graph_gptoss", "Oss"), ("pair_gptoss", "PairOss"),
                     ("pair_llama", "PairLlama")):
        L, W = _rows(d, arm, "lambda"), _rows(d, arm, "wsum")
        Dd = _rows(d, arm, "dsum")
        I = _rows(d, arm, "indep")
        Ln = _rows(d, arm, "lin")
        out[f"LcsWsumInc{tag}"] = paired_ci(L, W, inc)
        if I:
            out[f"LcsIndepInc{tag}"] = paired_ci(L, I, inc)
            out[f"IndepWsumInc{tag}"] = paired_ci(I, W, inc)
        if I and Ln:
            out[f"LinWsumInc{tag}"] = paired_ci(Ln, W, inc)
            out[f"IndepLinInc{tag}"] = paired_ci(I, Ln, inc)
            # exact McNemar for the three steps of the chain (third review N31: the bootstrap
            # is anti-conservative when the discordant pairs are few)
            for name, (X_, Y_) in (("Asym", (Ln, W)), ("Curv", (I, Ln)), ("Inter", (L, I)),
                                   ("Total", (L, W))):
                mc[(name, tag)] = mcnemar_exact(X_, Y_, inc)
                fs[(name, tag)] = family_sign(X_, Y_, inc)
        if Dd:
            out[f"LcsDsumInc{tag}"] = paired_ci(L, Dd, inc)
    L = _rows(d, "graph_gpt6", "lambda")
    J = {(r["ladder"], tuple(r["pair"])): r for r in fair["pairs"]["pairwise_verdicts__gpt-6-sol"]}
    out["LcsPairVInc"] = paired_ci(L, J, inc)
    out["LcsPairVInv"] = paired_ci(L, J, inv)
    for k, v in out.items():
        print(k, tuple(round(x, 4) if isinstance(x, float) else x for x in v))
    # Holm over the family of the chain's three steps on the four mined arms (12 tests)
    fam = sorted(((k, v) for k, v in mc.items() if k[0] != "Total"), key=lambda kv: kv[1][2])
    m = len(fam)
    holm, run = {}, 0.0
    for i, (k, v) in enumerate(fam):
        run = max(run, min(1.0, (m - i) * v[2]))
        holm[k] = run
    for k, v in mc.items():
        print("mcnemar", k, v, "holm", holm.get(k))
    if args.macros:
        Lm = ["% Generated by scripts/arr_phaseb.py paired -- do not edit by hand."]
        f = lambda x: f"\\ensuremath{{{100 * x:+.1f}}}"  # noqa: E731
        for k, (p, lo, hi, n) in out.items():
            Lm.append(f"\\newcommand{{\\pc{k}}}{{{f(p)}}}")
            Lm.append(f"\\newcommand{{\\pc{k}Lo}}{{{f(lo)}}}")
            Lm.append(f"\\newcommand{{\\pc{k}Hi}}{{{f(hi)}}}")
            Lm.append(f"\\newcommand{{\\pc{k}N}}{{{n}}}")
        for (name, tag), (b, c, pv) in mc.items():
            Lm.append(f"\\newcommand{{\\mc{name}{tag}B}}{{{b}}}")
            Lm.append(f"\\newcommand{{\\mc{name}{tag}C}}{{{c}}}")
            Lm.append(f"\\newcommand{{\\mc{name}{tag}P}}{{{pfmt(pv)}}}")
            if (name, tag) in holm:
                Lm.append(f"\\newcommand{{\\mc{name}{tag}Holm}}{{{pfmt(holm[(name, tag)])}}}")
        Lm.append(f"\\newcommand{{\\mcFamily}}{{{m}}}")
        for (name, tag), (b, c, pv) in fs.items():
            Lm.append(f"\\newcommand{{\\mc{name}{tag}FamB}}{{{b}}}")
            Lm.append(f"\\newcommand{{\\mc{name}{tag}FamC}}{{{c}}}")
            Lm.append(f"\\newcommand{{\\mc{name}{tag}FamP}}{{{pfmt(pv)}}}")
        open(args.macros, "w").write("\n".join(Lm) + "\n")
        print(f"wrote {args.macros}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["noise", "paired"])
    ap.add_argument("--macros", default=None)
    args = ap.parse_args()
    return {"noise": cmd_noise, "paired": cmd_paired}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
