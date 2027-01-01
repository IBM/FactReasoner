"""Option B, part 1 (review 9): where aggregation matters, on existing LoCoBench data. No model calls.

Plan and predictions: docs/arr2027/coherence/OPTION_B_PLAN.md (B1), fixed before this ran.

* ``reencode``  B1a/Q1. Equivalence-preserving rewrites leave Phi_R unchanged on every world:
                EQV(p) -> ENT(a->b, p) + ENT(b->a, p) and EXC(p) -> CNC(p) + CON(p). Each relation
                of each graph is rewritten with probability 1/2 (20 seeds); the share of pair
                decisions (rise / tie / fall, the paper's tie rule) that change is reported per
                score. The family members are checked numerically on gold and GPT-6 graphs (3 seeds);
                they are invariant by Theorem 1 (R2).
* ``samples``   B1a/Q2. How often the GPT-6 graph-level miner encodes one claim pair differently
                across its five samples (raw sample cache).
* ``soft``      B1b/Q3. Uncertain verdicts: hard CS at the drawn verdicts against
                E_eta[CS] = sum_x eta(x) Phi_R(x) / max Phi_R (a partition function under the prior eta),
                the hard and expected conflict counts, hard LCS and E_eta[Lambda]. Settings: simulated
                calibrated errors (c ~ U(0.5, 0.99), verdict wrong w.p. 1 - c, one draw per ladder, 20
                draws; as scripts/arr_priors.py) and the closed-book GPT-6 verifier (TRUE .85 / UNSURE .5
                / FALSE .15). Declared orders are those of the error-free labels.

    .venv/bin/python scripts/arr_optb_free.py all
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_priors as P  # noqa: E402
import arr_review8_family as F  # noqa: E402
import arr_review8_judges as J  # noqa: E402
import arr_review9_consistency as C  # noqa: E402

E, A = J.E, F.A
OUT = os.path.join(REPO, "results", "arr2027_review9", "optb_free")
SEED = 20261227
SEEDS, FAM_SEEDS, DRAWS = 20, 3, 20


def load():
    E.DATA, E.ROOT = J.DATA, J.ROOT
    items, _f, ladders = E.load()
    arms = {"gold": {iid: E.gold_relations(it) for iid, it in items.items()}}
    for arm in E.MINED:
        m = E.mined_relations(arm)
        if m:
            arms[arm] = m
    return items, ladders, arms


def tup(rels):
    return [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"])) for r in rels]


def xv_of(it):
    return np.array([1 if a["factual"] else 0 for a in sorted(it["atoms"], key=lambda a: a["pos"])])


# --------------------------------------------------------------------------- B1a re-encoding
def reencode(g, rng):
    out = []
    for s, t, ty, p in g:
        if ty == "equivalence" and rng.random() < 0.5:
            out += [(s, t, "entailment", p), (t, s, "entailment", p)]
        elif ty == "exclusive" and rng.random() < 0.5:
            out += [(s, t, "co_necessity", p), (s, t, "contradiction", p)]
        else:
            out.append((s, t, ty, p))
    return out


def cheap_scores(g, x, n):
    sup = [A.is_support(r, x) for r in g]
    return {"ccount": -float(sum(not s for s in sup)), "count": float(sum(1 if s else -1 for s in sup)),
            "supcount": float(sum(sup)),
            "wsum": float(sum(r[3] * (1 if s else -1) for r, s in zip(g, sup))),
            "indep": float(A.independent_evidence(np.full(n, 0.5), g, x))}


def family_scores(g, x, n):
    fam, U, Cx, _ = F.family(n, g, x, alphas=(0.0, 1.0, math.inf))
    return {"cs": math.exp(fam[math.inf]), "lcs": A.lcs_flat(fam[1.0], n), "L0": fam[0.0]}


def decisions(ladders, val):
    """(ladder, i, j) -> -1 / 0 / +1 with the paper's relative tie."""
    out = {}
    for lad in ladders:
        v = [val.get(i) for i in lad["item_ids"]]
        if any(a is None for a in v):
            continue
        for i, j in itertools.combinations(range(3), 2):
            d, t = v[j] - v[i], E._thr(v[i], v[j], E.REL_TIE, True)
            out[(lad["ladder_id"], i, j)] = 1 if d > t else (-1 if d < -t else 0)
    return out


def run_reencode(items, ladders, arms):
    res = {}
    for arm, rels in arms.items():
        base_g = {iid: tup(r) for iid, r in rels.items()}
        n_of = {iid: items[iid]["num_atoms"] for iid in base_g}
        x_of = {iid: xv_of(items[iid]) for iid in base_g}
        touched = sum(any(r[2] in ("equivalence", "exclusive") for r in g) for g in base_g.values())
        kinds = ["ccount", "count", "supcount", "wsum", "indep"]
        fam_kinds = ["cs", "lcs", "L0"] if arm in ("gold", "graph_gpt6") else []
        base = {iid: cheap_scores(g, x_of[iid], n_of[iid]) for iid, g in base_g.items()}
        if fam_kinds:
            for iid, g in base_g.items():
                base[iid] |= family_scores(g, x_of[iid], n_of[iid])
        bdec = {k: decisions(ladders, {i: s[k] for i, s in base.items()}) for k in kinds + fam_kinds}
        changed = defaultdict(list)
        maxdiff = defaultdict(float)
        for seed in range(SEEDS):
            rng = random.Random(SEED + seed)
            gg = {iid: reencode(g, rng) for iid, g in sorted(base_g.items())}
            sc = {iid: cheap_scores(g, x_of[iid], n_of[iid]) for iid, g in gg.items()}
            if fam_kinds and seed < FAM_SEEDS:
                for iid, g in gg.items():
                    sc[iid] |= family_scores(g, x_of[iid], n_of[iid])
                    for k in fam_kinds:
                        maxdiff[k] = max(maxdiff[k], abs(sc[iid][k] - base[iid][k]))
            for k in kinds + (fam_kinds if seed < FAM_SEEDS else []):
                d = decisions(ladders, {i: s[k] for i, s in sc.items()})
                ch = sum(d[key] != bdec[k][key] for key in d)
                changed[k].append(ch / max(1, len(d)))
        res[arm] = {"graphs": len(base_g), "graphs_with_eqv_or_exc": touched,
                    "changed_pct": {k: 100 * float(np.mean(v)) for k, v in changed.items()},
                    "changed_pct_max": {k: 100 * float(np.max(v)) for k, v in changed.items()},
                    "family_max_abs_diff": dict(maxdiff)}
        print(arm, json.dumps(res[arm]["changed_pct"]), touched, flush=True)
    return res


# --------------------------------------------------------------------------- B1a/Q2 samples
def run_samples():
    files = glob.glob(os.path.join(J.ROOT, "samples", "gpt-6-sol", "graph", "*.json"))
    cats = Counter()
    for p in files:
        try:
            S = json.load(open(p))["samples"]
        except Exception:  # noqa: BLE001
            continue
        seen = defaultdict(list)  # unordered pair -> list of (coupling, directed?) per sample
        for s in S:
            try:
                rels = json.loads(s["text"])
            except Exception:  # noqa: BLE001
                continue
            per = defaultdict(set)
            for r in rels:
                a, b, cp = r.get("source"), r.get("target"), r.get("coupling")
                if a is None or b is None or a == b:
                    continue
                key = (min(a, b), max(a, b))
                tag = cp if cp != "entailment" else ("ent>" if a < b else "ent<")
                per[key].add(tag)
            for k, v in per.items():
                seen[k].append(frozenset(v))
        for k, enc in seen.items():
            if len(enc) < 2:
                continue
            cats["pairs_in_2plus"] += 1
            allc = set().union(*enc)
            if len(set(enc)) == 1:
                cats["same_encoding"] += 1
                continue
            if "equivalence" in allc and ({"ent>", "ent<"} & allc):
                cats["eqv_vs_ent"] += 1
            elif "exclusive" in allc and ({"contradiction", "co_necessity"} & allc):
                cats["exc_vs_con_or_cnc"] += 1
            elif allc == {"ent>", "ent<"}:
                cats["ent_direction"] += 1
            elif "none" in allc and len(allc - {"none"}) <= 1:
                cats["none_vs_coupling"] += 1
            else:
                cats["other"] += 1
    n = cats["pairs_in_2plus"]
    out = {"files": len(files), "counts": dict(cats),
           "pct": {k: 100 * v / n for k, v in cats.items() if k != "pairs_in_2plus"}}
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------- B1b soft verdicts
def soft_rows(items, ladders, rels, setting, rng, ver):
    """Synthetic ladders (one per draw) and their values per score."""
    vals = defaultdict(dict)
    lads = []
    grids = {}
    for lad in ladders:
        its = [items[i] for i in lad["item_ids"]]
        if any(i not in rels for i in lad["item_ids"]):
            continue
        atoms = sorted(its[0]["atoms"], key=lambda a: a["pos"])
        n = len(atoms)
        lab = np.array([1 if a["factual"] else 0 for a in atoms])
        if n not in grids:
            grids[n] = A.World.grid(n)
        X = grids[n]
        G = [tup(rels[it["id"]]) for it in its]
        LP = [F.log_phi(X, g) if g else np.zeros(len(X)) for g in G]
        lpi_flat = A.log_prior_mass(X, np.full(n, 0.5))
        logZ = [A.logsumexp(lpi_flat + lp) for lp in LP]
        if setting == "verifier":
            v = [ver.get((lad["family_id"], a["text"])) for a in atoms]
            draws = [(np.array([1 if a == "TRUE" else 0 for a in v]),
                      np.array([0.85 if a == "TRUE" else (0.15 if a == "FALSE" else 0.5) for a in v]))]
        else:
            draws = []
            for _ in range(DRAWS):
                c = np.array([rng.uniform(0.5, 0.99) for _ in range(n)])
                right = np.array([rng.random() < ci for ci in c])
                x = np.where(right, lab, 1 - lab)
                draws.append((x, np.where(x == 1, c, 1 - c)))
        for d, (x, eta) in enumerate(draws):
            eta = np.clip(eta, 1e-9, 1 - 1e-9)
            lpe = A.log_prior_mass(X, eta)
            pe = np.exp(lpe)
            wx = F.windex(x)
            ids = []
            for it, g, lp, lz in zip(its, G, LP, logZ):
                k = f"{it['id']}#{d}"
                ids.append(k)
                mx = lp.max()
                vals["cs_hard"][k] = math.exp(lp[wx] - mx)
                vals["cs_soft"][k] = math.exp(A.logsumexp(lpe + lp) - mx)
                vals["ccount_hard"][k] = -float(sum(not A.is_support(r, x) for r in g))
                vals["ccount_soft"][k] = -float(sum(P.viol_prob(eta, s, t, ty) for s, t, ty, p in g))
                lam = lp[wx] - lz
                vals["lcs_hard"][k] = A.lcs_flat(lam, n)
                vals["lam_soft"][k] = float((pe * lp).sum() - lz)
            lads.append({"type": lad["type"], "family_id": lad["family_id"],
                         "ladder_id": f"{lad['ladder_id']}#{d}", "item_ids": ids})
    return lads, vals


def run_soft(items, ladders, arms):
    ver = {}
    for line in open(os.path.join(P.V.OUT, "verdicts__gpt-6-sol.jsonl")):
        r = json.loads(line)
        if r.get("ok"):
            ver[tuple(r["key"])] = r["answer"]
    unit = {"cs_hard": True, "cs_soft": True, "lcs_hard": True}
    res = {}
    for arm in ("gold", "graph_gpt6"):
        for setting in ("calibrated", "verifier"):
            rng = random.Random(SEED)
            lads, vals = soft_rows(items, ladders, arms[arm], setting, rng, ver)
            for k, val in vals.items():
                u = unit.get(k, False)
                rows = E.pair_rows(lads, lambda i: val.get(i), E.REL_TIE,
                                   (lambda i: val.get(i)) if u else None, rel=True)
                res[f"{arm}:{setting}:{k}"] = C.split_metrics(rows, u)
                m = res[f"{arm}:{setting}:{k}"]
                print(arm, setting, k, "viol rise %.1f fall %.1f | kept %.1f" % (
                    100 * m["viol"]["rise"][0], 100 * m["viol"]["fall"][0], 100 * m["viol"]["kept"][0]),
                    flush=True)
    return res


# --------------------------------------------------------------------------- macros
def write_macros(path):
    L = ["% Generated by scripts/arr_optb_free.py macros -- do not edit by hand."]
    m = lambda k, v: L.append(f"\\newcommand{{\\rz{k}}}{{{v}}}")  # noqa: E731
    f1 = lambda x: f"{x:.1f}"  # noqa: E731
    R = json.load(open(os.path.join(OUT, "reencode.json")))
    # Pairwise Nemotron is recorded but not in the paper (dropped 2027-01-01): no macros, not in ranges.
    R = {a: r for a, r in R.items() if a not in ("pair_nemotron",)}
    tag = {"gold": "Gold", **{a: v[0] for a, v in E.MINED.items()}}
    KT = {"ccount": "Ccount", "count": "Count", "supcount": "Supcount", "wsum": "Wsum",
          "indep": "Indep", "cs": "Cs", "lcs": "Lcs", "L0": "Cl"}
    for arm, r in R.items():
        for k, v in r["changed_pct"].items():
            m(f"{tag[arm]}Changed{KT[k]}", f1(v))
        m(f"{tag[arm]}Touched", r["graphs_with_eqv_or_exc"])
    for k in ("ccount", "count", "supcount", "wsum", "indep"):
        vals = [r["changed_pct"][k] for r in R.values()]
        m(f"Changed{KT[k]}Min", f"{min(vals):.0f}")
        m(f"Changed{KT[k]}Max", f"{max(vals):.0f}")
    t = [r["graphs_with_eqv_or_exc"] for r in R.values()]
    m("TouchedMin", min(t))
    m("TouchedMax", max(t))
    m("Graphs", next(iter(R.values()))["graphs"])
    Sm = json.load(open(os.path.join(OUT, "samples.json")))
    m("SamplePairs", f"{Sm['counts']['pairs_in_2plus']:,}".replace(",", "{,}"))
    for k, n in (("same_encoding", "Same"), ("eqv_vs_ent", "EqvEnt"), ("exc_vs_con_or_cnc", "Exc"),
                 ("ent_direction", "Dir"), ("none_vs_coupling", "None")):
        m(f"Sample{n}Pct", f"{Sm['pct'].get(k, 0):.2f}" if n != "Same" else f1(Sm["pct"][k]))
    m("SampleEquivPct", f"{Sm['pct'].get('eqv_vs_ent', 0) + Sm['pct'].get('exc_vs_con_or_cnc', 0):.1f}")
    So = json.load(open(os.path.join(OUT, "soft.json")))
    ST = {"cs_hard": "CsHard", "cs_soft": "CsSoft", "ccount_hard": "CcHard", "ccount_soft": "CcSoft",
          "lcs_hard": "LcsHard", "lam_soft": "LamSoft"}
    for key, v in So.items():
        arm, setting, sc = key.split(":")
        t_ = {"gold": "Gold", "graph_gpt6": "Gpt"}[arm] + {"calibrated": "Cal", "verifier": "Ver"}[setting] + ST[sc]
        for k, kk in (("rise", "Rise"), ("fall", "Fall"), ("kept", "Kept")):
            m(t_ + kk, f1(100 * v["viol"][k][0]))
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {len(L) - 1} macros -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("reencode", "samples", "soft", "all", "macros"))
    ap.add_argument("--macros", default=os.path.join(REPO, "docs", "arr2027", "coherence",
                                                     "numbers_optb_free.tex"))
    args = ap.parse_args()
    if args.part == "macros":
        write_macros(args.macros)
        return 0
    os.makedirs(OUT, exist_ok=True)
    parts = ("reencode", "samples", "soft") if args.part == "all" else (args.part,)
    items = ladders = arms = None
    if {"reencode", "soft"} & set(parts):
        items, ladders, arms = load()
    for part in parts:
        res = {"reencode": lambda: run_reencode(items, ladders, arms), "samples": run_samples,
               "soft": lambda: run_soft(items, ladders, arms)}[part]()
        json.dump(res, open(os.path.join(OUT, f"{part}.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
