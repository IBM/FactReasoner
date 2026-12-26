"""The score family Lambda_alpha, the intrinsic inconsistency U(R) and the premise-gated variant
(coherence paper, eighth review, plan items T2.20 and the checks for T1.9-T1.11). Offline.

Fixed claims, product prior pi, committed world x*. Each relation r has scope (s_r, t_r), forbidden
set V(kappa_r), weight p_r, w_r = -log(1 - p_r) and factor psi_r = 1 - p_r on V(kappa_r), else 1;
Phi_R = prod_r psi_r and rho_R(x) = Phi_R(x) / Phi_R(x*). The family:

    Lambda_alpha(R) = -(1/alpha) log E_pi[rho_R^alpha]   (alpha > 0),
    Lambda_0        = -E_pi[log rho_R]  (= the clause evidence Lambda^cl),
    Lambda_1        = Lambda = log P_R(x*) / pi(x*)       (LCS is its [0, 1] reading),
    Lambda_inf      = -log max_x rho_R(x) = U(R) - C(x*),

with C(x*) = sum of w_r over the relations x* violates and U(R) = min_x sum of w_r over the
relations x violates (truth-independent; 0 iff R is jointly satisfiable).

Parts (each writes into results/arr2027_review8/family/family.json):

* ``identity_checks``: random small MRFs (n <= 6), claims (a)-(g) of the plan against a slow
  reference implementation. Fast; exercised by tests/test_arr_review8_family.py.
* LoCoBench test split, gold and every mined arm of scripts/arr_slot3_eval.py:
  (1) Increase rise / fall / tie and Invariance kept for every alpha, decided exactly as
      arr_slot3_eval.py decides the clause evidence (relative tie REL_TIE on the value in nats);
  (2) the semantic order rho_hi <= rho_lo against the syntactic dominance of Def. 4;
  (3) U(R) per arm and ladder type;
  (4) the premise-gated Lambda and Lambda^cl;
  (5) the verdict flip on gold graphs.
* U(R) on the mined natural-text graphs (ContraDoc, ChatProtect, SummEval, ASAP 2.0).

    .venv/bin/python scripts/arr_review8_family.py \\
        --macros docs/arr2027/coherence/numbers_r8_family.tex
"""

from __future__ import annotations

import argparse
import itertools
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

import arr_coherence_eval as A  # noqa: E402
import arr_slot3_eval as E  # noqa: E402

OUT = os.path.join(REPO, "results", "arr2027_review8", "family")
INF = math.inf
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, INF)
ATAG = {0.0: "Zero", 0.25: "Quarter", 0.5: "Half", 1.0: "One", 2.0: "Two", 4.0: "Four",
        INF: "Inf"}
COUPLINGS = tuple(A.VIOLATED)
SEM_TOL = 1e-12  # relative tolerance on rho (absolute on log rho) for the semantic order
PREFIX = "rfFm"
HEADLINE = ("gold", "graph_gpt6", "graph_gptoss", "pair_gptoss", "pair_llama")


def akey(a):
    return "inf" if a == INF else f"{a:g}"


# --------------------------------------------------------------------------- the family
def log_phi(X, rels):
    """log Phi_R on every row of X (A's clamp of p, as the paper's evaluation)."""
    return A.penalty_logpot(X, rels)


def weight(p):
    return -math.log(1.0 - A._clamp(p))


def committed_cost(rels, x):
    """C(x*): the total weight of the relations x* violates."""
    return float(sum(weight(r[3]) for r in rels if not A.is_support(r, x)))


def windex(x):
    return int(sum(int(b) << i for i, b in enumerate(x)))


def family_from_logs(lpi, lr, alphas=ALPHAS):
    """Lambda_alpha from log pi and log rho over all worlds."""
    out = {}
    for a in alphas:
        if a == 0:
            out[a] = float(-(np.exp(lpi) * lr).sum())
        elif a == INF:
            out[a] = float(-lr.max())
        else:
            out[a] = float(-A.logsumexp(lpi + a * lr) / a)
    return out


def family(n, rels, x, pri=None, alphas=ALPHAS):
    """Every Lambda_alpha, U(R) and C(x*) by enumeration (n <= ~16)."""
    pri = np.full(n, 0.5) if pri is None else np.asarray(pri, float)
    X = A.World.grid(n)
    lp = log_phi(X, rels)
    lpi = A.log_prior_mass(X, pri)
    lr = lp - lp[windex(x)]
    out = family_from_logs(lpi, lr, alphas)
    return out, float(-lp.max()) if rels else 0.0, committed_cost(rels, x), lr


def lcs_alpha(lam_a, a, log_u0):
    """The [0, 1] reading of Lambda_alpha: LCS of the tempered graph R^(alpha), since
    alpha Lambda_alpha(R) = Lambda(R^(alpha)). Defined for 0 < alpha < inf."""
    return A.odds_lcs(a * lam_a, log_u0)


# --------------------------------------------------------------------------- U(R), exact
def _components(n, rels):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s, t, _ty, _p in rels:
        parent[find(s)] = find(t)
    g = defaultdict(list)
    for i in range(n):
        g[find(i)].append(i)
    return [sorted(v) for v in g.values()]


def _min_sum_ve(n, rels, max_width=22):
    """min_x sum_r w_r 1[x_{e_r} in V_r] by min-sum variable elimination (min-fill order)."""
    factors = []
    for s, t, ty, p in rels:
        w = weight(p)
        if s == t:
            c = np.zeros(2)
            for a, b in A.VIOLATED[ty]:
                if a == b:
                    c[a] += w
            factors.append(((s,), c))
            continue
        c = np.zeros((2, 2))
        for a, b in A.VIOLATED[ty]:
            c[a, b] += w
        if s > t:
            s, t, c = t, s, c.T
        factors.append(((s, t), c))
    adj = defaultdict(set)
    for vs, _ in factors:
        for u in vs:
            adj[u].update(v for v in vs if v != u)
    remaining = set(range(n))
    total, width = 0.0, 0
    while remaining:
        def fill(v):
            nb = list(adj[v] & remaining)
            return sum(1 for i in range(len(nb)) for j in range(i + 1, len(nb))
                       if nb[j] not in adj[nb[i]])
        v = min(remaining, key=lambda u: (fill(u), len(adj[u] & remaining), u))
        nb = sorted(adj[v] & remaining)
        width = max(width, len(nb))
        if len(nb) > max_width:
            raise ValueError(f"induced width {len(nb)} > {max_width}")
        bucket = [f for f in factors if v in f[0]]
        if not bucket:  # an isolated variable costs nothing
            remaining.discard(v)
            continue
        factors = [f for f in factors if v not in f[0]]
        scope = sorted({u for vs, _ in bucket for u in vs})
        acc = np.zeros([2] * len(scope))
        for vs, c in bucket:
            shape = [2 if u in vs else 1 for u in scope]
            acc = acc + c.reshape(shape)  # vs is sorted, so its axes are in scope order
        new = acc.min(axis=scope.index(v))
        rest = tuple(u for u in scope if u != v)
        if rest:
            factors.append((rest, new))
        else:
            total += float(new)
        for a in nb:
            adj[a].update(b for b in nb if b != a)
            adj[a].discard(v)
        remaining.discard(v)
    for vs, c in factors:  # only constant factors can remain
        total += float(np.min(c))
    return total, width


def intrinsic_inconsistency(n, rels, enum_max=16):
    """U(R) = min over worlds of the violated weight, summed over connected components."""
    total = 0.0
    for comp in _components(n, rels):
        cs = set(comp)
        sub = [r for r in rels if r[0] in cs]
        if not sub:
            continue
        idx = {v: k for k, v in enumerate(comp)}
        loc = [(idx[s], idx[t], ty, p) for s, t, ty, p in sub]
        if len(comp) <= enum_max:
            total += float(-log_phi(A.World.grid(len(comp)), loc).max())
        else:
            total += _min_sum_ve(len(comp), loc)[0]
    return total


# --------------------------------------------------------------------------- identity checks
def _ref_family(n, pri, rels, x, a):
    """Slow reference: plain loops over worlds, psi applied cell by cell, no clamp."""
    def phi(y):
        v = 1.0
        for s, t, ty, p in rels:
            if (y[s], y[t]) in A.VIOLATED[ty]:
                v *= 1.0 - p
        return v

    def prior(y):
        return math.prod(pri[i] if y[i] else 1 - pri[i] for i in range(n))

    f0 = phi(tuple(x))
    W = list(itertools.product((0, 1), repeat=n))
    if a == 0:
        return -sum(prior(y) * math.log(phi(y) / f0) for y in W)
    if a == INF:
        return -math.log(max(phi(y) / f0 for y in W))
    return -math.log(sum(prior(y) * (phi(y) / f0) ** a for y in W)) / a


def _rand_graph(rng, n, kmax=8):
    rels = []
    for _ in range(rng.randint(1, kmax)):
        s, t = rng.sample(range(n), 2)
        rels.append((s, t, rng.choice(COUPLINGS), rng.uniform(0.05, 0.95)))
    if rels and rng.random() < 0.5:  # a parallel copy
        s, t, ty, _p = rng.choice(rels)
        rels.append((s, t, ty, rng.uniform(0.05, 0.95)))
    return rels


def _rand_case(rng, nmin=2, nmax=6):
    n = rng.randint(nmin, nmax)
    pri = [rng.uniform(0.05, 0.95) for _ in range(n)]
    x = [rng.randint(0, 1) for _ in range(n)]
    return n, pri, x, _rand_graph(rng, n)


def _sem(lr_hi, lr_lo, tol=SEM_TOL):
    """Semantic comparison of two graphs at one x*: 'forward' (hi strictly above lo), 'equal',
    'backward' or 'incomparable'."""
    le = bool(np.all(lr_hi <= lr_lo + tol))
    ge = bool(np.all(lr_hi >= lr_lo - tol))
    if le and ge:
        return "equal"
    if le:
        return "forward"
    if ge:
        return "backward"
    return "incomparable"


def _improve_semantic(rng, n, rels, x):
    """A graph R' with R' >= R semantically (and usually not syntactically): one of an
    elementary improvement, a support's coupling strengthened to one with a larger forbidden set
    that x* still satisfies, or two parallel supports merged into one at least as strong."""
    R = list(rels)
    kind = rng.choice(("add_support", "raise_support", "drop_conflict", "lower_conflict",
                       "strengthen", "merge"))
    sup = [i for i, r in enumerate(R) if A.is_support(r, x)]
    con = [i for i, r in enumerate(R) if not A.is_support(r, x)]
    if kind == "add_support":
        for _ in range(50):
            s, t = rng.sample(range(n), 2)
            ty = rng.choice(COUPLINGS)
            if (x[s], x[t]) not in A.VIOLATED[ty]:
                return R + [(s, t, ty, rng.uniform(0.05, 0.95))], kind
    if kind == "raise_support" and sup:
        i = rng.choice(sup)
        s, t, ty, p = R[i]
        R[i] = (s, t, ty, rng.uniform(p, 0.97))
        return R, kind
    if kind == "drop_conflict" and con:
        R.pop(rng.choice(con))
        return R, kind
    if kind == "lower_conflict" and con:
        i = rng.choice(con)
        s, t, ty, p = R[i]
        R[i] = (s, t, ty, rng.uniform(0.0, p))
        return R, kind
    if kind == "strengthen" and sup:
        i = rng.choice(sup)
        s, t, ty, p = R[i]
        sup_ty = [u for u in COUPLINGS if set(A.VIOLATED[u]) > set(A.VIOLATED[ty])
                  and (x[s], x[t]) not in A.VIOLATED[u]]
        if sup_ty:
            R[i] = (s, t, rng.choice(sup_ty), p)
            return R, kind
    if kind == "merge" and sup:
        s, t, ty, p = R[rng.choice(sup)]
        q = rng.uniform(0.05, 0.6)
        lo = R + [(s, t, ty, q)]  # lo: two parallel supports p, q; hi: one at >= 1-(1-p)(1-q)
        hi = R + [(s, t, ty, min(0.99, 1 - (1 - p) * (1 - q) + rng.uniform(0, 0.05)))]
        return (lo, hi), kind
    return None, kind


def identity_checks(trials=400, seed=20261226):
    """Claims (a)-(g) of the review-8 plan on random small MRFs. Returns a report dict whose
    ``ok`` is True iff every claim holds within ``tol``; ``counterexamples`` lists failures."""
    rng = random.Random(seed)
    tol = 1e-9
    fin = [a for a in ALPHAS if a != INF]
    rep = {k: {"checked": 0, "max_err": 0.0, "fail": 0} for k in
           ("ref_impl", "lam0_is_clause", "lam1_is_lambda", "a_tempered", "b_nonincreasing",
            "c_bound", "d_inf_is_U_minus_C", "e_semantic_strict", "e_inf_strict",
            "f_additive", "g_flip_all_alpha", "U_ve", "limits", "e_numeric_ties")}
    cex = []

    def note(k, err, case=None, ok=None):
        r = rep[k]
        r["checked"] += 1
        r["max_err"] = max(r["max_err"], float(err))
        bad = (err > tol) if ok is None else (not ok)
        if bad:
            r["fail"] += 1
            if case is not None and len(cex) < 20:
                cex.append({"claim": k, **case})

    for _ in range(trials):
        n, pri, x, rels = _rand_case(rng)
        fam, U, C, lr = family(n, rels, x, pri)
        case = {"n": n, "pri": pri, "x": x, "rels": rels}
        for a in ALPHAS:
            note("ref_impl", abs(fam[a] - _ref_family(n, pri, rels, x, a)), case)
        note("lam0_is_clause", abs(fam[0.0] - A.clause_evidence(np.array(pri), rels, x)), case)
        note("lam1_is_lambda", abs(fam[1.0] - A.confirmation(np.array(pri), rels, x)), case)
        for a in fin[1:]:
            temp = [(s, t, ty, 1 - (1 - p) ** a) for s, t, ty, p in rels]
            note("a_tempered", abs(fam[a] - A.confirmation(np.array(pri), temp, x) / a), case)
        seq = [fam[a] for a in ALPHAS]
        note("b_nonincreasing", max(0.0, max(b - a for a, b in zip(seq, seq[1:]))), case)
        lpx = math.log(math.prod(pri[i] if x[i] else 1 - pri[i] for i in range(n)))
        for a in fin[1:]:
            note("c_bound", max(0.0, fam[a] + lpx / a), case)
        # (d) U from an independent brute-force minimum over worlds
        Ub = min(sum(-math.log(1 - p) for s, t, ty, p in rels if (y[s], y[t]) in A.VIOLATED[ty])
                 for y in itertools.product((0, 1), repeat=n))
        note("d_inf_is_U_minus_C", abs(fam[INF] - (Ub - C)), case)
        note("U_ve", abs(_min_sum_ve(n, rels)[0] - Ub), case)
        note("U_ve", abs(intrinsic_inconsistency(n, rels) - Ub), case)
        # limits alpha -> 0 and alpha -> inf
        f = family(n, rels, x, pri, (1e-7, 1e5))[0]
        note("limits", abs(f[1e-7] - fam[0.0]), case, ok=abs(f[1e-7] - fam[0.0]) < 1e-5)
        note("limits", abs(f[1e5] - fam[INF]), case, ok=abs(f[1e5] - fam[INF]) < 1e-3)
        # (e) semantic order: improvements (incl. non-syntactic ones)
        res, kind = _improve_semantic(rng, n, rels, x)
        if res is not None:
            lo, hi = res if kind == "merge" else (rels, res)
            fl, _, _, lrl = family(n, lo, x, pri)
            fh, _, _, lrh = family(n, hi, x, pri)
            sem = _sem(lrh, lrl)
            c2 = {**case, "lo": lo, "hi": hi, "kind": kind, "sem": sem}
            note("e_semantic_strict", 0.0, c2, ok=sem in ("forward", "equal"))
            if sem == "forward":
                for a in fin:
                    # A step below double precision (large alpha, the changed worlds carry
                    # rho^alpha ~ 1e-16 of the mass) is a numerical tie, counted apart.
                    tied = abs(fh[a] - fl[a]) <= 1e-12 * max(1.0, abs(fl[a]))
                    rep["e_numeric_ties"]["checked"] += 1
                    rep["e_numeric_ties"]["fail"] += tied and not fh[a] > fl[a]
                    note("e_semantic_strict", 0.0, {**c2, "alpha": a}, ok=fh[a] > fl[a] or tied)
                rep["e_inf_strict"]["checked"] += 1
                if not fh[INF] > fl[INF] + 1e-12:
                    rep["e_inf_strict"]["fail"] += 1  # expected: Lambda_inf only weakly monotone
                    if fh[INF] < fl[INF] - 1e-12:
                        cex.append({"claim": "e_inf_weak_violated", **c2})
        # (f) additivity over two graphs on disjoint claim sets
        n1, n2 = rng.randint(2, 3), rng.randint(2, 3)
        r1, r2 = _rand_graph(rng, n1, 4), _rand_graph(rng, n2, 4)
        p1 = [rng.uniform(.05, .95) for _ in range(n1 + n2)]
        x1 = [rng.randint(0, 1) for _ in range(n1 + n2)]
        r12 = r1 + [(s + n1, t + n1, ty, p) for s, t, ty, p in r2]
        F1, U1, _, _ = family(n1, r1, x1[:n1], p1[:n1])
        F2, U2, _, _ = family(n2, r2, x1[n1:], p1[n1:])
        F12, U12, _, _ = family(n1 + n2, r12, x1, p1)
        for a in ALPHAS:
            note("f_additive", abs(F12[a] - F1[a] - F2[a]), {"r1": r1, "r2": r2, "alpha": a})
        note("f_additive", abs(U12 - U1 - U2), {"r1": r1, "r2": r2, "what": "U"})
        # (g) flipping x*_i changes every Lambda_alpha by C(x*) - C(x*'), i.e. by
        # sum over r containing i of +w_r (violated -> satisfied) or -w_r (satisfied -> violated)
        i = rng.randrange(n)
        y = list(x)
        y[i] = 1 - y[i]
        fy = family(n, rels, y, pri)[0]
        pred = sum((weight(r[3]) if not A.is_support(r, x) else -weight(r[3]))
                   for r in rels if i in (r[0], r[1]) and A.is_support(r, x) != A.is_support(r, y))
        for a in ALPHAS:
            note("g_flip_all_alpha", abs((fy[a] - fam[a]) - pred), {**case, "flip": i, "alpha": a})
    ok = all(v["fail"] == 0 for k, v in rep.items() if k not in ("e_inf_strict", "e_numeric_ties"))
    # Named examples: the review's T2 counterexample (order reversal across alpha), T3
    # (an unsatisfiable set scoring neutral) and the weak strictness of Lambda_inf.
    ex = {}
    x3 = [1, 1, 1]
    RA = [(2, 1, "entailment", 0.47)]
    RB = [(1, 0, "contradiction", 0.47), (0, 1, "equivalence", 0.925)]
    fa, fb = family(3, RA, x3, alphas=(1.0, 3.0))[0], family(3, RB, x3, alphas=(1.0, 3.0))[0]
    ex["T2_reversal"] = {"A": fa, "B": fb}
    Rt = [(0, 1, "contradiction", .9), (0, 1, "entailment", .9), (1, 0, "entailment", .9),
          (0, 1, "co_necessity", .9)]
    ft, Ut, Ct, _ = family(2, Rt, [1, 1])
    ex["T3_unsat"] = {"lcs": A.lcs_flat(ft[1.0], 2), "U": Ut, "C": Ct,
                      "lam": {akey(a): v for a, v in ft.items()},
                      "con_alone_lcs": A.lcs_flat(family(2, Rt[:1], [1, 1])[0][1.0], 2)}
    fe, _, _, _ = family(2, [], [1, 1])
    fs, _, _, _ = family(2, [(0, 1, "entailment", .9)], [1, 1])
    ex["inf_weak"] = {"empty": fe[INF], "one_support": fs[INF], "lam1_empty": fe[1.0],
                      "lam1_support": fs[1.0]}
    return {"ok": ok, "trials": trials, "seed": seed, "tol": tol, "checks": rep,
            "counterexamples": cex, "examples": ex}


# --------------------------------------------------------------------------- LoCoBench
def gate(tup, x, any_end=False):
    """Premise gating: drop every support (relation x* satisfies) whose source claim is false at
    x* (``any_end``: whose source or target is false); conflicts are always kept."""
    out = []
    for r in tup:
        if A.is_support(r, x) and (x[r[0]] == 0 or (any_end and x[r[1]] == 0)):
            continue
        out.append(r)
    return out


def score_arm(items, rels_by_item):
    sc = {}
    for iid, rels in rels_by_item.items():
        it = items[iid]
        atoms = sorted(it["atoms"], key=lambda a: a["pos"])
        n = len(atoms)
        xv = np.array([1 if a["factual"] else 0 for a in atoms])
        tup = [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
               for r in rels]
        fam, U, C, _ = family(n, tup, xv)
        lu0 = -n * math.log(2)
        row = {"n": n, "graph": tup, "xv": xv, "U": U, "C": C,
               "lcs": A.lcs_flat(fam[1.0], n), "nrel": len(tup)}
        for a, v in fam.items():
            row[f"L{akey(a)}"] = v
            if 0 < a < INF:
                row[f"S{akey(a)}"] = lcs_alpha(v, a, lu0)
        for tag, any_end in (("g", False), ("ga", True)):
            g = gate(tup, xv, any_end)
            fg = family(n, g, xv, alphas=(0.0, 1.0))[0]
            row[f"{tag}L0"], row[f"{tag}L1"] = fg[0.0], fg[1.0]
            row[f"{tag}S1"] = A.lcs_flat(fg[1.0], n)
            row[f"{tag}drop"] = len(tup) - len(g)
        sc[iid] = row
    return sc


def outcomes(ladders, sc, key, tol_key=None):
    """Rise / fall / tie on Increase pairs and kept on Invariance pairs, overall and per type,
    decided as arr_slot3_eval.py decides the clause evidence (relative REL_TIE on the value);
    tolerant numbers at TOL on ``tol_key``'s scale (default: the value itself, in nats)."""
    val = lambda i: sc[i][key] if i in sc else None  # noqa: E731
    tv = (lambda i: sc[i][tol_key] if i in sc else None) if tol_key else val  # noqa: E731
    rows = E.pair_rows(ladders, val, E.REL_TIE, tv, rel=True)
    out = {}
    for grp, types in (("inc", E.INCREASE), ("inv", E.INVARIANCE)):
        for t in (None,) + types:
            R = [r for r in rows if r["type"] in (types if t is None else (t,))]
            k = grp if t is None else t
            if grp == "inc":
                out[k] = {"rise": sum(r["ok"] for r in R), "tie": sum(r["tie"] for r in R),
                          "fall": sum(not r["ok"] and not r["tie"] for r in R),
                          "rise_tol": sum(r["ok_tol"] for r in R), "n": len(R)}
            else:
                out[k] = {"kept": sum(r["ok"] for r in R), "kept_tol": sum(r["ok_tol"] for r in R),
                          "n": len(R)}
    # SIGN by rung step: 01 = derive F -> no link, 12 = no link -> refute F, 02 = the span.
    for st_ in ((0, 1), (1, 2), (0, 2)):
        R = [r for r in rows if r["type"] == "SIGN" and tuple(r["pair"]) == st_]
        out[f"SIGN_{st_[0]}{st_[1]}"] = {"rise": sum(r["ok"] for r in R), "tie": sum(r["tie"] for r in R),
                                         "fall": sum(not r["ok"] and not r["tie"] for r in R), "n": len(R)}
    return out


def order_compare(ladders, sc):
    """Increase pairs: syntactic (Def. 4) and semantic order, and every Lambda_alpha's step."""
    lr_cache = {}

    def lr(iid):
        if iid not in lr_cache:
            r = sc[iid]
            lr_cache[iid] = family(r["n"], r["graph"], r["xv"], alphas=())[3]
        return lr_cache[iid]

    rows = []
    for lad in ladders:
        if lad["type"] not in E.INCREASE or any(i not in sc for i in lad["item_ids"]):
            continue
        ids = lad["item_ids"]
        for i, j in itertools.combinations(range(3), 2):
            lo, hi = sc[ids[i]], sc[ids[j]]
            g = A.dominates(hi["graph"], lo["graph"], hi["xv"])
            rv = A.dominates(lo["graph"], hi["graph"], hi["xv"])
            syn = ("forward" if g == "strict" else "equal" if g == "equal" else
                   "backward" if rv == "strict" else "incomparable")
            sem = _sem(lr(ids[j]), lr(ids[i]))
            sem6 = _sem(lr(ids[j]), lr(ids[i]), 1e-6)
            g3 = A.dominates(hi["graph"], lo["graph"], hi["xv"], tol=1e-3)
            rv3 = A.dominates(lo["graph"], hi["graph"], hi["xv"], tol=1e-3)
            syn3 = ("forward" if g3 == "strict" else "equal" if g3 == "equal" else
                    "backward" if rv3 == "strict" else "incomparable")
            d = {akey(a): hi[f"L{akey(a)}"] - lo[f"L{akey(a)}"] for a in ALPHAS}
            rise = {}
            for a in ALPHAS:
                k = f"L{akey(a)}"
                rise[akey(a)] = bool(E.pair_ok("CHAIN", lo[k], hi[k], E.REL_TIE, True))
            rows.append({"ladder": lad["ladder_id"], "type": lad["type"], "pair": [i, j],
                         "syn": syn, "sem": sem, "sem6": sem6, "syn3": syn3, "d": d,
                         "rise": rise})
        if len(lr_cache) > 64:
            lr_cache.clear()
    return rows


def flip_check(items):
    """Flip each claim with at least one gold relation; check Delta Lambda_alpha = C(x*) - C(x*')."""
    rows, maxdev = [], {akey(a): 0.0 for a in ALPHAS}
    for it in items.values():
        rels = E.gold_relations(it)
        atoms = sorted(it["atoms"], key=lambda a: a["pos"])
        n = len(atoms)
        xv = np.array([1 if a["factual"] else 0 for a in atoms])
        tup = [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
               for r in rels]
        base, _, C0, _ = family(n, tup, xv)
        l0 = A.lcs_flat(base[1.0], n)
        for i in range(n):
            deg = sum(i in (s, t) for s, t, _ty, _p in tup)
            if not deg:
                continue
            y = xv.copy()
            y[i] = 1 - y[i]
            fy, _, C1, _ = family(n, tup, y)
            pred = C0 - C1
            for a in ALPHAS:
                maxdev[akey(a)] = max(maxdev[akey(a)], abs(fy[a] - base[a] - pred))
            rows.append({"deg": deg, "dlam": fy[1.0] - base[1.0], "pred": pred,
                         "dlcs": A.lcs_flat(fy[1.0], n) - l0,
                         "flips": sum(A.is_support(r, xv) != A.is_support(r, y) for r in tup),
                         "bound": sum(weight(r[3]) for r in tup if i in (r[0], r[1]))})
    ab = lambda k: [abs(r[k]) for r in rows]  # noqa: E731
    return {"touched": len(rows), "max_dev": maxdev,
            "median_abs_dlam": st.median(ab("dlam")), "median_abs_dlcs": st.median(ab("dlcs")),
            "p90_abs_dlam": float(np.quantile(ab("dlam"), .9)),
            "max_abs_dlam": max(ab("dlam")),
            "median_bound": st.median(ab("bound")),
            "share_zero": sum(abs(r["dlam"]) < 1e-12 for r in rows) / len(rows),
            "share_at_bound": sum(abs(abs(r["dlam"]) - r["bound"]) < 1e-9 for r in rows) / len(rows)}


def two_sided(rels):
    """Necessary for U(R) > 0: the all-false world satisfies ENT, EQV and CON and the all-true
    world ENT, EQV and CNC, so U > 0 needs a CNC or EXC and a CON or EXC relation."""
    tys = {r[2] for r in rels}
    return bool(tys & {"co_necessity", "exclusive"}) and bool(tys & {"contradiction", "exclusive"})


def u_summary(vals):
    v = np.asarray(vals, float)
    pos = v[v > 1e-12]
    return {"n": int(len(v)), "pos": int(len(pos)), "pos_hundredth": int((v > 0.01).sum()),
            "share_pos": float(len(pos) / len(v)) if len(v) else 0.0,
            "median_pos": float(np.median(pos)) if len(pos) else 0.0,
            "q90_pos": float(np.quantile(pos, .9)) if len(pos) else 0.0,
            "max": float(v.max()) if len(v) else 0.0, "mean": float(v.mean()) if len(v) else 0.0}


def locobench():
    E.DATA = os.path.join(REPO, "data", "locobench-slot3-test")
    E.ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
    items, _fams, ladders = E.load()
    arms = {"gold": {iid: E.gold_relations(it) for iid, it in items.items()}}
    for arm in E.MINED:
        m = E.mined_relations(arm)
        if m:
            arms[arm] = m
    res = {}
    type_items = defaultdict(set)
    for lad in ladders:
        type_items[lad["type"]].update(lad["item_ids"])
    for arm, rels in arms.items():
        sc = score_arm(items, rels)
        r = {"n_items": len(sc), "alpha": {}, "alpha_tol_lcs": {}, "gated": {}}
        for a in ALPHAS:
            r["alpha"][akey(a)] = outcomes(ladders, sc, f"L{akey(a)}")
            if 0 < a < INF:
                r["alpha_tol_lcs"][akey(a)] = outcomes(ladders, sc, f"L{akey(a)}", f"S{akey(a)}")
        r["lcs"] = outcomes(ladders, sc, "lcs")  # the paper's decision, on LCS itself
        for g in ("g", "ga"):
            r["gated"][g] = {"L1": outcomes(ladders, sc, f"{g}L1", f"{g}S1"),
                             "L0": outcomes(ladders, sc, f"{g}L0"),
                             "dropped_supports": sum(v[f"{g}drop"] for v in sc.values()),
                             "items_with_drop": sum(v[f"{g}drop"] > 0 for v in sc.values())}
        r["U"] = {"all": u_summary([v["U"] for v in sc.values()])}
        r["U"]["two_sided"] = sum(two_sided(v["graph"]) for v in sc.values())
        # Saturation of Lambda_alpha at its ceiling n log 2 / alpha (flat priors).
        r["ceiling"] = {akey(a): sum(v[f"L{akey(a)}"] >= (1 - E.REL_TIE) * v["n"] * math.log(2) / a
                                     for v in sc.values()) for a in ALPHAS if 0 < a < INF}
        for t, ids in type_items.items():
            r["U"][t] = u_summary([sc[i]["U"] for i in ids if i in sc])
        # U along Increase ladders: does it move?
        moves = Counter()
        for lad in ladders:
            if all(i in sc for i in lad["item_ids"]):
                for i, j in itertools.combinations(range(3), 2):
                    du = sc[lad["item_ids"][j]]["U"] - sc[lad["item_ids"][i]]["U"]
                    moves[(lad["type"], "up" if du > 1e-9 else "down" if du < -1e-9 else "0")] += 1
        r["U"]["moves"] = {f"{t}:{k}": v for (t, k), v in sorted(moves.items())}
        rows = order_compare(ladders, sc)
        oc = Counter((x["syn"], x["sem"]) for x in rows)
        r["order"] = {"n": len(rows), "cross": {f"{a}|{b}": v for (a, b), v in oc.items()},
                      "syn": dict(Counter(x["syn"] for x in rows)),
                      "sem": dict(Counter(x["sem"] for x in rows)),
                      "newly_comparable": sum(x["syn"] == "incomparable" and x["sem"] != "incomparable"
                                              for x in rows),
                      "newly_forward": sum(x["syn"] == "incomparable" and x["sem"] == "forward"
                                           for x in rows),
                      "syn_not_sem": sum(x["syn"] == "forward" and x["sem"] != "forward" for x in rows)}
        r["order"]["sem6"] = dict(Counter(x["sem6"] for x in rows))
        r["order"]["syn3"] = dict(Counter(x["syn3"] for x in rows))
        sf = [x for x in rows if x["sem"] == "forward"]
        r["order"]["sem_forward_rise_exact"] = {akey(a): sum(x["d"][akey(a)] > 0 for x in sf)
                                                for a in ALPHAS}
        r["order"]["sem_forward_rise_rule"] = {akey(a): sum(x["rise"][akey(a)] for x in sf)
                                               for a in ALPHAS}
        r["order"]["sem_forward_fall"] = {akey(a): sum(x["d"][akey(a)] < 0 for x in sf)
                                          for a in ALPHAS}
        r["order"]["sem_forward_min_step"] = {akey(a): (min(x["d"][akey(a)] for x in sf) if sf else None)
                                              for a in ALPHAS}
        r["order"]["by_type"] = {t: dict(Counter(x["sem"] for x in rows if x["type"] == t))
                                 for t in E.INCREASE}
        sb = [x for x in rows if x["sem"] == "backward"]
        r["order"]["sem_backward_fall_rule"] = {
            akey(a): sum(not x["rise"][akey(a)] and x["d"][akey(a)] < 0 for x in sb) for a in ALPHAS}
        res[arm] = r
        print(f"[{arm}] items {len(sc)}  L1 inc {r['alpha']['1']['inc']}  inv {r['alpha']['1']['inv']}"
              f"  sem {r['order']['sem']}  U>0 {r['U']['all']['share_pos']:.3f}", flush=True)
    flip = flip_check(items)
    return {"arms": res, "flip": flip, "n_ladders": len(ladders)}


# --------------------------------------------------------------------------- natural text
def natural_text():
    import ext_eval as X
    import asap_lcs as AS
    CONF = {"contradiction", "exclusive"}
    out = {}

    def nn(n, rels):
        return max([n] + [max(r[0], r[1]) + 1 for r in rels])

    for ds in ("contradoc", "chatprotect", "summeval"):
        its = X.items(ds)
        for arm in ("graph_gpt6", "graph_gptoss"):
            recs, err = X.records(ds, arm)
            U = {}
            for iid, rec in recs.items():
                if iid not in its:
                    continue
                R = X.rels_of(rec)
                U[iid] = intrinsic_inconsistency(nn(its[iid]["num_atoms"], R), R) if R else 0.0
            o = {"U": u_summary(list(U.values())), "errors": err,
                 "two_sided": sum(two_sided(X.rels_of(rec)) for iid, rec in recs.items() if iid in its),
                 "types": dict(Counter(r[2] for iid, rec in recs.items() if iid in its
                                       for r in X.rels_of(rec)))}
            if ds == "contradoc":
                by = defaultdict(dict)
                for x in its.values():
                    if x["expected"]["check"] == "contradoc":
                        by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
                pr = []
                for V in by.values():
                    a, b = V.get("a"), V.get("b")
                    if not a or not b or a["id"] not in recs or b["id"] not in recs:
                        continue
                    evi = {int(e[1:]) for e in b["expected"]["evidence_atoms"]}
                    rb = X.rels_of(recs[b["id"]])
                    found = any(r[2] in CONF and (r[0] in evi or r[1] in evi) for r in rb)
                    pr.append({"found": found, "du": U[b["id"]] - U[a["id"]]})
                o["pairs"] = pair_moves(pr)
            if ds == "chatprotect":
                by = defaultdict(dict)
                for x in its.values():
                    by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
                pr = []
                for V in by.values():
                    d0, d1 = V.get("d0"), V.get("d1")
                    if not d0 or not d1 or d0["id"] not in recs or d1["id"] not in recs:
                        continue
                    s, s2 = int(d1["expected"]["s_atom"][1:]), int(d1["expected"]["s2_atom"][1:])
                    R1 = X.rels_of(recs[d1["id"]])
                    found = any(r[2] in CONF and {r[0], r[1]} == {s, s2} for r in R1)
                    pr.append({"found": found, "strong": d1["expected"]["label"] == "strong",
                               "du": U[d1["id"]] - U[d0["id"]]})
                o["pairs"] = pair_moves([p for p in pr if p["strong"]])
                o["pairs_ctl"] = pair_moves([p for p in pr if not p["strong"]])
            out[f"{ds}:{arm}"] = o
            print(f"[{ds}:{arm}] U>0 {o['U']['pos']}/{o['U']['n']}", flush=True)
    for tag in ("120",):
        data, root = AS.paths(tag)
        its = {r["id"]: r for r in AS.jsonl(os.path.join(data, "items.jsonl"))}
        recs, err = X.records(None, "graph_gpt6", root=root)
        U = []
        for iid, rec in recs.items():
            if iid in its:
                R = X.rels_of(rec)
                U.append(intrinsic_inconsistency(nn(its[iid]["num_atoms"], R), R) if R else 0.0)
        out[f"asap{tag}:graph_gpt6"] = {
            "U": u_summary(U), "errors": err,
            "two_sided": sum(two_sided(X.rels_of(rec)) for iid, rec in recs.items() if iid in its),
            "types": dict(Counter(r[2] for iid, rec in recs.items() if iid in its
                                  for r in X.rels_of(rec)))}
        print(f"[asap{tag}] U>0 {out[f'asap{tag}:graph_gpt6']['U']['pos']}/{len(U)}", flush=True)
    return out


def pair_moves(pr):
    o = {}
    for g, R in (("all", pr), ("found", [p for p in pr if p["found"]]),
                 ("missed", [p for p in pr if not p["found"]])):
        o[g] = {"n": len(R), "up": sum(p["du"] > 1e-9 for p in R),
                "down": sum(p["du"] < -1e-9 for p in R),
                "zero": sum(abs(p["du"]) <= 1e-9 for p in R)}
    return o


# --------------------------------------------------------------------------- macros
ARM_TAG = {"gold": "Gold", **{a: v[0] for a, v in E.MINED.items()}}


def write_macros(path, J):
    L = ["% Generated by scripts/arr_review8_family.py -- do not edit by hand.",
         "% Score family Lambda_alpha, intrinsic inconsistency U(R), premise gating, verdict flip.",
         "% LoCoBench test split; Increase/Invariance decided as the clause evidence is (relative tie).",
         ""]

    def m(name, val, comment):
        assert name.isalpha(), name
        L.append(f"% {comment}")
        L.append(f"\\newcommand{{\\{PREFIX}{name}}}{{{val}}}")

    def frac(a, b):
        return f"{a}/{b}"

    def pct(a, b):
        return f"{100 * a / b:.1f}" if b else "---"

    ic = J["identities"]
    m("IdTrials", ic["trials"], "random small MRFs (n <= 6) in the identity checks")
    m("IdFails", sum(v["fail"] for k, v in ic["checks"].items()
                    if k not in ("e_inf_strict", "e_numeric_ties")),
      "identity-check failures over all claims (a)-(g) except the strictness of Lambda_inf")
    ei = ic["checks"]["e_inf_strict"]
    m("IdInfNonStrict", frac(ei["fail"], ei["checked"]),
      "semantically ordered random pairs on which Lambda_inf does not rise strictly (it is only weakly monotone)")
    ex = ic["examples"]
    m("TTwoLamA", f"{ex['T2_reversal']['A'][1.0]:.3f}", "T2 example: Lambda of A = {ENT a3->a2 .47}")
    m("TTwoLamB", f"{ex['T2_reversal']['B'][1.0]:.3f}", "T2 example: Lambda of B = {CON(a2,a1) .47, EQV(a1,a2) .925}")
    m("TTwoLamThreeA", f"{ex['T2_reversal']['A'][3.0]:.3f}", "T2 example: Lambda_3 of A")
    m("TTwoLamThreeB", f"\\ensuremath{{{ex['T2_reversal']['B'][3.0]:.3f}}}", "T2 example: Lambda_3 of B")
    lb = J["locobench"]
    for arm, r in lb["arms"].items():
        tg = ARM_TAG[arm]
        for a in ALPHAS:
            at = ATAG[a]
            c, v = r["alpha"][akey(a)]["inc"], r["alpha"][akey(a)]["inv"]
            m(f"{tg}{at}Inc", frac(c["rise"], c["n"]), f"{arm}, Lambda_{akey(a)}: Increase pairs that rise")
            m(f"{tg}{at}IncPct", pct(c["rise"], c["n"]), f"{arm}, Lambda_{akey(a)}: Increase rise, percent")
            m(f"{tg}{at}IncFalls", c["fall"], f"{arm}, Lambda_{akey(a)}: Increase pairs that fall")
            m(f"{tg}{at}IncTies", c["tie"], f"{arm}, Lambda_{akey(a)}: Increase pairs tied (relative 1e-10)")
            m(f"{tg}{at}Inv", frac(v["kept"], v["n"]), f"{arm}, Lambda_{akey(a)}: Invariance pairs kept (relative 1e-10)")
            m(f"{tg}{at}InvPct", pct(v["kept"], v["n"]), f"{arm}, Lambda_{akey(a)}: Invariance kept, percent")
            m(f"{tg}{at}InvTol", frac(v["kept_tol"], v["n"]),
              f"{arm}, Lambda_{akey(a)}: Invariance kept within 0.01 nats")
            m(f"{tg}{at}IncTol", frac(c["rise_tol"], c["n"]),
              f"{arm}, Lambda_{akey(a)}: Increase pairs rising by more than 0.01 nats")
            if 0 < a < INF:
                ct = r["alpha_tol_lcs"][akey(a)]["inc"]
                m(f"{tg}{at}IncTolS", frac(ct["rise_tol"], ct["n"]),
                  f"{arm}, Lambda_{akey(a)}: Increase pairs rising by more than 0.01 on the LCS_alpha scale")
                vt = r["alpha_tol_lcs"][akey(a)]["inv"]
                m(f"{tg}{at}InvTolS", frac(vt["kept_tol"], vt["n"]),
                  f"{arm}, Lambda_{akey(a)}: Invariance kept within 0.01 on the LCS_alpha scale")
            if arm in HEADLINE:
                for t in E.INCREASE:
                    c = r["alpha"][akey(a)][t]
                    m(f"{tg}{at}{t.title()}", frac(c["rise"], c["n"]), f"{arm}, Lambda_{akey(a)}: {t} pairs that rise")
                    m(f"{tg}{at}{t.title()}Falls", c["fall"], f"{arm}, Lambda_{akey(a)}: {t} pairs that fall")
                for t in E.INVARIANCE:
                    c = r["alpha"][akey(a)][t]
                    m(f"{tg}{at}{t.title()}", frac(c["kept"], c["n"]), f"{arm}, Lambda_{akey(a)}: {t} pairs kept")
        for g, gt in (("g", "Gate"), ("ga", "GateAny")):
            for k, kt in (("L1", "Lam"), ("L0", "Cl")):
                o = r["gated"][g][k]
                what = "source false" if g == "g" else "source or target false"
                m(f"{tg}{gt}{kt}Inc", frac(o["inc"]["rise"], o["inc"]["n"]),
                  f"{arm}, premise-gated ({what}) {k}: Increase pairs that rise")
                m(f"{tg}{gt}{kt}IncFalls", o["inc"]["fall"], f"{arm}, premise-gated ({what}) {k}: Increase falls")
                m(f"{tg}{gt}{kt}Inv", frac(o["inv"]["kept"], o["inv"]["n"]),
                  f"{arm}, premise-gated ({what}) {k}: Invariance pairs kept")
                for t in E.TYPES:
                    c = o[t]
                    val = frac(c["rise"], c["n"]) if t in E.INCREASE else frac(c["kept"], c["n"])
                    m(f"{tg}{gt}{kt}{t.title()}", val, f"{arm}, premise-gated ({what}) {k}: {t} pairs rising/kept")
                for t in E.INCREASE:
                    m(f"{tg}{gt}{kt}{t.title()}Falls", o[t]["fall"],
                      f"{arm}, premise-gated ({what}) {k}: {t} pairs that fall")
        if arm in HEADLINE:
            for st_, stt in (("01", "Derive"), ("12", "Refute"), ("02", "Span")):
                for a in (0.0, 1.0, INF):
                    c = r["alpha"][akey(a)][f"SIGN_{st_}"]
                    m(f"{tg}{ATAG[a]}Sign{stt}", frac(c["rise"], c["n"]),
                      f"{arm}, Lambda_{akey(a)}: SIGN {stt.lower()} step ({st_[0]}->{st_[1]}) pairs that rise")
                for g, gt in (("g", "Gate"), ("ga", "GateAny")):
                    for k, kt in (("L1", "Lam"), ("L0", "Cl")):
                        c = r["gated"][g][k][f"SIGN_{st_}"]
                        m(f"{tg}{gt}{kt}Sign{stt}", frac(c["rise"], c["n"]),
                          f"{arm}, premise-gated ({g}) {k}: SIGN {stt.lower()} step pairs that rise")
        u = r["U"]["all"]
        m(f"{tg}UTwoSided", frac(r["U"]["two_sided"], u["n"]),
          f"{arm}: graphs with a CNC/EXC and a CON/EXC relation (necessary for U > 0)")
        m(f"{tg}UPosHund", frac(u["pos_hundredth"], u["n"]), f"{arm}: graphs with U(R) > 0.01 nats")
        m(f"{tg}UPos", frac(u["pos"], u["n"]), f"{arm}: graphs with U(R) > 0")
        m(f"{tg}UPosPct", pct(u["pos"], u["n"]), f"{arm}: graphs with U(R) > 0, percent")
        m(f"{tg}UMed", f"{u['median_pos']:.2f}", f"{arm}: median U(R) in nats over graphs with U > 0")
        m(f"{tg}UMax", f"{u['max']:.2f}", f"{arm}: largest U(R) in nats")
        for t in E.TYPES:
            ut = r["U"][t]
            m(f"{tg}UPos{t.title()}", frac(ut["pos"], ut["n"]), f"{arm}: {t}-ladder graphs with U(R) > 0")
        o = r["order"]
        m(f"{tg}SynFwd", o["syn"].get("forward", 0), f"{arm}: Increase pairs ordered as declared, Def. 4")
        m(f"{tg}SynInc", o["syn"].get("incomparable", 0), f"{arm}: Increase pairs incomparable, Def. 4")
        m(f"{tg}SynBack", o["syn"].get("backward", 0), f"{arm}: Increase pairs reversed, Def. 4")
        m(f"{tg}SemFwd", o["sem"].get("forward", 0), f"{arm}: Increase pairs ordered as declared, semantic order")
        m(f"{tg}SemInc", o["sem"].get("incomparable", 0), f"{arm}: Increase pairs incomparable, semantic order")
        m(f"{tg}SemBack", o["sem"].get("backward", 0), f"{arm}: Increase pairs reversed, semantic order")
        m(f"{tg}SemEq", o["sem"].get("equal", 0), f"{arm}: Increase pairs with equal rho, semantic order")
        m(f"{tg}SemNew", o["newly_comparable"], f"{arm}: Increase pairs incomparable under Def. 4 but comparable semantically")
        m(f"{tg}SemNewFwd", o["newly_forward"], f"{arm}: of those, ordered as declared")
        m(f"{tg}SemSixFwd", o["sem6"].get("forward", 0),
          f"{arm}: Increase pairs ordered as declared, semantic order at tolerance 1e-6 on log rho")
        m(f"{tg}SynTolFwd", o["syn3"].get("forward", 0),
          f"{arm}: Increase pairs ordered as declared, Def. 4 at weight tolerance 1e-3")
        m(f"{tg}SynNotSem", o["syn_not_sem"],
          f"{arm}: pairs ordered under Def. 4 (tol 1e-12 on p) but not semantically (tol 1e-12 on log rho)")
        nf = o["sem"].get("forward", 0)
        m(f"{tg}SemFwdTiesMax", max(nf - o["sem_forward_rise_rule"][akey(a)] for a in ALPHAS if a != INF),
          f"{arm}: semantically ordered pairs tied under the relative rule, worst finite alpha")
        m(f"{tg}SemFwdFalls", max(o["sem_forward_fall"][akey(a)] for a in ALPHAS),
          f"{arm}: semantically ordered pairs on which some Lambda_alpha falls (theory: 0)")
    f = lb["flip"]
    m("FlipTouched", f"{f['touched']:,}".replace(",", "{,}"), "gold flips of a claim with at least one relation")
    m("FlipMaxDev", f"\\ensuremath{{10^{{{math.floor(math.log10(max(f['max_dev'].values()))) + 1}}}}}",
      "upper bound on |Delta Lambda_alpha - (C(x*) - C(x*'))| over flips and alphas (read 'below')")
    m("FlipMedLam", f"{f['median_abs_dlam']:.3f}", "median |Delta Lambda| (nats) over touched flips, every alpha alike")
    m("FlipMedLcs", f"{f['median_abs_dlcs']:.3f}", "median |Delta LCS| over touched flips (reproduces flipMedian)")
    m("FlipMedBound", f"{f['median_bound']:.3f}",
      "median summed weight of the flipped claim's relations (the bound on |Delta Lambda_alpha|)")
    m("FlipPNinetyLam", f"{f['p90_abs_dlam']:.2f}", "90th percentile of |Delta Lambda| over touched flips")
    m("FlipMaxLam", f"{f['max_abs_dlam']:.2f}", "largest |Delta Lambda| over touched flips")
    m("FlipZero", f"{100 * f['share_zero']:.0f}", "percent of touched flips that leave every Lambda_alpha unchanged")
    m("FlipAtBound", f"{100 * f['share_at_bound']:.0f}",
      "percent of touched flips with |Delta Lambda| equal to the summed weight of the claim's relations")
    for key, o in J["natural"].items():
        ds, arm = key.split(":")
        tg = {"contradoc": "Cd", "chatprotect": "Cp", "summeval": "Se", "asap120": "Asap"}[ds] + \
            {"graph_gpt6": "Gpt", "graph_gptoss": "Oss"}[arm]
        u = o["U"]
        m(f"Nat{tg}UTwoSided", frac(o["two_sided"], u["n"]),
          f"{key}: mined graphs with a CNC/EXC and a CON/EXC relation (necessary for U > 0)")
        m(f"Nat{tg}UPos", frac(u["pos"], u["n"]), f"{key}: mined graphs with U(R) > 0")
        m(f"Nat{tg}UPosPct", pct(u["pos"], u["n"]), f"{key}: mined graphs with U(R) > 0, percent")
        m(f"Nat{tg}UMed", f"{u['median_pos']:.2f}", f"{key}: median U(R) in nats over graphs with U > 0")
        if "pairs" in o:
            for g in ("found", "all"):
                p = o["pairs"][g]
                m(f"Nat{tg}{g.title()}N", p["n"], f"{key}: contradiction-insertion pairs ({g})")
                m(f"Nat{tg}{g.title()}UUp", p["up"], f"{key}: {g} pairs on which U rises")
                m(f"Nat{tg}{g.title()}UDown", p["down"], f"{key}: {g} pairs on which U falls")
    open(path, "w").write("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default=None)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--skip-natural", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ic = identity_checks(args.trials)
    print("identities ok:", ic["ok"], {k: (v["checked"], v["fail"], f"{v['max_err']:.1e}")
                                       for k, v in ic["checks"].items()}, flush=True)
    J = {"identities": ic, "locobench": locobench()}
    J["natural"] = {} if args.skip_natural else natural_text()
    json.dump(J, open(os.path.join(OUT, "family.json"), "w"), indent=1, default=str)
    if args.macros:
        write_macros(args.macros, J)
        print("wrote", args.macros)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
