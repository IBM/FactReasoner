#!/usr/bin/env python
# coding=utf-8
# Copyright 2023-present the International Business Machines.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LCS and its variants (coherence paper, App. B and App. E): derivations checked by exact
enumeration, worked examples, and the randomized verification of the variants.

The four scores, for a relation graph R, priors pi and committed world x*:

    Lambda    = log P_R(x*) - log pi(x*)                     (LCS = sigma(logit P_R(x*) - logit pi(x*)))
    Lam^cl    = sum_r w_r (v_r - 1[x* in E_r])               w_r = -log(1 - p_r), v_r = pi(E_r)
    Lam^perp  = sum_r lambda_r,  lambda_r = Lambda({r})
    Sigma_pm  = sum_r p_r (1 - 2 1[x* in E_r])

with E_r = {x : x_{e_r} in V(kappa_r)} the violation event of r. Every formula of App. B is
checked here against brute-force enumeration over {0,1}^n, on random graphs with every coupling,
random priors and random committed worlds, with assertions. Sections:

  vtable     v_r per coupling (general and flat priors) against enumeration
  identities Prop. 1(i)/(ii) and the nesting proposition (a)-(e), Lam^cl as a functional of P_R
  a1         A1 for every variant on the random improving edits of arr_coherence_eval.theory()
             (same seed, same edits: asserted to reproduce \\thmSteps and \\xsSteps)
  a2         split invariance (Lambda, Lam^cl) and its failure (Lam^perp, Sigma_pm, first order)
  tables     the effect of an arbitrary positive table on Lam^cl is graph-free
  bounds     floors and ceilings; LCS < 1 - 2^-n without cnc/exc under flat priors
  shape      convexity of lambda_r and the rising cost-to-gain ratio
  copies     saturation over copies (I_R > 0), two-relation interaction criterion
  contested  the contested-premise lemma (and the refutation discount)
  soft       the soft-verdict expectations of every variant, and E_rho Lambda = E_rho Lam^cl - KL
  confident  every variant under confident priors (Voyager)
  examples   per-relation terms of all four scores: Voyager A and B, the three-claim example

No LLM calls. Output: LaTeX macros (prefix ``va``) and a JSON dump.

    .venv/bin/python scripts/arr_variants.py \\
        --macros docs/arr2027/coherence/numbers_variants.tex \\
        --json results/arr2027_coherence/variants.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import arr_coherence_eval as ev  # noqa: E402
from fact_reasoner.lcs.variants import ces_from_l0  # noqa: E402

VIOLATED = ev.VIOLATED
COUPLINGS = tuple(VIOLATED)  # entailment, equivalence, co_necessity, contradiction, exclusive
TAG = {"entailment": "ent", "equivalence": "eqv", "co_necessity": "cnc",
       "contradiction": "con", "exclusive": "exc"}
TOL = 1e-9
TIE_CS = 1e-12  # exact enumeration: a CS difference below this is a tie
SEED = 20261128
NUMBERS = os.path.join(REPO, "docs", "arr2027", "coherence", "numbers.tex")


# ---------------------------------------------------------------------------
# Exact quantities by enumeration (no clamping: weights stay in [0, 1)).
# ---------------------------------------------------------------------------


def grid(n):
    return ev.World.grid(n)


def idx(x):
    return int(sum(int(b) << i for i, b in enumerate(x)))


def event(X, rel):
    s, t, ty, _ = rel
    return ev.violated_mask(X, s, t, ty)


def log_prior(X, pri):
    return ev.log_prior_mass(X, pri)


def log_pot(X, rels):
    lp = np.zeros(X.shape[0])
    for r in rels:
        lp[event(X, r)] += math.log(1.0 - r[3])
    return lp


def log_z(pri, rels):
    X = grid(len(pri))
    return ev.logsumexp(log_prior(X, pri) + log_pot(X, rels))


def posterior(pri, rels):
    X = grid(len(pri))
    w = log_prior(X, pri) + log_pot(X, rels)
    return np.exp(w - ev.logsumexp(w))


def lam(pri, rels, x):
    """Lambda = log P_R(x*) - log pi(x*), by enumeration."""
    X = grid(len(pri))
    lpri = log_prior(X, pri)
    w = lpri + log_pot(X, rels)
    k = idx(x)
    return float(w[k] - ev.logsumexp(w) - lpri[k])


def kl_prior_post(pri, rels):
    """KL(pi || P_R), by enumeration."""
    X = grid(len(pri))
    lpri = log_prior(X, pri)
    w = lpri + log_pot(X, rels)
    lpost = w - ev.logsumexp(w)
    return float(np.sum(np.exp(lpri) * (lpri - lpost)))


def v_enum(pri, rel):
    X = grid(len(pri))
    return float(np.exp(log_prior(X, pri))[event(X, rel)].sum())


def v_closed(pri, rel):
    """The v_r table of App. B.1."""
    s, t, ty, _ = rel
    a, b = float(pri[s]), float(pri[t])
    return {"entailment": a * (1 - b),
            "equivalence": a * (1 - b) + (1 - a) * b,
            "co_necessity": (1 - a) * (1 - b),
            "contradiction": a * b,
            "exclusive": a * b + (1 - a) * (1 - b)}[ty]


def viol(rel, x):
    s, t, ty, _ = rel
    return (int(x[s]), int(x[t])) in VIOLATED[ty]


def w_of(p):
    return -math.log(1.0 - p)


def clause(pri, rels, x):
    return sum(w_of(r[3]) * (v_closed(pri, r) - viol(r, x)) for r in rels)


def lam_r(pri, r, x):
    p, v = r[3], v_closed(pri, r)
    return (math.log(1 - p) if viol(r, x) else 0.0) - math.log(1 - p * v)


def indep(pri, rels, x):
    return sum(lam_r(pri, r, x) for r in rels)


def ssum(rels, x):
    return sum(r[3] * (1 - 2 * viol(r, x)) for r in rels)


def first_order(pri, rels, x):
    return sum(r[3] * (v_closed(pri, r) - viol(r, x)) for r in rels)


def linf(rels, x):
    """Lambda_inf = U(R) - C(x*) = log Phi_R(x*) - max_x log Phi_R(x), by enumeration (prior-free);
    CS = exp(Lambda_inf)."""
    if not rels:
        return 0.0
    X = grid(len(x))
    lp = log_pot(X, rels)
    return float(lp[idx(x)] - lp.max())


def u_cost(rels, n):
    """U(R) = min_x sum of w_r over the relations x violates, by enumeration."""
    return float(-log_pot(grid(n), rels).max()) if rels else 0.0


def c_cost(rels, x):
    """C(x*): the total weight of the relations x* violates."""
    return sum(w_of(r[3]) for r in rels if viol(r, x))


def kl_one(pri, r):
    """KL(pi || P_{r}) = log(1 - p v) + w v, in closed form."""
    p, v = r[3], v_closed(pri, r)
    return math.log(1 - p * v) + w_of(p) * v


def interaction(pri, rels):
    return log_z(pri, rels) - sum(math.log(1 - r[3] * v_closed(pri, r)) for r in rels)


def lcs_of(pri, rels, x):
    X = grid(len(pri))
    lpri = log_prior(X, pri)
    w = lpri + log_pot(X, rels)
    k = idx(x)
    lu = float(w[k] - ev.logsumexp(w))
    lu0 = float(lpri[k])
    return ev.odds_lcs(lu - lu0, lu0)


def rand_rel(rng, n, couplings=COUPLINGS, lo=0.02, hi=0.98):
    s, t = rng.sample(range(n), 2)
    return (s, t, rng.choice(couplings), rng.uniform(lo, hi))


def rand_graph(rng, n, m=None, couplings=COUPLINGS):
    m = rng.randint(0, 2 * n) if m is None else m
    return [rand_rel(rng, n, couplings) for _ in range(m)]


def rand_pri(rng, n, lo=0.05, hi=0.95):
    return np.array([rng.uniform(lo, hi) for _ in range(n)])


def rand_x(rng, n):
    return np.array([rng.randint(0, 1) for _ in range(n)])


def _macro(tex, name):
    """The body of \\newcommand{\\name}{...} in a generated macro file (one per line)."""
    return re.search(r"^\\newcommand\{\\%s\}\{(.*)\}$" % name, tex, re.M).group(1)


class Err:
    """Running maximum absolute error per named check."""

    def __init__(self):
        self.d = {}

    def __call__(self, name, a, b):
        e = abs(float(a) - float(b))
        self.d[name] = max(self.d.get(name, 0.0), e)
        return e

    def check(self, tol=TOL):
        bad = {k: v for k, v in self.d.items() if not v < tol}
        assert not bad, f"identities above {tol}: {bad}"

    def max(self):
        return max(self.d.values()) if self.d else 0.0


# ---------------------------------------------------------------------------
# Checks.
# ---------------------------------------------------------------------------


def check_vtable(rng):
    err = Err()
    for _ in range(2000):
        n = rng.randint(2, 5)
        pri = rand_pri(rng, n, 0.01, 0.99)
        for ty in COUPLINGS:
            s, t = rng.sample(range(n), 2)
            r = (s, t, ty, 0.5)
            err(ty, v_closed(pri, r), v_enum(pri, r))
    flat = {ty: v_closed(np.full(2, 0.5), (0, 1, ty, 0.5)) for ty in COUPLINGS}
    assert flat == {"entailment": .25, "equivalence": .5, "co_necessity": .25,
                    "contradiction": .25, "exclusive": .5}
    err.check()
    return {"max_err": err.max(), "flat": flat}


def check_identities(rng, trials=3000):
    """Prop. 1(i)/(ii), the nesting proposition (a)-(d), Lam^cl as a functional of P_R, the MLN
    reading, and (e) the shared first order."""
    err = Err()
    n_graphs = 0
    neg_i = 0
    for _ in range(trials):
        n = rng.randint(2, 7)
        pri = rand_pri(rng, n)
        rels = rand_graph(rng, n)
        x = rand_x(rng, n)
        X = grid(n)
        L = lam(pri, rels, x)
        cl, ind, kl = clause(pri, rels, x), indep(pri, rels, x), kl_prior_post(pri, rels)
        I = interaction(pri, rels)
        n_graphs += 1
        neg_i += I < -1e-12
        # closed form of Lambda (Eq. lambda)
        err("lambda_closed", L, sum(math.log(1 - r[3]) for r in rels if viol(r, x))
            - log_z(pri, rels))
        # lambda_r closed form against Lambda({r}) by enumeration
        for r in rels:
            err("lambda_r", lam_r(pri, r, x), lam(pri, [r], x))
            err("kl_r", kl_one(pri, r), kl_prior_post(pri, [r]))
        # Prop. 1(i)
        err("prop1_i", L, ind - I)
        # (a) = Prop. 1(ii)
        err("nest_a", L, cl - kl)
        # (b)
        err("nest_b", ind, cl - sum(kl_one(pri, r) for r in rels))
        # (c)
        err("nest_c", I, kl - sum(kl_one(pri, r) for r in rels))
        # (d): Lam^cl at v = 1/2 and w -> p is Sigma_pm / 2
        err("nest_d", ssum(rels, x), 2 * sum(r[3] * (0.5 - viol(r, x)) for r in rels))
        # Lam^cl as a functional of P_R and pi: log P/pi at x* minus its prior expectation
        lpri = log_prior(X, pri)
        w = lpri + log_pot(X, rels)
        lratio = w - ev.logsumexp(w) - lpri
        err("cl_functional", cl, lratio[idx(x)] - float(np.sum(np.exp(lpri) * lratio)))
        # MLN reading: sum_r w_r (f_r(x*) - E_pi f_r), f_r the satisfied indicator
        mln = sum(w_of(r[3]) * ((not viol(r, x)) - float(np.exp(lpri)[~event(X, r)].sum()))
                  for r in rels)
        err("cl_mln", cl, mln)
        # E_pi[log P_R / pi] = -KL
        err("e_pi_log_ratio", float(np.sum(np.exp(lpri) * lratio)), -kl)
        # I_R does not depend on x*
        err("i_free_of_x", I, indep(pri, rels, 1 - x) - lam(pri, rels, 1 - x))
        assert kl >= -1e-12
    err.check()
    # (e) the shared first order: |S - F| = O(t^2) as every weight is scaled by t -> 0.
    ratios = {"lambda": [], "clause": [], "indep": []}
    for _ in range(300):
        n = rng.randint(2, 6)
        pri = rand_pri(rng, n)
        rels = rand_graph(rng, n, m=rng.randint(1, 2 * n))
        x = rand_x(rng, n)
        for t in (1e-2, 1e-3):
            rs = [(s, u, ty, p * t) for s, u, ty, p in rels]
            F = first_order(pri, rs, x)
            for k, S in (("lambda", lam(pri, rs, x)), ("clause", clause(pri, rs, x)),
                         ("indep", indep(pri, rs, x))):
                ratios[k].append((t, abs(S - F) / t**2 / len(rels) ** 2))
    fo = {k: max(r for _, r in v) for k, v in ratios.items()}
    # |S - F| / (t^2 m^2) stays bounded (by 1 here) as t falls, so the difference is second order.
    assert all(v < 1.0 for v in fo.values()), fo
    return {"graphs": n_graphs, "max_err": err.max(), "errors": err.d,
            "i_negative_share": neg_i / n_graphs, "first_order_c": fo}


def _scores(pri, rels, x):
    return {"lambda": lam(pri, rels, x), "clause": clause(pri, rels, x),
            "indep": indep(pri, rels, x), "ssum": ssum(rels, x),
            "first": first_order(pri, rels, x)}


def check_a1():
    """Replay the random improving edits of arr_coherence_eval.theory() (same seed, same rng
    calls) and score every variant on them."""
    rng = random.Random(0)
    falls = {k: 0 for k in ("lambda", "clause", "indep", "ssum", "first")}
    # CS = exp(Lambda_inf) is only weakly monotone: count falls, ties and rises (on CS, tie TIE_CS).
    cs = {"falls": 0, "ties": 0, "rises": 0}
    xcs = {"falls": 0, "ties": 0, "rises": 0}

    def cs_step(d, a, b):
        ca, cb = math.exp(a), math.exp(b)
        d["falls" if cb < ca - TIE_CS else ("rises" if cb > ca + TIE_CS else "ties")] += 1

    steps = 0
    one = None
    for _ in range(2000):
        n = rng.randint(2, 8)
        pri, rels = ev._rand_case(rng, n)
        one = np.ones(n, dtype=int)
        cur = _scores(pri, rels, one)
        lcur = linf(rels, one)
        for _ in range(rng.randint(1, 6)):
            rels = ev._improve(rng, n, rels)
            nxt = _scores(pri, rels, one)
            lnxt = linf(rels, one)
            steps += 1
            for k in falls:
                falls[k] += not nxt[k] > cur[k]
            cs_step(cs, lcur, lnxt)
            cur, lcur = nxt, lnxt
    xfalls = {k: 0 for k in falls}
    xsteps = 0
    for _ in range(2000):
        n = rng.randint(2, 8)
        pri, rels = ev._rand_case(rng, n)
        x = np.array([rng.randint(0, 1) for _ in range(n)])
        cur = _scores(pri, rels, x)
        lcur = linf(rels, x)
        for _ in range(rng.randint(1, 6)):
            kinds = ["add_support"]
            if any(ev.is_support(r, x) for r in rels):
                kinds.append("strengthen")
            if any(not ev.is_support(r, x) for r in rels):
                kinds += ["delete_conflict", "weaken"]
            kind = rng.choice(kinds)
            new = list(rels)
            if kind == "add_support":
                while True:
                    s_, t_ = rng.sample(range(n), 2)
                    cand = (s_, t_, rng.choice(ev.SUPPORTS + ev.CONFLICTS), rng.uniform(0.02, 0.98))
                    if ev.is_support(cand, x):
                        break
                new.append(cand)
            else:
                want = kind == "strengthen"
                i = rng.choice([i for i, r in enumerate(rels) if ev.is_support(r, x) == want])
                s_, t_, ty, p_ = rels[i]
                if kind == "strengthen":
                    new[i] = (s_, t_, ty, p_ + (0.99 - p_) * rng.uniform(0.05, 1))
                elif kind == "weaken":
                    new[i] = (s_, t_, ty, p_ * rng.uniform(0, 0.95))
                else:
                    del new[i]
            rels = new
            nxt = _scores(pri, rels, x)
            lnxt = linf(rels, x)
            xsteps += 1
            for k in xfalls:
                xfalls[k] += not nxt[k] > cur[k]
            cs_step(xcs, lcur, lnxt)
            cur, lcur = nxt, lnxt
    # The replay must reproduce the edits of App. E's Table (\thmSteps, \xsSteps).
    tex = open(NUMBERS).read()
    def num(name):
        return int(_macro(tex, name).replace("{,}", ""))
    assert steps == num("thmSteps"), (steps, num("thmSteps"))
    assert xsteps == num("xsSteps"), (xsteps, num("xsSteps"))
    assert all(v == 0 for v in falls.values()), falls
    assert all(v == 0 for v in xfalls.values()), xfalls
    assert cs["falls"] == 0 and xcs["falls"] == 0, (cs, xcs)  # weakly monotone
    assert sum(cs.values()) == steps and sum(xcs.values()) == xsteps
    return {"steps": steps, "falls": falls, "xsteps": xsteps, "xfalls": xfalls,
            "cs": cs, "xcs": xcs}


def _split(rng, r):
    """Split r into two relations whose tables multiply to r's table."""
    s, t, ty, p = r
    kind = rng.choice(["copies"] + (["eqv"] if ty == "equivalence" else [])
                      + (["exc"] if ty == "exclusive" else []))
    if kind == "eqv":
        return [(s, t, "entailment", p), (t, s, "entailment", p)], kind
    if kind == "exc":
        return [(s, t, "contradiction", p), (s, t, "co_necessity", p)], kind
    p1 = rng.uniform(0, p)
    p2 = 1 - (1 - p) / (1 - p1)
    return [(s, t, ty, p1), (s, t, ty, p2)], kind


def check_a2(rng, trials=2000):
    err = Err()
    changed = {"indep": 0, "ssum": 0, "first": 0}
    for _ in range(trials):
        n = rng.randint(2, 6)
        pri = rand_pri(rng, n)
        rels = rand_graph(rng, n, m=rng.randint(1, 2 * n))
        x = rand_x(rng, n)
        i = rng.randrange(len(rels))
        parts, _ = _split(rng, rels[i])
        new = rels[:i] + rels[i + 1:] + parts
        X = grid(n)
        err("same_model", 0.0, float(np.max(np.abs(posterior(pri, rels) - posterior(pri, new)))))
        a, b = _scores(pri, rels, x), _scores(pri, new, x)
        err("lambda", a["lambda"], b["lambda"])
        err("clause", a["clause"], b["clause"])
        for k in changed:
            changed[k] += abs(a[k] - b[k]) > 1e-9
        # Lam^cl adds over an arbitrary split of R, scopes shared or not, as a functional of P_R.
        cut = rng.randint(0, len(new))
        def fun(rs):
            lpri = log_prior(X, pri)
            w = lpri + log_pot(X, rs)
            lr = w - ev.logsumexp(w) - lpri
            return lr[idx(x)] - float(np.sum(np.exp(lpri) * lr))
        err("clause_additive", fun(new), fun(new[:cut]) + fun(new[cut:]))
        del X
    err.check()
    # The counterexamples of App. B (p = 0.9, flat priors, x* = 1 or (1, 0)).
    p = 0.9
    half = np.full(2, 0.5)
    ents = [(0, 1, "entailment", p), (1, 0, "entailment", p)]
    eqv = [(0, 1, "equivalence", p)]
    one, ten = np.array([1, 1]), np.array([1, 0])
    ex = {
        "p": p,
        "indep_two_ent": indep(half, ents, one), "indep_eqv": indep(half, eqv, one),
        "lambda_eqv": lam(half, eqv, one), "clause_eqv": clause(half, eqv, one),
        "clause_two_ent": clause(half, ents, one),
        "ssum_two_ent": ssum(ents, one), "ssum_eqv": ssum(eqv, one),
        "ssum_two_ent_viol": ssum(ents, ten), "ssum_eqv_viol": ssum(eqv, ten),
        "first_two_ent": first_order(half, [(0, 1, "entailment", p)] * 2, one),
        "first_one_ent": first_order(half, [(0, 1, "entailment", 1 - (1 - p) ** 2)], one),
    }
    assert ex["indep_two_ent"] < ex["indep_eqv"]
    assert abs(ex["clause_two_ent"] - ex["clause_eqv"]) < TOL
    assert abs(lam(half, ents, one) - ex["lambda_eqv"]) < TOL
    assert abs(ex["ssum_two_ent"] - 2 * p) < TOL and abs(ex["ssum_eqv"] - p) < TOL
    assert abs(ex["ssum_two_ent_viol"]) < TOL and abs(ex["ssum_eqv_viol"] + p) < TOL
    return {"trials": trials, "max_err": err.max(), "changed": changed, "examples": ex}


def check_tables(rng, trials=1000):
    """Adding an arbitrary positive table psi on a pair changes the Lam^cl functional by
    log psi(x*_e) - E_pi log psi, whatever the graph."""
    err = Err()
    wrong_sign_lambda = 0
    for _ in range(trials):
        n = rng.randint(2, 6)
        pri = rand_pri(rng, n)
        rels = rand_graph(rng, n)
        x = rand_x(rng, n)
        s, t = rng.sample(range(n), 2)
        tab = np.array([rng.uniform(0.05, 1.0) for _ in range(4)])
        X = grid(n)
        lpri = log_prior(X, pri)
        cell = 2 * X[:, s] + X[:, t]
        def fun(extra):
            w = lpri + log_pot(X, rels) + extra
            lr = w - ev.logsumexp(w) - lpri
            return lr[idx(x)] - float(np.sum(np.exp(lpri) * lr)), lr[idx(x)]
        c0, l0 = fun(0.0)
        c1, l1 = fun(np.log(tab)[cell])
        ltab = np.log(tab)
        predicted = ltab[2 * x[s] + x[t]] - float(np.sum(np.exp(lpri) * ltab[cell]))
        err("table_effect", c1 - c0, predicted)
        wrong_sign_lambda += (l1 - l0) * predicted < 0
    err.check()
    return {"trials": trials, "max_err": err.max(), "lambda_disagrees": wrong_sign_lambda}


def check_bounds(rng, trials=3000):
    worst = {}
    def note(k, slack):
        worst[k] = min(worst.get(k, math.inf), slack)
    for _ in range(trials):
        n = rng.randint(2, 7)
        pri = rand_pri(rng, n)
        rels = rand_graph(rng, n)
        x = rand_x(rng, n)
        X = grid(n)
        L = lam(pri, rels, x)
        cons = [r for r in rels if viol(r, x)]
        note("lambda_floor", L - sum(math.log(1 - r[3]) for r in cons))
        note("lambda_ceiling", -float(log_prior(X, pri)[idx(x)]) - L)
        note("clause_floor", clause(pri, rels, x)
             + sum(w_of(r[3]) * (1 - v_closed(pri, r)) for r in cons))
        note("indep_floor", indep(pri, rels, x) - sum(lam_r(pri, r, x) for r in cons))
        S = ssum(rels, x)
        note("ssum_floor", S + sum(r[3] for r in cons))
        note("ssum_ceiling", sum(r[3] for r in rels if not viol(r, x)) - S)
    assert all(v >= -1e-12 for v in worst.values()), worst
    assert worst["lambda_ceiling"] > 0
    # LCS < 1 - 2^-n without cnc/exc, flat priors, x* != 0, n >= 2; P_R(x*) <= P_R(0) <= ...
    rng2 = random.Random(SEED + 1)
    max_lcs = {}
    for _ in range(4000):
        n = rng2.randint(2, 6)
        pri = np.full(n, 0.5)
        rels = rand_graph(rng2, n, m=rng2.randint(1, 3 * n),
                          couplings=("entailment", "equivalence", "contradiction"))
        rels = [(s, t, ty, rng2.choice([p, 0.999])) for s, t, ty, p in rels]
        x = rand_x(rng2, n)
        if not x.any():
            x[rng2.randrange(n)] = 1
        P = posterior(pri, rels)
        assert P[idx(x)] <= P[0] + 1e-15 and P[idx(x)] < 0.5
        L = lcs_of(pri, rels, x)
        assert L < 1 - 2.0 ** -n
        max_lcs[n] = max(max_lcs.get(n, 0.0), L)
    return {"trials": trials, "min_slack": worst, "ceiling_trials": 4000, "max_lcs": max_lcs}


def check_shape():
    """lambda_r: the gain -log(1 - p v) and the cost log((1 - p v)/(1 - p)) are convex in p; the
    cost-to-gain ratio rises strictly from (1 - v)/v."""
    ps = np.linspace(1e-4, 0.999, 4000)
    out = {}
    for v in np.linspace(0.02, 0.98, 49):
        g = -np.log(1 - ps * v)
        c = np.log((1 - ps * v) / (1 - ps))
        g2 = v**2 / (1 - ps * v) ** 2
        c2 = 1 / (1 - ps) ** 2 - v**2 / (1 - ps * v) ** 2
        assert (g2 > 0).all() and (c2 > 0).all()
        assert (np.diff(g, 2) > 0).all() and (np.diff(c, 2) > 0).all()
        ratio = c / g
        assert (np.diff(ratio) > 0).all(), v
        assert abs(ratio[0] - (1 - v) / v) < 1e-3 * max(1, (1 - v) / v)
        # Lam^cl: the ratio is exactly (1 - v)/v at every p.
        w = -np.log(1 - ps)
        assert np.allclose((w * (1 - v)) / (w * v), (1 - v) / v)
    # At the flat-prior values, the ratio at p = 0.9.
    for v, k in ((0.25, "one"), (0.5, "two")):
        p = 0.9
        out[f"ratio_{k}_cell"] = math.log((1 - p * v) / (1 - p)) / -math.log(1 - p * v)
    return out


def check_copies(rng, trials=2000):
    """Copies: I_R > 0 because the violation events coincide (pi(E1 & E2) = v > v^2); for two
    relations, I_R > 0 exactly when pi(E1 & E2) > v1 v2."""
    mismatch = 0
    for _ in range(trials):
        n = rng.randint(2, 6)
        pri = rand_pri(rng, n)
        r1, r2 = rand_rel(rng, n), rand_rel(rng, n)
        if rng.random() < 0.3:
            r2 = r1[:3] + (rng.uniform(0.02, 0.98),)
        X = grid(n)
        pm = np.exp(log_prior(X, pri))
        e1, e2 = event(X, r1), event(X, r2)
        joint, v1, v2 = pm[e1 & e2].sum(), pm[e1].sum(), pm[e2].sum()
        I = interaction(pri, [r1, r2])
        if abs(joint - v1 * v2) > 1e-12:
            mismatch += (I > 0) != (joint > v1 * v2)
    assert mismatch == 0
    # m copies of one support: Lambda converges, the others grow linearly.
    pri = np.full(2, 0.5)
    one = np.array([1, 1])
    r = (0, 1, "entailment", 0.9)
    rows = []
    for m in range(1, 6):
        rs = [r] * m
        rows.append({"m": m, "lambda": lam(pri, rs, one), "clause": clause(pri, rs, one),
                     "indep": indep(pri, rs, one), "ssum": ssum(rs, one),
                     "I": interaction(pri, rs)})
    gains = [rows[0]["lambda"]] + [rows[k]["lambda"] - rows[k - 1]["lambda"] for k in range(1, 5)]
    assert all(gains[k + 1] < gains[k] for k in range(4))
    assert all(rows[k]["I"] > 0 for k in range(1, 5))
    lim = -math.log(1 - 0.25)  # -log(1 - v): the m -> infinity limit for one ent
    assert rows[-1]["lambda"] < lim
    for k in range(5):
        assert abs(rows[k]["clause"] - (k + 1) * rows[0]["clause"]) < TOL
        assert abs(rows[k]["indep"] - (k + 1) * rows[0]["indep"]) < TOL
    # copies of a random relation on a random graph: I_{r, r} > 0 for supports and conflicts alike
    for _ in range(trials):
        n = rng.randint(2, 6)
        pri = rand_pri(rng, n)
        r = rand_rel(rng, n)
        r2 = r[:3] + (rng.uniform(0.02, 0.98),)
        assert interaction(pri, [r, r2]) > 0
    return {"trials": trials, "rows": rows, "gains": gains, "limit": lim}


def check_contested(rng, trials=3000):
    """Lemma (contested premise). b in no other relation: adding a => b gains
    -log(1 - p P_R(a=1)(1 - pi_b)) (a support) or costs log((1 - p)/(1 - p P_R(a=1)(1 - pi_b)));
    adding any r' whose violation event lies inside {a = 1} lowers P_R(a = 1), hence the gain."""
    err = Err()
    lowered = gain_lowered = cost_raised = raised = gain_raised = 0
    refutations = refutation_lowered = 0
    for _ in range(trials):
        n = rng.randint(3, 7)
        pri = rand_pri(rng, n)
        a, b = rng.sample(range(n), 2)
        others = [i for i in range(n) if i != b]
        rels = []
        for _ in range(rng.randint(0, 2 * n)):
            s, t = rng.sample(others, 2)
            rels.append((s, t, rng.choice(COUPLINGS), rng.uniform(0.02, 0.98)))
        x = rand_x(rng, n)
        p = rng.uniform(0.02, 0.98)
        r = (a, b, "entailment", p)
        X = grid(n)
        P = posterior(pri, rels)
        pa = float(P[X[:, a] == 1].sum())
        gain = lam(pri, rels + [r], x) - lam(pri, rels, x)
        q = pa * (1 - pri[b])
        pred = (math.log(1 - p) if viol(r, x) else 0.0) - math.log(1 - p * q)
        err("gain", gain, pred)
        # r' with E_{r'} inside {a=1}: a => c or a con c, c != b; either sign at x*.
        c = rng.choice([i for i in others if i != a])
        ty = rng.choice(["entailment", "contradiction"])
        r2 = (a, c, ty, rng.uniform(0.02, 0.98))
        assert event(X, r2)[X[:, a] == 0].sum() == 0
        P2 = posterior(pri, rels + [r2])
        pa2 = float(P2[X[:, a] == 1].sum())
        lowered += pa2 < pa
        gain2 = lam(pri, rels + [r2, r], x) - lam(pri, rels + [r2], x)
        err("gain_after", gain2, (math.log(1 - p) if viol(r, x) else 0.0)
            - math.log(1 - p * pa2 * (1 - pri[b])))
        if viol(r, x):
            cost_raised += gain2 < gain
        else:
            gain_lowered += gain2 < gain
        if ty == "contradiction" and x[a] == 1 and x[c] == 0:
            refutations += 1  # a satisfied con between a true a and a false c
            refutation_lowered += gain2 < gain
        # r'' with E_{r''} inside {a=0}: c => a or a cnc c; it raises P_R(a=1) and the gain.
        ty3 = rng.choice(["entailment", "co_necessity"])
        r3 = (c, a, ty3, rng.uniform(0.02, 0.98))
        assert event(X, r3)[X[:, a] == 1].sum() == 0
        P3 = posterior(pri, rels + [r3])
        raised += float(P3[X[:, a] == 1].sum()) > pa
        gain3 = lam(pri, rels + [r3, r], x) - lam(pri, rels + [r3], x)
        gain_raised += gain3 > gain
    err.check()
    assert lowered == trials and raised == trials and gain_raised == trials
    assert gain_lowered + cost_raised == trials
    assert refutation_lowered == refutations
    # A concrete instance (flat priors, x* = 1): a => b at p, then a con c at the same p.
    p = 0.9
    pri = np.full(3, 0.5)
    one = np.ones(3, dtype=int)
    alone = lam(pri, [(0, 1, "entailment", p)], one)
    con = [(0, 2, "contradiction", p)]
    after = lam(pri, con + [(0, 1, "entailment", p)], one) - lam(pri, con, one)
    pa_con = float(posterior(pri, con)[grid(3)[:, 0] == 1].sum())
    # the refutation case: x* = (1, 1, 0), the con a-c is a support
    x2 = np.array([1, 1, 0])
    after_ref = lam(pri, con + [(0, 1, "entailment", p)], x2) - lam(pri, con, x2)
    sup = [(2, 0, "entailment", p)]  # c => a: support for the premise
    after_sup = lam(pri, sup + [(0, 1, "entailment", p)], one) - lam(pri, sup, one)
    pa_sup = float(posterior(pri, sup)[grid(3)[:, 0] == 1].sum())
    assert after_ref < alone and abs(after_ref - after) < TOL and after_sup > alone
    return {"trials": trials, "max_err": err.max(), "lowered": lowered,
            "refutations": refutations,
            "example": {"p": p, "alone": alone, "after_conflict": after, "pa": pa_con,
                        "after_refutation": after_ref, "after_support": after_sup,
                        "pa_support": pa_sup}}


def soft_closed(pri, rels, rho):
    """Closed forms of E_rho of each variant, x* ~ prod rho (rho(E_r) from rho's marginals)."""
    out = {"clause": 0.0, "indep": 0.0, "ssum": 0.0}
    for r in rels:
        rp = v_closed(rho, r)  # rho(E_r): the v_r table at rho
        p, v, w = r[3], v_closed(pri, r), w_of(r[3])
        out["clause"] += w * (v - rp)
        out["indep"] += rp * math.log(1 - p) - math.log(1 - p * v)
        out["ssum"] += p * (1 - 2 * rp)
    out["lambda"] = sum(v_closed(rho, r) * math.log(1 - r[3]) for r in rels) - log_z(pri, rels)
    return out


def soft_enum(pri, rels, rho):
    n = len(pri)
    X = grid(n)
    wts = np.exp(log_prior(X, rho))
    acc = {"clause": 0.0, "indep": 0.0, "ssum": 0.0, "lambda": 0.0}
    for k in range(X.shape[0]):
        s = _scores(pri, rels, X[k])
        for key in acc:
            acc[key] += wts[k] * s[key]
    return acc


def check_soft(rng, trials=800):
    err = Err()
    for _ in range(trials):
        n = rng.randint(2, 6)
        pri = rand_pri(rng, n)
        rels = rand_graph(rng, n)
        rho = rand_pri(rng, n, 0.01, 0.99)
        c, e = soft_closed(pri, rels, rho), soft_enum(pri, rels, rho)
        for k in c:
            err(k, c[k], e[k])
        kl = kl_prior_post(pri, rels)
        err("lambda_eq_clause_minus_kl", c["lambda"], c["clause"] - kl)
        err("indep_eq_clause_minus_klr", c["indep"],
            c["clause"] - sum(kl_one(pri, r) for r in rels))
        # rho = pi: the soft clause evidence vanishes, the soft Lambda is -KL
        cp = soft_closed(pri, rels, pri)
        err("clause_at_pi", cp["clause"], 0.0)
        err("lambda_at_pi", cp["lambda"], -kl)
    err.check()
    # One entailment at p = 0.925 between two claims at rho, flat priors: every variant.
    p = 0.925
    ill = {}
    for rho in (0.5, 0.8, 0.95):
        ill[rho] = soft_closed(np.full(2, 0.5), [(0, 1, "entailment", p)], np.full(2, rho))
    return {"trials": trials, "max_err": err.max(), "errors": err.d, "p": p, "one_ent": ill}


def check_confident():
    """Voyager under priors 1 - e / e at the verdict world: Lambda, Lam^cl, Lam^perp -> 0;
    Sigma_pm unchanged; LCS informative. Lambda is cross-checked against \\degA..., \\degB...."""
    xv = np.array([1, 1, 1, 0, 0])
    out = []
    for e in (0.1, 0.01, 0.001):
        pe = np.array([1 - e] * 3 + [e] * 2)
        row = {"e": e}
        for nm, rels in ev.VOYAGER.items():
            row[nm] = {"lambda": lam(pe, rels, xv), "clause": clause(pe, rels, xv),
                       "indep": indep(pe, rels, xv), "ssum": ssum(rels, xv),
                       "lcs": lcs_of(pe, rels, xv)}
            assert abs(row[nm]["lambda"] - ev.confirmation(pe, rels, xv)) < 1e-9
            row[nm]["cs"] = math.exp(linf(rels, xv))  # prior-free: the same at every e
        out.append(row)
    for nm in ("A", "B"):
        for k in ("lambda", "clause", "indep"):
            assert abs(out[-1][nm][k]) < abs(out[0][nm][k])
            assert abs(out[-1][nm][k]) < 0.05
    return out


def example(pri, rels, x):
    """Per-relation terms of the four scores, and the totals."""
    rows = []
    L = lam(pri, rels, x)
    for k, r in enumerate(rels):
        rows.append({"rel": r, "sign": "conflict" if viol(r, x) else "support",
                     "p": r[3], "v": v_closed(pri, r), "w": w_of(r[3]),
                     "ssum": r[3] * (1 - 2 * viol(r, x)),
                     "clause": w_of(r[3]) * (v_closed(pri, r) - viol(r, x)),
                     "indep": lam_r(pri, r, x),
                     "loo": L - lam(pri, rels[:k] + rels[k + 1:], x),
                     "kl_r": kl_one(pri, r)})
    tot = {"ssum": ssum(rels, x), "clause": clause(pri, rels, x), "indep": indep(pri, rels, x),
           "lambda": L, "kl": kl_prior_post(pri, rels), "I": interaction(pri, rels),
           "kl_r": sum(kl_one(pri, r) for r in rels), "lcs": lcs_of(pri, rels, x),
           "loo_sum": sum(rw["loo"] for rw in rows)}
    tot["linf"] = linf(rels, x)
    tot["U"], tot["C"] = u_cost(rels, len(x)), c_cost(rels, x)
    tot["cs"] = math.exp(tot["linf"])
    assert abs(tot["linf"] - (tot["U"] - tot["C"])) < TOL
    assert abs(tot["lambda"] - (tot["clause"] - tot["kl"])) < TOL
    assert abs(tot["indep"] - (tot["clause"] - tot["kl_r"])) < TOL
    assert abs(tot["I"] - (tot["indep"] - tot["lambda"])) < TOL
    return {"rows": rows, "tot": tot}


def check_examples():
    pu = np.full(5, 0.5)
    xv = np.array([1, 1, 1, 0, 0])
    out = {nm: example(pu, rels, xv) for nm, rels in ev.VOYAGER.items()}
    # cross-check against the macros of arr_coherence_eval (numbers.tex)
    tex = open(NUMBERS).read()
    def mac(name):
        return float(_macro(tex, name))
    words = ("One", "Two", "Three", "Four")
    for nm in ("A", "B"):
        assert abs(out[nm]["tot"]["lambda"] - mac(f"vy{nm}Lam")) < 0.006
        assert abs(out[nm]["tot"]["lcs"] - mac(f"vy{nm}LCS")) < 0.0006
        for k, w in enumerate(words):
            assert abs(out[nm]["rows"][k]["loo"] - mac(f"vy{nm}DRaw{w}")) < 6e-5
    # CS of the Voyager pair against arr_review9_consistency (numbers_r9_consistency.tex)
    r9 = open(os.path.join(os.path.dirname(NUMBERS), "numbers_r9_consistency.tex")).read()
    for nm in ("A", "B"):
        assert abs(out[nm]["tot"]["cs"] - float(_macro(r9, f"rqVoy{nm}Cs"))) < 6e-4
    # the coordinator's hand check for A
    a = out["A"]["tot"]
    assert abs(a["clause"] - 2.10) < 0.01 and abs(a["indep"] - 0.99) < 0.01
    assert abs(a["ssum"] - 3.5) < 1e-9
    pri3 = np.full(3, 0.5)
    rels3 = [(0, 1, "entailment", 0.9), (1, 2, "entailment", 0.9), (0, 2, "contradiction", 0.8)]
    out["T"] = example(pri3, rels3, np.ones(3, dtype=int))
    assert abs(out["T"]["tot"]["lambda"] - mac("wkChainConflictLam")) < 6e-4
    return out


# ---------------------------------------------------------------------------
# Macros.
# ---------------------------------------------------------------------------


def _alpha(s):
    return re.sub(r"[^A-Za-z]", "", s)


def sci(x):
    """An upper bound 10^k on a small error, for the text."""
    if x == 0:
        return "0"
    return f"10^{{{math.ceil(math.log10(x))}}}"


def write_macros(path, R):
    L = ["% Generated by scripts/arr_variants.py -- do not edit by hand.\n"]

    def m(name, val):
        assert re.fullmatch(r"va[A-Za-z]+", name), name
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}\n")

    def sg(x, d=2):
        return f"{x:+.{d}f}".replace("-", "-")

    # worked examples
    for nm, tag in (("A", "A"), ("B", "B"), ("T", "T")):
        ex = R["examples"][nm]
        for k, rw in enumerate(ex["rows"], 1):
            w = _alpha({1: "One", 2: "Two", 3: "Three", 4: "Four"}[k])
            m(f"va{tag}Sum{w}", sg(rw["ssum"]))
            m(f"va{tag}Cl{w}", sg(rw["clause"]))
            m(f"va{tag}Ind{w}", sg(rw["indep"]))
            m(f"va{tag}Loo{w}", sg(rw["loo"]))
            m(f"va{tag}Klr{w}", f"{rw['kl_r']:.2f}")
        t = ex["tot"]
        m(f"va{tag}Sum", sg(t["ssum"]))
        m(f"va{tag}Cl", sg(t["clause"]))
        m(f"va{tag}Ces", f"{ces_from_l0(t['clause']):.3f}")  # CES = sigma(Lambda^cl), Def. def:ces
        m(f"va{tag}Ind", sg(t["indep"]))
        m(f"va{tag}Lam", sg(t["lambda"]))
        m(f"va{tag}Kl", f"{t['kl']:.2f}")
        m(f"va{tag}Klr", f"{t['kl_r']:.2f}")
        m(f"va{tag}I", sg(t["I"]))
        m(f"va{tag}LCS", f"{t['lcs']:.3f}")
        m(f"va{tag}LooSum", sg(t["loo_sum"]))
        m(f"va{tag}CS", f"{t['cs']:.3f}")
        m(f"va{tag}Linf", f"{t['linf'] + 0.0:.2f}")  # + 0.0: no "-0.00"
        m(f"va{tag}U", f"{t['U'] + 0.0:.2f}")
        m(f"va{tag}Cost", f"{t['C'] + 0.0:.2f}")
    # copies
    cp = R["copies"]
    for k, rw in enumerate(cp["rows"], 1):
        w = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}[k]
        m(f"vaCopyLam{w}", f"{rw['lambda']:.3f}")
        m(f"vaCopyCl{w}", f"{rw['clause']:.3f}")
        m(f"vaCopyInd{w}", f"{rw['indep']:.3f}")
    m("vaCopyLimit", f"{cp['limit']:.3f}")
    # A2 counterexamples
    ex = R["a2"]["examples"]
    m("vaAtwoP", f"{ex['p']:.1f}")
    m("vaAtwoIndTwoEnt", f"{ex['indep_two_ent']:.3f}")
    m("vaAtwoIndEqv", f"{ex['indep_eqv']:.3f}")
    m("vaAtwoClEqv", f"{ex['clause_eqv']:.3f}")
    m("vaAtwoFirstTwo", f"{ex['first_two_ent']:.3f}")
    m("vaAtwoFirstOne", f"{ex['first_one_ent']:.3f}")
    # shape
    m("vaRatioOneCell", f"{R['shape']['ratio_one_cell']:.2f}")
    m("vaRatioTwoCell", f"{R['shape']['ratio_two_cell']:.2f}")
    # contested premise
    ce = R["contested"]["example"]
    m("vaConP", f"{ce['p']:.1f}")
    m("vaConAlone", f"{ce['alone']:.3f}")
    m("vaConAfter", f"{ce['after_conflict']:.3f}")
    m("vaConAfterRef", f"{ce['after_refutation']:.3f}")
    m("vaConPa", f"{ce['pa']:.3f}")
    m("vaConAfterSup", f"{ce['after_support']:.3f}")
    m("vaConPaSup", f"{ce['pa_support']:.3f}")
    # soft illustration
    so = R["soft"]
    m("vaSoftP", f"{so['p']:.3f}")
    for rho, tag in ((0.5, "Half"), (0.8, "Eight"), (0.95, "NinetyFive")):
        d = so["one_ent"][rho]
        m(f"vaSoftLam{tag}", f"\\ensuremath{{{d['lambda']:+.2f}}}")
        m(f"vaSoftCl{tag}", f"\\ensuremath{{{d['clause']:+.2f}}}")
        m(f"vaSoftInd{tag}", f"\\ensuremath{{{d['indep']:+.2f}}}")
        m(f"vaSoftSum{tag}", f"\\ensuremath{{{d['ssum']:+.2f}}}")
    # confident priors
    for k, row in enumerate(R["confident"], 1):
        w = {1: "One", 2: "Two", 3: "Three"}[k]
        for nm in ("A", "B"):
            m(f"vaConf{nm}Cl{w}", f"{row[nm]['clause']:+.3f}")
            m(f"vaConf{nm}Ind{w}", f"{row[nm]['indep']:+.3f}")
            m(f"vaConf{nm}CS{w}", f"{row[nm]['cs']:.3f}")
            m(f"vaConf{nm}Ces{w}", f"{ces_from_l0(row[nm]['clause']):.3f}")  # CES = sigma(Lambda^cl)
    # verification (App. E)
    a1 = R["a1"]
    for k, v in a1["falls"].items():
        m(f"vaFalls{_alpha(k.title())}", v)
        m(f"vaFallsPct{_alpha(k.title())}", f"{100 * v / a1['steps']:.1f}")
    for k, v in a1["xfalls"].items():
        m(f"vaXFalls{_alpha(k.title())}", v)
    # CS on the same edits: falls / ties / rises (weakly monotone)
    for k, v in a1["cs"].items():
        m(f"vaCs{_alpha(k.title())}", f"{v:,}".replace(",", "{,}"))
        m(f"vaCs{_alpha(k.title())}Pct", f"{100 * v / a1['steps']:.1f}")
    for k, v in a1["xcs"].items():
        m(f"vaXCs{_alpha(k.title())}", f"{v:,}".replace(",", "{,}"))
        m(f"vaXCs{_alpha(k.title())}Pct", f"{100 * v / a1['xsteps']:.1f}")
    idn = R["identities"]
    m("vaIdGraphs", f"{idn['graphs']:,}".replace(",", "{,}"))
    m("vaIdErr", sci(idn["max_err"]))
    m("vaTol", sci(TOL))
    m("vaFirstC", f"{max(idn['first_order_c'].values()):.2f}")
    m("vaINegPct", f"{100 * idn['i_negative_share']:.0f}")
    m("vaVtableErr", sci(R["vtable"]["max_err"]))
    m("vaAtwoTrials", f"{R['a2']['trials']:,}".replace(",", "{,}"))
    m("vaAtwoErr", sci(R["a2"]["max_err"]))
    for k, v in R["a2"]["changed"].items():
        m(f"vaAtwoChanged{_alpha(k.title())}", f"{v:,}".replace(",", "{,}"))
    m("vaTabTrials", f"{R['tables']['trials']:,}".replace(",", "{,}"))
    m("vaTabErr", sci(R["tables"]["max_err"]))
    m("vaTabLamDisagree", R["tables"]["lambda_disagrees"])
    m("vaSoftTrials", f"{so['trials']:,}".replace(",", "{,}"))
    m("vaSoftErr", sci(so["max_err"]))
    m("vaConTrials", f"{R['contested']['trials']:,}".replace(",", "{,}"))
    m("vaConErr", sci(R["contested"]["max_err"]))
    m("vaConRefutations", R["contested"]["refutations"])
    m("vaBoundTrials", f"{R['bounds']['trials']:,}".replace(",", "{,}"))
    m("vaCeilTrials", f"{R['bounds']['ceiling_trials']:,}".replace(",", "{,}"))
    m("vaCeilMaxFive", f"{R['bounds']['max_lcs'][5]:.5f}")
    m("vaCeilBoundFive", f"{1 - 2 ** -5:.5f}")
    m("vaCopyTrials", f"{cp['trials']:,}".replace(",", "{,}"))
    # App. B.2.1: the step in Lambda that moves LCS by tau, tau / [LCS (1 - LCS)].
    slot3 = open(os.path.join(os.path.dirname(NUMBERS), "numbers_slot3.tex")).read()
    tau = float(_macro(slot3, "sThreeTol"))
    m("vaTauHalf", f"{tau / 0.25:.2f}")
    m("vaTauEnd", f"{tau / (0.01 * 0.99):.2f}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.writelines(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--macros",
                    default=os.path.join(REPO, "docs/arr2027/coherence/numbers_variants.tex"))
    ap.add_argument("--json", default=os.path.join(REPO, "results/arr2027_coherence/variants.json"))
    args = ap.parse_args()
    rng = random.Random(SEED)
    R = {}
    R["vtable"] = check_vtable(rng)
    R["identities"] = check_identities(rng)
    R["a1"] = check_a1()
    R["a2"] = check_a2(rng)
    R["tables"] = check_tables(rng)
    R["bounds"] = check_bounds(rng)
    R["shape"] = check_shape()
    R["copies"] = check_copies(rng)
    R["contested"] = check_contested(rng)
    R["soft"] = check_soft(rng)
    R["confident"] = check_confident()
    R["examples"] = check_examples()
    write_macros(args.macros, R)
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for k in ("vtable", "identities", "a1", "a2", "tables", "bounds", "shape", "contested", "soft"):
        d = {kk: vv for kk, vv in R[k].items() if kk not in ("examples", "rows")}
        print(k, json.dumps(d, default=str))
    for nm in ("A", "B", "T"):
        t = R["examples"][nm]["tot"]
        print(nm, {k: round(v, 4) for k, v in t.items()})
        for rw in R["examples"][nm]["rows"]:
            print("   ", rw["rel"], rw["sign"], {k: round(rw[k], 4) for k in
                                                  ("ssum", "clause", "indep", "loo", "kl_r")})
    print("copies", R["copies"]["rows"])
    print("contested", R["contested"]["example"])
    print("confident", R["confident"])
    print("soft one ent", R["soft"]["one_ent"])


if __name__ == "__main__":
    main()
