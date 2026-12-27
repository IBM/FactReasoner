"""What changes when the claim priors are not flat (coherence paper; exploratory).

Every result in the paper uses flat priors, pi_i = 1/2. The theory holds for any priors, and a
factuality pipeline such as FactReasoner supplies a posterior per claim, which is the natural prior
for the coherence MRF. No FactReasoner run exists for LoCoBench's claims, so this script compares
flat priors with three stand-ins, on the LoCoBench test ladders (gold and GPT-6 graphs):

* ``agree``      confident priors that agree with the labels: 0.9 for a true claim, 0.1 for a false one;
* ``calibrated`` simulated calibrated posteriors: each claim gets a confidence c ~ U(0.5, 0.99); its
                 verdict is right with probability c (the same draw on the three rungs of a ladder);
                 the prior is the posterior P(true) and x* is the verdict (20 draws per ladder);
* ``verifier``   the closed-book GPT-6 verifier's answers as posteriors (TRUE 0.85, UNSURE 0.5, FALSE
                 0.15), with x* its verdict (UNSURE counts as false, as verdict polarity prescribes).

Scores: LCS (decided as Lambda, since rungs share claims and priors), the clause evidence (whose v_r
are prior masses), the independent evidence Lambda-perp (the sum of the per-relation lambda_r), the
signed sum (prior-free) and, since 2026-12-27, the consistency score CS = exp(Lambda_inf) =
exp(U(R) - C_R(x*)), which is prior-free but moves with the verdicts x*; its soft row reports the
surrogate exp(E[Lambda_inf]) (E[Lambda_inf] = U(R) - E[C_R(x*)] is exact), as the LCS soft row
reports sigma(E[Lambda]). Adding CS consumes no random draws, so every other number is unchanged. Reported: the share of increases that rise, with
ties counted as half, and the median |Lambda|, and the per-relation weights under each prior.

A second use of posteriors keeps flat priors and treats them as uncertainty about the verdicts
("soft verdicts"): the score's expectation over x* drawn from the posteriors. It is exact and
closed-form for LCS and every variant (for Lambda because Z_R does not depend on x*), and is
reported for the calibrated posteriors and the verifier's answers. Notation: rho for the posteriors
(the paper's symbol), so the soft scores are expectations over x* ~ rho.

    .venv/bin/python scripts/arr_priors.py --json results/arr2027_slot3_test/priors.json \
        --macros docs/arr2027/coherence/numbers_priors.tex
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
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import arr_coherence_eval as A  # noqa: E402
import arr_review8_family as F  # noqa: E402
import arr_slot3_eval as E  # noqa: E402
import run_claim_verifier as V  # noqa: E402

SEED = 20261128
DRAWS = 20


def tup(rels):
    return [(E._idx(q["source"]), E._idx(q["target"]), q["type"], float(q["probability"])) for q in rels]


def scores(pri, g, x):
    lam = A.confirmation(np.asarray(pri, float), g, x)
    return {"lam": lam, "lin": A.linear_evidence(pri, g, x),
            "indep": A.independent_evidence(np.asarray(pri, float), g, x),
            "wsum": float(sum(p * (1 if A.is_support((s, t, ty, p), x) else -1) for s, t, ty, p in g))}


def log_phi(n, g):
    """log Phi_R on every world (A's clamp), computed once per graph for Lambda_inf."""
    return F.log_phi(A.World.grid(n), g)


def cs_at(lp, x):
    """CS = exp(Lambda_inf) at the hard world x, Lambda_inf = -max_x' log rho(x'), as in
    arr_review8_family.family (so the same values as arr_review9_consistency)."""
    return math.exp(float(-(lp - lp[F.windex(x)]).max()))


def cs_soft(lp, g, post):
    """exp(E[Lambda_inf]) over x* ~ posteriors: Lambda_inf = U(R) - C_R(x*), U = -max log Phi,
    and E[C_R(x*)] = sum_r w_r P(violated) (exact)."""
    u = float(-lp.max()) if g else 0.0
    ec = sum(F.weight(p) * viol_prob(post, s, t, ty) for s, t, ty, p in g)
    return math.exp(u - ec)


def viol_prob(post, s, t, ty):
    """P(x* violates the relation) for x* drawn from independent posteriors."""
    return sum((post[s] if a else 1 - post[s]) * (post[t] if b else 1 - post[t]) for a, b in A.VIOLATED[ty])


def soft_lam(n, g, post):
    """E over x* ~ posteriors of Lambda, flat priors, exact: Z_R does not depend on x*, so
    E[Lambda] = sum_r P(violated) log(1 - p_r) - log Z_R."""
    pu, x0 = np.full(n, 0.5), np.ones(n, dtype=int)
    lz = sum(np.log(1 - A._clamp(p)) for s, t, ty, p in g if not A.is_support((s, t, ty, p), x0)) \
        - A.confirmation(pu, g, x0)
    return float(sum(viol_prob(post, s, t, ty) * np.log(1 - A._clamp(p)) for s, t, ty, p in g) - lz)


def soft_indep(g, post):
    """E over x* ~ posteriors of the independent evidence, flat priors, exact: each lambda_r is
    -log(1 - p v) when satisfied and log(1 - p) - log(1 - p v) when violated, so its expectation is
    -log(1 - p v) + P(violated) log(1 - p), v = |V_r| / 4."""
    out = 0.0
    for s, t, ty, p in g:
        p = A._clamp(p)
        v = len(A.VIOLATED[ty]) / 4
        out += -math.log(1 - p * v) + viol_prob(post, s, t, ty) * math.log(1 - p)
    return float(out)


def soft_scores(g, post, n=None):
    """Expectations over x* ~ posteriors, flat priors: Lambda (exact, if n is given), the clause
    evidence sum_r w_r (v - P(violated)), the independent evidence and the signed sum
    sum_r p (1 - 2 P(violated))."""
    out = {"lam_soft": soft_lam(n, g, post)} if n is not None else {}
    # "lin" is the clause evidence (w_r = -log(1 - p_r)) since the seventh review
    return out | {"lin_soft": float(sum(-np.log(1 - A._clamp(p)) * (len(A.VIOLATED[ty]) / 4 - viol_prob(post, s, t, ty))
                                        for s, t, ty, p in g)),
            "indep_soft": soft_indep(g, post),
            "wsum_soft": float(sum(p * (1 - 2 * viol_prob(post, s, t, ty)) for s, t, ty, p in g))}


def cls(a, b):
    t = E.REL_TIE * max(abs(a), abs(b))
    return 1.0 if b - a > t else (0.0 if a - b > t else 0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--macros", default=None)
    args = ap.parse_args()
    E.DATA = os.path.join(REPO, "data", "locobench-slot3-test")
    E.ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
    items, _f, ladders = E.load()
    mined = E.mined_relations("graph_gpt6")
    inc = [l for l in ladders if l["type"] in E.INCREASE]
    ver = {}
    p = os.path.join(V.OUT, "verdicts__gpt-6-sol.jsonl")
    for line in open(p):
        r = json.loads(line)
        if r.get("ok"):
            ver[tuple(r["key"])] = r["answer"]
    rng = random.Random(SEED)
    out = {}
    for gsrc in ("gold", "gpt6"):
        res = defaultdict(lambda: defaultdict(list))   # setting -> score -> [credit]
        rise = defaultdict(lambda: defaultdict(list))
        mags = defaultdict(list)
        for lad in inc:
            if gsrc == "gpt6" and any(i not in mined for i in lad["item_ids"]):
                continue
            its = [items[i] for i in lad["item_ids"]]
            atoms = sorted(its[0]["atoms"], key=lambda a: a["pos"])
            n = len(atoms)
            lab = np.array([1 if a["factual"] else 0 for a in atoms])
            G = [tup(E.gold_relations(it)) if gsrc == "gold" else tup(mined[it["id"]]) for it in its]
            fam = lad["family_id"]
            settings = [("flat", np.full(n, 0.5), lab), ("agree", np.where(lab == 1, 0.9, 0.1), lab)]
            v = [ver.get((fam, a["text"])) for a in atoms]
            xv = np.array([1 if a == "TRUE" else 0 for a in v])
            pv = np.array([0.85 if a == "TRUE" else (0.15 if a == "FALSE" else 0.5) for a in v])
            settings += [("verifier_flat", np.full(n, 0.5), xv), ("verifier", pv, xv)]
            LP = [log_phi(n, g) for g in G]
            SV = [soft_scores(g, pv, n) | {"cs_soft": cs_soft(lp, g, pv)} for g, lp in zip(G, LP)]
            for k in ("lam_soft", "lin_soft", "indep_soft", "wsum_soft", "cs_soft"):
                for i, j in itertools.combinations(range(3), 2):
                    cr = cls(SV[i][k], SV[j][k])
                    res["verifier_soft"][k].append(cr)
                    rise["verifier_soft"][k].append(1.0 if cr == 1.0 else 0.0)
            for _ in range(DRAWS):
                c = np.array([rng.uniform(0.5, 0.99) for _ in range(n)])
                right = np.array([rng.random() < ci for ci in c])
                x = np.where(right, lab, 1 - lab)
                post = np.where(x == 1, c, 1 - c)
                settings += [("calibrated_flat", np.full(n, 0.5), x), ("calibrated", post, x)]
                SS = [soft_scores(g, post, n) | {"cs_soft": cs_soft(lp, g, post)}
                      for g, lp in zip(G, LP)]
                for k in ("lam_soft", "lin_soft", "indep_soft", "wsum_soft", "cs_soft"):
                    for i, j in itertools.combinations(range(3), 2):
                        cr = cls(SS[i][k], SS[j][k])
                        res["calibrated_soft"][k].append(cr)
                        rise["calibrated_soft"][k].append(1.0 if cr == 1.0 else 0.0)
            for name, pri, x in settings:
                S_ = [scores(pri, g, x) | {"cs": cs_at(lp, x)} for g, lp in zip(G, LP)]
                for k in ("lam", "lin", "indep", "wsum", "cs"):
                    for i, j in itertools.combinations(range(3), 2):
                        cr = cls(S_[i][k], S_[j][k])
                        res[name][k].append(cr)
                        rise[name][k].append(1.0 if cr == 1.0 else 0.0)
                mags[name] += [abs(s["lam"]) for s in S_]
        out[gsrc] = {name: {k: {"rise": float(np.mean(rise[name][k])), "half": float(np.mean(v_))}
                            for k, v_ in d.items()} for name, d in res.items()}
        for name in out[gsrc]:
            if mags[name]:
                out[gsrc][name]["median_abs_lambda"] = float(st.median(mags[name]))
    # per-relation weights at p = 0.925: a support and a violation of an entailment, by prior
    w = {}
    for pa, pb in ((0.5, 0.5), (0.9, 0.9), (0.9, 0.1), (0.6, 0.6)):
        pri = np.array([pa, pb])
        for name, x in (("support_true_true", np.array([1, 1])), ("violation_true_false", np.array([1, 0]))):
            w[f"ent {pa}/{pb} {name}"] = A.relation_evidence(pri, (0, 1, "entailment", 0.925), x)
    out["weights"] = w
    # soft verdicts: the expected contribution of one support (an entailment at p = 0.925) whose
    # endpoints have posteriors q, under Lambda and under the linear evidence
    soft = {}
    for q in (0.5, 0.8, 0.95):
        post = np.array([q, q])
        g = [(0, 1, "entailment", 0.925)]
        ss = soft_scores(g, post)
        soft[str(q)] = {"lam": soft_lam(2, g, post), "lin": ss["lin_soft"], "indep": ss["indep_soft"],
                        "wsum": ss["wsum_soft"]}
    out["soft_one_support"] = soft
    print(json.dumps(out, indent=1))
    if args.macros:
        L = ["% Generated by scripts/arr_priors.py -- do not edit by hand."]
        m = lambda k, v: L.append(f"\\newcommand{{\\pr{k}}}{{{v}}}")  # noqa: E731
        tag = {"gold": "Gold", "gpt6": "Gpt"}
        names = {"flat": "Flat", "agree": "Agree", "verifier_flat": "VerFlat", "verifier": "Ver",
                 "calibrated_flat": "CalFlat", "calibrated": "Cal", "calibrated_soft": "CalSoft",
                 "verifier_soft": "VerSoft"}
        sc = {"lam": "Lcs", "lin": "Lin", "indep": "Indep", "wsum": "Wsum", "lam_soft": "Lcs",
              "lin_soft": "Lin", "indep_soft": "Indep", "wsum_soft": "Wsum", "cs": "Cs",
              "cs_soft": "Cs"}
        for g, gt in tag.items():
            for name, d in out[g].items():
                for k, v in d.items():
                    if k == "median_abs_lambda":
                        m(f"{gt}{names[name]}MedLam", f"{v:.2f}")
                    else:
                        m(f"{gt}{names[name]}{sc[k]}Half", f"{100 * v['half']:.1f}")
        wn = {"ent 0.5/0.5 support_true_true": "FlatGain", "ent 0.5/0.5 violation_true_false": "FlatCost",
              "ent 0.9/0.9 support_true_true": "AgreeGain", "ent 0.9/0.1 violation_true_false": "AgreeCost",
              "ent 0.9/0.1 support_true_true": "AgainstGain", "ent 0.9/0.9 violation_true_false": "AgainstCost"}
        for k, v in out["weights"].items():
            if k in wn:
                m(wn[k], f"{abs(v):.2f}")
        for q, tagq in (("0.5", "Half"), ("0.8", "Eight"), ("0.95", "NinetyFive")):
            m(f"SoftLam{tagq}", f"\\ensuremath{{{out['soft_one_support'][q]['lam']:+.2f}}}")
            m(f"SoftLin{tagq}", f"\\ensuremath{{{out['soft_one_support'][q]['lin']:+.2f}}}")
            m(f"SoftIndep{tagq}", f"\\ensuremath{{{out['soft_one_support'][q]['indep']:+.2f}}}")
            m(f"SoftWsum{tagq}", f"\\ensuremath{{{out['soft_one_support'][q]['wsum']:+.2f}}}")
        open(args.macros, "w").write("\n".join(L) + "\n")
        print(f"wrote {args.macros}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
