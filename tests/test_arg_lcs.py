"""Pair accuracy, conditional logistic slope and stratified AUC of scripts/arg_lcs.py."""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import arg_lcs as M  # noqa: E402


def _r(i, v, words=100, **kw):
    return {"id": f"x{i}", "v": v, "words": words, **kw}


def test_pair_acc_counts_agreement_ties_and_weights():
    a, b, c = _r(0, 3.0), _r(1, 1.0), _r(2, 1.0)
    f = lambda r: r["v"]  # noqa: E731
    assert M.pair_acc([(a, b)], f) == 1.0          # winner scored higher
    assert M.pair_acc([(b, a)], f) == 0.0          # winner scored lower
    assert M.pair_acc([(b, c)], f) == 0.5          # scorer tie
    assert M.pair_acc([(a, b), (b, a)], f, w=[3, 1]) == 0.75
    assert M.pair_acc([(a, b), (b, a)], f, w=[0, 1]) == 0.0


def test_logit_beta_sign_follows_the_preference():
    rng = random.Random(0)
    rows = [_r(i, rng.random(), words=rng.randint(50, 300)) for i in range(60)]
    f = lambda r: r["v"]  # noqa: E731
    agree = [(a, b) if a["v"] > b["v"] else (b, a) for a, b in zip(rows[::2], rows[1::2])]
    assert M.logit_beta(agree * 3 + [p[::-1] for p in agree], f) > 0
    assert M.logit_beta([p[::-1] for p in agree] * 3 + agree, f) < 0


def _brute_auc(rows, f, key):
    num = den = 0.0
    strata = {key(r) for r in rows}
    for s in strata:
        neg = [f(r) for r in rows if key(r) == s and r["fallacy"] == 0]
        fal = [f(r) for r in rows if key(r) == s and r["fallacy"] == 1]
        for vn in neg:
            for vf in fal:
                num += 1.0 if vn > vf else 0.5 if vn == vf else 0.0
                den += 1
    return num / den


def test_strat_auc_matches_brute_force_with_ties_and_strata():
    rng = random.Random(1)
    rows = [{"v": rng.choice([0.1, 0.2, 0.2, 0.5, 0.9]), "fallacy": rng.randint(0, 1),
             "stratum": rng.choice("ab")} for _ in range(80)]
    f = lambda r: r["v"]  # noqa: E731
    key = lambda r: r["stratum"]  # noqa: E731
    assert abs(M.strat_auc(rows, f, key) - _brute_auc(rows, f, key)) < 1e-12


def test_strat_auc_extremes_and_weights_equal_duplication():
    rows = [{"v": 1.0, "fallacy": 0, "stratum": "a"}, {"v": 0.0, "fallacy": 1, "stratum": "a"},
            {"v": 0.5, "fallacy": 1, "stratum": "a"}]
    f = lambda r: r["v"]  # noqa: E731
    key = lambda r: r["stratum"]  # noqa: E731
    assert M.strat_auc(rows, f, key) == 1.0  # every negative above every fallacious comment
    flipped = [dict(r, v=-r["v"]) for r in rows]
    assert M.strat_auc(flipped, f, key) == 0.0
    w = [2, 1, 3]
    dup = [r for r, k in zip(rows, w) for _ in range(k)]
    mixed = [dict(r, v=0.5) for r in rows]
    assert M.strat_auc(mixed, f, key, w) == M.strat_auc([dict(r, v=0.5) for r in dup], f, key) == 0.5
