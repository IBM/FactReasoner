"""Closed-form variants of the coherence score (fact_reasoner.lcs.variants), checked against
brute-force enumeration of the coherence MRF."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from fact_reasoner.lcs import variants as V

COUPLINGS = list(V.VIOLATED)


def _worlds(atoms):
    for bits in itertools.product((0, 1), repeat=len(atoms)):
        yield dict(zip(atoms, bits))


def _prior_mass(x, priors):
    return math.prod(priors[a] if x[a] else 1 - priors[a] for a in x)


def _psi(x, rels):
    return math.prod((1 - r[3]) if (x[r[0]], x[r[1]]) in V.VIOLATED[r[2]] else 1.0 for r in rels)


def _lambda_and_kl(atoms, rels, priors, x_star):
    """Lambda = log P_R(x*)/pi(x*) and KL(pi || P_R), by enumeration."""
    Z = sum(_prior_mass(x, priors) * _psi(x, rels) for x in _worlds(atoms))
    lam = math.log(_psi(x_star, rels)) - math.log(Z)
    kl = sum(_prior_mass(x, priors) * (math.log(Z) - math.log(_psi(x, rels))) for x in _worlds(atoms))
    return lam, kl


def _random_case(rng, n=None):
    n = n or rng.randint(2, 5)
    atoms = [f"a{i}" for i in range(n)]
    priors = {a: rng.uniform(0.05, 0.95) for a in atoms}
    x_star = {a: rng.randint(0, 1) for a in atoms}
    rels = [(*rng.sample(atoms, 2), rng.choice(COUPLINGS), rng.uniform(0.0, 0.97))
            for _ in range(rng.randint(1, 6))]
    return atoms, priors, x_star, rels


def test_clause_evidence_is_lambda_plus_kl():
    rng = random.Random(0)
    for _ in range(200):
        atoms, priors, x_star, rels = _random_case(rng)
        lam, kl = _lambda_and_kl(atoms, rels, priors, x_star)
        assert V.clause_evidence(rels, x_star, priors) == pytest.approx(lam + kl, abs=1e-9)


def test_soft_clause_evidence_is_the_expectation():
    rng = random.Random(1)
    for _ in range(100):
        atoms, priors, _x, rels = _random_case(rng)
        rho = {a: rng.uniform(0, 1) for a in atoms}
        expect = sum(_prior_mass(x, rho) * V.clause_evidence(rels, x, priors) for x in _worlds(atoms))
        assert V.soft_clause_evidence(rels, rho, priors) == pytest.approx(expect, abs=1e-9)


def test_soft_clause_evidence_reduces_to_hard_at_certain_verdicts():
    rng = random.Random(2)
    atoms, priors, x_star, rels = _random_case(rng, n=4)
    rho = {a: float(x_star[a]) for a in atoms}
    assert V.soft_clause_evidence(rels, rho, priors) == pytest.approx(
        V.clause_evidence(rels, x_star, priors))


def test_independent_evidence_sums_single_relation_lambdas():
    rng = random.Random(3)
    for _ in range(100):
        atoms, priors, x_star, rels = _random_case(rng)
        ref = sum(_lambda_and_kl(atoms, [r], priors, x_star)[0] for r in rels)
        assert V.independent_evidence(rels, x_star, priors) == pytest.approx(ref, abs=1e-9)


def test_clause_evidence_scores_split_constraint_as_whole():
    """A2: an equivalence equals the two entailments a=>b, b=>a of the same weight."""
    x = {"a": 1, "b": 0}
    for p in (0.2, 0.6, 0.925):
        whole = [("a", "b", "equivalence", p)]
        halves = [("a", "b", "entailment", p), ("b", "a", "entailment", p)]
        assert V.clause_evidence(whole, x) == pytest.approx(V.clause_evidence(halves, x))
        assert V.signed_sum(whole, x) != pytest.approx(V.signed_sum(halves, x))


def test_every_variant_is_monotone_and_neutral():
    rng = random.Random(4)
    for _ in range(200):
        atoms, priors, x_star, rels = _random_case(rng)
        r = (*rng.sample(atoms, 2), rng.choice(COUPLINGS), rng.uniform(0.05, 0.95))
        sign = 1 if V.is_support(r, x_star) else -1
        for f in (lambda R: V.clause_evidence(R, x_star, priors),
                  lambda R: V.independent_evidence(R, x_star, priors),
                  lambda R: V.signed_sum(R, x_star)):
            assert f([]) == 0
            assert sign * (f(rels + [r]) - f(rels)) > 0
