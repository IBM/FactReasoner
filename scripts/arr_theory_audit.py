"""Exact small-graph checks for the coherence paper's scope qualifications.

Run with Python's standard library: python3 scripts/arr_theory_audit.py.
These checks complement the analytic proofs and scripts/arr_variants.py. They
use rational arithmetic independently of the production scorer and do not
regenerate experimental results or call a model.
"""
from fractions import Fraction as F
from itertools import product
from math import isclose, log

FORBIDDEN = {
    'ent': {(1, 0)}, 'eqv': {(0, 1), (1, 0)},
    'cnc': {(0, 0)}, 'con': {(1, 1)}, 'exc': {(0, 0), (1, 1)},
}


def distribution(priors, relations):
    worlds = list(product((0, 1), repeat=len(priors)))
    prior = {x: prod(p if bit else 1 - p for p, bit in zip(priors, x)) for x in worlds}
    mass = {x: prior[x] * prod(1 - p if (x[s], x[t]) in FORBIDDEN[k] else F(1)
                             for s, t, k, p in relations) for x in worlds}
    z = sum(mass.values())
    return prior, {x: value / z for x, value in mass.items()}


def prod(values):
    result = F(1)
    for value in values:
        result *= value
    return result


def score(priors, relations, world):
    prior, posterior = distribution(priors, relations)
    u0, u = prior[world], posterior[world]
    odds_factor = u * (1 - u0) / (u0 * (1 - u))
    return log(u / u0), odds_factor / (1 + odds_factor)


def probability(posterior, predicate):
    return sum(value for x, value in posterior.items() if predicate(x))


def check_zero_weights():
    priors = [F(1, 3), F(3, 4)]
    for kind in FORBIDDEN:
        for world in product((0, 1), repeat=2):
            lam, lcs = score(priors, [(0, 1, kind, F(0))], world)
            assert lam == 0 and lcs == F(1, 2)


def check_parallel_factors():
    priors = [F(1, 3), F(3, 4)]
    for kind in FORBIDDEN:
        copies = [(0, 1, kind, F(1, 2))] * 2
        merged = [(0, 1, kind, F(3, 4))]
        assert distribution(priors, copies) == distribution(priors, merged)
    # R2 equivalence is broader than merging identical scope--coupling pairs.
    ent = [(0, 1, 'ent', F(3, 4)), (1, 0, 'ent', F(3, 4))]
    eqv = [(0, 1, 'eqv', F(3, 4))]
    assert distribution(priors, ent) == distribution(priors, eqv)
    # Two supports cannot become one by the original elementary improvements:
    # those edits cannot delete supports. The merged representation can rise.
    original = [(0, 1, 'ent', F(1, 2))] * 2
    improved_merge = [(0, 1, 'ent', F(4, 5))]
    assert score(priors, improved_merge, (1, 1))[0] > score(priors, original, (1, 1))[0]


def check_lcs_increments():
    priors = [F(1, 2)] * 2
    base = [(0, 1, 'con', F(99, 100)), (0, 1, 'cnc', F(99, 100))]
    support = (0, 1, 'eqv', F(1, 2))
    values = [score(priors, base + [support] * m, (1, 1)) for m in range(3)]
    assert [v[1] for v in values] == [F(1, 68), F(3, 104), F(1, 18)]
    assert values[2][0] - values[1][0] < values[1][0] - values[0][0]
    assert values[2][1] - values[1][1] > values[1][1] - values[0][1]


def check_connected_conclusion():
    priors = [F(1, 2)] * 3
    base = [(1, 2, 'eqv', F(9, 10))]
    after = base + [(0, 2, 'con', F(9, 10))]
    _, p0 = distribution(priors, base)
    _, p1 = distribution(priors, after)
    a = lambda x: x[0] == 1
    violation = lambda x: x[0] == 1 and x[1] == 0
    assert probability(p0, a) == F(1, 2)
    assert probability(p1, a) == F(11, 31)
    assert probability(p0, violation) == F(1, 4)
    assert probability(p1, violation) == F(101, 341)
    inference = [(0, 1, 'ent', F(9, 10))]
    gain0 = score(priors, base + inference, (1, 1, 1))[0] - score(priors, base, (1, 1, 1))[0]
    gain1 = score(priors, after + inference, (1, 1, 1))[0] - score(priors, after, (1, 1, 1))[0]
    assert gain1 > gain0


def check_nonempty_neutral_graph():
    relations = [(0, 1, 'eqv', F(9, 10)), (0, 1, 'exc', F(9, 10))]
    for epsilon in [F(1, 2), F(1, 10), F(1, 1000)]:
        priors = [1 - epsilon] * 2
        prior, posterior = distribution(priors, relations)
        assert prior == posterior  # KL is zero despite a nonempty graph.
        assert score(priors, relations, (1, 1)) == (0, F(1, 2))


def check_soft_surrogate():
    priors = [F(1, 2)] * 2
    relations = [(0, 1, 'ent', F(9, 10))]
    rho, _ = distribution([F(4, 5)] * 2, [])
    expected_lam = sum(float(p) * score(priors, relations, x)[0] for x, p in rho.items())
    expected_lcs = sum(p * score(priors, relations, x)[1] for x, p in rho.items())
    from math import exp
    surrogate = 1 / (1 + exp(-expected_lam))
    assert not isclose(surrogate, float(expected_lcs), abs_tol=1e-3)


def check_unlinked_claim():
    priors = [F(1, 2)] * 2
    relations = [(0, 1, 'ent', F(9, 10))]
    lam0, lcs0 = score(priors, relations, (1, 1))
    lam1, lcs1 = score(priors + [F(1, 2)], relations, (1, 1, 1))
    assert isclose(lam0, lam1, abs_tol=1e-14)
    assert lcs1 < lcs0


if __name__ == '__main__':
    checks = [check_zero_weights, check_parallel_factors, check_lcs_increments,
              check_connected_conclusion, check_nonempty_neutral_graph,
              check_soft_surrogate, check_unlinked_claim]
    for check in checks:
        check()
        print(f'PASS {check.__name__}')
    print(f'{len(checks)} exact small-graph checks passed')
