"""The score family Lambda_alpha of scripts/arr_review8_family.py: identities (a)-(g) on random
small MRFs, U(R) by min-sum elimination, and the named examples of the eighth review."""

import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

F = pytest.importorskip("arr_review8_family")


def test_identity_checks_hold_on_random_mrfs():
    rep = F.identity_checks(trials=150, seed=7)
    assert rep["ok"], rep["counterexamples"][:3]
    for k in ("ref_impl", "a_tempered", "b_nonincreasing", "c_bound", "d_inf_is_U_minus_C",
              "f_additive", "g_flip_all_alpha", "U_ve"):
        assert rep["checks"][k]["checked"] > 0 and rep["checks"][k]["fail"] == 0, k


def test_lambda_inf_is_only_weakly_monotone():
    ex = F.identity_checks(trials=1)["examples"]["inf_weak"]
    assert ex["empty"] == ex["one_support"] == 0.0   # adding a support leaves Lambda_inf at 0
    assert ex["lam1_support"] > ex["lam1_empty"]     # while Lambda rises


def test_review_examples():
    ex = F.identity_checks(trials=1)["examples"]
    a, b = ex["T2_reversal"]["A"], ex["T2_reversal"]["B"]
    assert a[1.0] < b[1.0] and a[3.0] > b[3.0]       # alpha = 1 and alpha = 3 rank A, B oppositely
    t3 = ex["T3_unsat"]
    assert abs(t3["lcs"] - 0.5) < 1e-12 and t3["U"] > 0  # unsatisfiable set scores neutral
    assert abs(t3["U"] - t3["C"]) < 1e-12


def test_u_by_elimination_matches_enumeration_on_larger_graphs():
    rng = random.Random(3)
    for _ in range(40):
        n = rng.randint(8, 13)
        rels = [(*rng.sample(range(n), 2), rng.choice(F.COUPLINGS), rng.uniform(.05, .99))
                for _ in range(rng.randint(5, 25))]
        brute = float(-F.log_phi(F.A.World.grid(n), rels).max())
        assert math.isclose(F._min_sum_ve(n, rels)[0], brute, abs_tol=1e-9)
        assert math.isclose(F.intrinsic_inconsistency(n, rels, enum_max=4), brute, abs_tol=1e-9)


def test_u_vanishes_without_a_two_sided_pair_of_couplings():
    rng = random.Random(5)
    for _ in range(30):
        n = rng.randint(3, 8)
        rels = [(*rng.sample(range(n), 2), rng.choice(("entailment", "equivalence", "contradiction")),
                 rng.uniform(.05, .99)) for _ in range(rng.randint(1, 15))]
        assert not F.two_sided(rels) and F.intrinsic_inconsistency(n, rels) == 0.0


def test_premise_gate_drops_only_supports_with_a_false_source():
    x = [0, 1, 0]
    rels = [(0, 1, "entailment", .9),      # support, source false: dropped
            (1, 2, "contradiction", .9),   # support (1, 0), source true: kept
            (2, 1, "contradiction", .9),   # support (0, 1), source false: dropped
            (1, 0, "entailment", .9)]      # conflict (1, 0): kept
    assert F.gate(rels, x) == [rels[1], rels[3]]
    assert F.gate(rels, x, any_end=True) == [rels[3]]
