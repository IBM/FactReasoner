# Copyright contributors to the FactReasoner project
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

"""Closed-form variants of the logical coherence score (docs/arr2027/coherence, Sec. 2.6, App. B).

Relations are ``(source, target, coupling, p)`` tuples over atom ids; ``x_star`` maps each atom to
its committed value (0/1); ``priors`` maps atoms to prior probabilities (default: flat 1/2, the
paper's recommendation). For a relation r with forbidden cells V(kappa_r):

* ``v_r = pi(x_e in V)``, the prior mass it rules out;
* ``w_r = -log(1 - p_r)``, its Markov-logic clause weight.

Scores (all strictly monotone in the coherence order, 0 on the empty graph):

* :func:`clause_evidence` -- Lambda^cl = sum_r w_r (v_r - 1[x*_e in V]) = Lambda + KL(pi || P_R),
  the recommended default: closed form, presentation-invariant (A2), additive over relations;
* :func:`ces_from_l0` -- CES = sigma(Lambda^cl), the clause evidence score, its reported (0, 1)
  reading (not additive; decisions on Lambda^cl via :func:`ces_decide`);
* :func:`soft_clause_evidence` -- its expectation when the verdicts are uncertain,
  E_rho[Lambda^cl] = sum_r w_r (v_r - rho(x_e in V)), with rho the posteriors (soft verdicts);
* :func:`independent_evidence` -- Lambda^perp = sum_r Lambda({r});
* :func:`signed_sum` -- Sigma_pm = sum_supports p_r - sum_conflicts p_r.

LCS itself (the logistic of the weight of evidence) needs the partition function; see
:class:`fact_reasoner.lcs.lcs_scorer.LCSScorer`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

#: Joint cells (x_s, x_t) each coupling forbids (taxonomy v2).
VIOLATED = {
    "entailment": {(1, 0)},
    "equivalence": {(0, 1), (1, 0)},
    "co_necessity": {(0, 0)},
    "contradiction": {(1, 1)},
    "exclusive": {(0, 0), (1, 1)},
}
#: Weights are clipped below 1 so that every world keeps positive probability.
P_MAX = 1.0 - 1e-6

Relation = tuple[str, str, str, float]


def _prior(priors: Mapping[str, float] | None, atom: str) -> float:
    return 0.5 if priors is None else float(priors.get(atom, 0.5))


def _mass(coupling: str, ps: float, pt: float) -> float:
    """Probability, under independent marginals, that the pair falls in the forbidden cells."""
    return sum((ps if a else 1 - ps) * (pt if b else 1 - pt) for a, b in VIOLATED[coupling])


def forbidden_mass(rel: Relation, priors: Mapping[str, float] | None = None) -> float:
    """v_r = pi(x_e in V(kappa_r)): 1/4 for one-cell couplings and 1/2 for two-cell ones under
    flat priors."""
    s, t, coupling, _p = rel
    return _mass(coupling, _prior(priors, s), _prior(priors, t))


def clause_weight(p: float) -> float:
    """w_r = -log(1 - p_r), clipped at ``P_MAX``."""
    return -math.log(1.0 - min(max(float(p), 0.0), P_MAX))


def is_support(rel: Relation, x_star: Mapping[str, int]) -> bool:
    s, t, coupling, _p = rel
    return (int(x_star[s]), int(x_star[t])) not in VIOLATED[coupling]


def clause_evidence(relations: Iterable[Relation], x_star: Mapping[str, int],
                    priors: Mapping[str, float] | None = None) -> float:
    """Lambda^cl: w_r v_r for each support, -w_r (1 - v_r) for each conflict."""
    out = 0.0
    for r in relations:
        v, w = forbidden_mass(r, priors), clause_weight(r[3])
        out += w * v if is_support(r, x_star) else -w * (1.0 - v)
    return out


def ces_from_l0(l0: float) -> float:
    """CES = sigma(Lambda^cl), the clause evidence score on (0, 1); 1/2 on the empty graph.

    Equivalently Phi(x*) / (Phi(x*) + exp(E_pi log Phi)): the posterior of x* against a single
    competitor of potential equal to the prior geometric mean of Phi. Saturates to 0 or 1 in
    float64 beyond |Lambda^cl| ~ 37 nats, so decisions on signs and ties are taken on Lambda^cl
    (see :func:`ces_decide`)."""
    l0 = float(l0)
    if l0 >= 0:
        return 1.0 / (1.0 + math.exp(-l0))
    e = math.exp(l0)
    return e / (1.0 + e)


def ces_decide(l0_a: float, l0_b: float, tau: float | None = None,
               rel_tie: float = 1e-10) -> int:
    """Compare two graphs by CES: +1 if b scores higher, -1 if lower, 0 if tied.

    With ``tau=None`` the comparison is the sign of Lambda^cl_b - Lambda^cl_a with the relative
    tie |d| <= rel_tie * max(|a|, |b|); it equals the CES sign wherever CES does not saturate
    and never turns a decision into a tie when it does. With ``tau`` set, a step counts only
    when |CES_b - CES_a| > tau on the (0, 1) scale (the tau shared with CS and LCS)."""
    if tau is None:
        d = float(l0_b) - float(l0_a)
        if abs(d) <= rel_tie * max(abs(float(l0_a)), abs(float(l0_b))):
            return 0
        return 1 if d > 0 else -1
    d = ces_from_l0(l0_b) - ces_from_l0(l0_a)
    return 0 if abs(d) <= tau else (1 if d > 0 else -1)


def soft_clause_evidence(relations: Iterable[Relation], rho: Mapping[str, float],
                         priors: Mapping[str, float] | None = None) -> float:
    """E_rho[Lambda^cl] for committed worlds drawn independently from ``rho`` (posterior
    probabilities that each claim is true): sum_r w_r (v_r - rho(x_e in V)). With flat priors
    a relation between two claims at rho = 1/2 contributes nothing."""
    out = 0.0
    for r in relations:
        s, t, coupling, p = r
        v = forbidden_mass(r, priors)
        out += clause_weight(p) * (v - _mass(coupling, float(rho[s]), float(rho[t])))
    return out


def independent_evidence(relations: Iterable[Relation], x_star: Mapping[str, int],
                         priors: Mapping[str, float] | None = None) -> float:
    """Lambda^perp = sum_r Lambda({r}): -log(1 - p v) for a support, log((1 - p)/(1 - p v))
    for a conflict."""
    out = 0.0
    for r in relations:
        p, v = min(max(float(r[3]), 0.0), P_MAX), forbidden_mass(r, priors)
        lz = math.log(1.0 - p * v)
        out += -lz if is_support(r, x_star) else math.log(1.0 - p) - lz
    return out


def signed_sum(relations: Iterable[Relation], x_star: Mapping[str, int]) -> float:
    """Sigma_pm = sum of support weights minus sum of conflict weights (ignores the priors)."""
    return sum(float(r[3]) if is_support(r, x_star) else -float(r[3]) for r in relations)
