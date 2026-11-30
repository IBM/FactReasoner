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

# Logical Coherence Score (LCS) readouts from a coherence MRF.
#
# The deep-dive (docs/ideation/coherence_mrf_deepdive.pdf, Sections 7-8) defines
# FOUR candidate scores over the coherence MRF that ``RelationMiner`` builds:
#
#   (a) mean_marginal  -- LCS = (1/n) sum_i P(a_i=1)               (Eq. 4, DEFAULT)
#   (b) consistency    -- mean of a contradiction-conflict term and an
#       entailment/equivalence SUPPORT term (Eq. 5, revised -- see below)
#   (c) reified        -- P(R=1) for an added coherence node R      (Eqs. 6-7)
#   (d) log_partition  -- normalized (log Z - log Zmin)/(log Zmax - log Zmin) (Eq. 8),
#       graded in [0,1] between a maximally-coherent ceiling (contradictions
#       removed) and a maximally-incoherent floor (contradictions saturated to
#       p=1), both built from the SAME edge skeleton as the base (see below).
#
# (a) is the selected headline: MRF-native, monotone, constant-free, in [0,1], and
# read directly off Merlin's MAR marginals. (b)-(d) are alternative readouts that
# this scorer can compute on request via the ``method`` argument.
#
# All four are read off the SAME mined MRF (via the shared Merlin helper
# ``fact_reasoner.inference.run_merlin``); (b) and (c) add derived variables and
# (d) needs a second reference network, all built here from the fact graph reusing
# ``factors.build_markov_network``. This scorer only reads / augments the MRF; it
# does not define or duplicate the factuality scoring in ``assessor.py``.
#
# THE CONSISTENCY READOUT (b), AND WHY IT HAS TWO TERMS.
#
#   consistency = (conflict_term + support_term) / 2
#
#   conflict_term = P( no CONTRADICTION edge is jointly active )
#   support_term  = sum_r p_r * U_r / sum_r p_r    over entailment/equivalence/exclusive,
#                   U_r = P(a_s=1 AND a_t=1)   for entailment / equivalence
#                       = P(a_s != a_t)        for exclusive
#
# The original readout was the conflict term alone, over {contradiction, exclusive}.
# It had a documented defect (deep-dive Section 7(b)): it ignores entailment and
# equivalence entirely, so "a response with a beautifully satisfied causal spine and
# a response that is a disconnected bag of atoms score identically at 1.0 if neither
# has an active contradiction."
#
# The fix is NOT the obvious one. Extending the conflict event to "P(all relations
# honoured)" makes things WORSE, and measurably so: on the AeroParts family the
# disconnected bag scores 1.0 while the satisfied spine scores 0.22, turning a tie
# into an inversion. The cause is structural -- "are the mined relations honoured?"
# is a product over relations, an empty product is 1, and every count-normalized
# repair (geometric mean, expected fraction satisfied) is either still 1.0 on the bag
# or non-monotone across the coherence ladder. Such a score tracks the RELATION SET,
# not the response.
#
# What works is crediting a relation only when it is ACTIVELY upheld -- the
# informative world (s=1,t=1), not the vacuous (s=0,*). A bag of atoms upholds
# nothing, so its support term is 0 rather than 1. Measured on the AeroParts ladder
# (worse < base < concession < fixcasualty < coherent):
#
#   conflict:  0.686  0.813  0.661  0.849  1.000
#   support:   0.466  0.495  0.502  0.495  0.504
#   -> LCS(b): 0.576  0.654  0.582  0.672  0.752
#   satisfied spine 0.752  vs  disconnected bag 0.500
#
# The two terms are averaged, not multiplied: they measure different things (absence
# of conflict vs. presence of support) and neither should be able to zero out the
# other. The concession dip at rung 3 survives (0.654 -> 0.582), so LoCoBench's C2
# inversion contract still holds -- see ``locobench/perturb.py``.
#
# PER-ATOM PRIORS. Every readout resolves its unary priors through
# ``_node_priors``, which takes (1) an explicit ``node_priors`` argument, else
# (2) the atom's own probability on the fact-graph node (what the miner baked in),
# else (3) the uniform ``result.config["prior"]``. This is what lets the
# factuality pipeline's posterior marginals become the coherence MRF's priors
# (see ``lcs.priors`` / ``lcs.pipeline``): the augmented readouts (b)-(d) REBUILD
# the network from the fact graph, so without a single resolved prior set they
# would silently fall back to a uniform prior while (a) used the real one -- and
# (d) would normalize a real-prior log Z against a uniform-prior ceiling.
#
# THE CONFLICT-ESCAPE READOUT (e), AND WHY IT IS PROVABLY MONOTONE.
#
#   conflict_escape = E_{P0}[ prod_r (1 - w_r * [r violated]) ] = Z_pen / Z_0
#
# P0 is the network with every CONFLICT factor (contradiction, exclusive) removed --
# priors plus support relations, i.e. the log-partition ceiling network. Each conflict
# r gets a penalty weight w_r = p_r (capped below 1) and is "violated" in its penalized
# worlds V(tau_r): (1,1) for contradiction, (0,0) and (1,1) for exclusive. Z_pen is
# the partition function of P0 times one penalty-only factor [1 - w_r on V(tau_r),
# 1 elsewhere] per conflict.
#
# Every penalty factor lies in [0, 1] and is non-increasing in w_r, and P0 does not
# depend on any conflict. Deleting a conflict (factor -> 1) or softening it (w_r
# down) therefore cannot lower the product in any world, so cannot lower its
# expectation: the readout is monotone in conflict removal and resolution for ANY
# priors and support structure. (a) and (d) are not -- see the paper's
# Prop. prop-nonmono and Rem. rem-floor. The argument holds for ANY penalty map that
# is non-decreasing in p with values in [0, 1). The linear map is the default: an
# earlier threshold map, w = max(0, 2p - 1), charged nothing for p <= 1/2, and since
# LoCoBench's gold "weak" band enters at p = 0.47, resolving any weak conflict left
# (e) tied (gold Increase 34/50 and 205/335, against 44/50 and 271/335 linear). On
# the AeroParts family (worse < base < concession < fixcasualty < coherent) it reads
# 0.181 0.321 0.388 0.600 1.000.
#
# It is NOT in ``LCS_METHODS``, the default set that the batch pipelines compute,
# so adding it moved no existing output; request it by name (``ALL_LCS_METHODS``).
#
# THE BALANCED READOUT (f): SUPPORT AND CONFLICT, MONOTONE IN BOTH.
#
#   balanced = sigmoid( c * log E_pi[ prod_conf (1 - w_r V_r) * prod_sup (1 + u_r C_r) ] / n )
#
# The expectation is under the PRIORS ALONE (independent Bernoulli(pi_i)), not under
# any network that contains relations. Each conflict multiplies the worlds that
# violate it (V_r: (1,1) for contradiction; (0,0),(1,1) for exclusive) by 1 - w_r;
# each support multiplies the worlds where it does work (C_r: (1,1) for entailment
# and equivalence; exactly-one for co_necessity) by 1 + u_r. Both weights are
# linear in p: w_r = p_r (capped below 1), u_r = p_r.
#
# Monotone in EVERY relation, in the right direction: pi does not depend on any
# relation, conflict factors lie in [0,1] and fall with w_r, support factors are
# >= 1 and rise with u_r, so in every world the product moves the right way when a
# conflict is removed/softened or a support is added/strengthened -- hence so does
# its expectation, and the fixed-scale sigmoid of c * log/n preserves order (n never
# changes along a ladder, and c is a constant).
#
# THE DISPLAY SCALE c. Any fixed c > 0 gives the same orderings and the same theorem,
# so c only sets how far the score moves. It is fixed by the model, not fitted: a
# relation factor lies in (0, 2] since p <= 1, so the most log-evidence one support
# can add is log 2 -- one bit. With c = 2 the score is 4^b / (1 + 4^b) for b the net
# evidence per claim in bits: each bit per claim multiplies the odds by 4, so one
# maximal support per claim reads 0.8 (odds 4:1) and one maximal conflict per claim
# drives the score toward 0. c = 1 compresses gold ladder scores into ~0.45-0.55;
# c = 2 widens them to ~0.40-0.60. Override with ``LCSScorer(balanced_scale=...)``. (e) is monotone only in conflicts, because its base
# distribution P0 contains the supports; this readout fixes that by moving the
# supports out of the base and into rewards.
#
# A relation-free response scores exactly 0.5; support lifts it, conflict lowers it.
# Because adding support can never lower the score, PADDING a response with support
# relations raises it -- that is the price of support-monotonicity, not a bug. The
# co_necessity credit (exactly-one worlds only, not all three satisfying worlds) is
# what keeps a near-vacuous disjunction from being the cheapest way to pad.
#
# Gold ladders (exact enumeration): every satisfiable Increase pair rises -- 49/50 on
# the 70-item corpus (the miss is a pair with byte-identical gold graphs), 335/335 on
# the 100-family release -- with zero falls and every Invariance pair flat.
#
# THE CONFIRMATION READOUT (g): THE COMMITTED WORLD UNDER A SIGN-DEFINITE MRF.
#
#   Lambda      = log P_R(x*) - log pi(x*)
#               = sum_{r: x*_e in V_r} log(1 - p_r) - log E_pi[ prod_r (1 - p_r [x in V_r]) ]
#   confirmation = sigmoid(logit P_R(x*) - logit pi(x*))   (in [0, 1], 1/2 neutral)
#
# x* is the COMMITTED WORLD: the truth value (polarity) each claim is given. Two
# sources (``LCSScorer(polarity=...)``):
#   * "verdict" (default) -- x*_i = 1 iff the claim's prior is at least 1/2, i.e. the
#     factuality pipeline's verdict when the priors are its posteriors. x* then
#     depends on the claims and the evidence only, so every response over the same
#     claims is scored against the same world. A prior of exactly 1/2 (no evidence)
#     keeps the claim as asserted (1).
#   * "asserted" -- x* = 1: every claim taken as the response asserts it.
# An explicit {atom_id: 0/1} mapping may also be passed to score/score_all.
#
# The MRF's own priors follow ``confirmation_priors`` (default "uniform", flat 1/2, as the
# coherence paper recommends; "auto" uses factuality posteriors strictly inside (0, 1)
# as priors). Uncertain verdicts are better handled as soft verdicts with flat priors
# (fact_reasoner.lcs.variants.soft_clause_evidence); see CONFIRMATION_PRIORS below.
#
# With uniform node priors both sources give x* = 1. P_R is the coherence MRF with
# SIGN-DEFINITE (penalty-only)
# tables: every relation r, of any coupling, multiplies the worlds that violate it
# (V_r) by 1 - p_r and leaves the rest at 1 -- a Markov-logic soft constraint of
# weight -log(1 - p_r). Lambda is the log-ratio confirmation of the committed world by
# the relational evidence. A relation is a SUPPORT when x* satisfies it and a CONFLICT
# when x* violates it; with x* = 1 that is entailment / equivalence / co_necessity vs.
# contradiction / exclusive, but under verdict polarity a contradiction between a
# true and a false claim is a support and an entailment from a true claim to a false
# one is a conflict. The classification is derived, not chosen.
#
# Edit identity: adding r changes Lambda by log psi_r(1) - log E_{P_R}[psi_r], in ANY
# context. A support has psi_r(x*) = 1 >= E, a conflict has psi_r(x*) = 1 - p_r <= E,
# so every addition/deletion/reweighting moves Lambda in its direction for every
# priors and every other relation set -- monotone under ARBITRARY graph changes that
# are each improvements, strictly so when the tables are positive. Unlike (f) the
# expectation is under the MRF itself, so redundant supports saturate:
# Lambda <= -log pi(x*). One PR call. See docs/arr2027/coherence/main.tex.
#
# HEADLINE. (f) is the default headline of ``score`` (``method="balanced"``). The
# batch pipelines (locoeval, experiments, demo) store readouts by name and keep their
# own readout lists, so their records -- and the published tables -- are unchanged.
#
# INFERENCE SHARING. ``score(method=...)`` answers one readout; ``score_all`` answers
# several while running the base MAR and the base PR only ONCE. Per-method calls cost
# 14 Merlin invocations for all four readouts (each re-running the shared base pair);
# ``score_all`` costs the irreducible 7: base MAR, base PR, the consistency conflict
# U-chain MAR, the consistency SUPPORT MAR, the reified-R MAR, the contradiction-free
# ceiling PR, and the base MAP floor. The support term is a different functional of
# the joint (a weighted sum of pairwise joints, not an event probability), so it
# cannot be read off the conflict U-chain and needs its own MAR.

import math
from collections.abc import Sequence
from typing import Any

from fact_reasoner.fact_graph import Edge, FactGraph, Node
from fact_reasoner.factors import PROB_EPS, build_markov_network
from fact_reasoner.inference import run_merlin
from fact_reasoner.lcs.relation_miner import MiningResult, _atom_sort_key
from fact_reasoner.lcs.taxonomy import (
    LEVEL1_CONECESSITY,
    LEVEL1_CONFLICT_COUPLINGS,
    LEVEL1_CONTRADICTION,
    LEVEL1_ENTAILMENT,
    LEVEL1_EQUIVALENCE,
    LEVEL1_EXCLUSIVE,
)
from fact_reasoner.markov_network import MarkovNetwork

# The four LCS readouts. ``mean_marginal`` is the default headline (deep-dive Eq. 4).
LCS_METHODS = ("mean_marginal", "consistency", "reified", "log_partition")

# Readouts computed only when requested by name. Kept out of ``LCS_METHODS`` so the
# pipelines that default to "all readouts" produce the same records as before.
EXTRA_LCS_METHODS = ("conflict_escape", "balanced", "confirmation")

# Every readout ``score`` / ``score_all`` accept.
ALL_LCS_METHODS = LCS_METHODS + EXTRA_LCS_METHODS

# Conflict couplings whose both-true world is the incoherent configuration the
# conflict-free (log-partition ceiling) readout keys on: contradiction and
# exclusive (both down-weight (1,1)). co_necessity is a positive coupling and is
# NOT a conflict.
#
# NOTE: this set belongs to ``_contradiction_free_graph`` (the log_partition
# ceiling) ONLY. The consistency readout deliberately uses its own, narrower sets
# below -- narrowing THIS constant would silently move log_z_max / log_partition.
_CONFLICT_TYPES = frozenset(LEVEL1_CONFLICT_COUPLINGS)

# -- the consistency readout's two coupling sets ------------------------------
#
# The conflict EVENT keys on contradiction alone. An `exclusive` is an exhaustive
# exclusion: its incoherence is spread over BOTH same-value worlds, so reading only
# its both-true half ("active") describes half the coupling and mis-reports the
# other half as fine. Contradiction is the one coupling whose incoherence is
# exactly the both-true world, so it alone defines "a live conflict".
_CONSISTENCY_CONFLICT_TYPES = frozenset({LEVEL1_CONTRADICTION})

# Entailment / equivalence / exclusive enter through the SUPPORT term instead: they
# are the couplings a coherent response actively upholds. `exclusive` is upheld in
# its exactly-one world, which is also where its exclusion is honoured -- so it
# contributes positively here rather than as a conflict. `co_necessity` is credited
# in neither term (its defect is the both-false world, which the marginals see).
_CONSISTENCY_SUPPORT_TYPES = frozenset(
    {LEVEL1_ENTAILMENT, LEVEL1_EQUIVALENCE, LEVEL1_EXCLUSIVE}
)

# Supports the balanced readout (f) rewards: every edge-producing coupling that is
# not a conflict. co_necessity is included here (it is excluded from (b)'s support
# term), credited only in its exactly-one worlds -- see ``_credited``.
_BALANCED_SUPPORT_TYPES = frozenset(
    {LEVEL1_ENTAILMENT, LEVEL1_EQUIVALENCE, LEVEL1_CONECESSITY}
)

# Prefix for derived / auxiliary variables (consistency U-chain, reified R). It
# sorts after atom ids "a..." under Merlin's (cardinality, name) ordering, so the
# atom marginals keep their positions and the derived variable is addressable by
# its exact name.
_AUX = "z"

# Default cap on an augmented network's variable count, used to size the support
# term's aux-var batches. Set high enough that any real network is a single batch
# (one MAR); callers on a variable-limited backend lower it (see ``LCSScorer``).
DEFAULT_MAX_NETWORK_VARS = 1_000_000

# Readout (f)'s display scale: score = sigmoid(c * log E / n). c = 2 makes one maximal
# support relation per claim (one bit each) read 0.8, odds 4:1. See the module docstring.
DEFAULT_BALANCED_SCALE = 2.0

# Where readout (g)'s committed world x* comes from (see the module docstring).
POLARITIES = ("verdict", "asserted")
DEFAULT_POLARITY = "verdict"

# Which priors readout (g)'s MRF uses (docs/arr2027/coherence, Sec. 2.2 and App. I):
#   * "uniform" (default since 2026-11-28): every atom at 1/2, whatever the pipeline
#     returned. The paper's results use flat priors, and posteriors used as priors change
#     the construct and risk counting the relations twice (App. B.7); pass posteriors as
#     soft verdicts instead (fact_reasoner.lcs.variants).
#   * "auto": per atom, a resolved prior strictly inside (0, 1) is read as a
#     factuality POSTERIOR and used as the MRF prior; a hard label (exactly 0 or 1)
#     carries no confidence and gets the flat prior 1/2. So a probabilistic pipeline
#     (FactReasoner) feeds its posteriors in, a label-only one (FActScore) gets flat
#     priors, and coherence-only scoring (resolved priors all 1/2) stays flat.
#   * "posterior": every resolved prior, clipped into [PROB_EPS, 1 - PROB_EPS].
# In every mode x* comes from the resolved priors (or an explicit polarity), and the
# monotonicity theorem holds for any priors in (0, 1). Confident posteriors drive
# Lambda -> 0 but leave the headline score (a weight of evidence) informative.
CONFIRMATION_PRIORS = ("auto", "uniform", "posterior")
DEFAULT_CONFIRMATION_PRIORS = "uniform"
# Accepted for backward compatibility; maps to "posterior".
_CONFIRMATION_PRIOR_ALIASES = {"verdict": "posterior"}

# The headline ``score`` reports when no ``method`` is given.
DEFAULT_LCS_METHOD = "balanced"

# How many support aux vars to add per MAR when ``max_network_vars`` binds. Small on
# purpose: a variable-limited backend is typically one that enumerates, where each
# extra variable doubles the work, so several cheap MARs beat one at the ceiling.
_SUPPORT_BATCH_SLACK = 2


def _binary_entropy(p: float) -> float:
    """Normalized binary entropy H_2(p) in [0, 1] (0 at p in {0,1}, 1 at 0.5)."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


class LCSScorer:
    """Compute a Logical Coherence Score from a mined coherence MRF.

    The headline score is selected by ``score(..., method=...)``; the default is
    ``"mean_marginal"`` (deep-dive Eq. 4). The other three deep-dive candidates —
    ``"consistency"``, ``"reified"`` and ``"log_partition"`` — are available as
    alternatives.
    """

    def __init__(
        self,
        merlin_path: str,
        *,
        ibound: int = 6,
        verbose: bool = False,
        max_network_vars: int | None = None,
        balanced_scale: float = DEFAULT_BALANCED_SCALE,
        polarity: str = DEFAULT_POLARITY,
        confirmation_priors: str = DEFAULT_CONFIRMATION_PRIORS,
    ):
        """Initialize the scorer.

        Args:
            merlin_path: Path to the Merlin executable.
            ibound: The i-bound for Merlin's weighted mini-bucket inference.
            verbose: Whether the Merlin helper prints its progress.
            max_network_vars: Cap on the variable count of an augmented network,
                which the consistency support term uses to size its aux-var
                batches. Defaults to :data:`DEFAULT_MAX_NETWORK_VARS`, far above
                any real network, so production builds ONE batch and issues one
                MAR. Lower it to match an inference backend that cannot take the
                full network at once -- the offline brute-force oracle caps at 20
                variables. Batching is exact either way (the per-edge aux vars are
                mutually independent), so this only trades variables for MAR calls.
            balanced_scale: The fixed display scale ``c`` of readout (f),
                ``sigmoid(c * log E / n)``. Any ``c > 0`` preserves every ordering
                and the monotonicity theorem; it only sets the spread. Defaults to
                :data:`DEFAULT_BALANCED_SCALE` (2: one maximal support per claim
                reads 0.8).
        """
        if not merlin_path:
            raise ValueError("merlin_path is required to run inference.")
        # Read the module global at call time (not as a default argument) so an
        # offline oracle can lower the cap by patching DEFAULT_MAX_NETWORK_VARS.
        if max_network_vars is None:
            max_network_vars = DEFAULT_MAX_NETWORK_VARS
        if max_network_vars < 1:
            raise ValueError("max_network_vars must be at least 1.")
        if not balanced_scale > 0:
            raise ValueError("balanced_scale must be positive.")
        self.balanced_scale = float(balanced_scale)
        if polarity not in POLARITIES:
            raise ValueError(
                f"Unknown polarity {polarity!r} (expected one of {list(POLARITIES)})."
            )
        self.polarity = polarity
        confirmation_priors = _CONFIRMATION_PRIOR_ALIASES.get(
            confirmation_priors, confirmation_priors
        )
        if confirmation_priors not in CONFIRMATION_PRIORS:
            raise ValueError(
                f"Unknown confirmation_priors {confirmation_priors!r} "
                f"(expected one of {list(CONFIRMATION_PRIORS)})."
            )
        self.confirmation_priors = confirmation_priors
        self.merlin_path = merlin_path
        self.ibound = ibound
        self.verbose = verbose
        self.max_network_vars = max_network_vars

    # -- public API ----------------------------------------------------------

    def score(
        self,
        result: MiningResult,
        *,
        method: str = DEFAULT_LCS_METHOD,
        prior: float | None = None,
        reified_prior: float = 0.5,
        node_priors: dict[str, float] | None = None,
        polarity: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Compute the LCS and diagnostics for a mining result.

        A single-readout projection of :meth:`score_all`. When several readouts
        are wanted, call :meth:`score_all` instead -- it shares the base
        inference runs rather than repeating them per method.

        Args:
            result: The :class:`MiningResult` from ``RelationMiner``.
            method: Which readout is the headline ``"lcs"`` value. One of
                ``ALL_LCS_METHODS`` (default ``"balanced"``, readout (f)). The selected
                method's score is also stored under its own key; the other
                alternative keys are ``None`` unless that method was selected
                (they each need extra inference, so they are computed on demand).
            prior: A uniform atom prior override, used both for the unary factors
                and as the reference for "atoms dragged below their prior".
                Defaults to the per-atom priors resolved by :meth:`_node_priors`.
            reified_prior: The Bernoulli prior ``rho`` on the reified coherence
                node ``R`` (deep-dive default 0.5); used only by ``method="reified"``.
            node_priors: Explicit per-atom priors ``{atom_id: pi_i}``, the highest
                precedence prior source (see the module docstring). Atoms absent
                from the mapping fall back to their fact-graph node probability,
                then to the uniform ``result.config["prior"]``.
            polarity: Explicit committed world ``{atom_id: 0/1}`` for readout (g),
                overriding the scorer's ``polarity`` source per atom.

        Returns:
            A dict with:
              * ``"method"``: the selected method.
              * ``"lcs"``: the selected method's score (the headline).
              * ``"mean_marginal"``: Eq. 4 value (always computed).
              * ``"consistency"`` / ``"reified"`` / ``"log_partition"`` /
                ``"conflict_escape"``: the alternative scores, populated when
                selected (else ``None``).
              * ``"log_z_pen"``: log partition of the conflict-free network with
                penalty-only conflict factors (only for
                ``method="conflict_escape"``, else ``None``).
              * ``"consistency_conflict"`` / ``"consistency_support"``: the two
                terms ``consistency`` averages, for diagnostics (else ``None``).
              * ``"marginals"``: ``{atom_id: P(a_i=1)}`` from the base network.
              * ``"num_atoms"``, ``"num_below_prior"``, ``"avg_norm_entropy"``.
              * ``"node_priors"``: the resolved per-atom priors actually used.
              * ``"log_z"``: base-network log partition (always computed).
              * ``"log_z_max"``: contradiction-free (ceiling) log partition (only
                for ``method="log_partition"``, else ``None``).
              * ``"log_z_min"``: floor log partition -- the base network's MAP
                world mass, a provable lower bound on ``log Z`` (only for
                ``method="log_partition"``, else ``None``).

        Raises:
            ValueError: If ``method`` is not one of ``LCS_METHODS``.
        """
        if method not in ALL_LCS_METHODS:
            raise ValueError(
                f"Unknown LCS method: {method!r} "
                f"(expected one of {list(ALL_LCS_METHODS)})."
            )
        out = self.score_all(
            result,
            methods=(method,),
            prior=prior,
            reified_prior=reified_prior,
            node_priors=node_priors,
            polarity=polarity,
        )
        out["method"] = method
        out["lcs"] = out[method] if out[method] is not None else 0.0
        return out

    def score_all(
        self,
        result: MiningResult,
        *,
        methods: Sequence[str] = LCS_METHODS,
        prior: float | None = None,
        reified_prior: float = 0.5,
        node_priors: dict[str, float] | None = None,
        polarity: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Compute several LCS readouts, sharing the base inference runs.

        All four readouts sit on the same base network, and each needs its
        marginals (for the per-atom diagnostics) and its ``log Z``. Running them
        one at a time via :meth:`score` therefore repeats one MAR and one PR per
        method -- 14 Merlin invocations for all four. This runs the shared pair
        once and adds only each method's own extra inference, for the irreducible
        7: base MAR, base PR, the consistency conflict U-chain MAR, the consistency
        support MAR, the reified-R MAR, the contradiction-free ceiling PR, and the
        base MAP floor. (A low ``max_network_vars`` splits the support MAR into
        several batched MARs; see :meth:`__init__`.)

        Args:
            result: The :class:`MiningResult` from ``RelationMiner``.
            methods: Which readouts to compute (default: all of ``LCS_METHODS``;
                ``"conflict_escape"`` must be named explicitly). Unrequested
                readout keys are ``None``.
            prior: A uniform atom prior override (see :meth:`score`).
            reified_prior: The Bernoulli prior ``rho`` on the reified node ``R``.
            node_priors: Explicit per-atom priors (see :meth:`score`).
            polarity: Explicit committed world for readout (g) (see :meth:`score`).

        Returns:
            The same dict as :meth:`score`, with one populated key per requested
            method. ``"method"`` is the first requested method and ``"lcs"`` its
            score, so the return is also a valid single-readout result.

        Raises:
            ValueError: If ``methods`` is empty or names an unknown readout.
        """
        methods = tuple(methods)
        if not methods:
            raise ValueError("methods must name at least one LCS readout.")
        unknown = [m for m in methods if m not in ALL_LCS_METHODS]
        if unknown:
            raise ValueError(
                f"Unknown LCS method(s): {unknown!r} "
                f"(expected from {list(ALL_LCS_METHODS)})."
            )

        atoms = result.atoms
        n = len(atoms)

        out: dict[str, Any] = {
            "method": methods[0],
            "lcs": 0.0,
            "mean_marginal": 0.0,
            "consistency": None,
            "consistency_conflict": None,
            "consistency_support": None,
            "reified": None,
            "log_partition": None,
            "conflict_escape": None,
            "balanced": None,
            "confirmation": None,
            "log_confirmation": None,
            "committed_world": None,
            "confirmation_mrf_priors": None,
            "marginals": {},
            "num_atoms": n,
            "num_below_prior": 0,
            "avg_norm_entropy": 0.0,
            "node_priors": {},
            "log_z": None,
            "log_z_max": None,
            "log_z_min": None,
            "log_z_pen": None,
            "log_z_balanced": None,
        }
        if n == 0:
            return out

        # One resolved prior set drives every network built below, so the base,
        # the augmented variants and the log-Z references cannot disagree.
        priors = self._node_priors(result, node_priors, uniform=prior)
        out["node_priors"] = priors
        base = self._base_network(result, priors)

        # -- the two shared base runs (once, however many methods were asked for).
        marginals = self._marginals(base, sorted(atoms, key=_atom_sort_key))
        out["marginals"] = marginals
        support = list(marginals.values())
        out["mean_marginal"] = sum(support) / len(support) if support else 0.0
        # "Below prior" means below the atom's OWN prior, which generalizes the
        # uniform-prior reading without changing it.
        out["num_below_prior"] = sum(
            1 for aid, q in marginals.items() if q < priors.get(aid, 0.5)
        )
        out["avg_norm_entropy"] = (
            sum(_binary_entropy(q) for q in support) / len(support) if support else 0.0
        )
        out["log_z"] = self._log_z(base)

        # -- per-method extras.
        if "consistency" in methods:
            (
                out["consistency"],
                out["consistency_conflict"],
                out["consistency_support"],
            ) = self._consistency_probability(result, priors)
        if "reified" in methods:
            out["reified"] = self._reified_coherence(result, reified_prior, priors)
        if "log_partition" in methods:
            norm, log_z_max, log_z_min = self._normalized_log_partition(
                result, out["log_z"], priors
            )
            out["log_partition"] = norm
            out["log_z_max"] = log_z_max
            out["log_z_min"] = log_z_min
        if "conflict_escape" in methods:
            # Shares the conflict-free PR with the log-partition ceiling when that
            # readout was also requested.
            escape, log_z_pen, log_z_0 = self._conflict_escape(
                result, priors, log_z_0=out["log_z_max"]
            )
            out["conflict_escape"] = escape
            out["log_z_pen"] = log_z_pen
            if out["log_z_max"] is None:
                out["log_z_max"] = log_z_0
        if "balanced" in methods:
            out["balanced"], out["log_z_balanced"] = self._balanced(result, priors)
        if "confirmation" in methods:
            x_star = self._committed_world(result, priors, polarity)
            out["committed_world"] = x_star
            out["confirmation_mrf_priors"] = self._confirmation_mrf_priors(result, priors)
            out["confirmation"], out["log_confirmation"] = self._confirmation(
                result, priors, x_star
            )

        headline = out[methods[0]]
        out["lcs"] = headline if headline is not None else 0.0
        return out

    # -- inference helpers ---------------------------------------------------

    def _marginals(
        self, network: MarkovNetwork, query_variables: list[str]
    ) -> dict[str, float]:
        """Run MAR and return ``{variable: P(=1)}`` for the query variables."""
        mar = run_merlin(
            network,
            self.merlin_path,
            task="MAR",
            ibound=self.ibound,
            query_variables=query_variables,
            verbose=self.verbose,
        )
        return {m["variable"]: float(m["probabilities"][1]) for m in mar["marginals"]}

    def _log_z(self, network: MarkovNetwork) -> float | None:
        """Run PR and return log Z, or None if the PR task is unavailable."""
        try:
            pr = run_merlin(
                network, self.merlin_path, task="PR", ibound=self.ibound,
                verbose=self.verbose,
            )
            return pr["log_z"]
        except Exception as e:  # noqa: BLE001
            print(f"[LCSScorer] PR (log Z) task unavailable: {e}")
            return None

    def _log_map(self, network: MarkovNetwork) -> float | None:
        """Run MAP and return the log-mass of the most-probable configuration.

        Because ``Z = sum_x mass(x)`` is a sum of non-negative terms, the single
        largest term ``max_x mass(x)`` (the MAP world) satisfies
        ``log max_x mass(x) <= log Z`` for ANY network -- a provably valid, tight,
        and coherence-graded lower bound (strengthening a contradiction lowers even
        the best world's mass). Used as ``log Zmin`` for the normalized
        log-partition. Returns None if the MAP task is unavailable.
        """
        try:
            mp = run_merlin(
                network, self.merlin_path, task="MAP", ibound=self.ibound,
                verbose=self.verbose,
            )
            return mp["log_z"]
        except Exception as e:  # noqa: BLE001
            print(f"[LCSScorer] MAP (log Zmin) task unavailable: {e}")
            return None

    # -- (b) consistency: conflict term + support term ------------------------

    def _consistency_probability(
        self, result: MiningResult, priors: dict[str, float] | None = None
    ) -> tuple[float, float, float]:
        """The consistency readout — deep-dive Eq. 5 (revised, two terms).

        Returns ``(consistency, conflict_term, support_term)`` where the headline
        is the arithmetic mean of the two terms. See the module docstring for the
        definition, the measured ladder, and why a single "all relations honoured"
        event does not work.

        The two terms are averaged rather than multiplied so that neither can zero
        out the other: a live contradiction should not erase a well-supported
        spine, and a relation-free response should not inherit a perfect score.
        """
        conflict = self._conflict_free_probability(result, priors)
        support = self._support_term(result, priors)
        return (conflict + support) / 2.0, conflict, support

    def _conflict_free_probability(
        self, result: MiningResult, priors: dict[str, float] | None = None
    ) -> float:
        """P( no CONTRADICTION edge is jointly active ) — the conflict term.

        Adds, on a copy of the base network, one AND aux-var per contradiction edge
        (``u_r = a_s AND a_t``) and a running-OR accumulator ``U = OR_r u_r``, then
        reads ``P(U=0)``. All aux factors are deterministic and at most ternary (no
        2^k blow-up). Returns 1.0 when there are no contradiction edges.

        Only ``contradiction`` counts here (``_CONSISTENCY_CONFLICT_TYPES``).
        ``exclusive`` is an exhaustive exclusion whose incoherence covers both
        same-value worlds, so reading its both-true half alone would describe half
        the coupling; it is credited in the support term instead.
        """
        contradictions = [
            r
            for r in result.relations
            if r.level1_type in _CONSISTENCY_CONFLICT_TYPES
        ]
        if not contradictions:
            return 1.0

        network = self._base_network(result, priors)

        # One AND aux var per conflict edge: u_r = (s AND t).
        u_vars: list[str] = []
        for i, rel in enumerate(contradictions):
            u = f"{_AUX}u{i}"
            network.add_factor(
                [u, rel.source_id, rel.target_id],
                [2, 2, 2],
                _and_factor(),
            )
            u_vars.append(u)

        # Running-OR accumulator U = OR_r u_r, chained ternary factors.
        acc = u_vars[0]
        if len(u_vars) > 1:
            for i, u in enumerate(u_vars[1:], start=1):
                nxt = f"{_AUX}or{i}"
                network.add_factor([nxt, acc, u], [2, 2, 2], _or_factor())
                acc = nxt

        p_u = self._marginals(network, [acc])
        p_active = p_u.get(acc, 0.0)  # P(U=1) = some contradiction active
        return 1.0 - p_active

    def _support_term(
        self, result: MiningResult, priors: dict[str, float] | None = None
    ) -> float:
        """Confidence-weighted mass of ACTIVELY upheld entailment/equivalence.

        ``sum_r p_r * U_r / sum_r p_r`` over ``_CONSISTENCY_SUPPORT_TYPES``, where
        ``U_r`` is the probability that relation ``r`` is actively upheld:

          * entailment / equivalence -> ``P(a_s=1 AND a_t=1)``
          * exclusive               -> ``P(a_s != a_t)``

        "Actively" is the whole point. An entailment ``s -> t`` is *satisfied* in
        the vacuous world (s=0), but a response earns no coherence credit for an
        implication whose antecedent it never asserts -- and crediting satisfaction
        rather than upholding is exactly what makes a relation-free response score
        perfectly (see the module docstring). So the credited world is the
        informative one.

        Each ``U_r`` is a PAIRWISE joint, so the term is a weighted sum of pairwise
        joints -- a linear functional of the joint, not an event probability. That
        is why it needs its own MAR rather than another accumulator chain: one
        deterministic aux var per supported edge, all read in a single MAR.

        Returns 0.0 when there are no supported relations: a response with nothing
        upheld gets no support credit (it does not get a free 1.0).
        """
        supported = [
            r
            for r in result.relations
            if r.level1_type in _CONSISTENCY_SUPPORT_TYPES
        ]
        weight_total = sum(r.probability for r in supported)
        if not supported or weight_total <= 0.0:
            return 0.0

        # One aux var per supported edge, added in batches so the augmented network
        # stays within `max_network_vars`. Real Merlin has no such limit (one batch,
        # one MAR); the offline brute-force oracle caps at 20 variables, and the
        # batches are what keep the diagnostic examples scoreable there. Each u_r is
        # independent of the others, so batching is exact -- not an approximation.
        #
        # `max_network_vars` is a CEILING, not a target. Filling it exactly is the
        # worst choice for an enumerating backend, whose cost is 2^n: a 13-atom base
        # padded to 20 costs 2^20 per batch, several times over. When the cap binds,
        # add only a few aux vars per MAR so each stays near the base network's own
        # cost -- more MARs, but each one cheap. Uncapped (the production default)
        # this is a single batch.
        # The base network carries one variable per fact-graph NODE, which is what
        # the aux vars are added on top of (``result.atoms`` can in principle differ).
        n_base = len(result.fact_graph.get_nodes())
        if self.max_network_vars >= n_base + len(supported):
            room = len(supported)  # fits in one batch: the production path
        else:
            room = max(1, min(_SUPPORT_BATCH_SLACK, self.max_network_vars - n_base))
        weighted = 0.0
        for start in range(0, len(supported), room):
            batch = supported[start : start + room]
            network = self._base_network(result, priors)
            queries: list[tuple[str, float]] = []
            for i, rel in enumerate(batch):
                u = f"{_AUX}s{start + i}"
                network.add_factor(
                    [u, rel.source_id, rel.target_id],
                    [2, 2, 2],
                    _upheld_factor(rel.level1_type),
                )
                queries.append((u, rel.probability))
            upheld = self._marginals(network, [u for u, _ in queries])
            for u, p_r in queries:
                weighted += p_r * upheld.get(u, 0.0)

        return weighted / weight_total

    # -- (c) reified coherence node ------------------------------------------

    def _reified_coherence(
        self,
        result: MiningResult,
        rho: float,
        priors: dict[str, float] | None = None,
    ) -> float:
        """P(R=1) for the reified coherence node — deep-dive Eqs. 6-7.

        Adds a binary node ``R`` with Bernoulli prior ``rho`` and, per relation, a
        ternary noisy-AND vote factor ``h_r(R, a_s, a_t)`` that in the R=1 branch
        charges ``1 - p_r`` whenever the relation is violated, and is flat in the
        R=0 branch. Reads ``P(R=1)``.
        """
        if not result.relations:
            # No relations => R is decoupled; its marginal is just its prior.
            return rho

        network = self._base_network(result, priors)
        node_R = f"{_AUX}R"
        # R's Bernoulli prior factor [1-rho, rho].
        network.add_factor([node_R], [2], [1.0 - rho, rho])
        # One vote factor per relation.
        for rel in result.relations:
            network.add_factor(
                [node_R, rel.source_id, rel.target_id],
                [2, 2, 2],
                _vote_factor(rel.level1_type, rel.probability),
            )
        p_r = self._marginals(network, [node_R])
        return p_r.get(node_R, rho)

    # -- (d) normalized log-partition ----------------------------------------

    def _normalized_log_partition(
        self,
        result: MiningResult,
        log_z: float | None,
        priors: dict[str, float] | None = None,
    ) -> (Any):
        """(log Z - log Zmin)/(log Zmax - log Zmin) — deep-dive Eq. 8, graded.

        The two references bracket the base network's ``log Z``:

          * ``Zmax`` (ceiling): the SAME edge skeleton with all CONTRADICT factors
            removed -- the maximally-coherent arrangement, and an upper bound on
            ``log Z`` (removing constraint factors only adds mass).
          * ``Zmin`` (floor): the MAP world mass of the base network itself,
            ``max_x prod factors(x)``, obtained from Merlin's MAP task. Since
            ``Z = sum_x mass(x)`` is a sum of non-negative terms, the single
            largest term is a PROVABLE lower bound: ``log Zmin <= log Z`` for any
            network. It is also coherence-graded -- strengthening a contradiction
            lowers even the best world's mass -- so the base grades smoothly in
            ``[0, 1]``. (Earlier skeleton-derived floors -- "retype all edges to
            contradiction", or "saturate contradictions to p=1" -- are NOT valid
            lower bounds for the row-stochastic with-priors tables: the base's mix
            of a mass-concentrating entailment backbone and many soft
            contradictions can remove more mass than either, and empirically the
            base ``log Z`` fell below both on real graphs. The MAP world mass is
            the correct floor.)

        ``1.0`` = base is as coherent as the skeleton allows; ``0.0`` = base is at
        its own single-world floor (fully saturated conflict). Returns
        ``(normalized, log_z_max, log_z_min)``.

        All three quantities are computed on networks built from the SAME resolved
        per-atom priors. That matters once the priors are non-uniform: normalizing
        a real-prior ``log Z`` against a uniform-prior ceiling (or floor) would
        compare two different models.
        """
        if log_z is None:
            return None, None, None

        if priors is None:
            priors = self._node_priors(result)

        cf_graph = _contradiction_free_graph(result.fact_graph)
        cf_network = build_markov_network(
            cf_graph, use_priors=True, node_priors=priors
        )
        log_z_max = self._log_z(cf_network)

        # Zmin = MAP world mass of the BASE network (provable lower bound on log Z).
        # Rebuilt from the same priors as the base PR above, so the floor bounds the
        # value it is compared against rather than a differently-primed network.
        log_z_min = self._log_map(self._base_network(result, priors))

        if log_z_max is None or log_z_min is None:
            return None, log_z_max, log_z_min

        denom = log_z_max - log_z_min
        if abs(denom) < 1e-12:
            # Degenerate: ceiling and floor coincide (e.g. no edges, or a single
            # world carries all the mass). Nothing to grade -> maximally coherent.
            return 1.0, log_z_max, log_z_min
        norm = (log_z - log_z_min) / denom
        # Clamp for numerical safety: the MAP bound is exact in theory, but WMB
        # runs PR and MAP with finite i-bound, so tiny tolerance slips are possible.
        norm = max(0.0, min(1.0, norm))
        return norm, log_z_max, log_z_min

    # -- network construction helpers ----------------------------------------

    # -- (e) conflict escape -------------------------------------------------

    def _conflict_escape(
        self,
        result: MiningResult,
        priors: dict[str, float] | None = None,
        *,
        log_z_0: float | None = None,
    ) -> tuple[float | None, float | None, float | None]:
        """``E_{P0}[prod_r (1 - w_r [r violated])]`` -- the monotone readout (e).

        See the module docstring for the definition and the monotonicity argument.
        Computed as ``Z_pen / Z_0`` from two PR runs on the conflict-free network:
        ``Z_0`` as is, ``Z_pen`` with one penalty-only factor per conflict.

        Args:
            result: The mining result holding the fact graph.
            priors: The resolved per-atom priors (resolved from ``result`` if
                omitted).
            log_z_0: The conflict-free ``log Z`` if already computed (it is the
                log-partition ceiling), to skip one PR run.

        Returns:
            ``(score, log_z_pen, log_z_0)``. ``score`` is 1.0 when no conflict
            carries positive weight, and ``None`` when a PR run is unavailable.
        """
        if priors is None:
            priors = self._node_priors(result)
        penalties = [
            (edge.source, edge.target, edge.type, _penalty_weight(edge.probability))
            for edge in result.fact_graph.get_edges()
            if edge.type in _CONFLICT_TYPES
        ]
        penalties = [p for p in penalties if p[3] > 0.0]
        if not penalties:
            # Nothing is charged: the expectation of an empty product is 1.
            return 1.0, log_z_0, log_z_0

        cf_graph = _contradiction_free_graph(result.fact_graph)
        if log_z_0 is None:
            log_z_0 = self._log_z(
                build_markov_network(cf_graph, use_priors=True, node_priors=priors)
            )
        pen_network = build_markov_network(
            cf_graph, use_priors=True, node_priors=priors
        )
        for source, target, level1_type, w in penalties:
            pen_network.add_factor(
                [source, target], [2, 2], _penalty_factor(level1_type, w)
            )
        log_z_pen = self._log_z(pen_network)
        if log_z_0 is None or log_z_pen is None:
            return None, log_z_pen, log_z_0
        # Clamp for numerical safety: the ratio is in [0, 1] exactly, but WMB
        # computes both partition functions approximately.
        score = max(0.0, min(1.0, math.exp(log_z_pen - log_z_0)))
        return score, log_z_pen, log_z_0

    # -- (f) balanced: support rewards and conflict penalties ----------------

    def _balanced(
        self, result: MiningResult, priors: dict[str, float] | None = None
    ) -> tuple[float | None, float | None]:
        """``sigmoid(c * log E_pi[prod penalties * prod rewards] / n)`` -- readout (f).

        See the module docstring for the definition and the monotonicity argument.
        One PR run: the network is the prior unaries (which sum to one, so its
        partition function is the expectation under the priors) times one
        penalty-only factor per conflict and one reward-only factor per support.

        Returns:
            ``(score, log_z)``. ``score`` is 0.5 with no relations, and ``None``
            when the PR run is unavailable.
        """
        if priors is None:
            priors = self._node_priors(result)
        n = len(result.atoms)
        if n == 0:
            return None, None
        network = MarkovNetwork()
        for aid in sorted(result.atoms, key=_atom_sort_key):
            pi = min(1.0 - PROB_EPS, max(PROB_EPS, float(priors.get(aid, 0.5))))
            network.add_node(aid)
            network.add_factor([aid], [2], [1.0 - pi, pi])
        any_factor = False
        for edge in result.fact_graph.get_edges():
            if edge.type in _CONFLICT_TYPES:
                values = _penalty_factor(edge.type, _penalty_weight(edge.probability))
            elif edge.type in _BALANCED_SUPPORT_TYPES:
                values = _reward_factor(edge.type, max(0.0, float(edge.probability)))
            else:
                continue
            network.add_edge(edge.source, edge.target)
            network.add_factor([edge.source, edge.target], [2, 2], values)
            any_factor = True
        if not any_factor:
            return 0.5, 0.0
        log_z = self._log_z(network)
        if log_z is None:
            return None, None
        x = self.balanced_scale * log_z / n
        score = 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
        return score, log_z

    # -- (g) confirmation: the asserted world under a sign-definite MRF --------

    def _committed_world(
        self,
        result: MiningResult,
        priors: dict[str, float],
        polarity: dict[str, int] | None = None,
    ) -> dict[str, int]:
        """Resolve readout (g)'s committed world ``x*`` (see the module docstring).

        An explicit ``polarity`` mapping wins per atom; otherwise ``"verdict"`` sets
        ``x*_i = 1`` iff ``pi_i >= 1/2`` and ``"asserted"`` sets every ``x*_i = 1``.
        """
        x_star: dict[str, int] = {}
        for aid in result.atoms:
            if polarity is not None and aid in polarity:
                x_star[aid] = 1 if int(polarity[aid]) else 0
            elif self.polarity == "verdict":
                x_star[aid] = 0 if float(priors.get(aid, 0.5)) < 0.5 else 1
            else:
                x_star[aid] = 1
        return x_star

    def _confirmation(
        self,
        result: MiningResult,
        priors: dict[str, float] | None = None,
        x_star: dict[str, int] | None = None,
    ) -> tuple[float | None, float | None]:
        """``sigmoid(logit P_R(x*) - logit pi(x*))`` and ``Lambda = log P_R(x*) - log pi(x*)`` -- readout (g).

        See the module docstring. One PR run on the network of prior unaries times
        one penalty-only factor per relation (``1 - p`` on the relation's violated
        worlds, 1 elsewhere). Because the unaries sum to one, its partition function
        is ``E_pi[prod psi_r]``, and the committed world's unnormalized mass relative
        to its prior is ``prod_r psi_r(x*_e)``, the product of ``1 - p_r`` over the
        relations ``x*`` violates (the conflicts relative to ``x*``).

        Returns:
            ``(score, Lambda)``; ``(0.5, 0.0)`` with no relations, and
            ``(None, None)`` when the PR run is unavailable.
        """
        if priors is None:
            priors = self._node_priors(result)
        if x_star is None:
            x_star = self._committed_world(result, priors)
        n = len(result.atoms)
        if n == 0:
            return None, None
        network = MarkovNetwork()
        mrf_priors = self._confirmation_mrf_priors(result, priors)
        log_prior_x = 0.0  # log pi(x*) under the MRF's own priors
        for aid in sorted(result.atoms, key=_atom_sort_key):
            pi = mrf_priors[aid]
            network.add_node(aid)
            network.add_factor([aid], [2], [1.0 - pi, pi])
            log_prior_x += math.log(pi if x_star.get(aid, 1) else 1.0 - pi)
        log_asserted = 0.0
        any_factor = False
        for edge in result.fact_graph.get_edges():
            w = _penalty_weight(edge.probability)
            if w <= 0.0:
                continue
            values = _violation_factor(edge.type, w)
            network.add_edge(edge.source, edge.target)
            network.add_factor([edge.source, edge.target], [2, 2], values)
            cell = 2 * x_star.get(edge.source, 1) + x_star.get(edge.target, 1)
            log_asserted += math.log(values[cell])  # the committed cell
            any_factor = True
        if not any_factor:
            return 0.5, 0.0
        log_z = self._log_z(network)
        if log_z is None:
            return None, None
        lam = log_asserted - log_z
        return _odds_score(log_prior_x + lam, log_prior_x), lam

    def _confirmation_mrf_priors(
        self, result: MiningResult, priors: dict[str, float]
    ) -> dict[str, float]:
        """The unary priors of readout (g)'s MRF, per ``confirmation_priors``.

        ``"auto"`` uses a resolved prior strictly inside (0, 1) as a factuality
        posterior and gives a hard 0/1 label the flat prior 1/2; ``"uniform"`` is
        1/2 throughout; ``"posterior"`` clips every resolved prior into
        ``[PROB_EPS, 1 - PROB_EPS]``.
        """
        out: dict[str, float] = {}
        for aid in result.atoms:
            v = float(priors.get(aid, 0.5))
            if self.confirmation_priors == "uniform" or (
                self.confirmation_priors == "auto" and v in (0.0, 1.0)
            ):
                out[aid] = 0.5
            else:
                out[aid] = min(1.0 - PROB_EPS, max(PROB_EPS, v))
        return out

    def _node_priors(
        self,
        result: MiningResult,
        node_priors: dict[str, float] | None = None,
        *,
        uniform: float | None = None,
    ) -> dict[str, float]:
        """Resolve the per-atom priors used when (re)building a network.

        Per atom, the first source that has a value wins:

          1. an explicit ``node_priors`` entry -- what the factuality stage
             supplies (see ``lcs.priors``);
          2. the atom's own ``probability`` on the fact-graph node, i.e. whatever
             the miner baked in (``RelationMiner`` writes its own prior there);
          3. the uniform ``result.config["prior"]`` (default 0.5).

        A ``uniform`` argument overrides every atom, which is how the public
        ``prior=`` kwarg keeps working.

        Because the miner writes the SAME value to both the fact-graph nodes and
        ``config["prior"]``, sources (2) and (3) agree in the uniform case and the
        resolved mapping is identical to the pre-per-atom-priors behaviour.

        Args:
            result: The mining result whose fact graph and config are read.
            node_priors: Highest-precedence explicit priors, keyed by atom id.
            uniform: A single prior applied to every atom, overriding all sources.

        Returns:
            ``{atom_id: prior}`` covering every atom in ``result.atoms``.
        """
        if uniform is not None:
            return {aid: float(uniform) for aid in result.atoms}

        fallback = float(result.config.get("prior", 0.5))
        node_probability = {
            node.id: node.probability for node in result.fact_graph.get_nodes()
        }

        resolved: dict[str, float] = {}
        for aid in result.atoms:
            if node_priors is not None and aid in node_priors:
                resolved[aid] = float(node_priors[aid])
            elif aid in node_probability:
                resolved[aid] = float(node_probability[aid])
            else:
                resolved[aid] = fallback
        return resolved

    def _base_network(
        self, result: MiningResult, priors: dict[str, float] | None = None
    ) -> MarkovNetwork:
        """Rebuild the base coherence MRF from the fact graph.

        Rebuilding (rather than mutating ``result.markov_network``) gives a fresh
        network the derived variables can be appended to without disturbing the
        mining result, and applies the resolved per-atom priors.

        Args:
            result: The mining result holding the fact graph.
            priors: The resolved per-atom priors; resolved from ``result`` when
                omitted.
        """
        if priors is None:
            priors = self._node_priors(result)
        return build_markov_network(
            result.fact_graph, use_priors=True, node_priors=priors
        )


# ----------------------------------------------------------------------------
# Deterministic / vote factor tables (row-major over the listed variable order).
# ----------------------------------------------------------------------------


def _and_factor() -> list[float]:
    """Deterministic ``u = (s AND t)`` over [u, s, t] (row-major, 8 values).

    Value 1.0 iff ``u == (s==1 and t==1)``, else 0.0.
    """
    vals = []
    for u in (0, 1):
        for s in (0, 1):
            for t in (0, 1):
                vals.append(1.0 if u == (1 if (s == 1 and t == 1) else 0) else 0.0)
    return vals


def _or_factor() -> list[float]:
    """Deterministic ``w = (a OR b)`` over [w, a, b] (row-major, 8 values)."""
    vals = []
    for w in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                vals.append(1.0 if w == (1 if (a == 1 or b == 1) else 0) else 0.0)
    return vals


def _upheld_factor(level1_type: str) -> list[float]:
    """Deterministic "``r`` is actively upheld" indicator over [u, s, t].

    Row-major, 8 values, 1.0 iff ``u`` equals the upheld indicator at (s, t):

      * entailment / equivalence -> upheld at (1, 1): the response asserts both
        ends, so the implication / identity is doing work. NOTE this is narrower
        than :func:`_satisfied`, which also accepts the vacuous (s=0) worlds --
        see :meth:`LCSScorer._support_term` for why upholding, not satisfaction,
        is what earns coherence credit.
      * exclusive -> upheld at (s != t): exactly one endpoint holds, which is both
        where the exclusion is honoured and where it is informative.

    Raises:
        ValueError: If ``level1_type`` is not a support-credited coupling.
    """
    if level1_type in (LEVEL1_ENTAILMENT, LEVEL1_EQUIVALENCE):
        def upheld(s: int, t: int) -> bool:
            return s == 1 and t == 1
    elif level1_type == LEVEL1_EXCLUSIVE:
        def upheld(s: int, t: int) -> bool:
            return s != t
    else:
        raise ValueError(
            f"{level1_type!r} is not a support-credited coupling "
            f"(expected one of {sorted(_CONSISTENCY_SUPPORT_TYPES)})."
        )

    vals = []
    for u in (0, 1):
        for s in (0, 1):
            for t in (0, 1):
                vals.append(1.0 if u == (1 if upheld(s, t) else 0) else 0.0)
    return vals


def _vote_factor(level1_type: str, p: float) -> list[float]:
    """Reified vote factor ``h_r(R, s, t)`` over [R, s, t] (row-major, 8 values).

    R=0 branch is flat (1.0). R=1 branch is 1.0 when the relation is satisfied at
    (s, t) and ``1 - p`` when it is violated (deep-dive Eq. 6). Violation:
      * entailment   -> (s=1, t=0)
      * equivalence  -> (s != t)
      * contradiction-> (s=1, t=1)
      * exclusive    -> (s == t)          [both same-value world]
      * co_necessity -> (s=0, t=0)        [both-false world]
    """
    vals = []
    for R in (0, 1):
        for s in (0, 1):
            for t in (0, 1):
                if R == 0:
                    vals.append(1.0)
                else:
                    vals.append(1.0 if _satisfied(level1_type, s, t) else 1.0 - p)
    return vals


def _penalty_weight(p: float) -> float:
    """Conflict weight ``p`` -> penalty ``w = p``, clipped to ``[0, 1 - PROB_EPS]``.

    Shared by readouts (e) and (f). Their monotonicity theorems hold for any map
    non-decreasing in ``p`` with values in ``[0, 1)``; linear is the choice because a
    threshold at ``p = 1/2`` makes every weak conflict invisible (see the module
    docstring). The cap keeps every penalty factor strictly positive, since a zero
    entry would make ``log Z_pen`` undefined when every world violates some conflict.
    """
    return min(1.0 - PROB_EPS, max(0.0, float(p)))


def _penalty_factor(level1_type: str, w: float) -> list[float]:
    """Penalty-only conflict factor over [s, t] (row-major, 4 values).

    ``1 - w`` on the conflict's penalized worlds ``V(tau)`` and 1 elsewhere:
    (1,1) for contradiction; (0,0) and (1,1) for exclusive.
    """
    if level1_type not in _CONFLICT_TYPES:
        raise ValueError(
            f"{level1_type!r} is not a conflict coupling "
            f"(expected one of {sorted(_CONFLICT_TYPES)})."
        )
    return [
        1.0 - w if not _satisfied(level1_type, s, t) else 1.0
        for s in (0, 1)
        for t in (0, 1)
    ]


def _log1mexp(a: float) -> float:
    """``log(1 - exp(a))`` for ``a < 0``, computed stably."""
    if a > -0.6931471805599453:  # a > -log 2
        return math.log(-math.expm1(a))
    return math.log1p(-math.exp(a))


def _odds_score(log_u: float, log_u0: float) -> float:
    """Readout (g)'s display score ``sigmoid(logit u - logit u0)``.

    ``u = P_R(x*)`` and ``u0 = pi(x*)``. The score is 1/2 when the relations leave the
    committed world's probability at its prior, tends to 1 as they force it (u -> 1)
    and to 0 as they rule it out (u -> 0). ``logit u - logit u0`` is the weight of
    evidence the relations give x*, so the score is x*'s posterior from even odds.
    """
    log_u = min(log_u, -1e-15)
    log_u0 = min(log_u0, -1e-15)
    w = (log_u - _log1mexp(log_u)) - (log_u0 - _log1mexp(log_u0))
    return 1.0 / (1.0 + math.exp(-w)) if w >= 0 else math.exp(w) / (1.0 + math.exp(w))


def _violation_factor(level1_type: str, w: float) -> list[float]:
    """Sign-definite factor over [s, t] (row-major): ``1 - w`` on V(tau), 1 elsewhere.

    Used by readout (g) for EVERY coupling: the table attains its maximum at the
    asserted cell (1, 1) for supports and its minimum there for conflicts, which is
    exactly the condition under which adding the relation moves the asserted
    world's posterior in a fixed direction in every context.
    """
    return [
        1.0 - w if not _satisfied(level1_type, s, t) else 1.0
        for s in (0, 1)
        for t in (0, 1)
    ]


def _credited(level1_type: str, s: int, t: int) -> bool:
    """Whether support ``level1_type`` earns credit at (s, t) under readout (f).

    entailment / equivalence: (1, 1), where the relation is actively upheld -- the
    same world (b)'s support term credits. co_necessity: exactly one endpoint holds,
    the worlds where the disjunction does work; crediting all three satisfying
    worlds would make it the cheapest relation to pad a response with.
    """
    if level1_type in (LEVEL1_ENTAILMENT, LEVEL1_EQUIVALENCE):
        return s == 1 and t == 1
    if level1_type == LEVEL1_CONECESSITY:
        return s != t
    raise ValueError(
        f"{level1_type!r} is not a support coupling "
        f"(expected one of {sorted(_BALANCED_SUPPORT_TYPES)})."
    )


def _reward_factor(level1_type: str, u: float) -> list[float]:
    """Reward-only support factor over [s, t] (row-major): ``1 + u`` where credited."""
    return [
        1.0 + u if _credited(level1_type, s, t) else 1.0
        for s in (0, 1)
        for t in (0, 1)
    ]


def _satisfied(level1_type: str, s: int, t: int) -> bool:
    """Whether relation ``level1_type`` is satisfied at atom states (s, t)."""
    if level1_type == "entailment":
        return not (s == 1 and t == 0)
    if level1_type == "equivalence":
        return s == t
    if level1_type == "contradiction":
        return not (s == 1 and t == 1)
    if level1_type == "exclusive":  # exactly one holds: violated when s == t
        return s != t
    if level1_type == "co_necessity":  # at least one holds: violated only at (0,0)
        return not (s == 0 and t == 0)
    raise ValueError(f"Unknown relation type: {level1_type}")


def _contradiction_free_graph(fact_graph: FactGraph) -> FactGraph:
    """Return a copy of ``fact_graph`` with all CONFLICT edges removed.

    Conflict edges are ``contradiction`` and ``exclusive`` (both down-weight the
    both-true world); removing them gives the maximally-coherent ceiling network
    for the normalized-logZ score (deep-dive Section 8(d)). ``co_necessity`` is a
    positive/at-least-one coupling and is kept.
    """
    cf = FactGraph()
    for node in fact_graph.get_nodes():
        cf.add_node(Node(id=node.id, type=node.type, probability=node.probability))
    for edge in fact_graph.get_edges():
        if edge.type in _CONFLICT_TYPES:
            continue
        cf.add_edge(
            Edge(
                source=edge.source,
                target=edge.target,
                type=edge.type,
                probability=edge.probability,
                link=edge.link,
            )
        )
    return cf
