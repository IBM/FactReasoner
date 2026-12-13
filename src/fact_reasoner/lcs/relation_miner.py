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

# LLM-based inter-atom relation miner for the Logical Coherence Score (LCS).
#
# ``RelationMiner`` is the main entry point of the ``lcs`` module. Given either a
# raw LLM response or a list of atoms, it:
#   1. obtains atoms (via the existing Atomizer + optional Reviser when a raw
#      response is supplied);
#   2. selects candidate ordered atom pairs (candidate_pairs policies);
#   3. mines each pair with two LLM prompts -- Prompt A (Level-2 discourse sense +
#      one of the five Level-1 couplings entailment/contradiction/equivalence/
#      exclusive/co_necessity, with a type-confidence P(tau | a_i, a_j) read from
#      the [coupling=...] logprob span or SIMBA-UQ) and Prompt B (conditional
#      strength P(a_j | a_i, tau)) -- and forms p = type_confidence x strength;
#   4. discounts resolved-concession conflicts (contradiction or exclusive) that a
#      resolving holding atom concedes (Eq. 2);
#   5. builds the FactGraph and the Markov network (MRF) encoding.
#
# The output is a :class:`MiningResult` carrying the mined relations, their
# probabilities, the FactGraph, and the MarkovNetwork. Computing the scalar LCS
# from that MRF lives in ``lcs.lcs_scorer`` (kept separate so the miner is only
# about mining + network construction).

import asyncio
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import mellea.stdlib.functional as mfuncs
from mellea.backends import Backend
from mellea.core import MelleaLogger, ModelOutputThunk
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.requirements import check, simple_validate
from mellea.stdlib.sampling import RejectionSamplingStrategy

from fact_reasoner.core.atomizer import Atomizer
from fact_reasoner.core.base import Atom
from fact_reasoner.core.reviser import Reviser
from fact_reasoner.core.utils import build_atoms
from fact_reasoner.fact_graph import FactGraph
from fact_reasoner.factors import PROB_EPS, build_markov_network
from fact_reasoner.lcs import candidate_pairs as _cp
from fact_reasoner.lcs.prompts import (
    PROMPT_VARIANTS,
    build_sense_coupling_prompt,
    build_strength_prompt,
    build_surrogate_strength_prompt,
)
from fact_reasoner.lcs.strength import (
    IdentityCalibrator,
    StrengthCalibrator,
    affirm_fraction,
    surrogate_probability_from_logprobs,
)
from fact_reasoner.lcs.taxonomy import (
    LEVEL1_CONFLICT_COUPLINGS,
    LEVEL1_NONE,
    SENSE_MENUS,
    Level2Sense,
    compile_sense,
    coupling_from_string,
    is_admissible,
    is_explicit_none,
)
from fact_reasoner.markov_network import MarkovNetwork
from fact_reasoner.utils import (
    MAX_CONCURRENT_REQUESTS,
    BackendThrottle,
    extract_logprobs_from_output,
    run_throttled,
)

# Methods for estimating the type confidence P(tau|a_i,a_j), mirroring core/nli.py.
MINER_METHODS = ("logprobs", "simbauq")

# Methods for estimating the conditional strength P(a_j|a_i,tau):
#   * surrogate_logprobs -- renormalized P("Yes")/(P("Yes")+P("No")) from the
#     answer token's logprobs (needs a logprobs-capable backend).
#   * surrogate_sampled  -- affirm-fraction over N Yes/No samples (backend-agnostic).
#   * verbalized         -- the (weakly calibrated) baseline: parse [p=0.NN].
# "auto" resolves to surrogate_logprobs when logprobs are available, else
# surrogate_sampled.
STRENGTH_METHODS = ("surrogate_logprobs", "surrogate_sampled", "verbalized")

# What to do when the model names a relation-bearing sense but a none/unrecognised
# coupling. "ratchet" substitutes the sense's coupling (historical behaviour);
# "strict" leaves the pair dropped. See the `reconcile` argument.
RECONCILE_MODES = ("ratchet", "strict")

# Confidence used when a probability cannot be determined from the output.
_UNKNOWN_PROBABILITY = 0.5

# Reused rather than redefined so the value the miner RECORDS and the value the
# scorer builds a factor from can never drift apart. See `factors.PROB_EPS` for why
# a bare 0.0/1.0 is fatal to the coherence MRF.
_PROB_EPS = PROB_EPS


# ----------------------------------------------------------------------------
# Data classes: the mined relation and the overall result.
# ----------------------------------------------------------------------------


@dataclass
class MinedRelation:
    """A single mined inter-atom relation.

    Attributes:
        source_id / target_id: Atom ids; source precedes target in source order.
        level2_sense: The interpretable PDTB/RST discourse sense (string value of
            a :class:`Level2Sense`).
        level1_type: The inferential coupling the MRF uses, one of the five
            edge-producing couplings (``entailment`` / ``contradiction`` /
            ``equivalence`` / ``exclusive`` / ``co_necessity``). NONE relations are
            dropped, so a :class:`MinedRelation` always has an edge-producing
            coupling.
        probability: The factor strength ``p = type_confidence x strength`` (after
            any concession discount).
        type_confidence: ``P(tau | a_i, a_j)`` from Prompt A.
        strength: ``P(a_j | a_i, tau)`` from Prompt B.
        directed: Whether the sense is inherently directed.
        concession_resolved: True when this is a Concession whose contradiction a
            resolving holding atom discounts (deep-dive Eq. 2).
        resolving_atom_id: The holding atom that resolved the tension, if any.
    """

    source_id: str
    target_id: str
    level2_sense: str
    level1_type: str
    probability: float
    type_confidence: float
    strength: float
    strength_raw: float | None = None
    directed: bool = True
    concession_resolved: bool = False
    resolving_atom_id: str | None = None
    # The verbatim response span the model cited as drawing this link (Prompt A
    # v2). None under v1, which has no evidence slot.
    evidence_span: str | None = None
    # Detected semantic incompatibilities have a different provenance from drawn
    # discourse relations; their source spans and verification travel with them.
    provenance: dict[str, Any] | None = None

    def to_edge_dict(self) -> dict[str, Any]:
        """Return the FactGraph edge dict for this relation (link=atom_atom)."""
        return {
            "from": self.source_id,
            "to": self.target_id,
            "relation": self.level1_type,
            "probability": self.probability,
            "link": "atom_atom",
        }

    def __str__(self) -> str:
        arrow = "->" if self.directed else "<->"
        tail = " (resolved)" if self.concession_resolved else ""
        return (
            f"{self.source_id} {arrow} {self.target_id} "
            f"[{self.level2_sense} => {self.level1_type}] p={self.probability:.3f}"
            f" (type={self.type_confidence:.2f} x strength={self.strength:.2f})"
            f"{tail}"
        )


@dataclass
class MiningResult:
    """The full output of the relation miner.

    Attributes:
        atoms: The atoms, keyed by id (order encoded in the ids).
        relations: The mined edge-producing relations.
        fact_graph: The :class:`FactGraph` (atoms + atom_atom relation edges).
        markov_network: The :class:`MarkovNetwork` (MRF) encoding.
        coverage: What pairs were considered/scored/pruned (from candidate_pairs)
            plus mining bookkeeping (how many pairs mined, how many dropped NONE).
        config: The miner configuration in effect.
    """

    atoms: dict[str, Atom]
    relations: list[MinedRelation]
    fact_graph: FactGraph
    markov_network: MarkovNetwork
    coverage: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    # -- serialization -------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serializable representation (round-trips the graph)."""
        return {
            "atoms": {aid: a.text for aid, a in self.atoms.items()},
            "relations": [asdict(r) for r in self.relations],
            "fact_graph": self.fact_graph.as_json(),
            "coverage": self.coverage,
            "config": self.config,
        }

    def save(self, path: str) -> None:
        """Write :meth:`to_json` to a file."""
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    # -- convenience ---------------------------------------------------------

    def as_digraph(self):
        """Return a ``networkx.DiGraph`` view (delegates to the FactGraph)."""
        return self.fact_graph.as_digraph()

    def describe(self) -> str:
        """Return (and print) a human-readable summary of the mining result."""
        lines = []
        lines.append(f"Atoms ({len(self.atoms)}):")
        for aid in sorted(self.atoms, key=_atom_sort_key):
            lines.append(f"  {aid}: {self.atoms[aid].text}")
        lines.append(f"Relations ({len(self.relations)}):")
        if not self.relations:
            lines.append("  (none)")
        for r in self.relations:
            lines.append(f"  {r}")
        cov = self.coverage
        lines.append("Coverage:")
        lines.append(
            f"  policy={cov.get('policy')} "
            f"pairs_scored={cov.get('pairs_scored')} "
            f"pairs_selected={cov.get('pairs_selected')} "
            f"pairs_pruned={cov.get('pairs_pruned')} "
            f"dropped_none={cov.get('dropped_none')}"
        )
        text = "\n".join(lines)
        print(text)
        return text


def _atom_sort_key(atom_id: str):
    m = re.search(r"(\d+)$", atom_id)
    return (0, int(m.group(1))) if m else (1, atom_id)


def _output_text(output: Any) -> str:
    """Best-effort text of a sampling result / thunk / exception (empty on failure)."""
    if isinstance(output, Exception) or not getattr(output, "success", False):
        return ""
    try:
        return str(output.result)
    except Exception:  # noqa: BLE001
        return ""


def _starts_with_yes_no(s: str) -> bool:
    """Whether the answer's first word is Yes or No (the surrogate token)."""
    first = (s or "").strip().split()
    word = first[0].lower() if first else ""
    return word.startswith(("yes", "no"))


# ----------------------------------------------------------------------------
# Bracketed-span logprob reading (Prompt A [coupling=...] / Prompt B [p=0.NN]).
# ----------------------------------------------------------------------------


def _reconstruct_text_and_spans(logprobs) -> tuple[str, list[tuple[int, int, float]]]:
    """Rebuild decoded text from token strings, tracking per-token char spans."""
    spans = []
    pos = 0
    for item in logprobs:
        tok = str(item["token"])
        spans.append((pos, pos + len(tok), item["logprob"]))
        pos += len(tok)
    text = "".join(str(item["token"]) for item in logprobs)
    return text, spans


def _span_probability(logprobs, span: tuple[int, int]) -> float | None:
    """Geometric-mean token probability over a character span.

    Mirrors ``NLIExtractor._get_probability``: averages the logprobs of every
    token overlapping ``span`` and exponentiates. Returns None if no token
    overlaps (so the label and its probability are always read from the same
    span).
    """
    _, spans = _reconstruct_text_and_spans(logprobs)
    s0, s1 = span
    covered = [lp for (t0, t1, lp) in spans if t1 > s0 and t0 < s1]
    if not covered:
        return None
    return math.exp(sum(covered) / len(covered))


# Regexes for the bracketed answer spans (interior captured for the value/prob).
_COUPLING_RE = re.compile(r"\[\s*coupling\s*=\s*([^\]]*?)\s*\]", re.IGNORECASE)
_SENSE_RE = re.compile(r"\[\s*sense\s*=\s*([^\]]*?)\s*\]", re.IGNORECASE)
_PROB_RE = re.compile(r"\[\s*p\s*=\s*([0-9]*\.?[0-9]+)\s*\]", re.IGNORECASE)
# JSON fallbacks for Prompt A.
_JSON_COUPLING_RE = re.compile(r'"coupling"\s*:\s*"([^"]+)"', re.IGNORECASE)
_JSON_SENSE_RE = re.compile(r'"sense"\s*:\s*"([^"]+)"', re.IGNORECASE)
# Prompt A v2's evidence slot: a verbatim span the model must copy FROM THE
# RESPONSE. Quoted or bare, since models vary on the quoting.
_EVIDENCE_RE = re.compile(
    r"\[\s*evidence\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\]]*?))\s*\]", re.IGNORECASE
)
_JSON_EVIDENCE_RE = re.compile(r'"evidence"\s*:\s*"([^"]*)"', re.IGNORECASE)


def _last_match_span(
    pattern: re.Pattern, text: str
) -> tuple[str, tuple[int, int]] | None:
    """Return ``(value, interior_span)`` of the LAST match of ``pattern``."""
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    return m.group(1).strip(), m.span(1)


# ----------------------------------------------------------------------------
# The miner.
# ----------------------------------------------------------------------------


class RelationMiner:
    """Mine inter-atom relations and build the coherence MRF.

    See the module docstring for the pipeline. Mining is always RESPONSE-GROUNDED:
    every entry point needs the original response, so the two prompts (coupling +
    strength) see the full response and assert only relations it actually draws.
    The two ergonomic entry points are :meth:`mine_from_response` (atomizes a raw
    response first, grounding on that same text) and :meth:`mine_from_atoms`
    (takes pre-extracted atoms and the response they came from). Async variants
    (:meth:`amine_from_response` / :meth:`amine_from_atoms`) run the per-pair LLM
    calls concurrently (throttled).
    """

    def __init__(
        self,
        backend: Backend,
        *,
        nli_method: str = "logprobs",
        atomizer: Atomizer | None = None,
        reviser: Reviser | None = None,
        pair_policy: str = "windowed",
        window: int = 4,
        gate: str = "embedding",
        gate_threshold: float = 0.3,
        embedding_model: str = "all-MiniLM-L6-v2",
        prior: float | Mapping[str, float] = 0.5,
        concession_discount: float = 0.45,
        strength_method: str = "auto",
        strength_samples: int = 8,
        strength_calibrator: StrengthCalibrator | None = None,
        max_concurrency: int = MAX_CONCURRENT_REQUESTS,
        throttle: BackendThrottle | None = None,
        max_distance: int | None = None,
        discourse: bool | None = None,
        discourse_gate_threshold: float = 0.2,
        discourse_sentence_span: int = 2,
        sense_menu: str = "full",
        reconcile: str = "ratchet",
        prompt_variant: str = "v1",
        require_evidence: bool = False,
        show_progress: bool = False,
        on_progress: Callable[[str, int, int], None] | None = None,
        taxonomy: str = "v1",
    ):
        """Initialize the relation miner.

        Args:
            backend: The Mellea backend (e.g. from ``build_backend``).
            nli_method: How to estimate the type confidence ``P(tau|a_i,a_j)``:
                ``"logprobs"`` (from the ``[coupling=...]`` span logprobs; needs a
                logprobs-capable backend) or ``"simbauq"`` (self-consistency;
                backend-agnostic). Mirrors ``core/nli.py``.
            atomizer: Required only for :meth:`mine_from_response`; used to
                decompose the response into atoms.
            reviser: Optional; when provided, atoms from a response are
                decontextualized before mining.
            pair_policy: Candidate-pair policy (``"all_pairs"`` / ``"windowed"`` /
                ``"gated"``); see ``candidate_pairs``.
            window: Order-window radius for windowed/gated policies.
            gate: Long-range gate for the gated policy (``"embedding"`` /
                ``"entity"`` / ``"none"``).
            gate_threshold: Similarity threshold for the gate.
            embedding_model: Sentence-transformers model for the embedding gate.
            prior: The atom prior ``pi`` for the unary factors. Either a single
                float applied to every atom (0.5 for coherence-only, the default)
                or a ``{atom_id: pi_i}`` mapping -- e.g. the factuality pipeline's
                posterior marginals, so the coherence MRF starts from how well
                each atom is externally supported (see ``lcs.priors``). Atoms
                missing from a mapping fall back to 0.5. Can also be overridden
                per call on the mining entry points.
            concession_discount: The ``lambda * pi_h`` product applied to a
                resolved-concession contradiction: ``p_eff = p * (1 - discount)``
                (deep-dive Eq. 2; a discount of 0.45 with pi_h=1 maps p=0.80 to
                p_eff=0.44, matching the doc's softening direction).
            strength_method: How to estimate the conditional strength
                ``P(a_j|a_i,tau)``. One of ``STRENGTH_METHODS`` or ``"auto"``
                (default). ``"surrogate_logprobs"`` reads the renormalized
                ``P("Yes")/(P("Yes")+P("No"))`` from the answer token's logprobs
                (well-calibrated; needs a logprobs backend). ``"surrogate_sampled"``
                takes the affirm-fraction over ``strength_samples`` Yes/No samples
                (backend-agnostic; use for Ollama). ``"verbalized"`` parses a
                verbalized ``[p=0.NN]`` (weakly calibrated baseline, kept for
                comparison). ``"auto"`` picks ``surrogate_logprobs`` when
                ``nli_method=="logprobs"`` (logprobs available) else
                ``surrogate_sampled``.
            strength_samples: Number of Yes/No samples for ``surrogate_sampled``.
            strength_calibrator: Optional post-hoc calibrator applied to the raw
                strength (e.g. a fitted :class:`TemperatureCalibrator`). Defaults
                to the identity (no-op).
            max_concurrency: Ceiling on in-flight LLM calls while mining one
                response. Lower it for an endpoint that throttles under the
                default: a rate-limited call is captured by ``run_throttled`` and
                parsed as "no relation", so throttling silently costs recall
                rather than raising.
            throttle: A budget shared with every other batch sent to the same
                model (see :func:`fact_reasoner.utils.throttle_for`). When
                given it replaces ``max_concurrency``, so several responses
                mined at once share one ceiling instead of each taking its own.
            max_distance: Order-distance radius for ``pair_policy="bidirectional"``
                (both arc directions within ``|j-i| <= max_distance``). None uses
                ``window``.
            discourse: Whether to apply the response-anchored promote/demote
                refinement to candidate pairs. None keeps each policy's default
                (on for windowed/gated, off for bidirectional).
            discourse_gate_threshold: Content-token Jaccard above which two atoms
                count as discourse-linked. Previously hardcoded in
                ``candidate_pairs``; exposed so it can be swept and recorded.
            discourse_sentence_span: Sentence-distance radius for the same signal.
            sense_menu: Which senses the model may choose from, and which
                (sense, coupling) answers are admitted. ``"full"`` is the whole
                taxonomy (default, today's behaviour); ``"gold9"`` restricts to the
                9 combinations the LoCoBench corpora use, dropping answers built on
                senses those corpora never label.
            reconcile: What to do when the model names a relation-bearing sense but
                a ``none``/unrecognised coupling. ``"ratchet"`` (default, today's
                behaviour) substitutes the sense's coupling, so the pair becomes an
                edge. ``"strict"`` leaves the pair dropped -- respecting an explicit
                "none" as the model's answer rather than treating it as missing
                data, and refusing to invent a coupling for an unrecognised one.
            show_progress: If True, show a tqdm bar as pairs are mined.
            on_progress: Optional ``callback(stage, done, total)`` invoked as each
                LLM call completes, with ``stage`` one of ``"pairs"`` (Prompt A)
                or ``"strength"`` (Prompt B), plus ``"pairs"`` with ``done=0``
                once candidate pairs are selected. Lets a UI report live
                progress; exceptions it raises are not caught.

        Raises:
            ValueError: If ``backend`` is None, or ``nli_method`` / ``strength_method``
                is unknown.
        """
        if backend is None:
            raise ValueError("Mellea backend is None. Provide a valid backend.")
        if nli_method not in MINER_METHODS:
            raise ValueError(
                f"Unknown nli_method: {nli_method!r} (expected {list(MINER_METHODS)})."
            )

        # Resolve the strength method ("auto" -> logprobs-based when available).
        if strength_method == "auto":
            strength_method = (
                "surrogate_logprobs"
                if nli_method == "logprobs"
                else "surrogate_sampled"
            )
        if strength_method not in STRENGTH_METHODS:
            raise ValueError(
                f"Unknown strength_method: {strength_method!r} "
                f"(expected one of {list(STRENGTH_METHODS)} or 'auto')."
            )
        # `pair_policy` is validated here rather than left to `candidate_pairs`,
        # which only sees it after the atoms are prepared -- a typo should not cost
        # an atomization.
        if pair_policy not in _cp.PAIR_POLICIES:
            raise ValueError(
                f"Unknown pair_policy: {pair_policy!r} "
                f"(expected one of {list(_cp.PAIR_POLICIES)})."
            )
        if sense_menu not in SENSE_MENUS:
            raise ValueError(
                f"Unknown sense_menu: {sense_menu!r} "
                f"(expected one of {list(SENSE_MENUS)})."
            )
        if reconcile not in RECONCILE_MODES:
            raise ValueError(
                f"Unknown reconcile: {reconcile!r} "
                f"(expected one of {list(RECONCILE_MODES)})."
            )
        if prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(
                f"Unknown prompt_variant: {prompt_variant!r} "
                f"(expected one of {list(PROMPT_VARIANTS)})."
            )
        if require_evidence and prompt_variant == "v1":
            raise ValueError(
                "require_evidence=True needs prompt_variant='v2': v1 has no "
                "evidence slot, so every answer would be rejected."
            )

        self.backend = backend
        self.nli_method = nli_method
        self.atomizer = atomizer
        self.reviser = reviser
        self.pair_policy = pair_policy
        self.window = window
        self.gate = gate
        self.gate_threshold = gate_threshold
        self.embedding_model = embedding_model
        # A float prior keeps `self.prior` a float (callers and tests read it);
        # a mapping sets the per-atom table and leaves the scalar at the default,
        # which is also the fallback for atoms the mapping does not cover.
        if isinstance(prior, Mapping):
            self.node_priors: dict[str, float] | None = {
                aid: float(p) for aid, p in prior.items()
            }
            self.default_prior = _UNKNOWN_PROBABILITY
        else:
            self.node_priors = None
            self.default_prior = float(prior)
        self.prior = self.default_prior
        self.concession_discount = concession_discount
        self.strength_method = strength_method
        self.strength_samples = strength_samples
        self.strength_calibrator = strength_calibrator or IdentityCalibrator()
        self.max_concurrency = max(1, int(max_concurrency))
        self.throttle = throttle
        self.max_distance = max_distance
        # The refinement is a correlated filter, not an independent one: it selects
        # for the surface adjacency the sense prompt reads as "related". Off by
        # default for the bidirectional policy, on for the others (as before).
        self.discourse = (
            (pair_policy != "bidirectional") if discourse is None else bool(discourse)
        )
        self.discourse_gate_threshold = discourse_gate_threshold
        self.discourse_sentence_span = discourse_sentence_span
        self.sense_menu = sense_menu
        self.reconcile = reconcile
        self.prompt_variant = prompt_variant
        # v2 asks for an evidence span; requiring it only makes sense there.
        self.require_evidence = bool(require_evidence)
        self.show_progress = show_progress
        self.on_progress = on_progress
        # Why parsed answers were refused, reset per mining run.
        self._drop_reasons: dict[str, int] = {}

        # Response-grounded prompts: each takes a {{response}} context block so the
        # model asserts only relations the response actually draws (pruning
        # spurious, abstractly-plausible edges that cause over-connection).
        # Grounding is mandatory -- there is no ungrounded path.
        # Which compile map the prompt teaches and reconciliation uses: v1 (the
        # default, Contrast/Concession -> contradiction) or v2 (Refutation is the only
        # conflict sense; ARR coherence paper Table 1), for the slot3 corpora.
        self.taxonomy = taxonomy
        self._sense_prompt = build_sense_coupling_prompt(
            variant=prompt_variant, menu=sense_menu, taxonomy=taxonomy
        )
        self._strength_prompt = build_strength_prompt()
        self._surrogate_strength_prompt = build_surrogate_strength_prompt()

        # SIMBA-UQ strategy for backend-agnostic confidence, else rejection.
        if nli_method == "simbauq":
            from fact_reasoner.uncertainty import SIMBAUQSamplingStrategy

            self._strategy = SIMBAUQSamplingStrategy()
        else:
            self._strategy = RejectionSamplingStrategy(loop_budget=3)

        print(
            f"[RelationMiner] backend: {self.backend.model_id} "
            f"(nli: {self.nli_method}, strength: {self.strength_method}, "
            f"policy: {self.pair_policy})"
        )
        MelleaLogger.get_logger().setLevel(MelleaLogger.ERROR)

    # -- priors --------------------------------------------------------------

    def _prior_for(
        self, atom_id: str, node_priors: Mapping[str, float] | None = None
    ) -> float:
        """The unary prior for one atom.

        Precedence: a per-call ``node_priors`` entry, then the constructor's
        per-atom table, then the scalar default.
        """
        if node_priors is not None and atom_id in node_priors:
            return float(node_priors[atom_id])
        table = getattr(self, "node_priors", None)
        if table is not None and atom_id in table:
            return float(table[atom_id])
        # `prior` is the documented scalar attribute; fall back to it so a miner
        # built without __init__ (as some tests do) still resolves a prior.
        return float(getattr(self, "default_prior", getattr(self, "prior", 0.5)))

    def _resolve_priors(
        self, atoms: dict[str, Atom], node_priors: Mapping[str, float] | None = None
    ) -> dict[str, float]:
        """The resolved ``{atom_id: prior}`` table for a set of atoms."""
        return {aid: self._prior_for(aid, node_priors) for aid in atoms}

    # -- public entry points -------------------------------------------------

    @staticmethod
    def _require_response(response: str | None) -> str:
        """Validate that a non-empty response was supplied (grounding is required)."""
        if not response or not str(response).strip():
            raise ValueError(
                "A non-empty response is required: mining is always "
                "response-grounded. Pass mine_from_atoms(atoms, response=...) or "
                "use mine_from_response(response)."
            )
        return response

    def mine_from_response(
        self,
        response: str,
        *,
        query: str | None = None,
        node_priors: Mapping[str, float] | None = None,
    ) -> MiningResult:
        """Atomize ``response`` and mine its inter-atom relations (grounded).

        Args:
            response: The response to atomize and mine.
            query: Unused; accepted for symmetry with the factuality pipeline.
            node_priors: Optional per-atom unary priors, overriding the miner's
                own for this call.
        """
        self._require_response(response)
        atoms = self._atoms_from_response(response)
        return asyncio.run(
            self._mine(atoms, source_response=response, node_priors=node_priors)
        )

    def mine_from_atoms(
        self,
        atoms: list[str] | list[Atom] | dict[str, Atom],
        response: str,
        *,
        node_priors: Mapping[str, float] | None = None,
    ) -> MiningResult:
        """Mine inter-atom relations for already-decomposed atoms, grounded in the
        response they came from.

        Args:
            atoms: The atoms (strings, :class:`Atom`, or an ordered dict). Passing
                the atoms a factuality run already produced avoids re-atomizing
                (and re-revising) the response -- see ``lcs.pipeline``.
            response: The original response the atoms came from (REQUIRED). Mining
                is always response-grounded: it prunes relations the response does
                not draw and refines candidate pairs with discourse adjacency.
            node_priors: Optional per-atom unary priors, overriding the miner's
                own for this call.

        Raises:
            ValueError: If ``response`` is empty/None.
        """
        self._require_response(response)
        norm = self._normalize_atoms(atoms)
        return asyncio.run(
            self._mine(norm, source_response=response, node_priors=node_priors)
        )

    async def amine_from_response(
        self,
        response: str,
        *,
        query: str | None = None,
        node_priors: Mapping[str, float] | None = None,
    ) -> MiningResult:
        """Async variant of :meth:`mine_from_response`."""
        self._require_response(response)
        atoms = self._atoms_from_response(response)
        return await self._mine(
            atoms, source_response=response, node_priors=node_priors
        )

    async def amine_from_atoms(
        self,
        atoms: list[str] | list[Atom] | dict[str, Atom],
        response: str,
        *,
        node_priors: Mapping[str, float] | None = None,
    ) -> MiningResult:
        """Async variant of :meth:`mine_from_atoms` (response REQUIRED)."""
        self._require_response(response)
        norm = self._normalize_atoms(atoms)
        return await self._mine(
            norm, source_response=response, node_priors=node_priors
        )

    # -- atom preparation ----------------------------------------------------

    def _atoms_from_response(self, response: str) -> dict[str, Atom]:
        """Decompose a response into atoms (+ optional decontextualization)."""
        if self.atomizer is None:
            raise ValueError(
                "mine_from_response requires an Atomizer; pass atomizer=... to "
                "RelationMiner, or use mine_from_atoms with pre-extracted atoms."
            )
        atoms = build_atoms(response, self.atomizer)
        # An extractor that already decontextualizes (AtomizerReviser) needs no
        # separate revision pass.
        already_revised = getattr(self.atomizer, "revises_atoms", False)
        if self.reviser is not None and atoms and not already_revised:
            units = [atoms[aid].text for aid in sorted(atoms, key=_atom_sort_key)]
            revised = self.reviser.run(units, response)
            for aid, rev in zip(sorted(atoms, key=_atom_sort_key), revised):
                new_text = rev.get("revised_unit") or atoms[aid].text
                atoms[aid].set_text(new_text)
        return atoms

    @staticmethod
    def _normalize_atoms(
        atoms: list[str] | list[Atom] | dict[str, Atom],
    ) -> dict[str, Atom]:
        """Normalize atom inputs to an ordered ``Dict[str, Atom]``.

        Accepts a list of strings, a list of :class:`Atom`, or an existing dict.
        List inputs get ordered ids ``a0, a1, ...`` preserving input order.
        """
        if isinstance(atoms, dict):
            return atoms
        norm: dict[str, Atom] = {}
        for i, item in enumerate(atoms):
            if isinstance(item, Atom):
                # Preserve provided id if it looks positional; else re-id.
                norm[item.id] = item
            else:
                aid = f"a{i}"
                norm[aid] = Atom(id=aid, text=str(item))
        return norm

    # -- core mining ---------------------------------------------------------

    def _reset_call_errors(self) -> None:
        """Clear the per-run LLM failure tally."""
        self._call_errors: dict[str, Any] = {
            "calls": 0,
            "errors": 0,
            "by_stage": {},
            "by_type": {},
        }

    def _record_call_errors(self, stage: str, outputs: Sequence[Any]) -> None:
        """Tally how many of one stage's outputs are captured Exceptions.

        ``run_throttled`` returns the Exception in place of a result, and both
        output parsers treat an Exception as "nothing here" -- so without this
        tally a throttled run reports a sparse graph instead of a failure.
        """
        if not hasattr(self, "_call_errors"):
            self._reset_call_errors()
        errs = 0
        for out in outputs:
            if isinstance(out, Exception):
                errs += 1
                name = type(out).__name__
                self._call_errors["by_type"][name] = (
                    self._call_errors["by_type"].get(name, 0) + 1
                )
        self._call_errors["calls"] += len(outputs)
        self._call_errors["errors"] += errs
        if errs:
            self._call_errors["by_stage"][stage] = (
                self._call_errors["by_stage"].get(stage, 0) + errs
            )

    async def _mine(
        self,
        atoms: dict[str, Atom],
        *,
        source_response: str | None,
        node_priors: Mapping[str, float] | None = None,
    ) -> MiningResult:
        """Select pairs, mine each, discount concessions, build the MRF."""
        self._reset_call_errors()
        self._drop_reasons = {}
        # 1. candidate pairs (response-anchored; grounding is always on)
        pairs, coverage = _cp.select(
            atoms,
            policy=self.pair_policy,
            window=self.window,
            gate=self.gate,
            gate_threshold=self.gate_threshold,
            embedding_model=self.embedding_model,
            response=source_response,
            discourse_gate_threshold=self.discourse_gate_threshold,
            discourse_sentence_span=self.discourse_sentence_span,
            max_distance=self.max_distance,
            discourse=self.discourse,
        )

        # 2. mine each pair (Prompt A, then Prompt B when the coupling has an edge)
        relations: list[MinedRelation] = []
        dropped_none = 0
        if pairs:
            mined = await self._mine_pairs(atoms, pairs, response=source_response)
            for rel in mined:
                if rel is None:
                    dropped_none += 1
                else:
                    relations.append(rel)

        # 3. concession discount: a resolved concession's contradiction is softened
        self._apply_concession_discount(atoms, relations)

        # 4. build the FactGraph + Markov network. The resolved priors go on the
        # graph nodes AND into the network, so a caller reading either sees the
        # same unary priors (LCSScorer rebuilds from the graph).
        priors = self._resolve_priors(atoms, node_priors)
        fact_graph = self._build_fact_graph(atoms, relations, priors)
        markov_network = build_markov_network(
            fact_graph, use_priors=True, node_priors=priors
        )

        coverage = dict(coverage)
        coverage["pairs_scored"] = len(pairs)
        coverage["dropped_none"] = dropped_none
        coverage["relations_kept"] = len(relations)
        # LLM calls that failed and were parsed as "nothing here". Non-zero means
        # `dropped_none` overstates the number of genuine negatives.
        errs = dict(getattr(self, "_call_errors", {}) or {})
        coverage["llm_calls"] = errs.get("calls", 0)
        coverage["llm_call_errors"] = errs.get("errors", 0)
        coverage["llm_call_errors_by_stage"] = errs.get("by_stage", {})
        coverage["llm_call_errors_by_type"] = errs.get("by_type", {})
        # Why parsed answers were refused. `dropped_none` alone conflates a genuine
        # "unrelated", an inadmissible sense, and a failed call.
        drops = dict(getattr(self, "_drop_reasons", {}) or {})
        coverage["drops_by_reason"] = drops
        coverage["num_inadmissible_sense"] = drops.get("inadmissible_sense", 0)
        coverage["num_unparseable_coupling"] = drops.get("unparseable_coupling", 0)
        coverage["num_evidence_rejected"] = drops.get(
            "evidence_missing", 0
        ) + drops.get("evidence_not_in_response", 0)

        # `prior` stays a FLOAT: it is JSON-serialized and read as
        # `float(config["prior"])` by LCSScorer, so it holds the uniform fallback.
        # Per-atom priors are recorded alongside it, only when actually in effect.
        default_prior = self._prior_for("\0__absent__")
        per_atom = any(p != default_prior for p in priors.values())
        config: dict[str, Any] = {
            "nli_method": self.nli_method,
            "strength_method": self.strength_method,
            "strength_samples": self.strength_samples,
            "pair_policy": self.pair_policy,
            "window": self.window,
            "max_distance": self.max_distance,
            "gate": self.gate,
            "gate_threshold": self.gate_threshold,
            "discourse": self.discourse,
            "discourse_gate_threshold": self.discourse_gate_threshold,
            "discourse_sentence_span": self.discourse_sentence_span,
            "sense_menu": self.sense_menu,
            "taxonomy": self.taxonomy,
            "reconcile": self.reconcile,
            "prompt_variant": self.prompt_variant,
            "require_evidence": self.require_evidence,
            "prior": default_prior,
            "prior_source": "per_atom" if per_atom else "uniform",
            "concession_discount": self.concession_discount,
        }
        if per_atom:
            config["node_priors"] = priors

        return MiningResult(
            atoms=atoms,
            relations=relations,
            fact_graph=fact_graph,
            markov_network=markov_network,
            coverage=coverage,
            config=config,
        )

    async def _mine_pairs(
        self,
        atoms: dict[str, Atom],
        pairs: list[tuple[str, str]],
        *,
        response: str,
    ) -> list[MinedRelation | None]:
        """Run Prompt A for every pair (throttled), then Prompt B where needed.

        The response-grounded prompts are used throughout (with the response
        injected as context) so the model asserts only relations the response
        actually draws.
        """

        # Prompt A for all pairs, concurrently.
        def sense_factory(pair: tuple[str, str]):
            src, trg = pair
            user_vars = {
                "response": response,
                "atom_a": atoms[src].text,
                "atom_b": atoms[trg].text,
            }
            return mfuncs.ainstruct(
                self._sense_prompt,
                context=SimpleContext(),
                backend=self.backend,
                requirements=[
                    check(
                        "The output must contain a bracketed [coupling=...] tag "
                        'or a JSON object with a "coupling" field.',
                        validation_fn=simple_validate(
                            lambda s: (
                                _COUPLING_RE.search(s) is not None
                                or _JSON_COUPLING_RE.search(s) is not None
                            )
                        ),
                    )
                ],
                user_variables=user_vars,
                strategy=self._strategy,
                return_sampling_results=True,
                model_options=self._model_options(),
            )

        bar = None
        if self.show_progress and pairs:
            from tqdm import tqdm

            bar = tqdm(total=len(pairs), desc="Mining relations", unit="pair")
        on_progress = self._progress_hook("pairs", len(pairs), bar)
        try:
            sense_outputs = await run_throttled(
                sense_factory,
                pairs,
                max_concurrency=self.max_concurrency,
                throttle=self.throttle,
                on_progress=on_progress,
            )
        finally:
            if bar is not None:
                bar.close()

        # A failed call arrives here as an Exception (run_throttled captures rather
        # than raises) and `_parse_sense_output` maps it to None -- the same value a
        # genuine "unrelated" produces. Count them before that information is lost,
        # so a caller can tell a quiet endpoint from a sparse graph.
        self._record_call_errors("sense", sense_outputs)

        # Parse Prompt A → (sense, coupling, type_conf); compile to Level 1.
        interim: list[dict[str, Any] | None] = []
        for pair, out in zip(pairs, sense_outputs):
            interim.append(
                self._parse_sense_output(pair, out, response=response)
            )

        # Conditional strength P(a_j|a_i,tau) only for pairs producing an edge.
        edge_indices = [i for i, r in enumerate(interim) if r is not None]
        strengths_raw = await self._estimate_strengths(
            atoms, interim, edge_indices, response=response
        )

        # Assemble MinedRelation objects (None where coupling was NONE). Apply the
        # post-hoc calibrator to the raw strength before forming the factor weight.
        results: list[MinedRelation | None] = []
        for i, r in enumerate(interim):
            if r is None:
                results.append(None)
                continue
            strength_raw = strengths_raw.get(i, _UNKNOWN_PROBABILITY)
            strength = max(
                _PROB_EPS,
                min(1.0 - _PROB_EPS, self.strength_calibrator.transform(strength_raw)),
            )
            prob = max(
                _PROB_EPS, min(1.0 - _PROB_EPS, r["type_confidence"] * strength)
            )
            results.append(
                MinedRelation(
                    source_id=r["source_id"],
                    target_id=r["target_id"],
                    level2_sense=r["level2_sense"],
                    level1_type=r["level1_type"],
                    probability=prob,
                    type_confidence=r["type_confidence"],
                    strength=strength,
                    strength_raw=strength_raw,
                    directed=r["directed"],
                    concession_resolved=r["is_concession"],
                    evidence_span=r.get("evidence_span"),
                )
            )
        return results

    def _progress_hook(self, stage: str, total: int, bar: Any = None):
        """A ``run_throttled`` progress callback feeding ``bar`` and ``on_progress``.

        Returns None when neither is set, so the throttle skips the call entirely.
        """
        if bar is None and self.on_progress is None:
            return None
        done = 0
        if self.on_progress is not None:
            self.on_progress(stage, 0, total)

        def tick() -> None:
            nonlocal done
            done += 1
            if bar is not None:
                bar.update()
            if self.on_progress is not None:
                self.on_progress(stage, done, total)

        return tick

    async def _estimate_strengths(
        self,
        atoms: dict[str, Atom],
        interim: list[dict[str, Any] | None],
        edge_indices: list[int],
        *,
        response: str,
    ) -> dict[int, float]:
        """Estimate the raw conditional strength for each edge-producing pair.

        Dispatches on ``self.strength_method``:
          * ``surrogate_logprobs`` -- one Yes/No call per edge, strength read as the
            renormalized ``P("Yes")/(P("Yes")+P("No"))`` from the answer logprobs.
          * ``surrogate_sampled`` -- ``strength_samples`` Yes/No calls per edge,
            strength is the affirm-fraction (backend-agnostic).
          * ``verbalized`` -- one call per edge, parse the verbalized ``[p=0.NN]``.

        The response-grounded strength prompt is used so the strength reflects how
        strongly the response ties B to A.
        """
        strengths: dict[int, float] = {}
        if not edge_indices:
            return strengths

        if self.strength_method == "verbalized":
            outputs = await run_throttled(
                lambda idx: self._verbalized_call(
                    atoms, interim[idx], response=response
                ),
                edge_indices,
                max_concurrency=self.max_concurrency,
                throttle=self.throttle,
                on_progress=self._progress_hook("strength", len(edge_indices)),
            )
            self._record_call_errors("strength_verbalized", outputs)
            for idx, out in zip(edge_indices, outputs):
                strengths[idx] = self._parse_strength_output(out)
            return strengths

        if self.strength_method == "surrogate_logprobs":
            outputs = await run_throttled(
                lambda idx: self._surrogate_call(
                    atoms, interim[idx], logprobs=True, response=response
                ),
                edge_indices,
                max_concurrency=self.max_concurrency,
                throttle=self.throttle,
                on_progress=self._progress_hook("strength", len(edge_indices)),
            )
            self._record_call_errors("strength_surrogate_logprobs", outputs)
            for idx, out in zip(edge_indices, outputs):
                strengths[idx] = self._parse_surrogate_logprobs(out)
            return strengths

        # surrogate_sampled: N Yes/No samples per edge, one flattened fan-out.
        n = max(1, self.strength_samples)
        jobs = [(idx, s) for idx in edge_indices for s in range(n)]
        outputs = await run_throttled(
            lambda job: self._surrogate_call(
                atoms, interim[job[0]], logprobs=False, response=response
            ),
            jobs,
            max_concurrency=self.max_concurrency,
            throttle=self.throttle,
            on_progress=self._progress_hook("strength", len(jobs)),
        )
        self._record_call_errors("strength_surrogate_sampled", outputs)
        per_edge: dict[int, list[str]] = {idx: [] for idx in edge_indices}
        for (idx, _s), out in zip(jobs, outputs):
            per_edge[idx].append(_output_text(out))
        for idx, answers in per_edge.items():
            frac = affirm_fraction(answers)
            strengths[idx] = frac if frac is not None else _UNKNOWN_PROBABILITY
        return strengths

    def _verbalized_call(
        self, atoms: dict[str, Atom], r: dict[str, Any], *, response: str
    ):
        """One verbalized-strength ([p=0.NN]) generation for an edge (grounded)."""
        user_vars = {
            "response": response,
            "atom_a": atoms[r["source_id"]].text,
            "atom_b": atoms[r["target_id"]].text,
            "coupling": r["level1_type"],
        }
        return mfuncs.ainstruct(
            self._strength_prompt,
            context=SimpleContext(),
            backend=self.backend,
            requirements=[
                check(
                    "The output must end with a bracketed probability [p=0.NN].",
                    validation_fn=simple_validate(
                        lambda s: _PROB_RE.search(s) is not None
                    ),
                )
            ],
            user_variables=user_vars,
            strategy=self._strategy,
            return_sampling_results=True,
            model_options=self._model_options(),
        )

    def _surrogate_call(
        self,
        atoms: dict[str, Atom],
        r: dict[str, Any],
        *,
        logprobs: bool,
        response: str,
    ):
        """One Yes/No surrogate-strength generation for an edge (grounded).

        ``logprobs=True`` requests token logprobs (for ``surrogate_logprobs``);
        ``logprobs=False`` is a plain sampled generation (for ``surrogate_sampled``).
        """
        user_vars = {
            "response": response,
            "atom_a": atoms[r["source_id"]].text,
            "atom_b": atoms[r["target_id"]].text,
            "coupling": r["level1_type"],
        }
        return mfuncs.ainstruct(
            self._surrogate_strength_prompt,
            context=SimpleContext(),
            backend=self.backend,
            requirements=[
                check(
                    "The output must begin with Yes or No.",
                    validation_fn=simple_validate(_starts_with_yes_no),
                )
            ],
            user_variables=user_vars,
            strategy=RejectionSamplingStrategy(loop_budget=3),
            return_sampling_results=True,
            model_options={"logprobs": True, "top_logprobs": 5} if logprobs else None,
        )

    def _parse_surrogate_logprobs(self, output: Any) -> float:
        """Read the renormalized surrogate probability from a Yes/No answer."""
        if isinstance(output, Exception) or not getattr(output, "success", False):
            return _UNKNOWN_PROBABILITY
        try:
            lps = extract_logprobs_from_output(output.result)
        except Exception:  # noqa: BLE001
            lps = None
        if lps:
            p = surrogate_probability_from_logprobs(lps)
            if p is not None:
                return p
        # Fallback: no usable logprobs -- read the emitted word. Deliberately NOT a
        # bare 1.0/0.0: this branch is the high-volume path for a reasoning model
        # whose answer token carries no yes/no alternatives, and a hard extreme here
        # zeroes a factor-table cell and makes the whole network unnormalizable. It
        # also over-claims -- reading the word tells us the sign, not that the model
        # was certain.
        text = _output_text(output)
        first = text.strip().split()
        word = first[0].lower() if first else ""
        if word.startswith("yes"):
            return 1.0 - _PROB_EPS
        if word.startswith("no"):
            return _PROB_EPS
        return _UNKNOWN_PROBABILITY

    # -- prompt parsing ------------------------------------------------------

    @staticmethod
    def _normalize_for_match(text: str) -> str:
        """Collapse whitespace and case, for verbatim-span checking."""
        return re.sub(r"\s+", " ", str(text or "")).strip().lower()

    @staticmethod
    def _evidence_span(text: str) -> str | None:
        """The [evidence=...] span from a Prompt A v2 answer, if present.

        Accepts double-quoted, single-quoted and bare forms, since models vary --
        hence the three alternatives, and hence the group scan rather than
        `_last_match_span`, which assumes the value is group 1.
        """
        last = None
        for m in _EVIDENCE_RE.finditer(text):
            value = next((g for g in m.groups() if g is not None), "")
            last = value.strip().strip("\"'")
        if last is not None:
            return last
        m2 = None
        for m2 in _JSON_EVIDENCE_RE.finditer(text):
            pass
        return m2.group(1).strip() if m2 is not None else None

    def _parse_sense_output(
        self, pair: tuple[str, str], output: Any, *, response: str | None = None
    ) -> dict[str, Any] | None:
        """Parse a Prompt A result to a compiled interim relation dict.

        Returns None when the coupling is NONE (no edge) or on any failure (so the
        pair is simply dropped, matching "no relation").
        """
        src, trg = pair
        if isinstance(output, Exception) or not getattr(output, "success", False):
            return None
        try:
            text = str(output.result)
        except Exception:  # noqa: BLE001
            return None

        # Sense (for interpretability) and coupling (drives the model).
        sense_hit = _last_match_span(_SENSE_RE, text) or _last_match_span(
            _JSON_SENSE_RE, text
        )
        coupling_hit = _last_match_span(_COUPLING_RE, text) or _last_match_span(
            _JSON_COUPLING_RE, text
        )
        if coupling_hit is None:
            return None

        coupling_str, coupling_span = coupling_hit
        level1 = coupling_from_string(coupling_str)

        sense = (
            Level2Sense.from_string(sense_hit[0])
            if sense_hit is not None
            else Level2Sense.NONE
        )
        # Reconcile: if the sense implies a different coupling, trust the sense's
        # compiled coupling when the raw coupling is NONE/ambiguous, else keep the
        # explicit coupling (it is the span we measured confidence on).
        #
        # Under "strict" this substitution does not happen. It only ever pushes
        # none -> relation, never the reverse, so it is a one-way ratchet: a model
        # that names a causal sense but answers `coupling=none` -- i.e. "there is a
        # causal flavour here but the response does not assert it" -- has that
        # answer overridden into an edge. It also fires for any coupling string the
        # taxonomy does not recognise, inventing a coupling nobody supplied. And
        # because `_type_confidence` reads the logprobs of the coupling span, the
        # confidence then attached belongs to the DISCARDED answer.
        # In the taxonomy the prompt taught (v1 by default: its prompts say "Contrast,
        # Concession -> contradiction", so reconciling against v2 would discard the very
        # conflicts the prompt asked for).
        compiled_level1, _, spec = compile_sense(sense, None, taxonomy=self.taxonomy)
        if self.reconcile == "ratchet":
            if level1 == LEVEL1_NONE and compiled_level1 != LEVEL1_NONE:
                level1 = compiled_level1
        elif level1 == LEVEL1_NONE and not is_explicit_none(coupling_str):
            # Unrecognised coupling under "strict": record it, then drop.
            self._note_drop("unparseable_coupling")
        if level1 == LEVEL1_NONE:
            return None

        # Admissibility: under a restricted menu, an answer built on a sense the
        # target corpora never label cannot be scored against them and is a
        # guaranteed false positive. Drop it rather than let it reach the MRF.
        if not is_admissible(sense, level1, self.sense_menu):
            self._note_drop("inadmissible_sense")
            return None

        # Evidence: the model must be able to point at the words in the RESPONSE
        # that draw the link, and those words must actually be there. This is the
        # only precision mechanism here that is checkable rather than merely
        # requested -- "be grounded" is an instruction with no verification
        # surface, which is why it did not bite.
        #
        # Checked against the response, never the atoms: atoms are decontextualized
        # rewrites (only ~27% of them occur in the response even after
        # normalization) whereas the response is literal source text, so only a
        # response-quoted span can be verified at all.
        evidence = self._evidence_span(text)
        if self.require_evidence:
            if not evidence or is_explicit_none(evidence):
                self._note_drop("evidence_missing")
                return None
            if response:
                span = self._normalize_for_match(evidence)
                if span and span not in self._normalize_for_match(response):
                    self._note_drop("evidence_not_in_response")
                    return None

        type_conf = self._type_confidence(output.result, text, coupling_span)

        return {
            "source_id": src,
            "target_id": trg,
            "level2_sense": sense.value,
            "level1_type": level1,
            "type_confidence": type_conf,
            "directed": spec.directed,
            "is_concession": spec.is_concession,
            "evidence_span": evidence,
        }

    def _note_drop(self, reason: str) -> None:
        """Tally why a parsed answer was refused, so drops stay attributable.

        Without this, an answer refused on admissibility is indistinguishable in
        `dropped_none` from one the model genuinely called unrelated -- and from a
        failed LLM call.
        """
        self._drop_reasons[reason] = self._drop_reasons.get(reason, 0) + 1

    def _type_confidence(
        self, thunk: ModelOutputThunk, text: str, coupling_span: tuple[int, int]
    ) -> float:
        """Estimate ``P(tau | a_i, a_j)`` for the coupling.

        For the logprobs method, read the geometric-mean token probability over
        the ``[coupling=...]`` value span (the same span the coupling label came
        from). For SIMBA-UQ, read the consensus confidence stored on the thunk.
        Falls back to 0.5 when unavailable.
        """
        if self.nli_method == "simbauq":
            meta = getattr(thunk, "_meta", None) or {}
            conf = meta.get("simba_uq", {}).get("confidence")
            return float(conf) if conf is not None else _UNKNOWN_PROBABILITY

        # logprobs: align to the coupling value span within the token stream.
        try:
            logprobs = extract_logprobs_from_output(thunk)
        except Exception:  # noqa: BLE001
            return _UNKNOWN_PROBABILITY
        if not logprobs:
            return _UNKNOWN_PROBABILITY
        # Re-locate the coupling span in the reconstructed-from-tokens text (token
        # text may differ slightly from str(output)); find the last coupling tag.
        recon, _ = _reconstruct_text_and_spans(logprobs)
        hit = _last_match_span(_COUPLING_RE, recon)
        if hit is None:
            return _UNKNOWN_PROBABILITY
        p = _span_probability(logprobs, hit[1])
        return p if p is not None else _UNKNOWN_PROBABILITY

    def _parse_strength_output(self, output: Any) -> float:
        """Parse a Prompt B result to a conditional strength in [0, 1]."""
        if isinstance(output, Exception) or not getattr(output, "success", False):
            return _UNKNOWN_PROBABILITY
        try:
            text = str(output.result)
        except Exception:  # noqa: BLE001
            return _UNKNOWN_PROBABILITY
        hit = _last_match_span(_PROB_RE, text)
        if hit is None:
            return _UNKNOWN_PROBABILITY
        try:
            val = float(hit[0])
        except ValueError:
            return _UNKNOWN_PROBABILITY
        return max(0.0, min(1.0, val))

    def _model_options(self) -> dict[str, Any] | None:
        """Model options: request logprobs only for the logprobs method."""
        if self.nli_method == "logprobs":
            return {"logprobs": True, "top_logprobs": 5}
        return None

    # -- concession discount + graph building --------------------------------

    def _apply_concession_discount(
        self, atoms: dict[str, Atom], relations: list[MinedRelation]
    ) -> None:
        """Discount resolved-concession conflicts in place (Eq. 2).

        A Concession conflict ``s != t`` that a holding atom ``h`` resolves is
        softened: ``p_eff = p * (1 - lambda*pi_h)``. The conflict factor may be a
        ``contradiction`` OR an ``exclusive`` (the revised deep-dive models the
        AeroParts blame conflict, an exhaustive alternative, as a discounted
        ``exclusive``); both are handled here. We detect a resolving holding
        heuristically: a later atom (id after both endpoints) that shares content
        with the target and reads like an adjudication/holding. When found, the
        relation is flagged and its probability discounted.
        """
        if not relations:
            return
        holding_ids = [aid for aid, a in atoms.items() if _looks_like_holding(a.text)]
        for rel in relations:
            if (
                rel.level1_type not in LEVEL1_CONFLICT_COUPLINGS
                or not rel.concession_resolved
            ):
                # Only Concession-sensed conflicts (contradiction/exclusive) are
                # discountable.
                continue
            resolver = _find_resolving_holding(rel, holding_ids, atoms)
            if resolver is not None:
                rel.resolving_atom_id = resolver
                rel.probability = max(
                    _PROB_EPS, rel.probability * (1.0 - self.concession_discount)
                )
            else:
                # Sense said Concession but no resolver present: it stands as a
                # raw contradiction (not resolved).
                rel.concession_resolved = False

    def _build_fact_graph(
        self,
        atoms: dict[str, Atom],
        relations: list[MinedRelation],
        priors: Mapping[str, float] | None = None,
    ) -> FactGraph:
        """Build a FactGraph from atoms and mined atom_atom relation edges.

        Args:
            atoms: The atoms, keyed by id.
            relations: The mined edge-producing relations.
            priors: Resolved per-atom unary priors; resolved from the miner's own
                configuration when omitted.
        """
        fg = FactGraph()
        from fact_reasoner.fact_graph import Edge, Node

        if priors is None:
            priors = self._resolve_priors(atoms)
        for aid in sorted(atoms, key=_atom_sort_key):
            fg.add_node(
                Node(id=aid, type="atom", probability=self._prior_for(aid, priors))
            )
        for rel in relations:
            fg.add_edge(
                Edge(
                    source=rel.source_id,
                    target=rel.target_id,
                    type=rel.level1_type,
                    probability=rel.probability,
                    link="atom_atom",
                )
            )
        return fg


# ----------------------------------------------------------------------------
# Holding / resolution heuristics for the concession discount.
# ----------------------------------------------------------------------------

_HOLDING_CUES = (
    "held",
    "holding",
    "ruled",
    "ruling",
    "concluded",
    "found that",
    "tribunal",
    "court",
    "ultimately",
    "determined",
    "adjudicated",
    "resolved",
    "settled",
)


def _looks_like_holding(text: str) -> bool:
    """Heuristic: does this atom read like an adjudicating holding/conclusion?"""
    low = (text or "").lower()
    return any(cue in low for cue in _HOLDING_CUES)


def _find_resolving_holding(
    rel: MinedRelation, holding_ids: list[str], atoms: dict[str, Atom]
) -> str | None:
    """Find a holding atom that plausibly resolves ``rel``'s tension.

    A resolver is a holding-like atom that (a) is not one of the relation's own
    endpoints and (b) shares content with either endpoint. Returns its id or None.
    """
    endpoints = {rel.source_id, rel.target_id}
    endpoint_tokens = _cp._content_tokens(
        atoms[rel.source_id].text + " " + atoms[rel.target_id].text
    )
    best = None
    best_overlap = 0
    for hid in holding_ids:
        if hid in endpoints:
            continue
        overlap = len(_cp._content_tokens(atoms[hid].text) & endpoint_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best = hid
    return best if best_overlap > 0 else None
