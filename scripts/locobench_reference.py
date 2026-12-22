"""Reference results of the LoCoBench paper (Section 6): one benchmark-centred table and \\rf macros.

Every system is scored on the same rung pairs of the released ladders:

* single-response scores (surface cues, single-response judges, LCS) are compared on the two rungs
  with the relative tie rule of ``arr_slot3_eval`` (|a - b| <= REL_TIE * max(|a|, |b|));
* pairwise judges are read from their own preference over both presentation orders (net vote).

Systems
-------
Surface cues (no relations; computed here from the text and the claim labels):
  ``length``     word count (longer = higher);
  ``sentences``  sentence count;
  ``phrases3``   minus the count of the three conflict phrases "cannot be squared", "cannot both",
                 "rules out" (fewer = higher);
  ``markers``    the full connective lexicon of ``arr_slot3_eval`` (inferential minus
                 incompatibility markers), written after the data were seen;
  ``precision``  stance-aware factual precision (share of asserted claims that are true);
    ``comp``       the shortcut composite: precision, then the short marker count (the first cue
                 that differs decides);
  ``compplus``   the post-hoc composite: precision, then ``markers``, then ``length``.
Response-level NLI (optional): ``nli`` is read from results/.../nli_response/scores.json when it
  exists (mean over ordered sentence pairs of P(entail) - P(contradict)); otherwise the row is
  reported as not run.
Judges (GPT-6, cached): G-Eval and a direct 1-5 rating seeing the response only (5 runs, mean);
  a 1-5 rating given the claims with their truth values (3 runs, mean); a pairwise judge with and
  without the truth values (both orders).
LCS: on the gold graphs (a sanity check: admission requires ordered gold graphs) and on graphs
  mined by GPT-6 and gpt-oss-120b (graph-level), read at the verdict world.

Hard subset: Increase pairs on which neither composite rises.
Intervals: 95% bootstrap over clusters of families sharing an exact question (2,000 resamples).

    .venv/bin/python scripts/locobench_reference.py all
    .venv/bin/python scripts/locobench_reference.py check
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_slot3_eval as E  # noqa: E402

E.DATA = os.path.join(REPO, "data", "locobench-slot3-test")
E.ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
FAIR = os.path.join(E.ROOT, "fair_judges")
NLI = os.path.join(E.ROOT, "nli_response", "scores.json")
PAPER = os.path.join(REPO, "docs", "arr2027", "locobench")
MACROS = os.path.join(PAPER, "numbers_ref.tex")
TABLE = os.path.join(PAPER, "examples", "ref_main.tex")
JSON_OUT = os.path.join(E.ROOT, "reference.json")

INC, INV = E.INCREASE, E.INVARIANCE
PHRASES3 = ("cannot be squared", "cannot both", "rules out")
N_BOOT = 2000


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def phrase_count(text, phrases):
    t = " " + text.lower() + " "
    return sum(len(re.findall(r"\b" + re.escape(p) + r"\b", t)) for p in phrases)


def read_jsonl(path):
    """Rows of a JSONL file; a partly written last line (a run still appending) is skipped."""
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def pair_keys(ladders):
    for lad in ladders:
        for i, j in itertools.combinations(range(3), 2):
            yield lad, i, j


def decide_single(value, ladders, sd=None):
    """Outcome of a single-response score on every rung pair: 'r' rise, 'f' fall, 't' tie.

    ``sd`` (item -> run-to-run s.d.) widens the tie band on Invariance pairs only (the usage
    protocol: a pair is kept if the score moves by no more than its own noise); an Increase pair
    still needs a strict rise."""
    out = {}
    for lad, i, j in pair_keys(ladders):
        ids = lad["item_ids"]
        a, b = value(ids[i]), value(ids[j])
        if a is None or b is None:
            continue
        if sd is not None and lad["type"] in INV and not isinstance(a, tuple):
            band = max(sd.get(ids[i], 0.0), sd.get(ids[j], 0.0)) + E._thr(a, b, E.REL_TIE, True)
            out[(lad["ladder_id"], i, j)] = "t" if abs(b - a) <= band else (
                "r" if b > a else "f")
            continue
        if isinstance(a, tuple):  # lexicographic composite: the first differing cue decides
            o = "t"
            for x, y in zip(a, b):
                t = E._thr(x, y, E.REL_TIE, True)
                if y - x > t:
                    o = "r"
                    break
                if x - y > t:
                    o = "f"
                    break
        else:
            t = E._thr(a, b, E.REL_TIE, True)
            o = "r" if b - a > t else "f" if a - b > t else "t"
        out[(lad["ladder_id"], i, j)] = o
    return out


def judge_means(name):
    rows = E.load_baselines().get(name, {})
    return {k: v["score"] for k, v in rows.items()}, {
        k: float((v.get("diagnostics") or {}).get("sd") or 0.0) for k, v in rows.items()}


def fair_absolute(path):
    """Mean and s.d. of the ratings per response over its runs (a later ok row for the same
    (response, run) key replaces an earlier one)."""
    rating = {}
    if os.path.exists(path):
        for r in read_jsonl(path):
            if r.get("ok"):
                rating[tuple(r["key"])] = r["rating"]
    by = defaultdict(list)
    for (iid, _run), v in rating.items():
        by[iid].append(v)
    return ({k: st.mean(v) for k, v in by.items()},
            {k: (st.pstdev(v) if len(v) > 1 else 0.0) for k, v in by.items()})


def fair_pairwise(path, ladders, net=False):
    """Net vote over both presentation orders: 'r' if it favours the later rung, 'f' the earlier,
    't' if the two answers cancel or are both '='. With ``net``, also the net vote per pair
    (-2..2), the pairwise analogue of a score difference."""
    answer = {}  # (lid, i, j, order) -> +1 / 0 / -1; a later ok row for the same key wins
    if os.path.exists(path):
        for r in read_jsonl(path):
            if not r.get("ok"):
                continue
            lid, i, j, order = r["key"]
            later = "B" if order == "ij" else "A"
            answer[(lid, i, j, order)] = (0 if r["choice"] == "=" else
                                          (1 if r["choice"] == later else -1))
    votes, seen = defaultdict(int), defaultdict(int)
    for (lid, i, j, _o), v in answer.items():
        votes[(lid, i, j)] += v
        seen[(lid, i, j)] += 1
    out = {}
    for lad, i, j in pair_keys(ladders):
        k = (lad["ladder_id"], i, j)
        if seen.get(k) == 2:
            out[k] = "r" if votes[k] > 0 else "f" if votes[k] < 0 else "t"
    if net:
        return out, {k: votes[k] for k in out}
    return out


def clusters(items, fams):
    """Families grouped by exact question (meta.framing): the bootstrap unit."""
    q = {}
    for it in items.values():
        q.setdefault(it["expected"]["family_id"], it["meta"].get("framing", ""))
    groups = defaultdict(list)
    for f, text in q.items():
        groups[text.strip()].append(f)
    fam2c = {}
    for c, (_t, fs) in enumerate(sorted(groups.items(), key=lambda kv: sorted(kv[1]))):
        for f in fs:
            fam2c[f] = c
    dups = [sorted(fs) for fs in groups.values() if len(fs) > 1]
    return fam2c, sorted(dups)


# ---------------------------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------------------------

def lcs_item(item, rels):
    """Lambda and LCS at the verdict world (flat priors): ``E.score_item`` without its slow
    mean-marginal readout, with the keys ``E.dominance_rows`` reads."""
    atoms = sorted(item["atoms"], key=lambda a: a["pos"])
    n = len(atoms)
    xv = np.array([1 if a["factual"] else 0 for a in atoms])
    tup = [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
           for r in rels]
    lam = E.A.confirmation(np.full(n, 0.5), tup, xv)
    return {"lambda": lam, "lcs": E.A.lcs_flat(lam, n), "graph": tup, "xv": xv, "n": n}


#: The coherence paper's baselines (results/.../baselines and arr_slot3_eval), under the names its
#: Table 15 uses: key -> (name in eval.json / the baseline files, label, what it reads).
SHARED_CUES = {
    "claims": ("control_claim_count", "claim count", "claims"),
    "length": ("control_length", "response length", "text"),
    "markers": ("control_markers", "marker count", "text"),
    "markersfull": ("control_markers_full", r"marker count, full lexicon$^{\dagger}$", "text"),
    "precision": ("control_precision", "factual precision", "claims, truth, stances"),
    "discrc": ("discourse_rc", "RC proxy", "text"),
    "disceg": ("discourse_entity_graph", "entity proxy", "text"),
    "nlicontra": ("nli_contradiction", "NLI contradiction, claims", "claims"),
    "roscoe": ("roscoe_sc", "ROSCOE SC, claims", "claims"),
}
#: The coherence paper's single-response judges (baselines/judge__*.jsonl, five runs each).
SHARED_JUDGES = {
    "geval": ("judge_geval@gpt-6-sol", "G-Eval/text, GPT-6 (5)", "text"),
    "gevaloss": ("judge_geval@gpt-oss-120b", "G-Eval/text, gpt-oss (5w)", "text"),
    "direct": ("judge_direct@gpt-6-sol", "Direct/text, GPT-6 (5)", "text"),
    "directoss": ("judge_direct@gpt-oss-120b", "Direct/text, gpt-oss (5w)", "text"),
}
#: Graph arms, as in the coherence paper: key -> (arm directory, label).
LCS_ARMS = {
    "lcsgold": ("gold", "gold graphs (sanity check)"),
    "lcsgpt": ("graph_gpt6", "graph miner, GPT-6"),
    "lcsoss": ("graph_gptoss", "graph miner, gpt-oss-120b"),
    "lcspaiross": ("pair_gptoss", "pair miner, gpt-oss-120b"),
    "lcspairllama": ("pair_llama", "pair miner, Llama-3.3-70B"),
}
#: The judge sweep (Phase C): results/.../sweep/<protocol>__<tag>.jsonl in the fair-judge format.
SWEEP = os.path.join(E.ROOT, "sweep")
SWEEP_PROTOCOLS = ("direct", "absverd", "pairverd")
#: Protocols added after the first sweep: G-Eval and the pairwise judge without the truth values.
SWEEP_EXTRA = ("geval", "pair")
SWEEP_PAIRWISE = ("pairverd", "pair")


def build_systems(items, ladders):
    base = E.load_baselines()
    base["control_markers"] = {i: {"score": E.marker_score(it["response"])}
                               for i, it in items.items()}
    base["control_markers_full"] = {
        i: {"score": E.marker_score(it["response"], E.MARKERS_INF_FULL, E.MARKERS_INC_FULL)}
        for i, it in items.items()}
    base["control_precision"] = {i: {"score": E.precision_score(it)} for i, it in items.items()}
    val = {k: {i: r["score"] for i, r in base.get(name, {}).items()}
           for k, (name, _l, _s) in {**SHARED_CUES, **SHARED_JUDGES}.items()}

    S, meta, values = {}, {}, {}

    def add(key, label, outcomes, group, sees, note="", value=None):
        S[key] = outcomes
        meta[key] = {"label": label, "group": group, "sees": sees, "note": note}
        if value is not None:
            values[key] = value

    for k, (_n, label, sees) in SHARED_CUES.items():
        v = val[k]
        add(k, label, decide_single(v.get, ladders), "cue", sees, value=v)
    prec, mk, mkf, ln = val["precision"], val["markers"], val["markersfull"], val["length"]
    add("comp", "shortcut composite", decide_single(lambda i: (prec[i], mk[i]), ladders), "cue",
        "claims, truth, stances")
    add("compplus", r"post-hoc composite$^{\dagger}$",
        decide_single(lambda i: (prec[i], mkf[i], ln[i]), ladders), "cue",
        "claims, truth, stances")
    nli = json.load(open(NLI)) if os.path.exists(NLI) else None
    add("nli", "NLI, response sentences",
        decide_single(lambda i: nli.get(i) if nli else None, ladders), "cue", "text",
        note="" if nli else "not run", value=nli)

    sd = {}
    for k, (name, label, sees) in SHARED_JUDGES.items():
        mean, sd[k] = judge_means(name)
        add(k, label, decide_single(mean.get, ladders), "judge", sees, value=mean)
    mean, sd["absverd"] = fair_absolute(os.path.join(FAIR, "absolute__gpt-6-sol.jsonl"))
    add("absverd", "Truth-aware, GPT-6 (3)", decide_single(mean.get, ladders), "judge", "text, truth",
        value=mean)
    for k, f, sees in (("pair", "pairwise__gpt-6-sol.jsonl", "two texts"),
                       ("pairverd", "pairwise_verdicts__gpt-6-sol.jsonl", "two texts, truth")):
        out, net = fair_pairwise(os.path.join(FAIR, f), ladders, net=True)
        add(k, "Pairwise/" + ("truth" if k == "pairverd" else "text") + ", GPT-6", out, "judge", sees, value=net)

    arms = {"gold": {iid: E.gold_relations(it) for iid, it in items.items()}}
    for _k, (arm, _l) in LCS_ARMS.items():
        if arm != "gold":
            arms[arm] = E.mined_relations(arm)
    arms["graph_llama"] = E.mined_relations("graph_llama")
    scores = {arm: {iid: lcs_item(items[iid], rels) for iid, rels in g.items()
                    if iid in items} for arm, g in arms.items()}
    for k, (arm, label) in LCS_ARMS.items():
        sc = scores[arm]
        v = {i: x["lcs"] for i, x in sc.items()}
        add(k, label, decide_single(v.get, ladders), "lcs",
            "gold, truth" if arm == "gold" else "text, truth", value=v)
    # Additional graph miner; coverage may grow beyond the original 48-family snapshot.
    sc = scores["graph_llama"]
    v = {i: x["lcs"] for i, x in sc.items()}
    add("lcsllama", "graph miner, Llama-3.3-70B",
        decide_single(v.get, ladders), "subset", "text, truth", value=v)

    # The judge sweep's GPT-6 anchor reuses the companion paper's GPT-6 runs, first run only, so
    # that it matches the frontier judges' single run (the main table keeps the run means).
    rows0 = E.load_baselines().get("judge_direct@gpt-6-sol", {})
    first = {i: ((r.get("diagnostics") or {}).get("ratings") or [None])[0] for i, r in rows0.items()}
    first = {i: v for i, v in first.items() if v is not None}
    add("sw:direct:gpt-6-sol", "gpt-6-sol", decide_single(first.get, ladders), "sweep", "text",
        value=first)
    first = {}
    for r in read_jsonl(os.path.join(FAIR, "absolute__gpt-6-sol.jsonl")):
        if r.get("ok"):
            first.setdefault(r["key"][0], {})[r["key"][1]] = r["rating"]
    first = {i: v[min(v)] for i, v in first.items()}
    add("sw:absverd:gpt-6-sol", "gpt-6-sol", decide_single(first.get, ladders), "sweep",
        "text, truth", value=first)
    rows0 = E.load_baselines().get("judge_geval@gpt-6-sol", {})
    first = {i: ((r.get("diagnostics") or {}).get("ratings") or [None])[0] for i, r in rows0.items()}
    first = {i: v for i, v in first.items() if v is not None}
    add("sw:geval:gpt-6-sol", "gpt-6-sol", decide_single(first.get, ladders), "sweep", "text",
        value=first)
    for proto in SWEEP_PAIRWISE:
        S[f"sw:{proto}:gpt-6-sol"], meta[f"sw:{proto}:gpt-6-sol"] = S[proto], {
            **meta[proto], "group": "sweep"}
        values[f"sw:{proto}:gpt-6-sol"] = values[proto]

    # The judge sweep, if run: one row per (protocol, model tag).
    for path in sorted(glob.glob(os.path.join(SWEEP, "*.jsonl"))):
        proto, tag = os.path.basename(path)[:-6].split("__", 1)
        if proto not in SWEEP_PROTOCOLS + SWEEP_EXTRA:
            continue
        key = f"sw:{proto}:{tag}"
        if proto in SWEEP_PAIRWISE:
            out, net = fair_pairwise(path, ladders, net=True)
            add(key, tag, out, "sweep", "two texts, truth" if proto == "pairverd" else "two texts",
                value=net)
        else:
            mean, sd[key] = fair_absolute(path)
            add(key, tag, decide_single(mean.get, ladders), "sweep",
                "text, truth" if proto == "absverd" else "text", value=mean)
    return S, meta, scores, sd, values


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------

def rates(out, ladders, hard=None, fams=None):
    """Per-type rise / fall / kept shares, joint ladder pass rate, hard-subset rise rate."""
    c = defaultdict(Counter)
    joint = [0, 0]
    for lad in ladders:
        if fams is not None and lad["family_id"] not in fams:
            continue
        ks = [(lad["ladder_id"], i, j) for i, j in itertools.combinations(range(3), 2)]
        os_ = [out.get(k) for k in ks]
        for k, o in zip(ks, os_):
            if o is None:
                continue
            for g in (lad["type"], "inc" if lad["type"] in INC else "inv"):
                c[g][o] += 1
                c[g]["n"] += 1
            if hard is not None and k in hard:
                c["hard"][o] += 1
                c["hard"]["n"] += 1
        if lad["type"] in INC and all(o is not None for o in os_):
            joint[0] += all(o == "r" for o in os_)
            joint[1] += 1
    pct = lambda a, n: 100.0 * a / n if n else float("nan")  # noqa: E731
    r = {}
    for g in INC + ("inc", "hard"):
        r[f"{g}_rise"] = pct(c[g]["r"], c[g]["n"])
        r[f"{g}_fall"] = pct(c[g]["f"], c[g]["n"])
        r[f"{g}_tie"] = pct(c[g]["t"], c[g]["n"])
        r[f"{g}_n"] = c[g]["n"]
    for g in INV + ("inv",):
        r[f"{g}_kept"] = pct(c[g]["t"], c[g]["n"])
        r[f"{g}_n"] = c[g]["n"]
    r["inc_half"] = pct(c["inc"]["r"] + 0.5 * c["inc"]["t"], c["inc"]["n"])
    r["joint"] = pct(*joint)
    r["joint_n"] = joint[1]
    return r


class Boot:
    """Cluster bootstrap: resampled family multiplicities, drawn once and shared by every stat."""

    def __init__(self, fam2c, seed=0):
        rng = np.random.default_rng(seed)
        self.fams = sorted(fam2c)
        self.fidx = {f: n for n, f in enumerate(self.fams)}
        cl = defaultdict(list)
        for f, c in fam2c.items():
            cl[c].append(self.fidx[f])
        cids = sorted(cl)
        self.W = np.zeros((N_BOOT, len(self.fams)))
        for b in range(N_BOOT):
            for c, m in Counter(rng.choice(cids, size=len(cids), replace=True)).items():
                self.W[b, cl[c]] += m

    def share(self, ladders, ok):
        """Point value and 95% interval of the pair-weighted mean of ``ok`` (x100)."""
        fi, v = [], []
        for lad in ladders:
            for i, j in itertools.combinations(range(3), 2):
                x = ok(lad, (lad["ladder_id"], i, j))
                if x is not None:
                    fi.append(self.fidx[lad["family_id"]])
                    v.append(float(x))
        if not v:
            return float("nan"), float("nan"), float("nan")
        fi, v = np.array(fi), np.array(v)
        num, den = np.zeros(len(self.fams)), np.zeros(len(self.fams))
        np.add.at(num, fi, v)
        np.add.at(den, fi, 1.0)
        bn, bd = self.W @ num, self.W @ den
        bs = 100.0 * bn[bd > 0] / bd[bd > 0]
        return (float(100.0 * num.sum() / den.sum()), float(np.percentile(bs, 2.5)),
                float(np.percentile(bs, 97.5)))


#: Cue-reliance contrasts (paper App. G, "Surface cues"): within one ladder type, Increase pairs
#: are split by how a surface cue moves; the contrast is rise(cell a) - rise(cell b).
#: CONFLICT has no contrast: every increase there shortens the response and drops a marker.
#: Strata are the rung step crossed with the direction of the other cue (``adjust``), because on
#: SIGN length and marker count move together.
CUE_CONTRASTS = (
    ("chainmark", "CHAIN", "markers", {"r"}, {"t", "f"}, "length"),   # link carries a marker
    ("signlen", "SIGN", "length", {"r"}, {"t", "f"}, "markers"),      # edit lengthens
    ("signmark", "SIGN", "markers", {"f"}, {"r", "t"}, "length"),     # marker count falls
)
CUE_TAGS = {"chainmark": "ChainMark", "signlen": "SignLen", "signmark": "SignMark"}
#: Systems whose cue reliance the appendix table lists (the cue baselines and composites are
#: left out: they define the cells). Sweep judges are summarized per protocol group.
CUE_SYSTEMS = ("discrc", "nli", "geval", "gevaloss", "direct", "directoss", "absverd", "pair",
               "pairverd", "lcsgpt", "lcsoss", "lcspaiross", "lcspairllama")
CUE_GROUPS = (("Single", ("geval", "direct", "absverd"), "judges of one response"),
              ("Pair", ("pair",), "pairwise, from the text"),
              ("PairVerd", ("pairverd",), "pairwise, given the truth values"))
CUE_TABLE = os.path.join(PAPER, "examples", "ref_cues.tex")
#: Per-system cue contrasts for the appendix forest plot (scripts/locobench_cue_figure.py).
CUE_JSON = os.path.join(PAPER, "reference_cues.json")


def cue_reliance(boot, S, ladders, keys):
    """Per system and contrast: rise rate in each cue cell and their difference, pooled over the
    strata (rung step x direction of the other cue) with Mantel-Haenszel weights
    n_a n_b / (n_a + n_b), so the contrast compares pairs of the same type and step on which the
    other cue moves the same way. Intervals: the shared cluster bootstrap."""
    fam = {l["ladder_id"]: boot.fidx[l["family_id"]] for l in ladders}
    lt = {l["ladder_id"]: l["type"] for l in ladders}
    nf = len(boot.fams)
    out = {}
    for name, typ, cue, cell_a, cell_b, adj in CUE_CONTRASTS:
        pairs = [k for k in S[cue] if lt[k[0]] == typ]
        for sk in keys:
            o = S.get(sk)
            if not o:
                continue
            tot = {"a": [0, 0], "b": [0, 0]}
            num_pt = den_pt = 0.0
            bnum = np.zeros(boot.W.shape[0])
            bden = np.zeros(boot.W.shape[0])
            for step, ao in itertools.product(((0, 1), (0, 2), (1, 2)), "rtf"):
                vec = {}
                for c, cells in (("a", cell_a), ("b", cell_b)):
                    a, n = np.zeros(nf), np.zeros(nf)
                    for k in pairs:
                        if (k[1:] == step and S[adj][k] == ao and S[cue][k] in cells
                                and k in o):
                            a[fam[k[0]]] += o[k] == "r"
                            n[fam[k[0]]] += 1
                    vec[c] = (a, n)
                    tot[c][0] += a.sum()
                    tot[c][1] += n.sum()
                (aa, na), (ab, nb) = vec["a"], vec["b"]
                if na.sum() and nb.sum():
                    w = na.sum() * nb.sum() / (na.sum() + nb.sum())
                    num_pt += w * (aa.sum() / na.sum() - ab.sum() / nb.sum())
                    den_pt += w
                    Na, Nb = boot.W @ na, boot.W @ nb
                    ok = (Na > 0) & (Nb > 0)
                    wb = np.where(ok, Na * Nb / np.where(ok, Na + Nb, 1), 0.0)
                    diff = np.where(ok, (boot.W @ aa) / np.where(ok, Na, 1)
                                    - (boot.W @ ab) / np.where(ok, Nb, 1), 0.0)
                    bnum += wb * diff
                    bden += wb
            pct = lambda x: 100.0 * x[0] / x[1] if x[1] else float("nan")  # noqa: E731
            bs = 100.0 * bnum[bden > 0] / bden[bden > 0]
            out[(name, sk)] = {
                "a": pct(tot["a"]), "b": pct(tot["b"]), "na": tot["a"][1], "nb": tot["b"][1],
                "d": 100.0 * num_pt / den_pt if den_pt else float("nan"),
                "lo": float(np.percentile(bs, 2.5)) if len(bs) else float("nan"),
                "hi": float(np.percentile(bs, 97.5)) if len(bs) else float("nan")}
    return out


def sep_deltas(value, ladders, pairwise=False):
    """(family, score change) of every decided Increase and Invariance pair, as ``separation``
    uses them."""
    inc, inv = [], []
    for lad, i, j in pair_keys(ladders):
        if pairwise:
            d = value.get((lad["ladder_id"], i, j))
        else:
            a, b = value.get(lad["item_ids"][i]), value.get(lad["item_ids"][j])
            d = None if a is None or b is None else (
                0.0 if abs(b - a) <= E._thr(a, b, E.REL_TIE, True) else b - a)
        if d is not None:
            (inc if lad["type"] in INC else inv).append((lad["family_id"], float(d)))
    return inc, inv


def boot_separation(boot, value, ladders, pairwise=False):
    """Separation (x100) with a 95% cluster-bootstrap interval. The pair-of-pairs statistic is
    aggregated to a family-by-family matrix, so each resample is a weighted quadratic form."""
    inc, inv = sep_deltas(value, ladders, pairwise)
    if not inc or not inv:
        return float("nan"), float("nan"), float("nan")
    fi = np.array([boot.fidx[f] for f, _ in inc])
    fj = np.array([boot.fidx[f] for f, _ in inv])
    di = np.array([d for _, d in inc])[:, None]
    dj = np.abs(np.array([d for _, d in inv]))[None, :]
    s = (di > dj) + 0.5 * (di == dj)
    nf = len(boot.fams)
    A = np.zeros((len(inc), nf)); A[np.arange(len(inc)), fi] = 1.0
    B = np.zeros((len(inv), nf)); B[np.arange(len(inv)), fj] = 1.0
    F = A.T @ s @ B
    n_inc, n_inv = A.sum(0), B.sum(0)
    W = boot.W
    num = ((W @ F) * W).sum(1)
    den = (W @ n_inc) * (W @ n_inv)
    bs = 100.0 * num[den > 0] / den[den > 0]
    point = 100.0 * F.sum() / (n_inc.sum() * n_inv.sum())
    return float(point), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def inv_kept_ok(out):
    def ok(lad, k):
        if lad["type"] not in INV or k not in out:
            return None
        return out[k] == "t"
    return ok


def inc_rise(out, hard=None):
    def ok(lad, k):
        if lad["type"] not in INC or k not in out or (hard is not None and k not in hard):
            return None
        return out[k] == "r"
    return ok


def joint_pass(out):
    """Joint ladder pass as a per-pair statistic for ``Boot.share``: each increasing ladder
    whose three pairs are all decided contributes once (on its (0, 1) pair), 1 if all three rise.
    Matches ``rates(...)["joint"]``."""
    def ok(lad, k):
        if lad["type"] not in INC or k[1:] != (0, 1):
            return None
        os_ = [out.get((lad["ladder_id"], i, j)) for i, j in itertools.combinations(range(3), 2)]
        if any(o is None for o in os_):
            return None
        return all(o == "r" for o in os_)
    return ok


def separation(value, ladders, pairwise=False):
    """Probability that a random Increase pair moves up by more than a random Invariance pair
    moves at all, ties counted as half: P(d_inc > |d_inv|) + P(d_inc = |d_inv|) / 2.

    ``value`` maps a response to its score, or, with ``pairwise``, a rung pair to the judge's net
    vote over both orders. This ranks differences, not scores: nonlinear monotone transforms
    can change it. Positive rescaling preserves it, including the relative tie rule. A shift
    preserves the unthresholded statistic but can alter the relative tie threshold. Differences
    within that rule count as 0; a constant gets 1/2. No additional noise band is used."""
    inc, inv = sep_deltas(value, ladders, pairwise)
    inc, inv = [d for _, d in inc], [d for _, d in inv]
    if not inc or not inv:
        return float("nan")
    inc, inv = np.array(inc), np.sort(np.abs(np.array(inv)))
    below = np.searchsorted(inv, inc, side="left")
    equal = np.searchsorted(inv, inc, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(inc) * len(inv)))


def order_crossings(items, ladders):
    """Coupled gold relations of the ORDER ladders' first rungs, and how many join claims in
    different paragraphs (a claim is placed in the paragraph sharing most of its content words)."""
    def words(t):
        return {w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 3}
    total = cross = 0
    for lad in ladders:
        if lad["type"] != "ORDER":
            continue
        it = items[lad["item_ids"][0]]
        paras = [words(p) for p in it["response"].split("\n\n") if p.strip()]
        where = {}
        for a in it["atoms"]:
            aw = words(a["text"])
            where[a["id"]] = max(range(len(paras)), key=lambda k: len(aw & paras[k]))
        for r in it["relations"]:
            if r.get("level1_coupling") in (None, "none"):
                continue
            total += 1
            cross += where[r["source_id"]] != where[r["target_id"]]
    return total, cross


def world_ladders(items, ladders):
    """Increasing ladders whose edited slots join only world-verifiable claims (not claims
    whose truth is stipulated by a hypothetical scenario)."""
    keep = set()
    for lad in ladders:
        if lad["type"] not in INC:
            continue
        asg = [items[iid]["expected"].get("assignment") or {} for iid in lad["item_ids"]]
        edited = {k for k in set().union(*asg) if len({a.get(k) for a in asg}) > 1}
        ends = set()
        for iid in lad["item_ids"]:
            for r in items[iid]["relations"]:
                if r.get("slot_id") in edited:
                    ends.add((iid, r["source_id"]))
                    ends.add((iid, r["target_id"]))
        ver = {(iid, a["id"]): a.get("verifiable", "world") for iid in lad["item_ids"]
               for a in items[iid]["atoms"]}
        if ends and all(ver.get(e) == "world" for e in ends):
            keep.add(lad["ladder_id"])
    return keep


def inv_kept(out):
    def ok(lad, k):
        if lad["type"] not in INV or k not in out:
            return None
        return out[k] == "t"
    return ok


def paired_diff(a, b, ladders, hard=None):
    """ok(lad, k) for the paired difference a - b on the Increase pairs both systems decide."""
    def ok(lad, k):
        if lad["type"] not in INC or k not in a or k not in b:
            return None
        if hard is not None and k not in hard:
            return None
        return (a[k] == "r") - (b[k] == "r")
    return ok


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------

def sfmt(x):
    """Signed integer points for the cue analysis, with no '-0'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return "0" if round(x) == 0 else f"{x:.0f}"


def fmt(x, nd=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def compute():
    items, fams, ladders = E.load()
    fam2c, dups = clusters(items, fams)
    S, meta, scores, sd, values = build_systems(items, ladders)
    hard = {k for k, o in S["comp"].items() if o != "r"
            and S["compplus"].get(k) != "r"
            and k[0] in {l["ladder_id"] for l in ladders if l["type"] in INC}}
    lad_type = {l["ladder_id"]: l["type"] for l in ladders}
    R = {k: rates(v, ladders, hard) for k, v in S.items()}
    # Separation (relative ties, no extra noise band) and world-verifiable edited slots.
    for k in S:
        if k in values and values[k]:
            R[k]["sep"] = 100.0 * separation(values[k], ladders,
                                             pairwise=k in ("pair", "pairverd")
                                             or k.split(":")[1:2] in (["pairverd"], ["pair"]))
        else:
            R[k]["sep"] = float("nan")
    world = world_ladders(items, ladders)
    wl = [l for l in ladders if l["ladder_id"] in world]
    for k, v in S.items():
        w = rates(v, wl, hard)
        R[k]["world_inc"], R[k]["world_n"] = w["inc_rise"], w["inc_n"]

    # Coverage: pairs each system decides, against the full set.
    full_inc = sum(1 for l, i, j in pair_keys(ladders) if l["type"] in INC)
    full_inv = sum(1 for l, i, j in pair_keys(ladders) if l["type"] in INV)
    cov = {k: (R[k]["inc_n"], R[k]["inv_n"]) for k in S}

    # Intervals for the headline rates and paired differences.
    boot = Boot(fam2c)
    ci = {}
    for k in [k for k in S if meta[k]["group"] != "subset"]:
        if not S[k] or meta[k]["group"] == "cue" and k not in ("comp", "compplus", "nli"):
            continue
        ci[f"{k}_inc"] = boot.share(ladders, inc_rise(S[k]))[1:]
        ci[f"{k}_hard"] = boot.share(ladders, inc_rise(S[k], hard))[1:]
    # Intervals for every panel of the reference figure.
    fig_ci = {}
    for k in [k for _h, ks in MAIN_GROUPS for k in ks] + [k for k in S if k.startswith("sw:")]:
        if True:
            if not S.get(k):
                continue
            pw = k in ("pair", "pairverd") or k.split(":")[1:2] in (["pairverd"], ["pair"])
            fig_ci[k] = {
                "inc": boot.share(ladders, inc_rise(S[k])),
                "inv": boot.share(ladders, inv_kept_ok(S[k])),
                "hard": boot.share(ladders, inc_rise(S[k], hard)),
                "joint": boot.share(ladders, joint_pass(S[k])),
                "sep": (boot_separation(boot, values[k], ladders, pairwise=pw)
                        if values.get(k) else (float("nan"),) * 3),
            }
    diffs = {}
    for name, a, b in (("lcsgpt_comp", "lcsgpt", "comp"),
                       ("lcsgpt_pairverd", "lcsgpt", "pairverd"),
                       ("lcsgpt_absverd", "lcsgpt", "absverd")):
        for sub, h in (("all", None), ("hard", hard)):
            diffs[f"{name}_{sub}"] = boot.share(ladders, paired_diff(S[a], S[b], ladders, h))

    # Dominance split per miner, and the split of GPT-6's misses.
    dom = {}
    for arm in ("graph_gpt6", "graph_gptoss", "pair_gptoss", "pair_llama"):
        rows = E.dominance_rows(ladders, scores[arm])
        dom[arm] = Counter(r["kind"] for r in rows)
        dom[arm + "_miss"] = Counter(r["kind"] for r in rows if not r["rises"])

    # Noise-calibrated invariance: judges within their seed s.d.; LCS within tau on its scale.
    noise = {}
    for key in ("geval", "direct"):
        rows = E.load_baselines().get({"geval": "judge_geval@gpt-6-sol",
                                       "direct": "judge_direct@gpt-6-sol"}[key], {})
        ok, n = E.judge_tol_invariance(ladders, rows)
        noise[key] = 100.0 * ok / n if n else float("nan")
    # The same band for the truth-aware rater, and the floor a uniformly random 1-5 rater
    # averaged over k runs reaches under it (the band is a single run's spread, so a pure-noise
    # rater keeps most pairs: the band is reported as a sensitivity analysis only).
    mean, sdv = fair_absolute(os.path.join(FAIR, "absolute__gpt-6-sol.jsonl"))
    noise["absverd"] = rates(decide_single(mean.get, ladders, sdv), ladders)["inv_kept"]
    rng = np.random.default_rng(0)
    for k in (3, 5):
        r = rng.integers(1, 6, size=(200_000, 2, k))
        m, sd_ = r.mean(-1), r.std(-1)
        noise[f"random{k}"] = 100.0 * float(np.mean(np.abs(m[:, 0] - m[:, 1])
                                                    <= sd_.max(-1) + 1e-12))
    # SIGN ladders whose falsehood is retracted elsewhere: their asserted world is the verdict
    # world on the edited relation, so the declared order holds there too.
    n_ret = 0
    for lad in ladders:
        if lad["type"] != "SIGN":
            continue
        vals = []
        for iid in lad["item_ids"]:
            it = items[iid]
            atoms = sorted(it["atoms"], key=lambda a: a["pos"])
            xa = np.array([E.asserted_value(a) for a in atoms])
            tup = [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
                   for r in E.gold_relations(it)]
            vals.append(E.A.confirmation(np.full(len(atoms), 0.5), tup, xa))
        n_ret += int(vals[0] < vals[1] < vals[2])
    noise["sign_retract"] = n_ret
    for arm, key in (("graph_gpt6", "lcsgpt"), ("graph_gptoss", "lcsoss")):
        sc = scores[arm]
        ok = n = 0
        for lad, i, j in pair_keys(ladders):
            if lad["type"] not in INV:
                continue
            a, b = lad["item_ids"][i], lad["item_ids"][j]
            if a in sc and b in sc:
                ok += abs(sc[a]["lcs"] - sc[b]["lcs"]) <= E.TOL
                n += 1
        noise[key] = 100.0 * ok / n if n else float("nan")

    hard_types = Counter(lad_type[k[0]] for k in hard)
    hard_pairs = Counter((lad_type[k[0]], k[1], k[2]) for k in hard)
    sub = {l["family_id"] for l in ladders
           if all(i in scores["graph_llama"] for i in l["item_ids"])}
    subset = {k: rates(S[k], [l for l in ladders if l["family_id"] in sub], hard)
              for k in ("lcsllama", "lcsgpt", "lcsoss")}
    return dict(items=items, ladders=ladders, S=S, meta=meta, R=R, hard=hard, world=world,
                subset=subset, n_subset=len(sub),
                hard_types=hard_types, hard_pairs=hard_pairs, cov=cov, full_inc=full_inc,
                full_inv=full_inv, ci=ci, fig_ci=fig_ci, diffs=diffs, dom=dom, noise=noise, dups=dups,
                n_clusters=len(set(fam2c.values())), n_fams=len(fam2c), boot=boot)


def add_cues(res):
    """Cue reliance (App. G "Surface cues") for the listed systems and every Figure 4 judge."""
    S = res["S"]
    sweep = [f"sw:{p}:{j['tag']}" for _g, ps, _l in CUE_GROUPS for p in ps
             for j in figure_judges(res) if S.get(f"sw:{p}:{j['tag']}")]
    res["cue"] = cue_reliance(res["boot"], S, res["ladders"], list(CUE_SYSTEMS) + sweep)
    groups = {}
    for name, *_ in CUE_CONTRASTS:
        for g, ps, _l in CUE_GROUPS:
            rs = [res["cue"][(name, k)] for k in sweep
                  if k.split(":")[1] in ps and (name, k) in res["cue"]]
            groups[(name, g)] = {
                "n": len(rs), "med": float(np.median([r["d"] for r in rs])),
                "min": min(r["d"] for r in rs), "max": max(r["d"] for r in rs),
                "pos": sum(r["lo"] > 0 for r in rs), "neg": sum(r["hi"] < 0 for r in rs)}
    res["cue_groups"] = groups
    res["cue_n"] = {name: (res["cue"][(name, "pairverd")]["na"], res["cue"][(name, "pairverd")]["nb"])
                    for name, *_ in CUE_CONTRASTS}


def cue_macros(res):
    """Macro lines for the cue analysis (signed values; ``Abs`` variants for running text)."""
    out = []

    def m(name, val):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        out.append(f"\\newcommand{{\\rf{name}}}{{{val}}}")

    for name, *_ in CUE_CONTRASTS:
        t = CUE_TAGS[name]
        na, nb = res["cue_n"][name]
        m(f"Cue{t}Na", int(na))
        m(f"Cue{t}Nb", int(nb))
        for k in CUE_SYSTEMS:
            r = res["cue"].get((name, k))
            if not r:
                continue
            tg = tag_of(k)
            for suf, v in (("D", r["d"]), ("Lo", r["lo"]), ("Hi", r["hi"])):
                m(f"Cue{t}{tg}{suf}", sfmt(v))
            m(f"Cue{t}{tg}DAbs", fmt(abs(r["d"])))
        for g, _ps, _l in CUE_GROUPS:
            r = res["cue_groups"][(name, g)]
            for suf in ("med", "min", "max"):
                m(f"Cue{t}{g}{suf.title()}", sfmt(r[suf]))
                m(f"Cue{t}{g}{suf.title()}Abs", fmt(abs(r[suf])))
            for suf in ("n", "pos", "neg"):
                m(f"Cue{t}{g}{suf.title()}", r[suf])
    return out


def write_cue_table(res, path=CUE_TABLE):
    """Appendix table: cue reliance per system, then the sweep judges per protocol group."""
    meta = res["meta"]

    def cell(r):
        if r is None:
            return "--"
        sig = r["lo"] > 0 or r["hi"] < 0
        v = f"${sfmt(r['d'])}$ [${sfmt(r['lo'])}$, ${sfmt(r['hi'])}$]"
        return rf"{{\bfseries\boldmath {v}}}" if sig else v

    L = [r"% Generated by scripts/locobench_reference.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"& \cp{chain}: link has a marker & \cp{sign}: edit lengthens & "
         r"\cp{sign}: marker count falls \\",
         rf"& ({res['cue_n']['chainmark'][0]:.0f} vs.\ {res['cue_n']['chainmark'][1]:.0f} pairs) "
         rf"& ({res['cue_n']['signlen'][0]:.0f} vs.\ {res['cue_n']['signlen'][1]:.0f}) "
         rf"& ({res['cue_n']['signmark'][0]:.0f} vs.\ {res['cue_n']['signmark'][1]:.0f}) \\",
         r"\midrule"]
    for k in CUE_SYSTEMS:
        lab = meta[k]["label"] + (r" $\circ$" if "truth" in meta[k]["sees"] else "")
        L.append(lab + " & " + " & ".join(cell(res["cue"].get((n, k))) for n, *_ in CUE_CONTRASTS)
                 + r" \\")
    L += [r"\midrule",
          r"\multicolumn{4}{@{}l}{\emph{Judge sweep} (the models of Figures~\ref{fig:ref-full}--\ref{fig:ref-pairwise}): "
          r"median [min, max]; judges whose interval excludes 0, below/above} \\"]
    for g, _ps, lab in CUE_GROUPS:
        cs = []
        for n, *_ in CUE_CONTRASTS:
            r = res["cue_groups"][(n, g)]
            cs.append(f"${sfmt(r['med'])}$ [${sfmt(r['min'])}$, ${sfmt(r['max'])}$]; "
                      f"{r['neg']}/{r['pos']} of {r['n']}")
        L.append(f"{lab} & " + " & ".join(cs) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Surface cues.} Difference in rise rate (points) between Increase "
          r"pairs on which a cue moves one way and pairs on which it does not, within one ladder "
          r"type, pooled over strata of the same rung step and the same direction of the other cue "
          r"(Mantel--Haenszel weights), with 95\% cluster-bootstrap intervals (exploratory, unadjusted); bold: the interval "
          r"excludes 0. \emph{Link has a marker}: the added link's filler raises the marker count "
          r"(an inference marker) against fillers that do not. \emph{Edit lengthens}: the higher "
          r"rung is longer. \emph{Marker count falls}: the edited filler drops an inference marker "
          r"or adds an incompatibility marker. \cp{conflict} has no contrast: every increase there "
          r"shortens the response and drops a marker. The cue baselines and composites define the "
          r"cells and are not listed. $\circ$: reads the factuality labels.}",
          r"\label{tab:ref-cues}", r"\end{table*}"]
    open(path, "w").write("\n".join(L) + "\n")


TAGS = {"claims": "Claims", "length": "Len", "markers": "Mark", "markersfull": "MarkFull",
        "precision": "Prec", "discrc": "DiscRc", "disclc": "DiscLc", "disceg": "DiscEg",
        "nlicontra": "NliContra", "roscoe": "Roscoe", "comp": "Comp", "compplus": "CompPlus",
        "nli": "Nli", "geval": "Geval", "gevaloss": "GevalOss", "direct": "Direct",
        "directoss": "DirectOss", "absverd": "AbsVerd", "pair": "Pair", "pairverd": "PairVerd",
        "lcsgold": "LcsGold", "lcsgpt": "LcsGpt", "lcsoss": "LcsOss", "lcspaiross": "LcsPairOss",
        "lcspairllama": "LcsPairLlama", "lcsllama": "LcsLlama"}
DIGITS = dict(zip("0123456789", ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven",
                                 "Eight", "Nine")))


def tag_of(key):
    """Macro tag (letters only): fixed for the shared systems; for a sweep row
    ``sw:<protocol>:<model tag>``, 'Sw' + protocol + the model tag in CamelCase, digits spelled."""
    if key in TAGS:
        return TAGS[key]
    _sw, proto, model = key.split(":", 2)
    words = re.split(r"[^A-Za-z0-9]+", model)
    name = "".join(w[:1].upper() + w[1:] for w in words if w)
    name = "".join(DIGITS.get(c, c) for c in name)
    return "Sw" + TAGS.get(proto, proto.title()) + name


def write_macros(res, path=MACROS):
    R, ci, d = res["R"], res["ci"], res["diffs"]
    L = ["% Generated by scripts/locobench_reference.py -- do not edit by hand.",
         "% Rates are percentages without the % sign. Inc = share of Increase pairs on which the",
         "% score strictly rises (a tie is a miss); Fall = share on which it falls; Inv = share of",
         "% Invariance pairs kept; Hard = rise rate on the hard subset (Increase pairs on which",
         "% neither shortcut composite rises); Joint = share of increasing ladders whose three",
         "% pairs all rise. Intervals: 95% bootstrap over question clusters."]

    def m(name, val):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        L.append(f"\\newcommand{{\\rf{name}}}{{{val}}}")

    m("HardN", len(res["hard"]))
    m("HardPct", fmt(100.0 * len(res["hard"]) / res["full_inc"]))
    for t in INC:
        m(f"Hard{t.title()}", res["hard_types"].get(t, 0))
    for (t, i, j), n in sorted(res["hard_pairs"].items()):
        m(f"Hard{t.title()}{'abc'[i]}{'abc'[j]}", n)
    m("IncN", res["full_inc"])
    m("InvN", res["full_inv"])
    tags = {k: tag_of(k) for k in R}
    for k, r in R.items():
        t = tags[k]
        if res["S"][k]:
            m(f"{t}Inc", fmt(r["inc_rise"]))
            m(f"{t}Fall", fmt(r["inc_fall"]))
            m(f"{t}Ties", fmt(r["inc_tie"]))
            m(f"{t}Inv", fmt(r["inv_kept"]))
            m(f"{t}Hard", fmt(r["hard_rise"]))
            m(f"{t}Joint", fmt(r["joint"]))
            m(f"{t}IncHalf", fmt(r["inc_half"]))
            for ty in INC:
                m(f"{t}{ty.title()}", fmt(r[f"{ty}_rise"]))
                m(f"{t}{ty.title()}Fall", fmt(r[f"{ty}_fall"]))
            for ty in INV:
                m(f"{t}{ty.title()}", fmt(r[f"{ty}_kept"]))
            m(f"{t}Sep", fmt(r["sep"]))
            m(f"{t}World", fmt(r["world_inc"]))
            m(f"{t}IncN", r["inc_n"])
            m(f"{t}InvN", r["inv_n"])
        else:
            for s in ("Inc", "Fall", "Ties", "Inv", "Hard", "Joint", "Sep"):
                m(f"{t}{s}", "--")
    m("ShortConflict", fmt(R["length"]["CONFLICT_fall"]))
    # Share of the Increase misses that are ties, for the absolute judges.
    for k in ("geval", "direct", "absverd"):
        r = R[k]
        m(f"{tags[k]}MissTie", fmt(100 * r["inc_tie"] / (100 - r["inc_rise"])))
    for k, (lo, hi) in ci.items():
        base, kind = k.rsplit("_", 1)
        m(f"{tags[base]}{kind.title()}Lo", fmt(lo))
        m(f"{tags[base]}{kind.title()}Hi", fmt(hi))
    for k, (pt, lo, hi) in d.items():
        name = "".join(w.title() for w in k.split("_"))
        m(f"Diff{name}", fmt(pt))
        m(f"Diff{name}Lo", fmt(lo))
        m(f"Diff{name}Hi", fmt(hi))
    # Placeholders for configured sweep judges without results yet, so the text always compiles.
    cfg = json.load(open(SWEEP_CONFIG))["judges"] if os.path.exists(SWEEP_CONFIG) else []
    for j in cfg:
        for proto in SWEEP_PROTOCOLS + SWEEP_EXTRA:
            k = f"sw:{proto}:{j['tag']}"
            if k not in R:
                for st_ in ("Inc", "Fall", "Ties", "Inv", "Hard", "Joint", "Sep"):
                    m(f"{tag_of(k)}{st_}", "--")
    # The judge sweep: ranges over the judge configurations with results, per protocol.
    sw = sweep_judges(res)
    m("SweepConfigs", len(sw))
    m("SweepModels", len({j["label"] for j in sw}))
    m("SweepOpen", len({j["label"] for j in sw if j["open"]}))
    m("SweepFrontier", len({j["label"] for j in sw if not j["open"]}))
    # Ranges are over the judges of Figure 4 (reasoning configuration where a model has one).
    for proto in SWEEP_PROTOCOLS + SWEEP_EXTRA:
        ks = [f"sw:{proto}:{j['tag']}" for j in figure_judges(res)
              if res["S"].get(f"sw:{proto}:{j['tag']}")]
        for stat, col in (("Inc", "inc_rise"), ("Inv", "inv_kept"), ("Sep", "sep"),
                          ("Hard", "hard_rise"), ("Joint", "joint"), ("Ties", "inc_tie"),
                          ("Chain", "CHAIN_rise"),
                          ("Conflict", "CONFLICT_rise"), ("Sign", "SIGN_rise")):
            v = [R[k][col] for k in ks if R[k][col] == R[k][col]]
            if v:
                m(f"Sweep{TAGS.get(proto, proto.title())}{stat}Min", fmt(min(v)))
                m(f"Sweep{TAGS.get(proto, proto.title())}{stat}Max", fmt(max(v)))
    # Judges of one response, all three protocols together (Figure 4): the range that has room.
    ks = [f"sw:{p}:{j['tag']}" for p in ("geval", "direct", "absverd") for j in figure_judges(res)
          if res["S"].get(f"sw:{p}:{j['tag']}")]
    for stat, col in (("Joint", "joint"), ("Sep", "sep")):
        v = [R[k][col] for k in ks if R[k][col] == R[k][col]]
        if v:
            m(f"SweepSingle{stat}Min", fmt(min(v)))
            m(f"SweepSingle{stat}Max", fmt(max(v)))
    reason = [j for j in sw if j["reasoning"] != "off"]
    for stat, col in (("Inc", "inc_rise"), ("Inv", "inv_kept"), ("Joint", "joint")):
        v = [R[f"sw:pairverd:{j['tag']}"][col] for j in reason
             if res["S"].get(f"sw:pairverd:{j['tag']}")]
        if v:
            m(f"SweepReasonPairVerd{stat}Min", fmt(min(v)))
            m(f"SweepReasonPairVerd{stat}Max", fmt(max(v)))
    n_ok = n_fb = 0
    cost = 0.0
    tried, answered = set(), set()
    for sweep_file in glob.glob(os.path.join(SWEEP, "*__*.jsonl")):
        for r in read_jsonl(sweep_file):
            n_ok += bool(r.get("ok"))
            n_fb += r.get("parse") == "fallback"
            cost += r.get("cost_usd") or 0.0
            key = (sweep_file, json.dumps(r["key"]))
            tried.add(key)
            if r.get("ok"):
                answered.add(key)
    m("SweepUnanswered", f"{len(tried - answered):,}".replace(",", "{,}"))
    m("SweepUnansweredPct", fmt(100.0 * len(tried - answered) / len(tried), 2) if tried else "--")
    m("SweepCalls", f"{n_ok:,}".replace(",", "{,}"))
    m("SweepFallback", f"{n_fb:,}".replace(",", "{,}"))
    m("SweepFallbackPct", fmt(100.0 * n_fb / n_ok, 1) if n_ok else "--")
    m("SweepCost", fmt(cost))
    oc_total, oc_cross = order_crossings(res["items"], res["ladders"])
    m("OrderCoupled", oc_total)
    m("OrderCrossing", oc_cross)
    audit = os.path.join(E.ROOT, "order_audit.json")
    if os.path.exists(audit):
        au = json.load(open(audit))
        m("OrderBackref", len(au["back_reference_families"]))
        m("OrderBorderline", len(au["borderline_families"]))
    main_keys = [r["key"] for r in figure_rows(res) if "key" in r]
    gaps = {k: R[k]["world_inc"] - R[k]["inc_rise"] for k in main_keys
            if R[k]["world_inc"] == R[k]["world_inc"]}
    worst = max(gaps, key=lambda k: abs(gaps[k]))
    m("WorldMaxGap", fmt(abs(gaps[worst])))
    m("WorldMaxGapSystem", res["meta"][worst]["label"])
    m("WorldLadders", len(res["world"]))
    m("WorldPairs", R["lcsgold"]["world_n"])
    m("SubsetFamilies", res["n_subset"])
    for k, r in res["subset"].items():
        m(f"Subset{tags[k]}Inc", fmt(r["inc_rise"]))
        m(f"Subset{tags[k]}Fall", fmt(r["inc_fall"]))
        m(f"Subset{tags[k]}Inv", fmt(r["inv_kept"]))
    for arm, tag in (("graph_gpt6", "Gpt"), ("graph_gptoss", "Oss"), ("pair_gptoss", "PairOss"),
                     ("pair_llama", "PairLlama")):
        for kind in ("forward", "incomparable", "backward", "equal"):
            m(f"Dom{tag}{kind.title()}", res["dom"][arm].get(kind, 0))
            m(f"Dom{tag}Miss{kind.title()}", res["dom"][arm + "_miss"].get(kind, 0))
        m(f"Dom{tag}Miss", sum(res["dom"][arm + "_miss"].values()))
    for k, v in res["noise"].items():
        if k == "sign_retract":
            m("SignRetract", v)
        elif k.startswith("random"):
            m(f"RandomInvNoise{'Three' if k.endswith('3') else 'Five'}", fmt(v))
        else:
            m(f"{tags[k]}InvNoise", fmt(v))
    m("DupGroups", len(res["dups"]))
    m("DupFamilies", sum(len(g) for g in res["dups"]))
    m("Clusters", res["n_clusters"])
    m("Families", res["n_fams"])
    m("Boot", f"{N_BOOT:,}".replace(",", "{,}"))
    missing = [res["meta"][k]["label"] for k in res["S"]
               if res["S"][k] and (res["cov"][k][0] < res["full_inc"]
                                   or res["cov"][k][1] < res["full_inv"])]
    m("PartialCoverage", ", ".join(missing) if missing else "none")
    open(path, "w").write("\n".join(L) + "\n")


GROUPS = [
    (r"\emph{Text baselines}",
     ("claims", "length", "markers", "markersfull", "precision", "discrc", "disceg",
      "nlicontra", "roscoe", "nli")),
    (r"\emph{Shortcut composites}", ("comp", "compplus")),
    (r"\emph{LLM judges}", ("geval", "gevaloss", "direct", "directoss", "absverd", "pair",
                            "pairverd")),
    (r"\emph{Graph scores} ($\LCS$ at the verdict world)",
     ("lcsgold", "lcsgpt", "lcsoss", "lcspaiross", "lcspairllama")),
]
#: Main-text table: the same groups without the scores that never move on LoCoBench (claim
#: count, entity graph and the two claim-list scores tie on every pair; they stay in App. G).
CONSTANT = ("claims", "disceg", "nlicontra", "roscoe")
MAIN_GROUPS = [(h, tuple(k for k in ks if k not in CONSTANT)) for h, ks in GROUPS]
TYPES_TABLE = os.path.join(PAPER, "examples", "ref_types.tex")
SWEEP_TABLE = os.path.join(PAPER, "examples", "ref_sweep.tex")
SWEEP_TABLE_EXTRA = os.path.join(PAPER, "examples", "ref_sweep_extra.tex")
SWEEP_CONFIG = os.path.join(REPO, "configs", "locobench_sweep.json")


def _rows(res, keys):
    R, S, meta = res["R"], res["S"], res["meta"]
    for k in keys:
        if k not in S:
            continue
        if not S[k]:
            yield k, None
        else:
            yield k, R[k]


def write_table(res, path=TABLE):
    """Main-text table: one row per system over all pairs."""
    meta = res["meta"]
    L = [r"% Generated by scripts/locobench_reference.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Increase} & Inv. & & & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}",
         r"System & rise & fall & kept & Sep. & Joint & S-open \\"]
    for head, keys in MAIN_GROUPS:
        L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{{head}}} \\"]
        for k, r in _rows(res, keys):
            lab = meta[k]["label"] + (r" $\circ$" if "truth" in meta[k]["sees"] else "")
            if r is None:
                L.append(rf"{lab} & \multicolumn{{6}}{{c}}{{\emph{{{meta[k]['note']}}}}} \\")
                continue
            L.append(rf"{lab} & " + " & ".join(
                fmt(r[c]) for c in ("inc_rise", "inc_fall", "inv_kept", "sep", "joint",
                                    "hard_rise")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Reference results} of Figure~\ref{fig:ref-main} as numbers, on the "
          r"\rfIncN{} Increase and \rfInvN{} Invariance pairs (\%). \emph{Rise}/\emph{fall}: share of Increase pairs on which the "
          r"score strictly rises/falls (relative tie rule $10^{-10}$); \emph{kept}: share of "
          r"Invariance pairs on which it does not move; \emph{Sep.}: separation, the probability "
          r"that an Increase pair rises by more than an Invariance pair moves (ties half; 50 for "
          r"a constant); \emph{Joint}: increasing ladders all three of whose pairs rise; "
          r"\emph{S-open}: rise rate on the \rfHardN{} shortcut-open pairs, the increases on "
          r"which neither composite rises. "
          r"$\circ$: reads the factuality labels. Pairwise judges are asked in both orders and "
          r"decided by their net vote. \emph{Graph}/\emph{pair miner}: $\LCS$ of the graph mined "
          r"whole or one claim pair at a time. Both marker lexicons and their composites were defined after reading the fillers; $^{\dagger}$marks the expanded variants. Parentheses: call count; 5w: five weighted ratings. Per-type "
          r"results are in Table~\ref{tab:ref-types}.}",
          r"\label{tab:ref-main}", r"\end{table*}"]
    open(path, "w").write("\n".join(L) + "\n")


def figure_rows(res, compact=False):
    """Rows of the reference figure (drawn by ``archive/locobench/locobench_figures.py``), each with its point value
    and 95% cluster-bootstrap interval on every panel. Text baselines, composites and graph scores
    are the main-table systems. The LLM judges are every sweep model, in its reasoning
    configuration where it has one, with all five protocols, split into judges of one response
    and judges of two rungs. The sweep's GPT-6 rows reuse the first run of the reference GPT-6
    judges."""
    meta, out = res["meta"], []

    def row(k, kind, label=None, truth=None):
        if res["S"].get(k) and k in res["fig_ci"]:
            out.append({"key": k, "kind": kind,
                        "label": (label or meta[k]["label"]).replace("--", "\u2013"),
                        "truth": ("truth" in meta[k]["sees"]) if truth is None else truth,
                        **res["fig_ci"][k]})

    groups = dict((h, ks) for h, ks in MAIN_GROUPS)
    heads = [h for h, _ in MAIN_GROUPS]
    if compact:
        for h, kind, ks in [
            ("Text baselines", "text", MAIN_GROUPS[0][1]),
            ("Shortcut composites (post-hoc)", "composite", MAIN_GROUPS[1][1]),
            ("Single-response ratings", "single", ("geval","gevaloss","direct","directoss","absverd")),
            ("Pairwise judgments (one call/order)", "pairwise", ("pair","pairverd")),
            ("Graph scores (LCS)", "graph", MAIN_GROUPS[3][1])]:
            out.append({"header": h})
            for k in ks:
                row(k, kind)
        return out
    out.append({"header": "Text baselines"})
    for k in groups[heads[0]]:
        row(k, "text")
    out.append({"header": "Shortcut composites"})
    for k in groups[heads[1]]:
        row(k, "composite")
    models = figure_judges(res)
    out.append({"header": "LLM judges of one response"})
    out.append({"subheader": "G-Eval, from the text"})
    for j in models:
        row(f"sw:geval:{j['tag']}", "single", j["label"], False)
    out.append({"subheader": "1\u20135 rating, from the text"})
    for j in models:
        row(f"sw:direct:{j['tag']}", "single", j["label"], False)
    out.append({"subheader": "1\u20135 rating, given the truth values", "truth": True})
    for j in models:
        row(f"sw:absverd:{j['tag']}", "single", j["label"], False)
    out.append({"header": "LLM judges of two rungs"})
    out.append({"subheader": "pairwise, from the text"})
    for j in models:
        row(f"sw:pair:{j['tag']}", "pairwise", j["label"], False)
    out.append({"subheader": "pairwise, given the truth values", "truth": True})
    for j in models:
        row(f"sw:pairverd:{j['tag']}", "pairwise", j["label"], False)
    out.append({"header": "Graph scores (LCS at the verdict world)"})
    for k in groups[heads[3]]:
        row(k, "graph")
    return out


def write_types_table(res, path=TYPES_TABLE):
    """Appendix table: rise/fall per increasing type and kept per invariant type."""
    meta = res["meta"]
    L = [r"% Generated by scripts/locobench_reference.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.6pt}",
         r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
         r"& & \multicolumn{2}{c}{\cp{conflict}} & \multicolumn{2}{c}{\cp{chain}} & "
         r"\multicolumn{2}{c}{\cp{sign}} & \cp{order} & \cp{control} & World \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}"
         r"\cmidrule(lr){10-10}\cmidrule(l){11-11}",
         r"System & Sees & rise & fall & rise & fall & rise & fall & kept & kept & rise \\"]
    for head, keys in GROUPS + [(r"\emph{Additional graph miner} (\rfSubsetFamilies{} "
                                  r"families)", ("lcsllama",))]:
        L += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{{head}}} \\"]
        for k, r in _rows(res, keys):
            if r is None:
                L.append(rf"{meta[k]['label']} & {meta[k]['sees']} & \multicolumn{{9}}{{c}}"
                         rf"{{\emph{{{meta[k]['note']}}}}} \\")
                continue
            if k == "lcsllama":
                r = res["subset"]["lcsllama"]
            cells = []
            for t in INC:
                cells += [fmt(r[f"{t}_rise"]), fmt(r[f"{t}_fall"])]
            cells += [fmt(r[f"{t}_kept"]) for t in INV]
            cells.append(fmt(res["R"][k]["world_inc"]))
            L.append(rf"{meta[k]['label']} & {meta[k]['sees']} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Reference results by ladder type (\% of rung pairs; a tie is neither a rise "
          r"nor a fall). \emph{World}: rise rate on the Increase pairs of the \rfWorldLadders{} "
          r"increasing ladders whose edited slots join only world-verifiable claims "
          r"(\rfWorldPairs{} pairs). The additional graph miner uses its available families.}",
          r"\label{tab:ref-types}", r"\end{table*}"]
    open(path, "w").write("\n".join(L) + "\n")


def sweep_judges(res):
    """Sweep configurations (configs/locobench_sweep.json order) that have any results."""
    cfg = json.load(open(SWEEP_CONFIG))["judges"] if os.path.exists(SWEEP_CONFIG) else []
    have = {k.split(":", 2)[2] for k in res["S"] if k.startswith("sw:") and res["S"][k]}
    return [j for j in cfg if j["tag"] in have]


def figure_judges(res):
    """Sweep models as Figure 4 shows them: each in its reasoning configuration where it has one."""
    sw = sweep_judges(res)
    has_on = {j["label"] for j in sw if j["reasoning"] != "off"}
    return [j for j in sw if not (j["reasoning"] == "off" and j["label"] in has_on)]


def cue_claims(res):
    """Print whether each statement the paper makes about the surface cues holds."""
    G, C = res["cue_groups"], res["cue"]
    out = [
        (all(G[("chainmark", g)]["pos"] == G[("chainmark", g)]["neg"] == 0
             for g, *_ in CUE_GROUPS),
         "no sweep judge's CHAIN marker interval excludes 0"),
        (G[("signlen", "Pair")]["max"] < 0,
         f"every text pairwise judge rises less when the SIGN edit lengthens: max "
         f"{G[('signlen', 'Pair')]['max']:.1f}"),
        (G[("signlen", "Single")]["med"] < 0 and G[("signlen", "Single")]["pos"] == 0,
         f"single-response judges: SIGN length median {G[('signlen', 'Single')]['med']:.1f}, "
         f"none above 0"),
        (G[("signmark", "Pair")]["min"] > 0,
         f"every text pairwise judge rises more when the SIGN marker count falls: min "
         f"{G[('signmark', 'Pair')]['min']:.1f}"),
        (C[("signmark", "pair")]["lo"] > 0, "GPT-6 text pairwise: SIGN marker interval above 0"),
        (all(G[(n, "PairVerd")]["pos"] == G[(n, "PairVerd")]["neg"] == 0
             for n, *_ in CUE_CONTRASTS)
         and all(C[(n, "pairverd")]["lo"] <= 0 <= C[(n, "pairverd")]["hi"]
                 for n, *_ in CUE_CONTRASTS),
         "no pairwise-with-truth judge's interval excludes 0 on any contrast"),
        (all(C[(n, "lcsgpt")]["lo"] <= 0 <= C[(n, "lcsgpt")]["hi"]
             for n in ("chainmark", "signmark")) and C[("signlen", "lcsgpt")]["lo"] > 0,
         "LCS on GPT-6 graphs: markers ~0, SIGN length above 0"),
    ]
    print("cue claims:")
    for ok, msg in out:
        print(f"  [{'ok' if ok else 'FAIL'}] {msg}")


def sweep_claims(res):
    """Print whether each statement the paper makes about the sweep holds on the current data."""
    R, S = res["R"], res["S"]
    sw = sweep_judges(res)

    def rise(proto, tag):
        k = f"sw:{proto}:{tag}"
        return R[k]["inc_rise"] if S.get(k) else None

    out = []
    # Sec. 6 names the judges for which pairwise-with-truth does not rise most: the two without
    # reasoning and gpt-oss-120b, which reasons but calls many increases equal.
    named = {"llama-3.3-70b", "nemotron-3-ultra-nothink", "gpt-oss-120b"}
    not_most = set()
    for j in sw:
        d, a, p = (rise(x, j["tag"]) for x in SWEEP_PROTOCOLS)
        if p is None or not all(x is None or p > x for x in (d, a)):
            not_most.add(j["tag"])
    out.append((not_most == named, f"pairwise+truth rises most except exactly {sorted(named)}: "
                                   f"{sorted(not_most)}"))
    # "Each of them misses more increases by a tie than by a fall" (judges of Figure 4).
    worse = [f"{p}:{j['tag']}" for j in figure_judges(res) for p in ("geval", "direct", "absverd")
             if S.get(f"sw:{p}:{j['tag']}")
             and R[f"sw:{p}:{j['tag']}"]["inc_tie"] <= R[f"sw:{p}:{j['tag']}"]["inc_fall"]]
    out.append((not worse, f"every sampled single-response judge ties more than it falls: {worse}"))
    # Sec. 6 / abstract: "no judge of one response passes as many increasing ladders as the
    # post-hoc composite", and only GPT-6 pairwise-with-truth and LCS on GPT-6 graphs pass >= 80%.
    single = {f"{p}:{j['tag']}": R[f"sw:{p}:{j['tag']}"]["joint"] for j in figure_judges(res)
              for p in ("geval", "direct", "absverd") if S.get(f"sw:{p}:{j['tag']}")}
    above = {k: v for k, v in single.items() if v >= R["compplus"]["joint"]}
    out.append((not above, f"no single-response judge reaches the post-hoc composite's joint "
                           f"{R['compplus']['joint']:.0f}: {above}"))
    figk = [f"sw:{p}:{j['tag']}" for j in figure_judges(res)
            for p in ("geval", "direct", "absverd", "pair", "pairverd") if S.get(f"sw:{p}:{j['tag']}")]
    figk += [k for _h, ks_ in MAIN_GROUPS for k in ks_ if S.get(k) and k != "lcsgold"]
    high = sorted(k for k in figk if R[k]["joint"] >= 80)
    out.append((set(high) <= {"pairverd", "sw:pairverd:gpt-6-sol", "lcsgpt"},
                f"joint >= 80 only for GPT-6 pairwise+truth and LCS on GPT-6 graphs: {high}"))
    # "The truth values raise every model's pairwise rise rate" and "even from the text alone, every
    # model separates better pairwise than with any of its single-response ratings".
    lift, sep_bad = [], []
    for j in figure_judges(res):
        t = j["tag"]
        if S.get(f"sw:pair:{t}") and S.get(f"sw:pairverd:{t}"):
            if R[f"sw:pairverd:{t}"]["inc_rise"] <= R[f"sw:pair:{t}"]["inc_rise"]:
                lift.append(t)
            singles = [R[f"sw:{p}:{t}"]["sep"] for p in ("geval", "direct", "absverd")
                       if S.get(f"sw:{p}:{t}")]
            if singles and R[f"sw:pair:{t}"]["sep"] <= max(singles):
                sep_bad.append(t)
    out.append((not lift, f"truth values raise every model's pairwise rise: exceptions {lift}"))
    out.append((not sep_bad, f"text pairwise separates better than the model's ratings: {sep_bad}"))
    k_oss = "sw:pairverd:gpt-oss-120b"
    if S.get(k_oss):
        r = R[k_oss]
        out.append((r["inc_tie"] > 40 and r["inc_fall"] < 3
                    and r["sep"] > R["sw:absverd:gpt-oss-120b"]["sep"] + 10,
                    f"gpt-oss pairwise ties often, rarely falls, separates better than its rating: "
                    f"tie {r['inc_tie']:.0f} fall {r['inc_fall']:.0f} sep {r['sep']:.0f} vs "
                    f"{R['sw:absverd:gpt-oss-120b']['sep']:.0f}"))
    for on, off in (("deepseek-v4.1-flash-think", "deepseek-v4.1-flash-nothink"),
                    ("nemotron-3-ultra-think", "nemotron-3-ultra-nothink")):
        a, b = rise("pairverd", on), rise("pairverd", off)
        if a is not None and b is not None:
            out.append((a > b + 10, f"reasoning lifts pairwise rise by >10 points: {on} {a:.0f} vs {b:.0f}"))
    best_rating = max((R[f"sw:{p}:{j['tag']}"]["inc_rise"] for j in sw for p in ("direct", "absverd")
                       if S.get(f"sw:{p}:{j['tag']}")), default=None)
    if best_rating is not None:
        out.append((best_rating < R["compplus"]["inc_rise"],
                    f"no rating judge rises as often as the post-hoc composite: best {best_rating:.0f}"
                    f" vs {R['compplus']['inc_rise']:.0f}"))
    gpt6 = rise("pairverd", "gpt-6-sol")
    others = [rise("pairverd", j["tag"]) for j in sw if j["tag"] != "gpt-6-sol"]
    others = [x for x in others if x is not None]
    if gpt6 is not None and others:
        out.append((gpt6 >= max(others), f"GPT-6 is the strongest pairwise judge: {gpt6:.0f} vs "
                                         f"best other {max(others):.0f}"))
    a, b = rise("pairverd", "llama-3.3-70b"), rise("absverd", "llama-3.3-70b")
    if a is not None and b is not None:
        out.append((a <= b + 2, f"Llama pairwise no better than its truth-aware rating: {a:.0f} vs {b:.0f}"))
    kept = [R[f"sw:pairverd:{j['tag']}"]["inv_kept"] for j in sw if j["reasoning"] != "off"
            and S.get(f"sw:pairverd:{j['tag']}")]
    if kept:
        out.append((min(kept) >= 90, f"reasoning pairwise judges keep >= 90% of invariances: min {min(kept):.0f}"))
    fb = Counter()
    for sweep_file in glob.glob(os.path.join(SWEEP, "*__*.jsonl")):
        for r in read_jsonl(sweep_file):
            if r.get("parse") == "fallback":
                fb[os.path.basename(sweep_file)[:-6].split("__", 1)[1]] += 1
    if fb:
        two = fb["gpt-oss-120b"] + fb["claude-haiku-5-5"]
        out.append((two >= 0.9 * sum(fb.values()),
                    f"fallback parses mostly from gpt-oss-120b and Claude Haiku 5.5: {dict(fb)}"))
    print("sweep claims (draft until the sweep completes):")
    for ok, text in out:
        print(f"  [{'ok' if ok else 'FAILS'}] {text}")


def sweep_coverage(judge, proto, n_items, n_pair_calls):
    """Planned calls of a sweep judge that have been made, with or without an answer:
    (attempted, planned). A call that still has no answer after its retries counts as made."""
    if judge.get("endpoint") == "reuse":
        return 1, 1
    path = os.path.join(SWEEP, f"{proto}__{judge['tag']}.jsonl")
    tried = set()
    if os.path.exists(path):
        tried = {json.dumps(r["key"]) for r in read_jsonl(path)}
    runs = 3 if judge["open"] else 1
    planned = n_pair_calls if proto in SWEEP_PAIRWISE else n_items * runs
    return len(tried), planned


#: The two sweep tables: (protocol, column header, last column) per block.
SWEEP_TABLES = [
    (SWEEP_TABLE, "tab:ref-sweep", "direct and truth-aware response ratings",
     [("direct", "Direct, text", "sep"), ("absverd", "Truth-aware rating", "sep")]),
    (SWEEP_TABLE_EXTRA, "tab:ref-sweep-extra", "G-Eval response ratings",
     [("geval", "G-Eval, text", "sep")]),
    (os.path.join(PAPER, "examples", "ref_sweep_pairwise.tex"), "tab:ref-sweep-pairwise",
     "pairwise judgments (kept denotes a net tie; separation uses net votes)",
     [("pair", "Pairwise, text", "sep"), ("pairverd", "Pairwise, truth-aware", "sep")]),
]


def write_sweep_table(res, path, label, what, blocks):
    """A judge-sweep table: one row per model configuration, the protocols side by side."""
    cfg = json.load(open(SWEEP_CONFIG))["judges"] if os.path.exists(SWEEP_CONFIG) else []
    R, S = res["R"], res["S"]
    protos = [p for p, _h, _l in blocks]
    have = {k.split(":", 2)[2] for k in S
            if k.startswith("sw:") and k.split(":")[1] in protos and S[k]}
    nc = 2 + 4 * len(blocks)
    last_name = {"sep": "Sep.", "hard_rise": "S-open"}
    rules = "".join(rf"\cmidrule({'l' if b == len(blocks) - 1 else 'lr'}){{{3 + 4 * b}-{6 + 4 * b}}}"
                    for b in range(len(blocks)))
    L = [r"% Generated by scripts/locobench_reference.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.4pt}",
         rf"\begin{{tabular}}{{@{{}}ll{'c' * (4 * len(blocks))}@{{}}}}", r"\toprule",
         "& & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{h}}}" for _p, h, _l in blocks) + r" \\",
         rules,
         "Judge & Reasoning & " + " & ".join(f"rise & kept & {last_name[l]} & Joint" for _p, _h, l in blocks)
         + r" \\"]

    def cells(key, last):
        if key not in S or not S[key]:
            return ["--"] * 4
        r = R[key]
        return [fmt(r["inc_rise"]), fmt(r["inv_kept"]), fmt(r[last]), fmt(r["joint"])]

    n_items = len(res["items"])
    n_pair_calls = 2 * (res["full_inc"] + res["full_inv"])
    partial = []
    for group, is_open in ((r"\emph{Open-weight} (three runs per rating)", True),
                           (r"\emph{Frontier} (one run, provider defaults)", False)):
        rows_ = [j for j in cfg if j["open"] == is_open and j["tag"] in have]
        if not rows_:
            continue
        L += [r"\midrule", rf"\multicolumn{{{nc}}}{{@{{}}l}}{{{group}}} \\"]
        for j in rows_:
            t = j["tag"]
            mark = r"$^{\ast}$" if j["overlap"] else ""
            cov = [sweep_coverage(j, p, n_items, n_pair_calls) for p in protos]
            done, planned = sum(c[0] for c in cov), sum(c[1] for c in cov)
            if done < planned:
                mark += r"$^{\ddagger}$"
                partial.append((j["label"], j["reasoning"], 100.0 * done / planned))
            cs = []
            for p, _h, last in blocks:
                cs += cells(f"sw:{p}:{t}", last)
            L.append(rf"{j['label']}{mark} & {j['reasoning']} & " + " & ".join(cs) + r" \\")
    res.setdefault("sweep_partial", []).extend(partial)
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{The judge sweep, {what} (\% of rung pairs; columns as in "
          r"Table~\ref{tab:ref-main}; Joint is a percentage of complete increasing ladders). Ratings are means over runs; pairwise judges are asked in "
          r"both orders. GPT-6 reuses the companion paper's GPT-6 runs, first run only. "
          r"$^{\ast}$Shares a vendor with the generator or the committee."
          + ((r" $^{\ddagger}$Incomplete stored coverage: rates exclude unanswered pairs; "
              + "; ".join(f"{lab} ({rs}) {min(pc, 99.9) if pc > 99 else pc:.{1 if pc > 99 else 0}f}\\%"
                          for lab, rs, pc in partial)
              + " of calls retained. Pair/ladder denominators are in Table~\ref{tab:review-coverage}.") if partial else "")
          + "}", rf"\label{{{label}}}", r"\end{table*}"]
    open(path, "w").write("\n".join(L) + "\n")


def report(res):
    R = res["R"]
    print(f"pairs: inc {res['full_inc']} inv {res['full_inv']}; clusters {res['n_clusters']} "
          f"of {res['n_fams']} families; duplicate groups {len(res['dups'])}")
    print(f"hard subset: {len(res['hard'])} {dict(res['hard_types'])} "
          f"{dict(sorted(res['hard_pairs'].items()))}")
    hdr = "system".ljust(44) + " ".join(s.rjust(9) for s in
                                        ("CONFL", "CHAIN", "SIGN", "ORDER", "CTRL", "joint",
                                         "hard", "inc", "n"))
    print(hdr)
    for k in res["S"]:
        r = R[k]
        if not res["S"][k]:
            print(res["meta"][k]["label"].ljust(44), res["meta"][k]["note"])
            continue
        cells = [f"{fmt(r[f'{t}_rise'])}/{fmt(r[f'{t}_fall'])}" for t in INC]
        cells += [fmt(r[f"{t}_kept"]) for t in INV]
        cells += [fmt(r["joint"]), fmt(r["hard_rise"]), fmt(r["inc_rise"]),
                  f"{r['inc_n']}/{r['inv_n']}"]
        print(res["meta"][k]["label"][:43].ljust(44) + " ".join(c.rjust(9) for c in cells))
    print("intervals:", {k: tuple(round(x, 1) for x in v) for k, v in res["ci"].items()})
    print("paired diffs:", {k: tuple(round(x, 1) for x in v) for k, v in res["diffs"].items()})
    print("dominance:", {k: dict(v) for k, v in res["dom"].items()})
    print("noise-calibrated invariance:", {k: round(v, 1) for k, v in res["noise"].items()})
    print("duplicate question groups:", res["dups"])


def check(res):
    R = res["R"]
    for k, r in R.items():
        if not res["S"][k]:
            continue
        for t in INC + ("inc",):
            s = r[f"{t}_rise"] + r[f"{t}_fall"] + r[f"{t}_tie"]
            assert abs(s - 100) < 1e-9 or r[f"{t}_n"] == 0, (k, t, s)
    assert R["lcsgold"]["inc_rise"] == 100.0, R["lcsgold"]["inc_rise"]
    assert R["lcsgold"]["inv_kept"] == 100.0, R["lcsgold"]["inv_kept"]
    assert res["full_inc"] == 540 and res["full_inv"] == 888, (res["full_inc"], res["full_inv"])
    for k in ("comp", "compplus"):
        assert all(res["S"][k][p] != "r" for p in res["hard"])
    # Text claims about separation (Sec. 6): single-response judges are near or below a constant;
    # the pair miners are near a constant; the GPT-6 miner is well above both.
    assert max(R[k]["sep"] for k in ("geval", "gevaloss", "direct", "directoss", "absverd")) < 55
    assert max(R[k]["sep"] for k in ("lcspaiross", "lcspairllama")) < 60
    assert R["lcsgpt"]["sep"] > 85 and R["lcsoss"]["sep"] < R["lcsgpt"]["sep"]
    # Monotonicity on mined graphs: no miss on a pair whose graphs are ordered as declared.
    for arm in ("graph_gpt6", "graph_gptoss"):
        assert res["dom"][arm + "_miss"].get("forward", 0) == 0, arm
    # Every system shared with the companion paper takes exactly its decisions: per ladder type,
    # the same number of satisfied pairs as arr_slot3_eval (eval.json) and run_fair_judges
    # (fair_judges/eval.json) report.
    evp = os.path.join(E.ROOT, "eval.json")
    if os.path.getmtime(evp) < os.path.getmtime(os.path.join(E.DATA, "items.jsonl")):
        sys.exit("check: eval.json is older than the data; re-run arr_slot3_eval.py first")
    ev = json.load(open(evp))
    fj = json.load(open(os.path.join(FAIR, "eval.json")))["counts"]
    lt = {l["ladder_id"]: l["type"] for l in res["ladders"]}

    def mine(k, t):
        want = "r" if t in INC else "t"
        return sum(o == want for (l, _i, _j), o in res["S"][k].items() if lt[l] == t)

    bad = []
    for k, (name, _l, _s) in {**SHARED_CUES, **SHARED_JUDGES}.items():
        for t in INC + INV:
            theirs = ev["baselines"][name][f"pair_{t}"][0]
            if mine(k, t) != theirs:
                bad.append((k, t, mine(k, t), theirs))
    for k, (arm, _l) in LCS_ARMS.items():
        for t in INC + INV:
            theirs = ev["arms"][arm]["lambda"][f"pair_{t}"][0]
            if mine(k, t) != theirs:
                bad.append((k, t, mine(k, t), theirs))
    for k, f in (("absverd", "absolute__gpt-6-sol"), ("pair", "pairwise__gpt-6-sol"),
                 ("pairverd", "pairwise_verdicts__gpt-6-sol")):
        for t in INC + INV:
            c = fj[f][t]
            theirs = c[0] if t in INC else c[2]
            if mine(k, t) != theirs:
                bad.append((k, t, mine(k, t), theirs))
    if bad:
        for row in bad:
            print("check: differs from the companion paper:", row)
        sys.exit("check: FAILED")
    print("check: ok")


def harness(path):
    """Score a new metric: a JSONL file of {"item_id", "score"[, "sd"]}, one row per response
    (higher = more coherent). Prints the table row, the joint and hard scores and the intervals."""
    items, fams, ladders = E.load()
    rows = [json.loads(l) for l in open(path) if l.strip()]
    val = {r["item_id"]: float(r["score"]) for r in rows}
    sd = {r["item_id"]: float(r.get("sd") or 0.0) for r in rows}
    res = compute()
    out = decide_single(val.get, ladders, sd)
    r = rates(out, ladders, res["hard"])
    fam2c, _ = clusters(items, fams)
    boot = Boot(fam2c)
    print(f"responses scored: {len(val)} of {len(items)}; pairs decided: {r['inc_n']} / "
          f"{r['inv_n']}")
    for t in INC:
        print(f"{t:9s} rise {fmt(r[f'{t}_rise'])}  fall {fmt(r[f'{t}_fall'])}  "
              f"tie {fmt(r[f'{t}_tie'])}")
    for t in INV:
        print(f"{t:9s} kept {fmt(r[f'{t}_kept'])}")
    lo_hi = boot.share(ladders, inc_rise(out))
    print(f"increases: rise {fmt(r['inc_rise'])} [{fmt(lo_hi[1])}, {fmt(lo_hi[2])}], ties as half "
          f"{fmt(r['inc_half'])}; joint {fmt(r['joint'])}; hard {fmt(r['hard_rise'])} "
          f"(n = {r['hard_n']})")
    for k in ("comp", "lcsgpt", "pairverd"):
        d = boot.share(ladders, paired_diff(out, res["S"][k], ladders))
        print(f"minus {res['meta'][k]['label']}: {fmt(d[0], 1)} [{fmt(d[1], 1)}, {fmt(d[2], 1)}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("all", "report", "check", "harness"))
    ap.add_argument("--scores", help="harness: JSONL of item_id, score[, sd]")
    ap.add_argument("--out", help="Write all generated artifacts to this directory instead of the paper/results")
    args = ap.parse_args()
    if args.cmd == "harness":
        harness(args.scores)
        return
    res = compute()
    add_cues(res)
    report(res)
    check(res)
    sweep_claims(res)
    cue_claims(res)
    if args.cmd == "all":
        def output(path):
            if not args.out:
                return path
            rel = os.path.relpath(path, PAPER) if path.startswith(PAPER + os.sep) else os.path.basename(path)
            target = os.path.join(args.out, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            return target
        write_macros(res, output(MACROS))
        with open(output(MACROS), "a") as fh:
            fh.write("% Surface cues: rise(cell a) - rise(cell b), points.\n"
                     + "\n".join(cue_macros(res)) + "\n")
        write_table(res, output(TABLE))
        write_cue_table(res, output(CUE_TABLE))
        json.dump({"contrasts": [n for n, *_ in CUE_CONTRASTS],
                   "n": {n: list(v) for n, v in res["cue_n"].items()},
                   "rows": [{"contrast": n, "key": k, **{f: res["cue"][(n, k)][f]
                                                         for f in ("d", "lo", "hi", "na", "nb")}}
                            for (n, k) in sorted(res["cue"])]},
                  open(output(CUE_JSON), "w"), indent=1)
        write_types_table(res, output(TYPES_TABLE))
        res["sweep_partial"] = []
        for spec in SWEEP_TABLES:
            write_sweep_table(res, output(spec[0]), *spec[1:])
        json.dump({"rates": res["R"], "ci": res["ci"], "diffs": res["diffs"],
                   "dominance": {k: dict(v) for k, v in res["dom"].items()},
                   "noise": res["noise"], "hard": sorted(map(list, res["hard"])),
                   "duplicates": res["dups"], "figure": figure_rows(res),
                   "compact_figure": figure_rows(res, compact=True)},
                  open(output(JSON_OUT), "w"), indent=1)
        print("wrote artifacts to", args.out or PAPER)


if __name__ == "__main__":
    main()
