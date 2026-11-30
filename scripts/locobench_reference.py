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
  ``comp``       the shortcut composite: precision, then ``phrases3`` (lexicographic: the first cue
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
    by = defaultdict(list)
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("ok"):
                by[r["key"][0]].append(r["rating"])
    return ({k: st.mean(v) for k, v in by.items()},
            {k: (st.pstdev(v) if len(v) > 1 else 0.0) for k, v in by.items()})


def fair_pairwise(path, ladders):
    votes, seen = defaultdict(int), defaultdict(int)
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if not r.get("ok"):
                continue
            lid, i, j, order = r["key"]
            later = "B" if order == "ij" else "A"
            votes[(lid, i, j)] += 0 if r["choice"] == "=" else (1 if r["choice"] == later else -1)
            seen[(lid, i, j)] += 1
    out = {}
    for lad, i, j in pair_keys(ladders):
        k = (lad["ladder_id"], i, j)
        if seen.get(k) == 2:
            out[k] = "r" if votes[k] > 0 else "f" if votes[k] < 0 else "t"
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


def build_systems(items, ladders):
    resp = {i: it["response"] for i, it in items.items()}
    prec = {i: E.precision_score(it) for i, it in items.items()}
    length = {i: float(len(t.split())) for i, t in resp.items()}
    sent = {i: float(len(sentences(t))) for i, t in resp.items()}
    ph3 = {i: -float(phrase_count(t, PHRASES3)) for i, t in resp.items()}
    mk = {i: E.marker_score(t, E.MARKERS_INF_FULL, E.MARKERS_INC_FULL) for i, t in resp.items()}

    S, meta = {}, {}

    def add(key, label, outcomes, group, note=""):
        S[key] = outcomes
        meta[key] = {"label": label, "group": group, "note": note}

    add("length", "Length (words)", decide_single(length.get, ladders), "cue")
    add("sentences", "Sentence count", decide_single(sent.get, ladders), "cue")
    add("phrases3", "Three conflict phrases (fewer)", decide_single(ph3.get, ladders), "cue")
    add("markers", r"Marker lexicon$^{\dagger}$", decide_single(mk.get, ladders), "cue")
    add("precision", "Factual precision", decide_single(prec.get, ladders), "cue")
    add("comp", "Composite: precision, phrases",
        decide_single(lambda i: (prec[i], ph3[i]), ladders), "cue")
    add("compplus", r"Composite$^{\dagger}$: precision, lexicon, length",
        decide_single(lambda i: (prec[i], mk[i], length[i]), ladders), "cue")
    nli = json.load(open(NLI)) if os.path.exists(NLI) else None
    add("nli", "Response-level NLI",
        decide_single(lambda i: nli.get(i) if nli else None, ladders), "cue",
        note="" if nli else "not run")

    sd = {}
    for key, name, label in (("geval", "judge_geval@gpt-6-sol", "G-Eval"),
                             ("direct", "judge_direct@gpt-6-sol", "1--5 rating")):
        mean, sd[key] = judge_means(name)
        add(key, label, decide_single(mean.get, ladders), "judge")
    mean, sd["absverd"] = fair_absolute(os.path.join(FAIR, "absolute__gpt-6-sol.jsonl"))
    add("absverd", r"1--5 rating, truth values", decide_single(mean.get, ladders), "judge")
    add("pair", "Pairwise", fair_pairwise(os.path.join(FAIR, "pairwise__gpt-6-sol.jsonl"),
                                          ladders), "judge")
    add("pairverd", "Pairwise, truth values",
        fair_pairwise(os.path.join(FAIR, "pairwise_verdicts__gpt-6-sol.jsonl"), ladders), "judge")

    arms = {"gold": {iid: E.gold_relations(it) for iid, it in items.items()}}
    for arm in ("graph_gpt6", "graph_gptoss"):
        arms[arm] = E.mined_relations(arm)
    scores = {arm: {iid: lcs_item(items[iid], rels) for iid, rels in g.items()
                    if iid in items} for arm, g in arms.items()}
    for arm, key, label in (("gold", "lcsgold", "Gold graphs (sanity check)"),
                            ("graph_gpt6", "lcsgpt", "GPT-6 graphs"),
                            ("graph_gptoss", "lcsoss", "gpt-oss graphs")):
        sc = scores[arm]
        add(key, label, decide_single(lambda i, sc=sc: sc[i]["lcs"] if i in sc else None,
                                      ladders), "lcs")
    return S, meta, scores, sd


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


def inc_rise(out, hard=None):
    def ok(lad, k):
        if lad["type"] not in INC or k not in out or (hard is not None and k not in hard):
            return None
        return out[k] == "r"
    return ok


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

def fmt(x, nd=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def compute():
    items, fams, ladders = E.load()
    fam2c, dups = clusters(items, fams)
    S, meta, scores, sd = build_systems(items, ladders)
    hard = {k for k, o in S["comp"].items() if o != "r"
            and S["compplus"].get(k) != "r"
            and k[0] in {l["ladder_id"] for l in ladders if l["type"] in INC}}
    lad_type = {l["ladder_id"]: l["type"] for l in ladders}
    R = {k: rates(v, ladders, hard) for k, v in S.items()}

    # Coverage: pairs each system decides, against the full set.
    full_inc = sum(1 for l, i, j in pair_keys(ladders) if l["type"] in INC)
    full_inv = sum(1 for l, i, j in pair_keys(ladders) if l["type"] in INV)
    cov = {k: (R[k]["inc_n"], R[k]["inv_n"]) for k in S}

    # Intervals for the headline rates and paired differences.
    boot = Boot(fam2c)
    ci = {}
    for k in ("comp", "compplus", "pairverd", "pair", "geval", "absverd", "lcsgpt", "lcsoss",
              "nli"):
        if not S[k]:
            continue
        ci[f"{k}_inc"] = boot.share(ladders, inc_rise(S[k]))[1:]
        ci[f"{k}_hard"] = boot.share(ladders, inc_rise(S[k], hard))[1:]
    diffs = {}
    for name, a, b in (("lcsgpt_comp", "lcsgpt", "comp"),
                       ("lcsgpt_pairverd", "lcsgpt", "pairverd"),
                       ("lcsgpt_absverd", "lcsgpt", "absverd")):
        for sub, h in (("all", None), ("hard", hard)):
            diffs[f"{name}_{sub}"] = boot.share(ladders, paired_diff(S[a], S[b], ladders, h))

    # Dominance split per miner, and the split of GPT-6's misses.
    dom = {}
    for arm in ("graph_gpt6", "graph_gptoss"):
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
    return dict(items=items, ladders=ladders, S=S, meta=meta, R=R, hard=hard,
                hard_types=hard_types, hard_pairs=hard_pairs, cov=cov, full_inc=full_inc,
                full_inv=full_inv, ci=ci, diffs=diffs, dom=dom, noise=noise, dups=dups,
                n_clusters=len(set(fam2c.values())), n_fams=len(fam2c))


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
    tags = {"comp": "Comp", "compplus": "CompPlus", "pairverd": "PairVerd", "pair": "Pair",
            "geval": "Geval", "direct": "Direct", "absverd": "AbsVerd", "lcsgpt": "LcsGpt",
            "lcsoss": "LcsOss", "lcsgold": "LcsGold", "length": "Len", "sentences": "Sent",
            "phrases": "Phr", "phrases3": "Phr", "markers": "Mark", "precision": "Prec",
            "nli": "Nli"}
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
            m(f"{t}IncN", r["inc_n"])
            m(f"{t}InvN", r["inv_n"])
        else:
            for s in ("Inc", "Fall", "Ties", "Inv", "Hard", "Joint"):
                m(f"{t}{s}", "--")
    m("ShortConflict", fmt(R["length"]["CONFLICT_fall"]))
    # Share of the Increase misses that are ties, for the absolute judges.
    for k in ("geval", "direct", "absverd"):
        r = R[k]
        m(f"{tags[k]}MissTie", fmt(100 * r["inc_tie"] / (100 - r["inc_rise"])))
    for k, (lo, hi) in ci.items():
        base, kind = k.split("_")
        m(f"{tags[base]}{kind.title()}Lo", fmt(lo))
        m(f"{tags[base]}{kind.title()}Hi", fmt(hi))
    for k, (pt, lo, hi) in d.items():
        name = "".join(w.title() for w in k.split("_"))
        m(f"Diff{name}", fmt(pt))
        m(f"Diff{name}Lo", fmt(lo))
        m(f"Diff{name}Hi", fmt(hi))
    for arm, tag in (("graph_gpt6", "Gpt"), ("graph_gptoss", "Oss")):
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


SEES = {"length": "text", "sentences": "text", "phrases3": "text", "markers": "text",
        "precision": "claims, truth, stances", "comp": "claims, truth, stances",
        "compplus": "claims, truth, stances",
        "nli": "text", "geval": "text", "direct": "text", "absverd": "text, truth",
        "pair": "two texts", "pairverd": "two texts, truth", "lcsgold": "gold, truth",
        "lcsgpt": "text, truth", "lcsoss": "text, truth"}
LABELS = {"length": "length (words)", "sentences": "sentence count",
          "phrases3": "marker count (3 phrases)", "markers": r"marker lexicon$^{\dagger}$",
          "precision": "factual precision", "comp": "shortcut composite",
          "compplus": r"composite + lexicon + length$^{\dagger}$",
          "nli": "NLI, response sentences", "geval": "G-Eval, GPT-6",
          "direct": "1--5 rating, GPT-6", "absverd": "1--5 rating, GPT-6",
          "pair": "pairwise judge, GPT-6", "pairverd": "pairwise judge, GPT-6",
          "lcsgold": r"$\LCS$, gold graphs (sanity check)",
          "lcsgpt": r"$\LCS$, graphs mined by GPT-6", "lcsoss": r"$\LCS$, graphs mined by gpt-oss"}
GROUPS = [(r"\emph{Surface cues and factuality}",
           ("length", "sentences", "phrases3", "markers", "precision", "comp", "compplus")),
          (r"\emph{Response-level models}", ("nli", "geval", "direct", "absverd", "pair",
                                              "pairverd") if os.path.exists(NLI) else
           ("geval", "direct", "absverd", "pair", "pairverd")),
          (r"\emph{Graph scores} ($\LCS$ at the verdict world)", ("lcsgold", "lcsgpt", "lcsoss"))]


def write_table(res, path=TABLE):
    R, S = res["R"], res["S"]
    L = [r"% Generated by scripts/locobench_reference.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.6pt}",
         r"\begin{tabular}{@{}llcccccccccc@{}}", r"\toprule",
         r"& & \multicolumn{2}{c}{\cp{conflict}} & \multicolumn{2}{c}{\cp{chain}} & "
         r"\multicolumn{2}{c}{\cp{sign}}", r"  & \cp{order} & \cp{control} & & Hard \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}"
         r"\cmidrule(lr){10-10}\cmidrule(l){12-12}",
         r"System & Sees & rise & fall & rise & fall & rise & fall & kept & kept & Joint & rise \\"]
    for gi, (head, keys) in enumerate(GROUPS):
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{12}}{{@{{}}l}}{{{head}}} \\")
        for k in keys:
            r = R[k]
            if not S[k]:
                L.append(rf"{LABELS[k]} & {SEES[k]} & \multicolumn{{10}}{{c}}"
                         rf"{{\emph{{{res['meta'][k]['note']}}}}} \\")
                continue
            cells = []
            for t in INC:
                cells += [fmt(r[f"{t}_rise"]), fmt(r[f"{t}_fall"])]
            cells += [fmt(r[f"{t}_kept"]) for t in INV]
            cells += [fmt(r["joint"]), fmt(r["hard_rise"])]
            L.append(rf"{LABELS[k]} & {SEES[k]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Reference results} (\% of rung pairs). \emph{Rise} and \emph{fall}: "
          r"share of a type's declared Increase pairs on which the score strictly rises or falls "
          r"(a tie is neither); \emph{kept}: share of declared Invariance pairs on which it does "
          r"not move (relative tie rule $10^{-10}$; a pairwise judge is asked in both orders, and "
          r"its net vote decides: a pair is kept when the two answers cancel or are both "
          r"``equal'');  \emph{Joint}: share of the \cp{conflict}, \cp{chain} and \cp{sign} ladders "
          r"all three of whose pairs rise; \emph{Hard}: rise rate on the \rfHardN{} hard pairs, on "
          r"which neither composite rises. \emph{Sees}: what the system reads besides the response "
          r"(truth: the factuality labels; stances: the gold stances). The shortcut composite compares factual precision, "
          r"then the 3-phrase count; the three phrases were also chosen after seeing the data. "
          r"Response-only judges are averaged over five runs, the rating "
          r"given truth values over three. $^{\dagger}$Defined after the data were seen. "
          r"95\% intervals, clustered by question, are in App.~\ref{app:reference}.}",
          r"\label{tab:ref-main}", r"\end{table*}"]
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
    # Monotonicity on mined graphs: no miss on a pair whose graphs are ordered as declared.
    for arm in ("graph_gpt6", "graph_gptoss"):
        assert res["dom"][arm + "_miss"].get("forward", 0) == 0, arm
    # The composite agrees with the counts of arr_slot3_eval's own baselines where they overlap.
    evp = os.path.join(E.ROOT, "eval.json")
    if os.path.getmtime(evp) < os.path.getmtime(os.path.join(E.DATA, "items.jsonl")):
        print("check: eval.json is older than the data; skipping the cross-check")
        print("check: ok")
        return
    ev = json.load(open(evp))
    pb = ev.get("pairs_baseline", {}).get("control_precision")
    if pb:
        n_ok = sum(r["ok"] for r in pb if r["type"] in INC)
        assert n_ok == sum(o == "r" for (l, i, j), o in res["S"]["precision"].items()
                           if l in {x["ladder_id"] for x in res["ladders"] if x["type"] in INC}), \
            "precision counts differ from arr_slot3_eval"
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
    args = ap.parse_args()
    if args.cmd == "harness":
        harness(args.scores)
        return
    res = compute()
    report(res)
    check(res)
    if args.cmd == "all":
        write_macros(res)
        write_table(res)
        json.dump({"rates": res["R"], "ci": res["ci"], "diffs": res["diffs"],
                   "dominance": {k: dict(v) for k, v in res["dom"].items()},
                   "noise": res["noise"], "hard": sorted(map(list, res["hard"])),
                   "duplicates": res["dups"]}, open(JSON_OUT, "w"), indent=1)
        print("wrote", MACROS, TABLE, JSON_OUT)


if __name__ == "__main__":
    main()
