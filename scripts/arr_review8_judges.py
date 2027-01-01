"""Review 8 (T1.14, T2.18): tie-robust metrics for every Figure 2 row and fine-scale judges.

No model calls. Every score is decided exactly as in ``scripts/arr_slot3_eval.py`` (its
``pair_rows`` with the relative tie ``REL_TIE``; tau = ``TOL`` on each score's [0, 1] scale), and
intervals are the figures' family bootstrap (``arr_slot3_figures.boot_share``: 2,000 resamples of
families, ``random.Random(0)``, the same percentile indices), extended to ratios of shares by
reusing the same resampled families for every statistic of a row.

Rows: LCS on gold graphs and the four mined arms of Figure 2; on every arm the variants
Lambda-perp (``indep``), Lambda-cl (``lin``), the signed weight sum (``wsum``) and the signed count
(``count``); every single-response baseline and judge of ``arr_slot3_eval.BASELINES``; the fairer
judges of ``run_fair_judges.py`` (1-5 with verdicts, pairwise with and without verdicts, read
from its ``eval.json`` for the pairwise rows); and the existing fine-scale verdict-aware judges
on the same 1,192 responses:

* E6 of the LoCoBench package (``results/locobench_arr_next_package_20261210``): GPT-6, gpt-oss
  and Muse, truth-aware integer 0-100 rating (``locobench_experiments.rating_prompt(item, "truth",
  101)``), five fresh calls per response; the mean of the five calls and, for GPT-6, the first
  call alone (``.../0/1``, a one-call judge);
* R4a (``results/locobench_logprob_20261225``): GLM-5.3, truth-aware 1-5 rating read as the
  probability-weighted mean digit (one call per response).

Per row, on the 540 Increase pairs: rise, fall and tie; rise among the non-tied pairs; net =
rise - fall; on the 888 Invariance pairs the exact kept rate; and joint = the mean of the
Increase rise rate and the Invariance kept rate. Where the score has a [0, 1] scale, the tau
readings too: resolved rise (up by more than tau), kept within tau, and their mean.

    .venv/bin/python scripts/arr_review8_judges.py
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_slot3_eval as E  # noqa: E402

# score_item also computes the mean marginal by brute force (old_readouts), which no row here
# reads; skip it. Every other readout of score_item is computed unchanged.
E.A.old_readouts = lambda ids, pri, rels: {"mean_marginal": float("nan")}

DATA = os.path.join(REPO, "data", "locobench-slot3-test")
ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
FAIR = os.path.join(ROOT, "fair_judges")
E6 = os.path.join(REPO, "results", "locobench_arr_next_package_20261210", "aggregate_scores.json")
R4A = os.path.join(REPO, "results", "locobench_logprob_20261225")
OUT = os.path.join(REPO, "results", "arr2027_review8", "judges")
MACROS = os.path.join(REPO, "docs", "arr2027", "coherence", "numbers_r8_judges.tex")
NBOOT, SEED = 2000, 0  # as arr_slot3_figures.boot_share

ARMS = {"gold": ("Gold", "gold graphs"), "graph_gpt6": ("GraphGpt", "graph-level miner, GPT-6"),
        "graph_gptoss": ("GraphOss", "graph-level miner, gpt-oss"),
        "pair_gptoss": ("PairOss", "pairwise miner, gpt-oss"),
        "pair_llama": ("PairLlama", "pairwise miner, Llama 3.3")}
READOUTS = {"lambda": ("Lam", "LCS", "lcs"), "indep": ("Indep", "Lambda-perp (no interaction)", None),
            "lin": ("Lin", "Lambda-cl (no KL term)", None),
            "wsum": ("Wsum", "Sigma-pm (signed weight sum)", None),
            "count": ("Count", "signed count", None)}
#: Baselines whose score is on [0, 1] (the tau readings apply): the judges (already rescaled
#: (r - 1) / 4 by the baseline runner) and the stance-aware precision.
UNIT_BASELINES = {n for n in E.BASELINES if n.startswith("judge_")} | {"control_precision"}


def jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ------------------------------------------------------------------------------ scores

def score_sources(items, ladders):
    """name -> dict(tag, label, group, value, unit) with value/unit: item id -> float or None."""
    src = {}
    for arm, (atag, alab) in ARMS.items():
        rels = ({iid: E.gold_relations(it) for iid, it in items.items()} if arm == "gold"
                else E.mined_relations(arm))
        sc = {iid: E.score_item(items[iid], r) for iid, r in rels.items()}
        for ro, (rtag, rlab, unit) in READOUTS.items():
            key = "lcs" if ro == "lambda" else ro
            v = {iid: s[key] for iid, s in sc.items()}
            src[f"arm:{arm}:{ro}"] = dict(tag=atag + rtag, label=f"{rlab}, {alab}",
                                          group="ours" if ro == "lambda" else "variant",
                                          value=v, unit=v if unit else None, n_items=len(v))
    base = E.load_baselines()
    base["control_markers"] = {i: {"score": E.marker_score(it["response"])} for i, it in items.items()}
    base["control_markers_full"] = {i: {"score": E.marker_score(it["response"], E.MARKERS_INF_FULL,
                                                                E.MARKERS_INC_FULL)}
                                    for i, it in items.items()}
    base["control_precision"] = {i: {"score": E.precision_score(it)} for i, it in items.items()}
    for name, (btag, blab) in E.BASELINES.items():
        rows = base.get(name)
        if not rows:
            continue
        v = {i: r["score"] for i, r in rows.items()}
        src[f"base:{name}"] = dict(tag="B" + btag, label=blab, group="baseline", value=v,
                                   unit=v if name in UNIT_BASELINES else None, n_items=len(v))
    # The fairer 1-5 judge with verdicts: mean over its three runs, as run_fair_judges eval.
    by = defaultdict(list)
    for r in jsonl(os.path.join(FAIR, "absolute__gpt-6-sol.jsonl")):
        if r.get("ok"):
            by[r["key"][0]].append(r["rating"])
    v = {i: st.mean(x) for i, x in by.items()}
    src["fair:absolute__gpt-6-sol"] = dict(
        tag="FairAbs", label="1-5 rating with verdicts, GPT-6 (3 runs)", group="judge", value=v,
        unit={i: (x - 1) / 4 for i, x in v.items()}, n_items=len(v),
        runs=sorted({len(x) for x in by.values()}))
    # E6: truth-aware 0-100 ratings, GPT-6 / gpt-oss / Muse, mean of five calls (budget 5) and
    # GPT-6's first call (budget 1).
    e6 = json.load(open(E6))
    for model, mtag, mlab in (("gpt6", "Gpt", "GPT-6"), ("gptoss", "Oss", "gpt-oss"),
                              ("muse_none", "Muse", "Muse")):
        for budget, btag in ((5, "Five"), (1, "One")):
            if model != "gpt6" and budget == 1:
                continue
            v = {}
            for iid in items:
                row = e6.get(f"{model}/full/{iid}/0/{budget}")
                if row and row.get("rating") is not None:
                    v[iid] = float(row["rating"])
            src[f"e6:{model}:{budget}"] = dict(
                tag=f"Fine{mtag}{btag}",
                label=f"0-100 rating with verdicts, {mlab} ({budget} call{'s' if budget > 1 else ''})",
                group="judge", value=v, unit={i: x / 100 for i, x in v.items()}, n_items=len(v))
    # The same E6 run's LCS (five-call graph aggregate, the package's own vote/weight rule), a
    # paired reference for the 0-100 judge: same model, same calls per response, same day.
    for model, mtag, mlab in (("gpt6", "Gpt", "GPT-6"), ("gptoss", "Oss", "gpt-oss"),
                              ("muse_none", "Muse", "Muse")):
        v = {}
        for iid in items:
            row = e6.get(f"{model}/full/{iid}/0/5")
            if row and row.get("lcs") is not None:
                v[iid] = float(row["lcs"])
        src[f"e6lcs:{model}:5"] = dict(
            tag=f"SixLcs{mtag}", label=f"LCS, E6 graph aggregate, {mlab} (5 calls)", group="ours",
            value=v, unit=v, n_items=len(v))
    # R4a: GLM-5.3 probability-weighted truth-aware 1-5 rating (one call).
    v = {}
    for r in jsonl(os.path.join(R4A, "absverd__glm-5.3.jsonl")):
        if r.get("ok") and r.get("weighted") is not None:
            v[r["key"][0]] = float(r["weighted"])
    src["r4a:absverd:glm-5.3"] = dict(
        tag="ProbGlm", label="1-5 rating with verdicts, probability-weighted, GLM-5.3 (1 call)",
        group="judge", value=v, unit={i: (x - 1) / 4 for i, x in v.items()}, n_items=len(v))
    return src


def cs_sources(items):
    """CS = exp(Lambda_inf) on gold graphs and the four mined arms (tags <Arm>Cs), from
    ``arr_cs_locobench_supp.item_scores`` (the scorer of tab:ladders), verdict world, on [0, 1]
    (tau on that scale). Kept out of ``score_sources``, which arr_review9_consistency reuses; the
    rows must equal arr_review9_consistency's ``Linf`` rows (checked in ``check_cs``)."""
    import arr_cs_locobench_supp as C
    src = {}
    for arm, (atag, alab) in ARMS.items():
        rels = ({iid: E.gold_relations(it) for iid, it in items.items()} if arm == "gold"
                else E.mined_relations(arm))
        v = {iid: C.item_scores(items[iid], r)["cs_v"] for iid, r in rels.items()}
        src[f"cs:{arm}"] = dict(tag=atag + "Cs", label=f"CS, {alab}", group="ours", value=v,
                                unit=v, n_items=len(v))
    return src


def check_cs(all_rows):
    """The CS rows against arr_review9_consistency's saved Linf rows (pair by pair)."""
    r9 = json.load(open(os.path.join(REPO, "results", "arr2027_review9", "consistency",
                                     "pair_rows.json")))
    bad = []
    for arm in ARMS:
        a = [(r["ladder"], tuple(r["pair"]), r["ok"], r["ok_tol"], r["tie"])
             for r in all_rows[f"cs:{arm}"]]
        b = [(r["ladder"], tuple(r["pair"]), r["ok"], r["ok_tol"], r["tie"])
             for r in r9[f"arm:{arm}:Linf"]]
        if a != b:
            bad.append((f"cs:{arm}", sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))))
    return bad


def rows_of(s, ladders):
    """Every rung pair's outcome under arr_slot3_eval's decision rule (relative REL_TIE)."""
    val, unit = s["value"], s["unit"]
    return E.pair_rows(ladders, lambda i: val.get(i), E.REL_TIE,
                       (lambda i: unit.get(i)) if unit else None, rel=True)


def fair_pair_rows():
    pairs = json.load(open(os.path.join(FAIR, "eval.json")))["pairs"]
    return {"fair:pairwise_verdicts__gpt-6-sol": dict(
                tag="FairPairV", label="pairwise with verdicts, GPT-6 (control)", group="control",
                rows=pairs["pairwise_verdicts__gpt-6-sol"], tol=False),
            "fair:pairwise__gpt-6-sol": dict(
                tag="FairPair", label="pairwise without verdicts, GPT-6 (control)", group="control",
                rows=pairs["pairwise__gpt-6-sol"], tol=False)}


# ------------------------------------------------------------------------------ bootstrap

_DRAWS = {}


def draws(fams):
    """Family resample counts (NBOOT x F), drawn exactly as arr_slot3_figures.boot_share."""
    key = tuple(fams)
    if key not in _DRAWS:
        import random
        rng = random.Random(SEED)
        W = np.zeros((NBOOT, len(fams)), dtype=np.int32)
        for b in range(NBOOT):
            for _ in range(len(fams)):
                W[b, rng.randrange(len(fams))] += 1
        _DRAWS[key] = W
    return _DRAWS[key]


def interval(stats):
    s = np.sort(stats[~np.isnan(stats)])
    n = len(s)
    if not n:  # undefined on every resample (e.g. a score that ties on every pair)
        return float("nan"), float("nan")
    return float(s[int(0.025 * n)]), float(s[int(0.975 * n) - 1])


INC_FIELDS = ("n", "rise", "fall", "tie", "rise_tol")
INV_FIELDS = ("n", "kept", "kept_tol")


def per_family(rows, inc):
    by = {}
    for r in rows:
        if (r["type"] in E.INCREASE) != inc:
            continue
        v = by.setdefault(r["family"], np.zeros(len(INC_FIELDS if inc else INV_FIELDS)))
        if inc:
            fall = not r["ok"] and not r["tie"]
            v += (1, r["ok"], fall, r["tie"], r["ok_tol"])
        else:
            v += (1, r["ok"], r["ok_tol"])
    return by


def metrics(rows, tol):
    inc, inv = per_family(rows, True), per_family(rows, False)
    out = {}

    def stats_inc(M):  # M: (..., fields) sums
        n, rise, fall, tie, rt = (M[..., k] for k in range(5))
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"rise": rise / n, "fall": fall / n, "tie": tie / n,
                    "rise_nontied": rise / (rise + fall), "net": (rise - fall) / n,
                    "rise_tol": rt / n}

    def stats_inv(M):
        n, kept, kt = (M[..., k] for k in range(3))
        return {"kept": kept / n, "kept_tol": kt / n}

    fi = list(inc)
    Vi = np.array([inc[f] for f in fi])
    tot_i = Vi.sum(0)
    pt = stats_inc(tot_i)
    bi = stats_inc(draws(fi) @ Vi)
    fv = list(inv)
    Vv = np.array([inv[f] for f in fv])
    tot_v = Vv.sum(0)
    pv = stats_inv(tot_v)
    bv = stats_inv(draws(fv) @ Vv)
    # Joint: one resample of all families, both groups read on it.
    fa = list(dict.fromkeys(r["family"] for r in rows))
    Ia = np.array([inc.get(f, np.zeros(len(INC_FIELDS))) for f in fa])
    Va = np.array([inv.get(f, np.zeros(len(INV_FIELDS))) for f in fa])
    Wa = draws(fa)
    ji, jv = stats_inc(Wa @ Ia), stats_inv(Wa @ Va)
    joint = {"joint": (pt["rise"] + pv["kept"]) / 2, "joint_tol": (pt["rise_tol"] + pv["kept_tol"]) / 2}
    bj = {"joint": (ji["rise"] + jv["kept"]) / 2, "joint_tol": (ji["rise_tol"] + jv["kept_tol"]) / 2}
    for k in pt:
        out[k] = (float(pt[k]), *interval(bi[k]))
    for k in pv:
        out[k] = (float(pv[k]), *interval(bv[k]))
    for k in joint:
        out[k] = (float(joint[k]), *interval(bj[k]))
    if not tol:
        for k in ("rise_tol", "kept_tol", "joint_tol"):
            out.pop(k)
    c = tot_i.astype(int)
    out["counts"] = {"inc": int(c[0]), "rise": int(c[1]), "fall": int(c[2]), "tie": int(c[3]),
                     "nontied": int(c[1] + c[2]), "inv": int(tot_v[0]), "kept": int(tot_v[1])}
    return out


# ------------------------------------------------------------------------------ checks

def check_against_published(src, ladders, all_rows):
    """The recomputed rows must equal the ones Figure 2 is drawn from."""
    ev = json.load(open(os.path.join(ROOT, "eval.json")))
    bad = []
    for name, rows in all_rows.items():
        kind = name.split(":")[0]
        if kind == "arm":
            _, arm, ro = name.split(":")
            ref = ev["pairs"].get(arm, {}).get(ro)
        elif kind == "base":
            ref = ev["pairs_baseline"].get(name.split(":", 1)[1])
        elif name == "fair:absolute__gpt-6-sol":
            ref = json.load(open(os.path.join(FAIR, "eval.json")))["pairs"]["absolute__gpt-6-sol"]
        else:
            continue
        if ref is None:
            bad.append((name, "missing in published json"))
            continue
        a = [(r["ladder"], tuple(r["pair"]), r["ok"], r["tie"]) for r in rows]
        b = [(r["ladder"], tuple(r["pair"]), r["ok"], r["tie"]) for r in ref]
        if a != b:
            bad.append((name, sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))))
    # The bootstrap reproduces boot_share on single shares.
    from arr_slot3_figures import boot_share
    r = all_rows["arm:graph_gpt6:lambda"]
    inc = [x for x in r if x["type"] in E.INCREASE]
    m = metrics(r, True)
    ref = boot_share(inc, "ok")
    assert all(abs(x - y) < 1e-12 for x, y in zip(ref, m["rise"])), (ref, m["rise"])
    ref = boot_share(inc, "falls")
    assert all(abs(x - y) < 1e-12 for x, y in zip(ref, m["fall"])), (ref, m["fall"])
    return bad


# ------------------------------------------------------------------------------ output

PCT_KEYS = ("rise", "fall", "tie", "rise_nontied", "net", "kept", "joint", "rise_tol",
            "kept_tol", "joint_tol")
MTAG = {"rise": "Rise", "fall": "Fall", "tie": "Tie", "rise_nontied": "NonTied", "net": "Net",
        "kept": "Kept", "joint": "Joint", "rise_tol": "RiseTol", "kept_tol": "KeptTol",
        "joint_tol": "JointTol"}
MDESC = {"rise": "Increase pairs on which the score rises (%)",
         "fall": "Increase pairs on which the score falls (%)",
         "tie": "Increase pairs on which the score ties (%)",
         "rise_nontied": "rises among the non-tied Increase pairs (%)",
         "net": "net = rise minus fall on Increase pairs (percentage points)",
         "kept": "Invariance pairs kept exactly (%)",
         "joint": "joint = mean of Increase rise rate and exact Invariance kept rate (%)",
         "rise_tol": "Increase pairs on which the [0,1] score rises by more than tau (%)",
         "kept_tol": "Invariance pairs kept within tau on the [0,1] score (%)",
         "joint_tol": "mean of resolved rise rate and within-tau kept rate (%)"}


def pct(x):
    if x != x:  # undefined (nan)
        return "---"
    v = round(100 * x)
    return f"\\textminus{{}}{-v}" if v < 0 else f"{v}"


def write_macros(res, meta):
    L = ["% Generated by scripts/arr_review8_judges.py -- do not edit by hand.",
         "% Review 8 (T1.14, T2.18): tie-robust metrics on LoCoBench test (results/arr2027_review8/judges).",
         "% Rounded percentages; Lo/Hi are 95% family-bootstrap intervals (2,000 resamples).",
         "% Negative values are typeset with \\textminus."]

    def m(name, val, comment):
        assert name.isalpha(), name
        L.append(f"\\newcommand{{\\rj{name}}}{{{val}}}% {comment}")

    m("NInc", meta["n_inc"], "number of declared Increase rung pairs")
    m("NInv", meta["n_inv"], "number of Invariance rung pairs")
    m("NItems", f"{meta['n_items']:,}".replace(",", "{,}"), "responses scored by every row")
    m("NBoot", f"{NBOOT:,}".replace(",", "{,}"), "bootstrap resamples of families")
    m("FineCalls", 5, "calls per response of the existing GPT-6 0-100 verdict-aware judge (E6)")
    m("FineAbsRuns", 3, "runs per response of the 1-5 verdict-aware judge of Figure 2")
    m("PaidCalls", 0, "new paid model calls made for this analysis")
    for name, r in res.items():
        t, lab = r["tag"], r["label"]
        for k in PCT_KEYS:
            if k not in r["metrics"]:
                continue
            p, lo, hi = r["metrics"][k]
            m(f"{t}{MTAG[k]}", pct(p), f"{lab}: {MDESC[k]}")
            m(f"{t}{MTAG[k]}Lo", pct(lo), f"{lab}: lower 95% bound of {MTAG[k]}")
            m(f"{t}{MTAG[k]}Hi", pct(hi), f"{lab}: upper 95% bound of {MTAG[k]}")
        c = r["metrics"]["counts"]
        m(f"{t}NonTiedN", c["nontied"], f"{lab}: number of non-tied Increase pairs")
        m(f"{t}Counts", f"{c['rise']}/{c['fall']}/{c['tie']}",
          f"{lab}: rise/fall/tie counts on the {c['inc']} Increase pairs")
    names = [l.split("}")[0] for l in L if l.startswith("\\newcommand")]
    assert len(names) == len(set(names)), "duplicate macro"
    open(MACROS, "w").write("\n".join(L) + "\n")
    return len(names)


def table(res):
    hdr = ("| row | n inc | rise | fall | tie | rise / non-tied | net | kept | joint | "
           "rise>tau | kept<=tau | joint tau |")
    L = [hdr, "|" + "---|" * 12]

    def f(r, k):
        if k not in r["metrics"]:
            return "--"
        p, lo, hi = r["metrics"][k]
        return f"{100 * p:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    for r in res.values():
        L.append(f"| {r['label']} | {r['metrics']['counts']['inc']} | "
                 + " | ".join(f(r, k) for k in PCT_KEYS) + " |")
    return "\n".join(L)


# ------------------------------------------------------------------------------ new judge runs

import run_fair_judges as F  # noqa: E402

RAW = os.path.join(OUT, "raw")
MODEL = "gpt-6-sol"
_TAIL5 = ("Rate the response's logical coherence from 1 (lowest) to 5 (highest). Reason briefly, then give\n"
          "your rating as a single digit in square brackets, for example [3].")
_TAIL100 = ("Rate the response's logical coherence from 0 (lowest) to 100 (highest). Reason briefly, then give\n"
            "your rating as an integer in square brackets, for example [50].")
#: The Figure 2 verdict-aware judge (run_fair_judges.ABSOLUTE, the CONSTRUCT prompt) on a 0-100
#: scale: identical except for the last sentence (the scale, the answer format and its example).
ABSOLUTE100 = """You will read a response and the claims it makes, each marked TRUE or FALSE by a
fact-check.

{construct}

Claims:
{claims}

Response:
{response}

Rate the response's logical coherence from 0 (lowest) to 100 (highest). Reason briefly, then give
your rating as an integer in square brackets, for example [50]."""
assert F.ABSOLUTE.count(_TAIL5) == 1 and ABSOLUTE100 == F.ABSOLUTE.replace(_TAIL5, _TAIL100)

#: run name -> (template, scale, seeds written by this script). The 1-5 run adds seeds 3 and 4 to
#: the three of run_fair_judges (fair_judges/absolute__gpt-6-sol.jsonl, left untouched).
RUNS = {"absolute100": (ABSOLUTE100, 100, range(5)), "absolute5extra": (F.ABSOLUTE, 5, range(3, 5))}


def gateway_generate():
    """prompt -> (text, logprob content), the path of run_fair_judges (Mellea instruct through
    make_backend_generate, logprobs requested, gateway cache bypassed), on the gateway host of
    ANTHROPIC_BASE_URL (the host in configs/rits_models.json is stale)."""
    from fact_reasoner.env import load_dotenv
    load_dotenv(verbose=False)
    assert os.getenv("LOCOBENCH_NO_CACHE"), "set LOCOBENCH_NO_CACHE=1"
    from fact_reasoner.backends import build_backend
    from fact_reasoner.coherence_baselines.judges import make_backend_generate
    be = build_backend("openai", model_id="azure/gpt-6-sol",
                       base_url=os.environ["ANTHROPIC_BASE_URL"].rstrip("/") + "/v1",
                       api_key=os.environ["ANTHROPIC_AUTH_TOKEN"])
    return make_backend_generate(be)


def _tok(t):
    return (t.get("token") if isinstance(t, dict) else getattr(t, "token", "")) or ""


def _lp(t):
    return t.get("logprob") if isinstance(t, dict) else getattr(t, "logprob", None)


def _top(t):
    return (t.get("top_logprobs") if isinstance(t, dict) else getattr(t, "top_logprobs", None)) or []


def digit_weights(content, rating):
    """Probability-weighted 1-5 reading, as R4a: the last token whose text (brackets, asterisks
    and spaces stripped) is the parsed digit; its top alternatives reduced the same way, digit
    probabilities summed and renormalized. None if the logprobs are absent."""
    import math
    if not content:
        return None
    clean = lambda s: s.strip().strip("[]*").strip()  # noqa: E731
    for t in reversed(content):
        if clean(_tok(t)) == str(rating):
            p = defaultdict(float)
            alts = _top(t) or [t]
            for a in alts:
                d = clean(_tok(a))
                if d in {"1", "2", "3", "4", "5"} and _lp(a) is not None:
                    p[d] += math.exp(_lp(a))
            z = sum(p.values())
            if not z:
                return None
            p = {k: v / z for k, v in p.items()}
            return {"weighted": sum(int(k) * v for k, v in p.items()), "p": p,
                    "n_alts": len(alts)}
    return None


def cmd_run(run, limit=None, workers=16):
    tmpl, scale, seeds = RUNS[run]
    items, _ = F.load_loco()
    gen = gateway_generate()
    rx = F._NUM if scale == 100 else F._DIGIT
    jobs = [{"key": [iid, s], "iid": iid} for iid in sorted(items) for s in seeds]
    if limit:
        jobs = jobs[:limit]

    def worker(job):
        it = items[job["iid"]]
        text, content = gen(tmpl.format(construct=F.CONSTRUCT, claims=F.claims_block(it),
                                        response=it["response"].strip()))
        m = rx.findall(text)
        r = int(m[-1]) if m and (1 if scale == 5 else 0) <= int(m[-1]) <= scale else None
        row = {"key": job["key"], "ok": r is not None, "rating": r, "tail": text[-300:],
               "has_logprobs": bool(content)}
        if scale == 5 and r is not None:
            row["prob"] = digit_weights(content, r)
        return row

    F.run_jobs(jobs, os.path.join(RAW, f"{run}__{MODEL}.jsonl"), worker, workers)
    return 0


def new_judge_sources(items):
    """Score sources for the new runs (only items with every seed)."""
    def runs(path, lo=None):
        by = defaultdict(dict)
        if os.path.exists(path):
            for r in jsonl(path):
                if r.get("ok"):
                    by[r["key"][0]][r["key"][1]] = r
        return by
    out = {}
    h = runs(os.path.join(RAW, f"absolute100__{MODEL}.jsonl"))
    for k, tag, lab in ((5, "ConstructHundred", "5 calls"), (1, "ConstructHundredOne", "1 call")):
        v = {i: st.mean(d[s]["rating"] for s in range(k)) for i, d in h.items()
             if all(s in d for s in range(k))}
        if len(v) >= 0.95 * len(items):  # a row only once (nearly) every response is rated
            out[f"construct100:gpt6:{k}"] = dict(
                tag=tag, label=f"0-100 rating with verdicts, construct prompt, GPT-6 ({lab})",
                group="judge", value=v, unit={i: x / 100 for i, x in v.items()}, n_items=len(v))
    old = runs(os.path.join(FAIR, f"absolute__{MODEL}.jsonl"))
    new = runs(os.path.join(RAW, f"absolute5extra__{MODEL}.jsonl"))
    v = {}
    for i in items:
        d = {**old.get(i, {}), **new.get(i, {})}
        if all(s in d for s in range(5)):
            v[i] = st.mean(d[s]["rating"] for s in range(5))
    if len(v) >= 0.95 * len(items):
        out["fair:absolute5__gpt-6-sol"] = dict(
            tag="FairAbsFive", label="1-5 rating with verdicts, GPT-6 (5 runs)", group="judge",
            value=v, unit={i: (x - 1) / 4 for i, x in v.items()}, n_items=len(v))
    for seeds, tag, lab in (((3,), "FairAbsProbOne", "1 call"), ((3, 4), "FairAbsProbTwo", "2 calls")):
        v = {}
        for i, d in new.items():
            ws = [d[s].get("prob") for s in seeds if s in d]
            if len(ws) == len(seeds) and all(ws):
                v[i] = st.mean(w["weighted"] for w in ws)
        if len(v) >= 0.95 * len(items):
            out[f"fairprob:absolute5:{len(seeds)}"] = dict(
                tag=tag, label=f"1-5 rating with verdicts, probability-weighted, GPT-6 ({lab})",
                group="judge", value=v, unit={i: (x - 1) / 4 for i, x in v.items()}, n_items=len(v))
    return out


def main() -> int:
    E.DATA, E.ROOT = DATA, ROOT
    items, fams, ladders = E.load()
    src = score_sources(items, ladders)
    src.update(new_judge_sources(items))
    src.update(cs_sources(items))
    all_rows = {name: rows_of(s, ladders) for name, s in src.items()}
    res = {}
    for name, s in src.items():
        res[name] = dict(tag=s["tag"], label=s["label"], group=s["group"], n_items=s["n_items"],
                         metrics=metrics(all_rows[name], s["unit"] is not None))
        if "runs" in s:
            res[name]["runs"] = s["runs"]
    for name, s in fair_pair_rows().items():
        all_rows[name] = s["rows"]
        res[name] = dict(tag=s["tag"], label=s["label"], group=s["group"],
                         n_items=None, metrics=metrics(s["rows"], False))
    bad = check_against_published(src, ladders, all_rows) + check_cs(all_rows)
    n_inc = sum(r["type"] in E.INCREASE for r in all_rows["arm:gold:lambda"])
    n_inv = len(all_rows["arm:gold:lambda"]) - n_inc
    meta = dict(n_inc=n_inc, n_inv=n_inv, n_items=len(items), n_boot=NBOOT, seed=SEED,
                rel_tie=E.REL_TIE, tau=E.TOL, published_mismatches=bad,
                sources={"e6": E6, "r4a": R4A, "fair": FAIR, "eval": os.path.join(ROOT, "eval.json")})
    os.makedirs(OUT, exist_ok=True)
    json.dump({"meta": meta, "rows": res}, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    with open(os.path.join(OUT, "pair_rows.json"), "w") as fh:
        json.dump(all_rows, fh)
    tab = table(res)
    open(os.path.join(OUT, "metrics.md"), "w").write(
        "# Review 8 tie-robust metrics (LoCoBench test)\n\n"
        f"{n_inc} Increase pairs, {n_inv} Invariance pairs; values in %, 95% family-bootstrap "
        f"intervals ({NBOOT} resamples). net in percentage points. Generated by "
        "scripts/arr_review8_judges.py.\n\n" + tab + "\n")
    k = write_macros(res, meta)
    print(tab)
    print(f"\nmismatches vs published rows: {bad}")
    print(f"wrote {k} macros to {os.path.relpath(MACROS, REPO)}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("run", choices=sorted(RUNS))
        ap.add_argument("--limit", type=int, default=None)
        ap.add_argument("--workers", type=int, default=16)
        a = ap.parse_args()
        raise SystemExit(cmd_run(a.run, a.limit, a.workers))
    raise SystemExit(main())
