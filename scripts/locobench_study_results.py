"""The LoCoBench human study: the registered analysis on every annotator's exports.

Runs the registered analysis (``locobench_study_analyze.analyze``) on the exports in
``docs/arr2027/locobench/study/locobench-study/exports`` (one folder per annotator, as the
analyzer expects) and writes, for Sec. 5.5, App. D and supplement SD of the paper:

* ``docs/arr2027/locobench/numbers_study_results.tex``: macros with prefix ``\\sr``;
* ``docs/arr2027/locobench/figures/fig_study.pdf`` (and a PNG preview in /tmp).

Deviation D16 (pre-registration): the headline analysis uses every annotator's readings, the
addendum annotator included (``PRIMARY_ALL``); the registered analysis of D8, on annotators 1-4 with
annotator 5 only as a substitute, is reported alongside as a robustness check (``\\srReg...``).

Only aggregate counts are written; no item-level answer is printed. Readers are named A, B, C, ...
in the order of their annotator numbers.

    uv run --with matplotlib .venv/bin/python scripts/locobench_study_results.py
"""

from __future__ import annotations

import collections
import itertools
import math
import statistics
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import locobench_study_analyze as Z  # noqa: E402
import locobench_study_build as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/locobench"
STUDY = PAPER / "study/locobench-study"
EXPORTS = STUDY / "exports"
PREVIEW = Path("/tmp/locobench-figures")
TYPES = ("CONFLICT", "CHAIN", "SIGN", "CONTROL")
HIGH = "#257de0"  # panel (a) bars; panel (b) uses a lighter tint so the reader dots stand out
INK, INK2 = "#1a1a1a", "#666666"
WORDS = "zero one two three four five six seven eight nine ten".split()
NAMES = "ABCDE"
# D16: the headline analysis uses every reader; False restores the registered D8 rater set.
PRIMARY_ALL = True

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def per_reader(key, ex):
    """Aggregates the registered analysis does not report: each reader's Task 1 readings and
    Task 2 preferences, on the items both readers saw (§7 drops the rest)."""
    t1 = collections.defaultdict(list)
    for a, t, ans, _ in ex["task1"]:
        k = key["task1"].get(t)
        if k and not k["check"] and Z.complete("task1", ans):
            ok, other, _got = Z.rater_ok(k, ans)
            t1[t].append((a, ok, other))
    t2 = collections.defaultdict(list)
    for a, t, ans, _ in ex["task2"]:
        k = key["task2"].get(t)
        if not k or k["check"] or not Z.complete("task2", ans):
            continue
        p = Z.PREF[ans["preference"]]
        chosen = None if p == "=" else (k["a_is_rung"] if p == "A" else k["b_is_rung"])
        s = 0 if chosen is None else (1 if chosen == max(k["rungs"]) else -1)
        t2[(k["ladder"], tuple(k["rungs"]))].append((a, k["type"], s))
    readers = sorted({a for v in t1.values() for a, *_ in v} | {a for v in t2.values() for a, *_ in v})
    shared = [v for v in t1.values() if len(v) >= Z.MIN_RATERS]
    seen = collections.Counter(a for v in shared for a, _o, _x in v)
    ok = collections.Counter(a for v in shared for a, o, _x in v if o)
    other = collections.Counter(a for v in shared for a, _o, x in v if x)
    pref = collections.Counter((ty, a, s) for v in t2.values() if len(v) >= Z.MIN_RATERS
                               for a, ty, s in v)
    n = collections.Counter(ty for v in t2.values() if len(v) >= Z.MIN_RATERS for ty in [v[0][1]])
    def primary(v):
        # Readers in the primary analysis: the registered raters present, plus the addendum
        # annotator in place of a missing one (D8).
        regs = sum(a in B.ANNOTATORS for a, *_ in v)
        return regs + (regs < Z.RATERS and any(a not in B.ANNOTATORS for a, *_ in v))
    t2_shared = [v for v in t2.values() if len(v) >= Z.MIN_RATERS]
    sizes = {"task1": collections.Counter(primary(v) for v in shared),
             "task2": collections.Counter(primary(v) for v in t2_shared),
             "task1_all": collections.Counter(len(v) for v in shared),
             "task2_all": collections.Counter(len(v) for v in t2_shared)}
    return readers, seen, ok, other, pref, n, sizes


def figure(R, readers, pref, n):
    """Figure 4: (a) Task 1 fillers read as intended, by committee verdict; (b) one row per ladder type, a bar for the share of
    pairs whose majority gives the declared answer and a dot per reader for the share of their own
    judgments that do (declared order on increasing types, "about equal" on CONTROL)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 2.9), layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 2.35]})
    h1, h4 = R["H1"], R["H4"]
    rej_pass = R["_rejected_pass"]
    rows = [("Admitted", h1["pass"], h1["n"], h4["human_pass_of_admitted"]),
            ("Rejected", rej_pass[0], rej_pass[1], Z.wilson(*rej_pass))]
    for i, (lab, k, m, ci) in enumerate(rows):
        y = len(rows) - 1 - i
        a1.barh(y, 100 * ci[0], height=.55, color=HIGH)
        a1.errorbar(100 * ci[0], y, xerr=[[100 * (ci[0] - ci[1])], [100 * (ci[2] - ci[0])]],
                    fmt="none", ecolor=INK, capsize=2.5, linewidth=.9)
        a1.text(101.5, y, f"{k}/{m}", va="center", fontsize=7, color=INK)
    a1.axvline(100 * Z.H1_NULL, color=INK2, linestyle="--", linewidth=.8)
    a1.text(100 * Z.H1_NULL - 1, 1.42, f"H1 threshold {100 * Z.H1_NULL:.0f}%", ha="right",
            va="bottom", fontsize=6.5, color=INK2)
    a1.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    a1.set_xlim(0, 112)
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_ylim(-.5, 1.85)
    a1.tick_params(axis="y", length=0)
    a1.set_xlabel("Fillers read as intended by a reader majority (%)", fontsize=7)
    a1.set_title("(a) Task 1: filler readings, by committee verdict", fontsize=7.5, loc="left")
    # (b) Task 2
    h2, h3 = R["H2"], R["H3"]
    major = {ty: (h2[ty]["agree"], h2[ty]["n"]) for ty in ("CONFLICT", "CHAIN", "SIGN")}
    major["CONTROL"] = (round(h3["equal_majority_ci"][0] * h3["n"]), h3["n"])
    BAR = "#a9cbf2"
    for i, ty in enumerate(TYPES):
        y = len(TYPES) - 1 - i
        k, m = major[ty]
        a2.barh(y, 100 * k / m, height=.74, color=BAR, zorder=1)
        a2.text(105, y, f"{k}/{m}", va="center", fontsize=7, color=INK)
        want = 0 if ty == "CONTROL" else 1
        vals = []
        for a in readers:
            tot = sum(pref[(ty, a, s_)] for s_ in (1, 0, -1))
            if tot:
                vals.append((100 * pref[(ty, a, want)] / tot, NAMES[readers.index(a)]))
        vals.sort()
        # Readers within one dot width of each other are spread vertically so no dot hides another.
        offs, prev, run = [], None, 0
        for v, _nm in vals:
            run = run + 1 if prev is not None and v - prev < 4.5 else 0
            offs.append((0, .34, -.34)[run % 3])
            prev = v
        for (v, nm), dy in zip(vals, offs):
            a2.scatter(v, y + dy, s=36, color=INK, edgecolor="white", linewidth=.7, zorder=3,
                       clip_on=False)
            a2.text(v, y + dy, nm, ha="center", va="center_baseline", fontsize=5, color="white",
                    fontweight="bold", zorder=4)
    a2.set_yticks(range(len(TYPES)), list(reversed(TYPES)), fontsize=7)
    a2.tick_params(axis="y", length=0)
    a2.set_xlim(-2, 115)
    a2.set_xticks([0, 25, 50, 75, 100])
    a2.spines["bottom"].set_bounds(0, 100)
    a2.set_ylim(-.6, len(TYPES) - .4)
    a2.set_xlabel("Judgments giving the declared answer (%)", fontsize=7)
    a2.set_title("(b) Task 2: which version is more coherent?", fontsize=7.5, loc="left", pad=11)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=BAR, label="pairs, majority vote"),
                       Line2D([], [], marker="o", linestyle="", markersize=4.5, color=INK,
                              markeredgecolor="white", label="each reader (A–E)")],
              fontsize=6.5, ncol=2, frameon=False, loc="lower left",
              bbox_to_anchor=(-.02, .99), handlelength=1, columnspacing=1.2, borderaxespad=0)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / "figures/fig_study.pdf", metadata={"CreationDate": None})
    fig.savefig(PREVIEW / "fig_study.png", dpi=200)
    plt.close(fig)


def fmt_p(p):
    if p < 0.001:
        return "$p<0.001$"
    return f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"


def macros(R, M, readers, seen, ok, other, pref, n, sizes, A, primary_readers, extra=None):
    h1, h2, h3, h4 = R["H1"], R["H2"], R["H3"], R["H4"]
    rej = R["_rejected_pass"]
    fillers = h1["n"] + rej[1]
    miss = {NAMES[i]: seen[a] - ok[a] for i, a in enumerate(readers)}
    worst = max(miss, key=miss.get)
    out = {
        "Readers": WORDS[len(primary_readers)],
        "ReadersCap": WORDS[len(primary_readers)].capitalize(),
        "ReadersAll": WORDS[len(readers)],
        "ReadersAllCap": WORDS[len(readers)].capitalize(),
        "ReaderMostMiss": worst,
        "ReaderOthersMissMax": max(v for k, v in miss.items() if k != worst),
        "CheckFailsMax": WORDS[max(R["check_fails"].values(), default=0)],
        "Excluded": WORDS[len(R["excluded"])],
        "Fillers": fillers, "Admitted": h1["n"], "Rejected": rej[1],
        "FillersThree": sizes["task1"][3], "FillersTwo": sizes["task1"][2],
        "PairsThree": sizes["task2"][3], "PairsTwo": sizes["task2"][2],
        "FillersFour": sizes["task1_all"][4], "PairsFour": sizes["task2_all"][4],
        "FillersDropped": R["dropped"]["task1"], "PairsDropped": R["dropped"]["task2"],
        "Families": h2["all"]["n_ladders"],
        "Pairs": h2["all"]["n"] + h3["n"], "IncPairs": h2["all"]["n"], "CtlPairs": h3["n"],
        "HOnePass": h1["pass"], "HOneRate": round(100 * h1["rate_ci"][0]),
        "HOneLo": round(100 * h1["rate_ci"][1]), "HOneHi": round(100 * h1["rate_ci"][2]),
        "HOneExactP": fmt_p(h1["p"]),
        "HOneWeighted": round(100 * h1["weighted_rate"]),
        "HOneLB": f"{h1['weighted_lb']:.2f}",
        "RejPass": rej[0], "RejPassRate": round(100 * rej[0] / rej[1]),
        "HFourKappa": f"{h4['kappa']:.2f}",
        "HFourAgree": round(100 * h4["agree_ci"][0]),
        "HFourAgreeLo": round(100 * h4["agree_ci"][1]), "HFourAgreeHi": round(100 * h4["agree_ci"][2]),
        "HFourWAdmitted": round(100 * h4["weighted_admitted"]),
        "HFourWRejected": round(100 * h4["weighted_rejected"]),
        "TwoAgree": h2["all"]["agree"], "TwoTie": h2["all"]["tie"],
        "TwoDisagree": h2["all"]["disagree"],
        "TwoAgreeRate": round(100 * h2["all"]["agree_cluster_ci"][0]),
        "TwoAgreeLo": round(100 * h2["all"]["agree_cluster_ci"][1]),
        "TwoAgreeHi": round(100 * h2["all"]["agree_cluster_ci"][2]),
        "TwoPerm": fmt_p(h2["all"]["p_perm"]),
        "ThreeEqual": round(100 * h3["equal_majority_ci"][0]),
        "ThreeEqualLo": round(100 * h3["equal_majority_cluster_ci"][1]),
        "ThreeEqualHi": round(100 * h3["equal_majority_cluster_ci"][2]),
        "ThreeLater": h3["later_rung"], "ThreeEarlier": h3["earlier_rung"],
        "ThreeSideP": fmt_p(h3["p_side"]),
        "AlphaLink": f"{R['alpha_link']:.2f}", "AlphaCoupling": f"{R['alpha_link_coupling']:.2f}",
        "AlphaPref": f"{R['alpha_pref']:.2f}",
    }
    # The other rater set: the registered analysis (D8) when the headline uses every reader (D16).
    out.update({
        "RegHOnePass": A["H1"]["pass"], "RegHOneLB": f"{A['H1']['weighted_lb']:.2f}",
        "RegTwoAgree": A["H2"]["all"]["agree"], "RegTwoPerm": fmt_p(A["H2"]["all"]["p_perm"]),
        "RegThreeEqual": round(100 * A["H3"]["equal_majority_ci"][0]),
        "RegThreeEarlier": A["H3"]["earlier_rung"], "RegThreeLater": A["H3"]["later_rung"],
        "RegThreeSideP": fmt_p(A["H3"]["p_side"]),
        "RegKappa": f"{A['H4']['kappa']:.2f}",
        "RegAlphaLink": f"{A['alpha_link']:.2f}", "RegAlphaPref": f"{A['alpha_pref']:.2f}",
    })
    for i, a in enumerate(readers):
        name = NAMES[i]
        out[f"Reader{name}Seen"] = seen[a]
        out[f"Reader{name}Ok"] = ok[a]
        out[f"Reader{name}Other"] = other[a]
        for ty in ("CONFLICT", "CHAIN", "SIGN", "CONTROL"):
            for s, word in ((1, "Higher"), (0, "Equal"), (-1, "Lower")):
                out[f"{ty.title()}{name}{word}"] = pref[(ty, a, s)]
    for ty in ("CONFLICT", "CHAIN", "SIGN"):
        out[ty.title() + "Agree"] = h2[ty]["agree"]
        out[ty.title() + "Tie"] = h2[ty]["tie"]
        out[ty.title() + "N"] = h2[ty]["n"]
        out[ty.title() + "Holm"] = fmt_p(h2[ty]["p_holm"])
        # Ladder-cluster bootstrap interval of the per-type agreement rate (Table 18 promises it).
        lo, hi = h2[ty]["agree_cluster_ci"][1:] if len(h2[ty]["agree_cluster_ci"]) == 3 else h2[ty]["agree_cluster_ci"]
        out[ty.title() + "AgreeLo"] = round(100 * lo)
        out[ty.title() + "AgreeHi"] = round(100 * hi)
    for ((r, kd), word) in zip(B.COMBOS, ("ConflictLinked", "ConflictNone", "ChainLinked", "ChainNone",
                                         "SignRefute", "SignNone", "SignDerive",
                                         "ControlOne", "ControlTwo", "ControlThree")):
        k, m = h1["by_combo"][f"{r}/{kd}"]
        out[f"Combo{word}Pass"], out[f"Combo{word}N"] = k, m
    for name, metric in (("Gold", "gold:lambda"), ("LcsGpt", "graph_gpt6:lambda"),
                         ("LcsOss", "graph_gptoss:lambda"),
                         ("DirectGpt", "judge_direct@gpt-6-sol"),
                         ("GevalGpt", "judge_geval@gpt-6-sol"),
                         ("DirectOss", "judge_direct@gpt-oss-120b"),
                         ("GevalOss", "judge_geval@gpt-oss-120b"),
                         ("Length", "control_length"), ("Markers", "control_markers_full"),
                         ("Precision", "control_precision")):
        out["Metric" + name] = M[metric]["agree"]
        out["MetricPairs"] = M[metric]["n"]
    out.update(extra or {})
    lines = ["% Generated by scripts/locobench_study_results.py -- do not edit.",
             "% The human study: every annotator's readings (D16); \\srReg... is the registered analysis."]
    for k, v in out.items():
        assert not any(ch.isdigit() for ch in k), k
        lines.append(f"\\newcommand{{\\sr{k}}}{{{v}}}")
    (PAPER / "numbers_study_results.tex").write_text("\n".join(lines) + "\n")
    return out


def rejected_pass(R):
    """Rejected fillers that pass with people (H4's other cell), as a count."""
    n_rej = R["H4"]["n"] - R["H1"]["n"]
    fail_rej = round(R["H4"]["human_fail_of_rejected"][0] * n_rej)
    return (n_rej - fail_rej, n_rej)


def bt_strengths(wins, n_items=3, iters=500):
    """Bradley-Terry strengths by the MM algorithm. ``wins[(i, j)]``: wins of i over j (ties count
    half to each side); a pseudo-count of one half tie per pair keeps every strength finite."""
    w = collections.defaultdict(float, wins)
    for i, j in itertools.combinations(range(n_items), 2):
        w[(i, j)] += .25
        w[(j, i)] += .25
    th = [1.0] * n_items
    for _ in range(iters):
        new = []
        for i in range(n_items):
            num = sum(w[(i, j)] for j in range(n_items) if j != i)
            den = sum((w[(i, j)] + w[(j, i)]) / (th[i] + th[j]) for j in range(n_items) if j != i)
            new.append(num / den)
        g = math.exp(sum(math.log(x) for x in new) / n_items)
        th = [x / g for x in new]
    return th


def kendall_declared(th):
    """Kendall tau between fitted strengths and the declared order 0 < 1 < 2 (ties in strength
    count zero)."""
    c = d = 0
    for i, j in itertools.combinations(range(len(th)), 2):
        diff = th[j] - th[i]
        if abs(diff) < 1e-9:
            continue
        c, d = (c + 1, d) if diff > 0 else (c, d + 1)
    return (c - d) / (len(th) * (len(th) - 1) / 2)


def headline_view(key, ex, excluded=()):
    """The rater set of the headline analysis: every reader (D16), or the D8 registered view."""
    if PRIMARY_ALL:
        return {task: [r for r in rows if r[0] not in excluded] for task, rows in ex.items()}
    return Z.registered_view(key, ex, set(excluded), set(B.ANNOTATORS))


def extras(key, ex):
    """Descriptive and secondary analyses on the headline rater set (D16): judgment-level
    agreement and pairwise reader agreement per type, Bradley-Terry strengths per ladder (pre-registered
    secondary), and the truth-aware and pairwise judges rescored against the reader majority."""
    ex = headline_view(key, ex)
    per_type = collections.Counter()
    units = collections.defaultdict(list)
    wins = collections.defaultdict(lambda: collections.defaultdict(float))
    lad_type = {}
    for a, t, ans, _ in ex["task2"]:
        k = key["task2"].get(t)
        if not k or k["check"] or not Z.complete("task2", ans):
            continue
        p = Z.PREF[ans["preference"]]
        chosen = None if p == "=" else (k["a_is_rung"] if p == "A" else k["b_is_rung"])
        lo, hi = min(k["rungs"]), max(k["rungs"])
        s = 0 if chosen is None else (1 if chosen == hi else -1)
        per_type[(k["type"], s)] += 1
        u = (k["ladder"], tuple(k["rungs"]))
        units[(k["type"], u)].append(s)
        lad_type[k["ladder"]] = k["type"]
        W = wins[k["ladder"]]
        if s == 0:
            W[(lo, hi)] += .5
            W[(hi, lo)] += .5
        else:
            W[(hi, lo) if s > 0 else (lo, hi)] += 1
    out = {}
    inc = ("CONFLICT", "CHAIN", "SIGN")
    for ty in inc + ("CONTROL",):
        for s, word in ((1, "Higher"), (0, "Equal"), (-1, "Lower")):
            out[f"Judge{ty.title()}{word}"] = per_type[(ty, s)]
        sub = {u: v for (t2, u), v in units.items() if t2 == ty}
        # Pairwise percent agreement (per-type alpha is uninformative: within a type almost
        # every judgment takes the same value, the prevalence effect).
        agree = pairs = 0
        for v in sub.values():
            for x, y in itertools.combinations(v, 2):
                pairs += 1
                agree += x == y
        out[f"PairAgree{ty.title()}"] = round(100 * agree / pairs) if pairs else 0
        # Chance-corrected agreement within the type: Krippendorff's nominal alpha and Gwet's AC1
        # (AC1 is less sensitive to prevalence). Units with one reading carry no information.
        vals = [v for v in sub.values() if len(v) >= 2]
        cats = (1, 0, -1)
        tot = sum(len(v) for v in vals)
        pi = {c: sum(v.count(c) for v in vals) / tot for c in cats} if tot else {}
        if tot:
            do = sum(sum(v.count(c) * (len(v) - v.count(c)) for c in cats) / (len(v) - 1)
                     for v in vals) / tot
            de = sum(pi[c] * (1 - pi[c]) for c in cats) * tot / (tot - 1)
            alpha = 1 - do / de if de else float("nan")
            pa = sum(sum(v.count(c) * (v.count(c) - 1) for c in cats) / (len(v) * (len(v) - 1))
                     for v in vals) / len(vals)
            pe = sum(pi[c] * (1 - pi[c]) for c in cats) / (len(cats) - 1)
            ac1 = (pa - pe) / (1 - pe)
            out[f"AlphaType{ty.title()}"] = f"{alpha:.2f}"
            out[f"AcOne{ty.title()}"] = f"{ac1:.2f}"
    n_inc = sum(per_type[(ty, s)] for ty in inc for s in (1, 0, -1))
    out["JudgeIncN"] = n_inc
    for s, word in ((1, "Higher"), (0, "Equal"), (-1, "Lower")):
        out[f"JudgeInc{word}"] = sum(per_type[(ty, s)] for ty in inc)
    out["JudgeIncHigherPct"] = round(100 * out["JudgeIncHigher"] / n_inc)
    out["JudgeIncLowerPct"] = round(100 * out["JudgeIncLower"] / n_inc)
    # Bradley-Terry strengths per increase ladder and Kendall tau with the declared order.
    rungs_of = {}
    for t, k in key["task2"].items():
        if not k["check"]:
            rungs_of.setdefault(k["ladder"], set()).update(k["rungs"])
    for ty in inc:
        taus = []
        for lad, W in wins.items():
            if lad_type[lad] != ty:
                continue
            order = sorted(rungs_of[lad])
            idx = {r: i for i, r in enumerate(order)}
            th = bt_strengths({(idx[i], idx[j]): v for (i, j), v in W.items()}, len(order))
            taus.append(kendall_declared(th))
        out[f"BtTau{ty.title()}"] = f"{statistics.mean(taus):.2f}"
        out[f"BtPerfect{ty.title()}"] = sum(t > 1 - 1e-9 for t in taus)
        out[f"BtLadders{ty.title()}"] = len(taus)
    return out


def rescore_reference(R):
    """The truth-aware and pairwise GPT-6 judges of the reference evaluation, rescored like
    ``Z.rescore_metrics`` on the non-tied increase pairs."""
    import locobench_reference as REF
    items, _fams, ladders = REF.E.load()
    S, *_ = REF.build_systems(items, ladders)
    human = {k: (1 if v > 0 else -1 if v < 0 else 0) for k, v in R["_inc"].items()}
    shift = 1 if min(int(k.rsplit(":", 1)[1].split("-")[0]) for k in human) >= 1 else 0
    out = {}
    for name, sysk in (("TruthGpt", "absverd"), ("PairGpt", "pairverd")):
        m = {}
        for (lad, i, j), o in S[sysk].items():
            m[f"{lad}:{i + shift}-{j + shift}"] = 1 if o == "r" else -1 if o == "f" else 0
        both = [k for k in human if k in m and human[k] != 0]
        out[f"Metric{name}"] = sum(m[k] == human[k] for k in both)
        out[f"Metric{name}N"] = len(both)
    return out


def prereg_rerun(key, ex, excluded):
    """Pre-registered consequence (App. D): every result is re-run without the family of each
    admitted filler that fails with people. The families are found here and never printed; only
    counts and rates leave this function."""
    import locobench_reference as REF
    view = headline_view(key, ex, excluded)
    per = collections.defaultdict(list)
    for a, t, ans, _ in view["task1"]:
        k = key["task1"].get(t)
        if not k or k["check"] or a in excluded or not Z.complete("task1", ans):
            continue
        ok, other, _got = Z.rater_ok(k, ans)
        per[t].append((ok, other))
    failed = set()
    for t, v in per.items():
        if len(v) < Z.MIN_RATERS or not key["task1"][t]["committee_admitted"]:
            continue
        n = len(v)
        if not (sum(o for o, _ in v) * 2 > n and not sum(x for _, x in v) * 2 > n):
            failed.add(key["task1"][t]["family_id"])
    items, fams, ladders = REF.E.load()
    keep = {lad["family_id"] for lad in ladders} - failed
    S, meta, *_ = REF.build_systems(items, ladders)
    systems = [k for _h, ks in REF.MAIN_GROUPS for k in ks] + [k for k in S if k.startswith("sw:")]
    deltas = {}
    for k in dict.fromkeys(systems):
        if not S.get(k):
            continue
        full, sub = REF.rates(S[k], ladders), REF.rates(S[k], ladders, fams=keep)
        for m in ("joint", "inc_rise", "inv_kept"):
            if full[m] == full[m] and sub[m] == sub[m]:
                deltas[(k, m)] = (full[m], sub[m])
    worst = max(abs(b - a) for a, b in deltas.values())
    worst_joint = max(abs(b - a) for (k, m), (a, b) in deltas.items() if m == "joint")
    lcs = deltas[("lcsgpt", "joint")]
    return {"DropFamilies": len(failed), "DropFamiliesWord": WORDS[len(failed)],
            "DropFamiliesNoun": "family" if len(failed) == 1 else "families", "DropMaxJoint": f"{worst_joint:.1f}", "DropMaxAny": f"{worst:.1f}",
            "DropLcsGptJoint": f"{lcs[1]:.0f}", "DropLcsGptJointFull": f"{lcs[0]:.0f}",
            "DropLaddersKept": sum(1 for lad in ladders if lad["family_id"] in keep
                                   and lad["type"] in REF.INC)}


def main() -> int:
    key = Z.load_key(str(STUDY / "key/key.json"))
    ex = Z.load_exports(str(EXPORTS))
    R = Z.analyze(key, ex, [], registered=None if PRIMARY_ALL else B.ANNOTATORS)
    R["_rejected_pass"] = rejected_pass(R)
    M = Z.rescore_metrics(R, str(ROOT / Z.EVAL))
    # Figure 4b and the per-reader macros cover every reader (D15, D16).
    primary_readers, *_ = per_reader(key, headline_view(key, ex))
    readers, seen, ok, other, pref, n, sizes = per_reader(key, ex)
    if PRIMARY_ALL:  # D16: readings per item are those of every reader
        sizes["task1"], sizes["task2"] = sizes["task1_all"], sizes["task2_all"]
    A = Z.analyze(key, ex, [], registered=B.ANNOTATORS if PRIMARY_ALL else None)
    extra = extras(key, ex)
    extra.update(rescore_reference(R))
    extra.update({k: v for k, v in prereg_rerun(key, ex, R.get("excluded", [])).items() if v is not None})
    out = macros(R, M, readers, seen, ok, other, pref, n, sizes, A, primary_readers, extra)
    figure(R, readers, pref, n)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
