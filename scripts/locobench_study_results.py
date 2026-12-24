"""The LoCoBench human study on the annotators who have finished (pre-registration deviation D11).

Runs the registered analysis (``locobench_study_analyze.analyze``) on the exports in
``docs/arr2027/locobench/study/locobench-study/exports`` (one folder per annotator, as the
analyzer expects) and writes, for Sec. 5.5, App. D and supplement SD of the paper:

* ``docs/arr2027/locobench/numbers_study_results.tex``: macros with prefix ``\\sr``;
* ``docs/arr2027/locobench/figures/fig_study.pdf`` (and a PNG preview in /tmp).

Only aggregate counts are written; no item-level answer is printed. Readers are named A, B, C, ...
in the order of their annotator numbers. The D10 sensitivity check re-runs the analysis with
annotator 1's superseded Task 1 export (``interim/superseded``).

    uv run --with matplotlib .venv/bin/python scripts/locobench_study_results.py
"""

from __future__ import annotations

import collections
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
SUPERSEDED = STUDY / "interim/superseded/annotator_1/task1_20261211.json"
PREVIEW = Path("/tmp/locobench-figures")
TYPES = ("CONFLICT", "CHAIN", "SIGN", "CONTROL")
# Diverging scale: declared-higher (blue) / about equal (neutral gray) / declared-lower (red).
HIGH, EQUAL, LOW = "#257de0", "#c4c4c4", "#ec4647"
INK, INK2 = "#1a1a1a", "#666666"
WORDS = "zero one two three four five six seven eight nine ten".split()
NAMES = "ABCDE"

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
    sizes = {"task1": collections.Counter(len(v) for v in shared),
             "task2": collections.Counter(len(v) for v in t2.values() if len(v) >= Z.MIN_RATERS)}
    return readers, seen, ok, other, pref, n, sizes


def figure(R, readers, pref, n):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 3.6), layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 3.6]})
    # (a) Task 1: share of fillers that pass with people, by committee verdict.
    h1, h4 = R["H1"], R["H4"]
    adm = (h1["pass"], h1["n"])
    rej_pass = R["_rejected_pass"]
    rows = [("Admitted", adm[0], adm[1], h4["human_pass_of_admitted"]),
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
    a1.set_xlabel("Fillers read as intended by a majority of readers (%)", fontsize=7)
    a1.set_title("(a) Task 1: filler readings, by committee verdict", fontsize=7.5, loc="left")
    # (b) Task 2: each reader's preferences per ladder type.
    labels, y = [], 0
    ys = []
    for ty in TYPES:
        for a in readers:
            cnt = [pref[(ty, a, s)] for s in (1, 0, -1)]
            tot = sum(cnt)
            left = 0.0
            for c, col, txt in zip(cnt, (HIGH, EQUAL, LOW), ("white", INK, "white")):
                w = 100 * c / tot if tot else 0
                if w:
                    a2.barh(-y, w, left=left, height=.72, color=col, edgecolor="white",
                            linewidth=1)
                    if w >= 9:
                        a2.text(left + w / 2, -y, str(c), ha="center", va="center",
                                fontsize=6.5, color=txt)
                left += w
            ys.append(-y)
            labels.append(NAMES[readers.index(a)])
            y += 1
        y += .45
    a2.set_yticks(ys, labels)
    a2.tick_params(axis="y", length=0)
    a2.set_xlim(0, 100)
    a2.set_xticks([0, 25, 50, 75, 100])
    a2.set_xlabel("Share of each reader's pair judgements (%)", fontsize=7)
    a2.set_title("(b) Task 2: which version is more coherent?", fontsize=7.5, loc="left",
                 pad=13)
    for ty, yy in zip(TYPES, ys[::len(readers)]):
        mid = yy - (len(readers) - 1) / 2
        a2.text(-.075, mid, ty, transform=a2.get_yaxis_transform(), ha="right", va="center",
                fontsize=7, color=INK)
        a2.text(100.8, mid, f"n={n[ty]}", va="center", fontsize=6.5, color=INK2,
                clip_on=False)
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=HIGH, label="higher / later"),
                       Patch(color=EQUAL, label="about equal"),
                       Patch(color=LOW, label="lower / earlier")],
              fontsize=6.5, ncol=3, frameon=False, loc="lower left",
              bbox_to_anchor=(-.02, .995), handlelength=1, columnspacing=1, borderaxespad=0)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / "figures/fig_study.pdf", metadata={"CreationDate": None})
    fig.savefig(PREVIEW / "fig_study.png", dpi=200)
    plt.close(fig)


def fmt_p(p):
    if p < 0.001:
        return "$p<0.001$"
    return f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"


def macros(R, M, readers, seen, ok, other, pref, n, sizes, S):
    h1, h2, h3, h4 = R["H1"], R["H2"], R["H3"], R["H4"]
    rej = R["_rejected_pass"]
    fillers = h1["n"] + rej[1]
    out = {
        "Readers": WORDS[len(readers)],
        "ReadersCap": WORDS[len(readers)].capitalize(),
        "CheckFailsMax": WORDS[max(R["check_fails"].values(), default=0)],
        "Excluded": WORDS[len(R["excluded"])],
        "Fillers": fillers, "Admitted": h1["n"], "Rejected": rej[1],
        "FillersThree": sizes["task1"][3], "FillersTwo": sizes["task1"][2],
        "PairsThree": sizes["task2"][3], "PairsTwo": sizes["task2"][2],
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
        "SensHOnePass": S["H1"]["pass"], "SensHOneN": S["H1"]["n"],
        "SensHOneLB": f"{S['H1']['weighted_lb']:.2f}",
        "SensTwoAgree": S["H2"]["all"]["agree"], "SensChecksA": WORDS[S["check_fails"].get(readers[0], 0)],
    }
    import statistics
    for i, a in enumerate(readers):
        name = NAMES[i]
        # Median Label Studio working time per screen (every screen, checks included); medians,
        # because a screen left open counts its idle time.
        for task, word in (("task1", "One"), ("task2", "Two")):
            out[f"Reader{name}Med{word}"] = round(statistics.median(
                lt for b, _t, _ans, lt in EX[task] if b == a))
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
    lines = ["% Generated by scripts/locobench_study_results.py -- do not edit.",
             "% The human study on the annotators who have finished (prereg deviation D11)."]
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


def main() -> int:
    key = Z.load_key(str(STUDY / "key/key.json"))
    ex = Z.load_exports(str(EXPORTS))
    global EX
    EX = ex
    R = Z.analyze(key, ex, [], registered=B.ANNOTATORS)
    R["_rejected_pass"] = rejected_pass(R)
    M = Z.rescore_metrics(R, str(ROOT / Z.EVAL))
    readers, seen, ok, other, pref, n, sizes = per_reader(key, ex)
    # D10 sensitivity: the same analysis with annotator 1's superseded Task 1 export.
    old = [r for r in json.load(open(SUPERSEDED))]
    ex_old = {"task1": [r for r in ex["task1"] if r[0] != 1], "task2": ex["task2"]}
    for t in old:
        anns = [x for x in t.get("annotations", []) if not x.get("was_cancelled")]
        if anns:
            x = anns[-1]
            ex_old["task1"].append((1, t["data"]["task_id"], Z.parse_results(x.get("result", [])),
                                    float(x.get("lead_time") or 0.0)))
    S = Z.analyze(key, ex_old, [], registered=B.ANNOTATORS)
    out = macros(R, M, readers, seen, ok, other, pref, n, sizes, S)
    figure(R, readers, pref, n)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
