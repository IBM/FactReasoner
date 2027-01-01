"""The coherence paper's human study: results for Sec. 3.3, App. D and supplement SD.

Runs the registered analysis (``coherence_study_analyze.py analyze``, HUMAN_STUDY.md §9.6 and
deviation 16) on the exports in ``docs/arr2027/coherence/study/exports`` (one folder per
annotator) and writes:

* ``numbers_human.tex``: the registered macros (prefix ``\\hs``), written by the analyzer;
* ``numbers_human_extra.tex``: descriptive and exploratory macros (prefix ``\\hx``) that the
  registered analysis does not produce: per-reader answer shares, data checks, the reading of
  every share against the version LCS prefers, and a Block B check without the addendum reader;
* ``tab_human.tex`` (main text), ``tab_supp_human_types.tex``, ``tab_supp_human_b.tex`` and
  ``tab_supp_human_qc.tex`` (supplement);
* ``figures/fig_human_pref.pdf`` and ``figures/fig_human_b.pdf`` (App. D), with PNG previews in
  /tmp/coherence-figures.

Only aggregates are written; no item-level answer is printed. Internally the annotators are named R1, R2, ...
in the order of their annotator numbers. Every share in the tables and the preference figure is
oriented to the version LCS prefers (the analyzer orients to the human hypothesis, which differs
only for ``nonseq``).

    uv run --with matplotlib .venv/bin/python scripts/coherence_study_results.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import coherence_study_analyze as A  # noqa: E402

B = A.B
ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/coherence"
EXPORTS = PAPER / "study/exports"
PREVIEW = Path("/tmp/coherence-figures")

# Paper palette (Figs. 2-3): LCS blue, its simpler variants green, baselines gray. Outcome bars
# (Figs. 3-5, 7) never use blue: the version LCS prefers is a dark neutral (SAME), about equal a
# light gray (LIGHT), the other version orange.
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, LIGHT = "#898781", "#d9d8d1"
SAME = "#3f3e3a"
INK, INK2 = "#0b0b0b", "#52514e"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

# One name per edit type in Fig. 4, Fig. 7 and every table: each names the version LCS prefers,
# to which every share is oriented ($T$/$F$: a true/false claim).
LABEL = {
    "repetition": "New, not restated", "premise": "Conflict on an idle claim",
    "padding": "Inference repeated", "selfcon": "$T$, $F$ called incompatible",
    "sign_derive": "Not deriving $F$ from $T$", "ff_derive": r"Inference $F_1\Rightarrow F_2$",
    "nonseq": "Non-sequitur", "valid": "Valid inference", "chain": "Two-step chain",
    "sign_refute": "Refuting $F$", "presentation": "Presentation", "control": "Rewording",
    "attention": "Attention check",
}
# what the version LCS prefers is, per type (for captions and the supplement table)
LCS_SIDE = {
    "repetition": "a new inference (vs.\\ a restated one)",
    "premise": "conflict on an idle claim (vs.\\ on a premise)",
    "padding": "an inference stated twice (vs.\\ once)",
    "selfcon": "$T$ and $F$ declared incompatible (vs.\\ unlinked)",
    "sign_derive": "$F$ left unlinked (vs.\\ derived from $T$)",
    "ff_derive": "$F_1\\Rightarrow F_2$ stated (vs.\\ unlinked)",
    "nonseq": "a non-sequitur added (vs.\\ base)",
    "valid": "a valid inference added (vs.\\ base)",
    "chain": "rung 2 (vs.\\ rung 0)",
    "sign_refute": "$F$ refuted (vs.\\ unlinked)",
    "attention": "the clean text (vs.\\ a self-contradiction)",
}
SHORT = {"repetition": "repetition", "premise": "premise", "padding": "padding",
         "selfcon": "self-contr.", "sign_derive": "derive $F$", "nonseq": "non-seq."}
HYP = {"repetition": "H1", "premise": "H2", "padding": "H3", "sign_derive": "H4", "selfcon": "H5"}
EXPLORATORY = ["ff_derive", "nonseq", "valid", "chain", "sign_refute"]
FIG_A = list(HYP) + EXPLORATORY + ["attention"]
A0_TYPES = [t for t, _ in B.TYPES_A0]
# Scores and references of the agreement columns. The weighted signed sum (wsum_*), which the
# registered analysis also scores, lies outside the family and is not reported.
METHODS = [("lcs_gold", r"$\LCS$"), ("lin_gold", r"$\CES$"),
           ("precision", "Pr."), ("judge", "Jud.")]
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------
def registered(exports: Path, macros: Path) -> dict:
    """The registered analysis, exactly as ``analyze`` runs it (stdout JSON, macro file)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        A.cmd_analyze(argparse.Namespace(exports=str(exports), macros=str(macros)))
    s = buf.getvalue()
    return json.loads(s[: s.rindex("\nwrote")])


def readers(E) -> dict[int, str]:
    present = [a for a in sorted(E) if any(E[a][blk] for blk in A.BLOCKS)]
    return {a: f"R{i + 1}" for i, a in enumerate(present)}


def lcs_counts(key, blk, jud, typ):
    """Judgments of one type: (for the LCS version, about equal, for the other version), and
    the item majorities on the same three outcomes plus 'no majority'."""
    want = key["types"][typ]["lcs_predicts"]
    tids = [t for t in jud if key[blk][t]["type"] == typ]
    c = Counter()
    m = Counter()
    for t in tids:
        for v in jud[t].values():
            c["tie" if v == "tie" else "lcs" if v == want else "other"] += 1
        mj = A.majority(list(jud[t].values()))
        m["none" if mj is None else "tie" if mj == "tie" else "lcs" if mj == want else "other"] += 1
    return c, m, len(tids)


def share(c):
    n = sum(c.values())
    return {k: c[k] / n if n else float("nan") for k in ("lcs", "tie", "other")}, n


def b1_ratings(key, E, who):
    coh = defaultdict(dict)
    for a in who:
        for tid, res in E[a]["blockB1"].items():
            if tid in key["blockB1"] and "rating" in res:
                coh[tid][a] = (int(res["rating"]), int(res["organization"])
                               if "organization" in res else None)
    return coh


def spearman(x, y):
    from scipy.stats import spearmanr  # noqa: PLC0415
    return float(spearmanr(x, y).statistic)


# ---------------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------------
def pct(v):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.0f}"


def num(v, signed=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    s = f"{v:+.2f}" if signed else f"{v:.2f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def fp(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def camel(s):
    return A.camel(s)


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def setup_mpl():
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.labelsize": 7, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


def fig_pref(plt, panels, names, path):
    """Stacked shares per type: one panel for the primary rater set, one per reader."""
    rows = [("Block A (definition given)", None)] + [(LABEL[t], ("blockA", t)) for t in FIG_A] \
        + [("Block A0 (no definition)", None)] + [(LABEL[t], ("blockA0", t)) for t in A0_TYPES]
    ys = np.arange(len(rows))[::-1].astype(float)
    cols = ["primary"] + list(names)
    FS = 7.0  # drawn at the printed size (text width), so >= 7 pt printed
    fig, axes = plt.subplots(1, len(cols), figsize=(6.3, 3.05), sharey=True,
                             gridspec_kw={"width_ratios": [1.6] + [1] * len(names),
                                          "wspace": 0.12},
                             layout="constrained")
    for ax, col in zip(axes, cols):
        for (lab, k), y in zip(rows, ys):
            if k is None:
                continue
            s, n = panels[col].get(k, ({}, 0))
            if not n:
                ax.text(0.5, y, "not seen", ha="center", va="center", color=INK2, fontsize=FS)
                continue
            left = 0.0
            for part, color in (("lcs", SAME), ("tie", LIGHT), ("other", ORANGE)):
                w = s[part]
                if w > 0:
                    ax.barh(y, w, left=left, height=0.72, color=color, edgecolor="white",
                            linewidth=0.8)
                    if col == "primary" and w >= 0.135:  # room for a 7 pt label
                        ax.text(left + w / 2, y, f"{100 * w:.0f}", ha="center", va="center",
                                fontsize=FS, color="white" if part != "tie" else INK)
                left += w
            if col == "primary":
                ax.text(1.03, y, f"{n}", va="center", fontsize=FS, color=INK2)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "50", "100%"])
        ax.set_title("All annotators" if col == "primary" else
                     names[col].replace("R", "Annotator "), fontsize=7.5,
                     color=INK, pad=3)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(ys, [r[0] for r in rows])
    for t, (lab, k) in zip(axes[0].get_yticklabels(), rows):
        if k is None:
            t.set_fontweight("bold")
            t.set_fontsize(FS)
    axes[0].text(1.03, ys[0], "judgments", va="center", fontsize=FS, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SAME, LIGHT, ORANGE)]
    fig.legend(handles, ["same choice as LCS", "about equal", "opposite to LCS"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=FS,
               handlelength=1.2, columnspacing=1.6)
    fig.savefig(path, metadata={"CreationDate": None})
    fig.savefig(PREVIEW / (path.stem + ".png"), dpi=200)
    plt.close(fig)


def fig_main(plt, prim, path):
    """Main-text figure (Sec. 3.3): readers agree with LCS on relations that conflict with the
    truth values, not on support that is added or restated. Shares of judgments, oriented to the
    version LCS prefers; the row label names the change LCS rewards. Right: the agreement of each
    member (CS, LCS, clause evidence) with the item majorities on the gold graphs, as in the
    appendix table (CS from scripts/arr_review10_human.py, exploratory); the best per row in bold."""
    agree = json.loads(CS_HUMAN.read_text())["gold"]["all"]
    groups = [
        ("Relation fits or conflicts with truth values", [
            (("blockA", "sign_derive"), LABEL["sign_derive"]),
            (("blockA0", "sign_derive"), "Same, no definition"),
            (("blockA", "sign_refute"), LABEL["sign_refute"]),
        ]),
        ("Support added or restated", [(("blockA", t), LABEL[t]) for t in
                                       ("repetition", "padding", "chain", "valid", "nonseq",
                                        "ff_derive")]),
    ]
    rows = []
    for head, items in groups:
        rows.append((head, None))
        rows += [(lab, k) for k, lab in items]
    ys = np.arange(len(rows))[::-1].astype(float)
    # Drawn at the printed size (column width 3.03 in), so every font size is printed: >= 7 pt.
    FS = 7.0
    fig, ax = plt.subplots(figsize=(3.03, 2.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
    # right edges of the item count and of the three agreement columns
    X_ITEMS, X_MEM, XMAX = 1.2, (1.47, 1.72, 1.97), 1.98
    MEMBERS = (("laminf", "CS"), ("lcs", "LCS"), ("lin", "CES"))
    for (lab, k), y in zip(rows, ys):
        if k is None:
            continue
        s, _n = prim[k]
        left = 0.0
        for part, color in (("lcs", SAME), ("tie", LIGHT), ("other", ORANGE)):
            w = s[part]
            if w > 0:
                ax.barh(y, w, left=left, height=0.72, color=color, edgecolor="white",
                        linewidth=0.8)
                if w >= 0.16:
                    ax.text(left + w / 2, y, f"{100 * w:.0f}", ha="center", va="center",
                            fontsize=FS, color=INK if part == "tie" else "white")
            left += w
        ax.text(X_ITEMS, y, str(ITEMS[k]), va="center", ha="right", fontsize=FS, color=INK2)
        vals = [pct(agree[f"{k[0]}:{k[1]}"][m]) for m, _ in MEMBERS]
        best = max(int(v) for v in vals)
        for x, v in zip(X_MEM, vals):
            ax.text(x, y, v, va="center", ha="right", fontsize=FS,
                    color=INK if int(v) == best else INK2,
                    fontweight="bold" if int(v) == best else "normal")
    ax.text(X_ITEMS, ys[0] + 0.95, "items", va="center", ha="right", fontsize=FS, color=INK2)
    for x, (_m, lab) in zip(X_MEM, MEMBERS):
        ax.text(x, ys[0] + 0.95, lab, va="center", ha="right", fontsize=FS, color=INK2)
    ax.text((X_MEM[0] + X_MEM[-1]) / 2 - 0.08, ys[0] + 1.85, "agreement (%)", va="center",
            ha="center", fontsize=FS, color=INK2)
    ax.plot([X_MEM[0] - 0.2, X_MEM[-1]], [ys[0] + 1.42] * 2, color=INK2, lw=0.5, clip_on=False)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 2.3)
    ax.set_xlim(0, XMAX)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "100%"])
    ax.tick_params(axis="x", labelsize=FS, pad=1.5)
    ax.set_yticks(ys, ["" if k is None else lab for lab, k in rows])
    from matplotlib.transforms import blended_transform_factory  # noqa: PLC0415
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    for (lab, k), y in zip(rows, ys):
        if k is None:
            ax.text(0.01, y, lab, transform=tr, ha="left", va="center", fontsize=FS,
                    fontweight="bold", color=INK)
    ax.tick_params(axis="y", labelsize=FS, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("share of annotators' judgments", fontsize=FS, labelpad=1)
    ax.xaxis.label.set_x(0.5 / XMAX)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SAME, LIGHT, ORANGE)]
    fig.legend(handles, ["prefer the version named", "about equal", "prefer the other"],
               loc="outside upper center", ncol=3, frameon=False, fontsize=FS,
               handlelength=0.9, columnspacing=0.8, handletextpad=0.35, borderpad=0.1)
    fig.savefig(path, metadata={"CreationDate": None})
    fig.savefig(PREVIEW / (path.stem + ".png"), dpi=220)
    plt.close(fig)


ITEMS: dict = {}
GAIN: dict = {}  # median gold |LCS(A) - LCS(B)| per (block, type)
GAIN_CL: dict = {}  # the same for the clause evidence (nats)


CS_B = ROOT / "results/arr2027_review9/expertqa_cs.json"


def with_cs(b):
    """Block B statistics plus CS and minus the conflict count at the expert verdicts (exploratory,
    from scripts/arr_review9_expertqa.py; same bootstrap and rater view as the registered ones)."""
    b = dict(b)
    if CS_B.exists():
        c = json.loads(CS_B.read_text())
        for k, v in c.items():
            if "nconf_v" in k:  # oriented so that higher means fewer conflicts, like every predictor
                k = k.replace("nconf_v", "mconf_v")
                v = [-v[1], -v[0]] if isinstance(v, list) else -v
            b[k] = v
    return b


def fig_b(plt, R, path):
    """Block B: Spearman rho of each score with the mean logical-coherence rating (filled, 95%
    interval) and with the organization rating (open); right: partial rho of LCS and the clause
    evidence after expert precision and length (and organization)."""
    b = with_cs(R["blockB"])
    preds = [("cs_v", "CS (exploratory)", BLUE), ("mconf_v", "Minus conflict count", GREEN),
             ("lcs_v", "LCS", GREEN), ("lin_v", "CES", GREEN),
             ("lcs_a", "LCS, all-true world", GREEN),
             ("n_rel", "Relation count", GRAY), ("precision", "Factual precision", GRAY),
             ("judge", "LLM judge (verdicts)", GRAY), ("geval", "G-Eval", GRAY),
             ("words", "Length", GRAY)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.04})
    ys = np.arange(len(preds))[::-1]
    for (p, lab, c), y in zip(preds, ys):
        lo, hi = b[f"rho_{p}_ci"]
        a1.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="round", alpha=0.55)
        a1.plot(b[f"rho_{p}"], y, "o", color=c, ms=5.2, mec="white", mew=0.8, zorder=3)
        a1.plot(b[f"rho_org_{p}"], y, "o", mfc="white", mec=c, ms=4.6, mew=1.0, zorder=3)
    a1.axvline(0, color=AXIS, lw=0.6)
    a1.set_yticks(ys, [p[1] for p in preds])
    a1.set_xlim(-0.6, 0.95)
    a1.set_xlabel(r"Spearman $\rho$ with the mean rating")
    a1.set_title("(a) Scores against human ratings", fontsize=7.5, loc="left", color=INK)
    h1, = a1.plot([], [], "o", color=INK2, ms=4.6)
    h2, = a1.plot([], [], "o", mfc="white", mec=INK2, ms=4.6)
    fig.legend([h1, h2], [r"logical-coherence rating (with 95% interval)", "organization rating"],
               loc="outside lower center", ncol=2, frameon=False, fontsize=7, handletextpad=0.2,
               columnspacing=1.6)
    a1.spines["left"].set_visible(False)
    rows = [("inc_lcs_v", "LCS", GREEN), ("inc_org_lcs_v", "also organization", GREEN),
            ("inc_lin_v", "CES", GREEN),
            ("inc_org_lin_v", "also organization", GREEN)]
    ys2 = np.arange(len(rows))[::-1]
    for (k, lab, c), y in zip(rows, ys2):
        lo, hi = b[f"{k}_ci"]
        a2.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="round", alpha=0.55)
        a2.plot(b[k], y, "o", color=c, ms=5.2, mec="white", mew=0.8, zorder=3)
    a2.axvline(0, color=AXIS, lw=0.6)
    a2.set_yticks(ys2, [r[1] for r in rows])
    a2.set_xlim(-0.35, 0.65)
    a2.set_xticks([-0.25, 0, 0.25, 0.5])
    a2.set_ylim(-0.6, len(rows) - 0.4)
    a2.set_xlabel(r"partial $\rho$ given precision, length")
    a2.set_title("(b) Beyond factual precision", fontsize=7.5, loc="left", color=INK)
    a2.spines["left"].set_visible(False)
    fig.savefig(path, metadata={"CreationDate": None})
    fig.savefig(PREVIEW / (path.stem + ".png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
CS_HUMAN = ROOT / "results/arr2027_review10/human.json"


def tab_main(R, prim):
    """App. D table: the confirmatory types and Block A0, with annotators' judgments and the
    agreement of each score and reference with the item majority (gold graphs). Types carry the
    names of Figs. 4 and 7 (LABEL), each naming the version LCS prefers."""
    L = [r"% Generated by scripts/coherence_study_results.py -- do not edit by hand.",
         r"\begin{tabular}{@{}l rr rrr rrr rr@{}}",
         r"\toprule",
         r"& \multicolumn{2}{c}{Items} & \multicolumn{3}{c}{\shortstack{Annotators'\\judgments (\%)}}"
         r" & \multicolumn{3}{c}{\shortstack{Scores:\\agreement (\%)}}"
         r" & \multicolumn{2}{c}{\shortstack{References:\\agreement (\%)}}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
         r"Type (the version $\LCS$ prefers) & all & maj. & for it & equal & other & "
         r"$\CS$ & $\LCS$ & $\CES$ & Prec. & Judge\\",
         r"\midrule",
         r"\multicolumn{11}{@{}l}{\emph{Block A: after the definition}}\\"]
    # CS (Lambda_inf) is exploratory: scripts/arr_review10_human.py, same majorities and rule.
    cs = json.loads(CS_HUMAN.read_text())["gold"]["all"] if CS_HUMAN.exists() else {}
    for blk, types in (("blockA", list(HYP)), ("blockA0", A0_TYPES)):
        if blk == "blockA0":
            L.append(r"\multicolumn{11}{@{}l}{\emph{Block A0: before the definition}}\\")
        for t in types:
            s, _n = prim[(blk, t)]
            r = R[blk][t]
            ag = r.get("agree", {})
            nmaj = r.get("agree_n", {}).get("lcs_gold", 0)
            lab = f"{HYP[t]} {LABEL[t]}" if blk == "blockA" else LABEL[t]
            L.append(f"{lab} & {r['items']} & {nmaj} & {pct(s['lcs'])} & "
                     f"{pct(s['tie'])} & {pct(s['other'])} & "
                     + pct(cs.get(f"{blk}:{t}", {}).get("laminf")) + " & "
                     + " & ".join(pct(ag.get(m)) for m, _ in METHODS) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_types(R, prim):
    L = [r"% Generated by scripts/coherence_study_results.py -- do not edit by hand.",
         r"\begin{tabular}{@{}lrrrrrrrrrrrr@{}}", r"\toprule",
         r"& & \multicolumn{3}{c}{Judgments (\%)} & \multicolumn{4}{c}{Item majorities}"
         r" & & \multicolumn{3}{c}{\shortstack{Agreement,\\mined (\%)}}\\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}\cmidrule(l){11-13}",
         r"Type & Items & $\LCS$ & $=$ & oth. & $\LCS$ & $=$ & oth. & split & $\alpha_K$ & $\CS$ & $\LCS$ & "
         r"$\CES$\\", r"\midrule"]
    # CS on the mined graphs is exploratory: scripts/arr_review10_human.py (LCS checked there).
    cs = json.loads(CS_HUMAN.read_text())["mined"] if CS_HUMAN.exists() else {}
    for blk, types, head in (("blockA", B.TYPE_NAMES, "Block A: definition given"),
                             ("blockA0", A0_TYPES, "Block A0: no definition")):
        L.append(rf"\multicolumn{{13}}{{@{{}}l}}{{\emph{{{head}}}}}\\")
        for t in types:
            if (blk, t) not in prim:
                continue
            s, _n = prim[(blk, t)]
            m = prim[(blk, t, "maj")]
            r = R[blk][t]
            ag = r.get("agree", {})
            tie_pred = key_types[t]["lcs_predicts"] == "tie"
            parts = (["--", pct(s["tie"]), "--"] if tie_pred else
                     [pct(s["lcs"]), pct(s["tie"]), pct(s["other"])])
            majs = (["--", str(m["tie"]), "--", str(m["none"])] if tie_pred else
                    [str(m["lcs"]), str(m["tie"]), str(m["other"]), str(m["none"])])
            al = r["alpha"]
            L.append(f"{LABEL[t]} & {r['items']} & " + " & ".join(parts) + " & "
                     + " & ".join(majs) + f" & {num(al, signed=False) if al == al else '--'} & "
                     + pct(cs.get(f"{blk}:{t}", {}).get("laminf")) + " & "
                     + " & ".join(pct(ag.get(k)) for k in ("lcs_mined", "lin_mined"))
                     + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_b(R, alt, alt_head):
    b = with_cs(R["blockB"])
    preds = [("cs_v", r"$\CS$ (exploratory)"), ("mconf_v", r"Minus conflict count (exploratory)"),
             ("lcs_v", r"$\LCS$"), ("lin_v", r"$\CES$"),
             ("lcs_a", r"$\LCS$, all-true world"), ("n_rel", "Relation count"),
             ("precision", "Factual precision"), ("judge", "LLM judge (verdicts)"),
             ("geval", "G-Eval"), ("words", "Length (words)")]

    def cell(d, k):
        if k not in d:
            return "--", "--"
        lo, hi = d[k + "_ci"]
        return num(d[k]), f"[{num(lo)}, {num(hi)}]"
    L = [r"% Generated by scripts/coherence_study_results.py -- do not edit by hand.",
         r"\begin{tabular}{@{}lrlrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Logical coherence} & After length & Organization & "
         r"Unsure as true & " + alt_head + r"\\", r"\midrule"]
    for k, lab in preds:
        v, c = cell(b, f"rho_{k}")
        aw = num(b.get(f"rho_{k}_after_words")) if k != "words" and f"rho_{k}_after_words" in b else "--"
        ut = num(b.get(f"rho_{k}_ut")) if f"rho_{k}_ut" in b else "--"
        nb = num(alt[f"rho_{k}"]) if f"rho_{k}" in alt else "--"
        L.append(f"{lab} & {v} & {c} & {aw} & {num(b[f'rho_org_{k}'])} & {ut} & {nb}\\\\")
    L += [r"\midrule",
          r"\multicolumn{7}{@{}l}{\emph{Partial $\rho$ with logical coherence}}\\"]
    for k, lab in (("inc_lcs_v", r"$\LCS$ after precision and length"),
                   ("inc_org_lcs_v", r"$\LCS$ after precision, length, organization"),
                   ("inc_lin_v", r"$\CES$ after precision and length"),
                   ("inc_org_lin_v", r"$\CES$ after precision, length, organization")):
        v, c = cell(b, k)
        ut = num(b[k + "_ut"]) if k + "_ut" in b else "--"
        L.append(f"{lab} & {v} & {c} & & & {ut} & {num(alt.get(k))}\\\\")
    L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Discriminant: $\rho$(logical) $-$ "
          r"$\rho$(organization)}}\\"]
    for k, lab in (("disc_lcs_v", r"$\LCS$"), ("disc_lin_v", r"$\CES$")):
        v, c = cell(b, k)
        L.append(f"{lab} & {v} & {c} & \\multicolumn{{4}}{{l}}{{one-sided $p={fp(b[k + '_p'])}$}}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def cs_sides(key):
    """Per Block A type: the version CS (Lambda_inf) prefers on the gold graphs, relative to the
    version LCS prefers there ("same", "tie" or "other"; strict rule, flat priors, verdict world),
    as scripts/arr_review10_human.py ``predictions`` counts it. Where LCS and CS both tie on an
    item's gold graph (the attention items, whose graph the edit leaves unchanged, and the tie
    types), CS agrees with LCS and the entry is LCS's own design side, as in the CES column:
    "tie" for a tie type, else "same". The graphs are rebuilt in memory by the registered builder
    and checked against the key; nothing is written."""
    import arr_review8_stats as S
    graphs, _ = S._rebuild_graphs(key)
    cnt = defaultdict(Counter)
    for t, v in key["blockA"].items():
        sa = S._version_scores(*graphs[("blockA", t)]["A"])
        sb = S._version_scores(*graphs[("blockA", t)]["B"])
        pl = S._pref(sa["lcs"], sb["lcs"], v["A"], v["B"])
        pc = S._pref(sa["laminf"], sb["laminf"], v["A"], v["B"])
        if pc == pl == "tie":
            k = "tie" if key["types"][v["type"]]["lcs_predicts"] == "tie" else "same"
        else:
            k = "tie" if pc == "tie" else "same" if pc == pl else "other"
        cnt[v["type"]][k] += 1
    out = {}
    for typ, c in cnt.items():
        if len(c) == 1:
            out[typ] = next(iter(c))
        else:  # mixed: the count of each outcome
            out[typ] = ", ".join(f"{k} {c[k]}" for k in ("same", "tie", "other") if c[k])
    return out


def tab_design(types, cs):
    pred = {"tie": "tie", "-": "--"}
    L = [r"% Generated by scripts/coherence_study_results.py -- do not edit by hand.",
         r"\begin{tabular}{@{}lrlccc@{}}", r"\toprule",
         r"Type & Items & The version $\LCS$ prefers & $\CS$ & $\CES$ & Prec.\\", r"\midrule"]
    for t in B.TYPE_NAMES:
        v = types[t]

        def side(x, v=v):
            x = str(x).split(" ")[0]
            if x in pred:
                return pred[x]
            return "same" if x == v["lcs_predicts"] else "other"
        desc = LCS_SIDE.get(t, "neither (a tie)")
        L.append(f"{LABEL[t]}{' (' + HYP[t] + ')' if t in HYP else ''} & {v['n']} & {desc} & "
                 f"{cs[t]} & {side(v['linear_predicts'])} & "
                 f"{side(v['precision_predicts'])}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_qc(Q, names):
    rows = [("Block A0 pairs", "n_blockA0"), ("Block A pairs", "n_blockA"),
            ("Block B1 answers", "n_blockB1"), ("Block B2 checks", "n_blockB2"),
            ("Attention checks failed", "att"), (r"``About equal'', Block A0 (\%)", "tie_a0"),
            (r"``About equal'', Block A (\%)", "tie_a"),
            ("Mean B1 coherence rating", "mean_b1"), (r"Ratings of 7, B1 (\%)", "sevens"),
            ("Readings in the primary set", "used")]
    L = [r"% Generated by scripts/coherence_study_results.py -- do not edit by hand.",
         r"\begin{tabular}{@{}l" + "r" * len(names) + "@{}}", r"\toprule",
         " & " + " & ".join(n.replace("R", "Ann.~") for n in names.values()) + r"\\",
         r"\midrule"]
    for lab, k in rows:
        L.append(lab + " & " + " & ".join(str(Q[a][k]) for a in names) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


key_types: dict = {}


# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", type=Path, default=EXPORTS)
    ap.add_argument("--out", type=Path, default=PAPER)
    args = ap.parse_args()
    PREVIEW.mkdir(parents=True, exist_ok=True)
    out = args.out
    R = registered(args.exports, out / "numbers_human.tex")
    key = A.load_key()
    key_types.update(key["types"])
    E = A.read_all(str(args.exports), key["annotators"])
    names = readers(E)
    excluded = set(R["excluded"])
    who = [a for a in key["annotators"] if a not in excluded]
    Ep, _ = A.registered_view(key, E, excluded)

    # shares oriented to the version LCS prefers: primary set and each reader
    prim, panels = {}, {"primary": {}}
    for blk, types in (("blockA", B.TYPE_NAMES), ("blockA0", A0_TYPES)):
        jud = A.judgments(key, Ep, blk, who)
        for t in types:
            c, m, n = lcs_counts(key, blk, jud, t)
            if n:
                prim[(blk, t)] = share(c)
                prim[(blk, t, "maj")] = m
                panels["primary"][(blk, t)] = share(c)
        for a in names:
            j1 = A.judgments(key, E, blk, [a])
            panels.setdefault(a, {})
            for t in types:
                c, _m, n = lcs_counts(key, blk, j1, t)
                if n:
                    panels[a][(blk, t)] = share(c)

    # data checks per reader
    Q = {}
    fails = R["attention_fails"]
    for a in names:
        q = {f"n_{blk}": sum(1 for r in E[a][blk].values() if A.VALID[blk] in r)
             for blk in A.BLOCKS}
        q["att"] = f"{fails[str(a)][0]} of {fails[str(a)][1]}"
        for blk, k in (("blockA0", "tie_a0"), ("blockA", "tie_a")):
            v = [r["preference"] for r in E[a][blk].values() if "preference" in r]
            q[k] = pct(sum(A.SIDE[x] == "=" for x in v) / len(v))
        rt = [int(r["rating"]) for r in E[a]["blockB1"].values() if "rating" in r]
        q["mean_b1"] = f"{np.mean(rt):.1f}"
        q["sevens"] = pct(sum(x == 7 for x in rt) / len(rt))
        q["used"] = sum(1 for blk in A.BLOCKS for t, r in Ep[a][blk].items() if A.VALID[blk] in r)
        Q[a] = q

    # agreement between readers on shared items
    pair_a, pair_a0, pair_b = {}, {}, {}
    for x, y in itertools.combinations(names, 2):
        for blk, store in (("blockA", pair_a), ("blockA0", pair_a0)):
            sh = [t for t in E[x][blk] if t in E[y][blk] and "preference" in E[x][blk][t]
                  and "preference" in E[y][blk][t] and t in key[blk]]
            if sh:
                store[(x, y)] = np.mean([E[x][blk][t]["preference"] == E[y][blk][t]["preference"]
                                         for t in sh])
        sh = [t for t in E[x]["blockB1"] if t in E[y]["blockB1"] and t in key["blockB1"]
              and "rating" in E[x]["blockB1"][t] and "rating" in E[y]["blockB1"][t]]
        if len(sh) >= 5:
            pair_b[(x, y)] = (spearman([int(E[x]["blockB1"][t]["rating"]) for t in sh],
                                       [int(E[y]["blockB1"][t]["rating"]) for t in sh]), len(sh))

    # exploratory: Block B without the addendum reader (registered readers only)
    reg = [a for a in key["registered"] if a in names]
    nob5 = A.block_b(key, {a: E[a] for a in reg}, reg, random.Random(A.SEED))

    # ------------------------------------------------------------------ macros
    M = ["% Generated by scripts/coherence_study_results.py -- do not edit by hand."]

    def m(k, v):
        M.append(f"\\newcommand{{\\hx{k}}}{{{v}}}")
    m("Readers", len(names))
    m("ReadersWord", WORDS[len(names)])
    m("ReadersWordCap", WORDS[len(names)].capitalize())
    m("ItemsA", len(key["blockA"]))
    m("ItemsNaive", len(key["blockA0"]))
    per = Counter(len(r["annotators"]) for r in key["blockA"].values())
    m("RatersPerItem", WORDS[per.most_common(1)[0][0]])
    m("ScaleMax", max(int(r["rating"]) for a in names for r in E[a]["blockB1"].values()
                      if "rating" in r))
    reg_missing = [a for a in key["registered"] if a not in names]
    m("RegisteredMissing", len(reg_missing))
    for a, nm in names.items():
        T = {"R1": "ROne", "R2": "RTwo", "R3": "RThree", "R4": "RFour", "R5": "RFive"}[nm]
        m(f"{T}TieA", Q[a]["tie_a"])
        m(f"{T}TieNaive", Q[a]["tie_a0"])
        m(f"{T}Sevens", Q[a]["sevens"])
        for t in HYP:
            s = panels[a].get(("blockA", t))
            if s:
                for part in ("lcs", "tie", "other"):
                    m(f"{T}{camel(t)}{camel(part)}", pct(s[0][part]))
    for (blk, t), (s, n) in ((k, v) for k, v in prim.items() if len(k) == 2):
        T = ("Naive" if blk == "blockA0" else "") + camel(t)
        m(f"{T}Lcs", pct(s["lcs"]))
        m(f"{T}Tie", pct(s["tie"]))
        m(f"{T}Other", pct(s["other"]))
        mj = prim[(blk, t, "maj")]
        for part in ("lcs", "tie", "other", "none"):
            m(f"{T}Maj{camel(part)}", mj[part])
    sub = R["substituted"]
    for blk, k in (("blockA0", "Naive"), ("blockA", "A"), ("blockB1", "BOne"), ("blockB2", "BTwo")):
        m(f"Sub{k}", sub.get(blk, 0))
    pa = list(pair_a.values())
    pa0 = list(pair_a0.values())
    pb = [v for v, _ in pair_b.values()]
    nm2 = {k: (names[k[0]], names[k[1]]) for k in pair_a}
    m("PairAThreeFour", pct(next(v for k, v in pair_a.items() if nm2[k] == ("R3", "R4"))))
    rest = [v for k, v in pair_a.items() if nm2[k] != ("R3", "R4")]
    m("PairAOthersLo", pct(min(rest)))
    m("PairAOthersHi", pct(max(rest)))
    m("BTwoAnswers", len({r["answer"] for r in key["blockB2"].values()}))
    ja = A.judgments(key, Ep, "blockA", who)
    m("TwoReadingsA", sum(1 for v in ja.values() if len(v) == 2))
    m("ThreeReadingsA", sum(1 for v in ja.values() if len(v) == 3))
    b1 = b1_ratings(key, Ep, who)
    m("TwoReadingsBOne", sum(1 for v in b1.values() if len(v) == 2))
    m("ThreeReadingsBOne", sum(1 for v in b1.values() if len(v) == 3))
    m("PairALo", pct(min(pa)))
    m("PairAHi", pct(max(pa)))
    m("PairNaiveLo", pct(min(pa0)))
    m("PairNaiveHi", pct(max(pa0)))
    m("PairBLo", num(min(pb), signed=False))
    m("PairBHi", num(max(pb), signed=False))
    # the addendum reader (annotator 5) against the registered readers
    add = {a for a in names if a not in key["registered"]}
    tie_all = [v for k, v in pair_b.items() if not add & set(k)]
    r_add = [v for k, v in pair_b.items() if add & set(k)]
    m("PairBRegLo", num(min(v for v, _ in tie_all), signed=False))
    m("PairBRegHi", num(max(v for v, _ in tie_all), signed=False))
    m("PairBAddLo", num(min(v for v, _ in r_add), signed=False))
    m("PairBAddHi", num(max(v for v, _ in r_add), signed=False))
    m("NoAddRhoLcsV", num(nob5["rho_lcs_v"]))
    m("NoAddRhoPrecision", num(nob5["rho_precision"]))
    m("NoAddIncLcsV", num(nob5["inc_lcs_v"]))
    m("NoAddIncLcsVLo", num(nob5["inc_lcs_v_ci"][0]))
    m("NoAddIncLcsVHi", num(nob5["inc_lcs_v_ci"][1]))
    m("NoAddAlphaCoherence", num(nob5["alpha_coherence"], signed=False))
    # gold LCS gain per type (|LCS(A) - LCS(B)| on the gold graphs), against the paper's tolerance
    tol = float(next(l for l in (out / "numbers_slot3.tex").read_text().splitlines()
                     if l.startswith("\\newcommand{\\sThreeTol}")).split("}{")[1].rstrip("}"))
    for blk, pre in (("blockA", ""), ("blockA0", "Naive")):
        for t in (B.TYPE_NAMES if blk == "blockA" else A0_TYPES):
            g = [abs(v["gold_scores"]["A"]["lcs_gold"] - v["gold_scores"]["B"]["lcs_gold"])
                 for v in key[blk].values() if v["type"] == t]
            if g and t not in ("attention", "control", "presentation"):
                m(f"{pre}{camel(t)}Gain", f"{np.median(g):.3f}")
                m(f"{pre}{camel(t)}GainLeTau", sum(x <= tol for x in g))
    # status groups (the key records no status for the registered readers)
    st = R["status"]
    m("StatusRecorded", sum(1 for a in names if st[str(a)] != "unrecorded"))
    # rounded helpers for prose
    b = R["blockB"]
    m("BRhoLcsVPlain", f"{b['rho_lcs_v']:.2f}")
    (out / "numbers_human_extra.tex").write_text("\n".join(M) + "\n")

    # ------------------------------------------------------------------ tables and figures
    (out / "tab_human.tex").write_text(tab_main(R, prim))
    (out / "tab_supp_human_types.tex").write_text(tab_types(R, prim))
    # last column: every reader (registered and addendum) when the addendum reader adds nothing
    # to the primary set, else the registered readers alone
    if any(R["substituted"].values()):
        alt, alt_head = nob5, r"Without ann.~" + names[min(add)][1:]
    else:
        alt, alt_head = R["all_raters"]["blockB"], "All readers"
    (out / "tab_supp_human_b.tex").write_text(tab_b(R, alt, alt_head))
    (out / "tab_supp_human_qc.tex").write_text(tab_qc(Q, names))
    (out / "tab_supp_human_design.tex").write_text(tab_design(key["types"], cs_sides(key)))
    plt = setup_mpl()
    pn = {"primary": panels["primary"], **{names[a]: panels[a] for a in names}}
    fig_pref(plt, pn, {names[a]: names[a] for a in names}, out / "figures/fig_human_pref.pdf")
    fig_b(plt, R, out / "figures/fig_human_b.pdf")
    ITEMS.update({(blk, t): R[blk][t]["items"] for blk in ("blockA", "blockA0") for t in R[blk]})
    for blk in ("blockA", "blockA0"):
        for t in R[blk]:
            g = [abs(v["gold_scores"]["A"]["lcs_gold"] - v["gold_scores"]["B"]["lcs_gold"])
                 for v in key[blk].values() if v["type"] == t]
            GAIN[(blk, t)] = float(np.median(g))
            GAIN_CL[(blk, t)] = float(np.median(
                [abs(v["gold_scores"]["A"]["lin_gold"] - v["gold_scores"]["B"]["lin_gold"])
                 for v in key[blk].values() if v["type"] == t]))
    fig_main(plt, prim, out / "figures/fig_human_main.pdf")
    print(json.dumps({"readers": names, "pair_a": {f"{names[x]}-{names[y]}": round(v, 2)
                                                   for (x, y), v in pair_a.items()},
                      "pair_b": {f"{names[x]}-{names[y]}": [round(v, 2), n]
                                 for (x, y), (v, n) in pair_b.items()},
                      "no_addendum": {k: nob5[k] for k in ("rho_lcs_v", "rho_precision", "inc_lcs_v",
                                                       "alpha_coherence")}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
