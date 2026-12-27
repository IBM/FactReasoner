"""Figure 3 of the coherence paper: LCS on natural text (Sec. 3.2), one panel per question.

    uv run --with matplotlib python scripts/arr_natural_figure.py \\
        --tex docs/arr2027/coherence --out docs/arr2027/coherence/figures/fig_natural.pdf

Every number is read from the paper's own macro files (numbers_ext.tex, numbers_appext.tex,
asap_numbers.tex), which scripts/ext_eval.py, scripts/arr_appendix_ext.py and scripts/asap_lcs.py
write, so the figure and the text cannot disagree. GPT-6 graph-level miner, every claim true.

(a) Contradictions: falls / no change / rises when a sentence is added, at the threshold tau
    (a change of at most tau is no change), for LCS (split by whether the miner found the
    contradiction), a direct GPT-6 contradiction prompt read as a yes/no flag and G-Eval, with
    ChatProtect's consistent second sentences as the control (numbers_r8_contra.tex,
    scripts/arr_review8_contra.py). The order analysis is in the appendix.
(b) SummEval: Spearman rho with expert coherence ratings, with 95% bootstrap intervals.
(c) ASAP 2.0 essays: partial Spearman rho with the human score after removing length (last row:
    length and the relation count both removed).
Palette: CS in categorical slot 1 (blue), the members that credit support in green, other comparisons in
muted gray, as in Figure 2.
"""

from __future__ import annotations

import argparse
import os
import re

BLUE, ORANGE = "#2a78d6", "#eb6834"
GREEN = "#1baf7a"          # members that credit support (LCS, clause evidence), as in Figure 2
GRAY, LIGHT = "#898781", "#d9d8d1"
INK, INK2 = "#0b0b0b", "#52514e"
GRID, AXIS = "#e1e0d9", "#c3c2b7"


def load_macros(texdir: str) -> dict[str, float]:
    """Numeric \\newcommand values of the macro files, with \\ensuremath and $+$/$-$ stripped."""
    out: dict[str, float] = {}
    for name in ("numbers_ext.tex", "numbers_appext.tex", "asap_numbers.tex", "numbers_r8_contra.tex",
                 "numbers_r9_natural.tex"):
        text = open(os.path.join(texdir, name)).read()
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", text, re.M):
            raw = m.group(2).replace("\\ensuremath{", "").replace("$-$", "-").replace("$+$", "+")
            raw = raw.replace("{,}", "").strip("{}$ ")
            try:
                out[m.group(1)] = float(raw)
            except ValueError:
                pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default="docs/arr2027/coherence")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", help="also write a PNG preview here")
    args = ap.parse_args()
    M = load_macros(args.tex)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory as blend
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.labelsize": 8, "pdf.fonttype": 42,
    })
    FS, FT = 8.2, 9.2          # labels and values; panel titles
    W, H = 6.3, 3.35
    fig = plt.figure(figsize=(W, H))
    # Layout: panel (a) fills the left column; (b) and (d) are stacked on the right.
    LEFT, RIGHT = (0.255, 0.395), (0.735, 0.935)
    TOP, BOT = (0.635, 0.86), (0.075, 0.345)
    ax_a = fig.add_axes([LEFT[0], BOT[0], LEFT[1] - LEFT[0], TOP[1] - BOT[0]])
    ax_b = fig.add_axes([RIGHT[0], TOP[0], RIGHT[1] - RIGHT[0], TOP[1] - TOP[0]])
    ax_d = fig.add_axes([RIGHT[0], BOT[0], RIGHT[1] - RIGHT[0], BOT[1] - BOT[0]])
    LBLUE, LGRAY, LGREEN = "#a9cdf5", "#cfcec7", "#a6dfc8"
    FALL, RISE = "#3f3e3a", ORANGE   # outcome colours; blue stays reserved for LCS

    def title(x, y, head, finding):
        fig.text(x, y, head, fontsize=FT, fontweight="bold", color=INK, va="bottom")
        fig.text(x, y - 0.012, finding, fontsize=FS + 0.3, color=INK2, va="top")

    title(0.0, TOP[1] + 0.105, "(a) Adding a contradicting sentence",
          "CS falls when the miner finds it, never on consistent text")
    title(0.52, TOP[1] + 0.105, "(b) Rated discourse coherence (SummEval)",
          "No member is a proxy for it")
    title(0.52, BOT[1] + 0.095, "(c) Essay quality beyond length (ASAP 2.0)",
          "Only support credit tracks it, like a relation count")

    def frame(ax):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)

    def ylabels(ax, ys, labels, styles):
        ax.set_yticks(ys, labels, fontsize=FS)
        for t, st in zip(ax.get_yticklabels(), styles):
            t.set_color(BLUE if st == "ours" else INK if st in ("head", "variant") else INK2)
            if st == "head":
                t.set_fontweight("bold")

    # (a) contradictions: one row per method on the same pairs ---------------------------
    ax = ax_a
    groups = [
        ("ContraDoc insertions", "Cd", "All", [
            ("CS, miner found it", "Found", "Cs", "ours"),
            ("CS, all pairs", "All", "Cs", "ours"),
            ("LCS, all pairs", "All", "Lcs", "variant"),
            ("clause evidence, all pairs", "All", "Cl", "variant"),
            ("contradiction prompt", "All", "DetFlag", "row"),
            ("G-Eval judge", "All", "Geval", "row")]),
        ("ChatProtect insertions", "Cp", "All", [
            ("CS, miner found it", "Found", "Cs", "ours"),
            ("CS, all pairs", "All", "Cs", "ours"),
            ("LCS, all pairs", "All", "Lcs", "variant"),
            ("clause evidence, all pairs", "All", "Cl", "variant"),
            ("contradiction prompt", "All", "DetFlag", "row"),
            ("G-Eval judge", "All", "Geval", "row")]),
        ("Control: consistent sentence", "Cp", "Ctl", [
            ("CS", "Ctl", "Cs", "ours"),
            ("LCS", "Ctl", "Lcs", "variant"),
            ("clause evidence", "Ctl", "Cl", "variant"),
            ("contradiction prompt", "Ctl", "DetFlag", "row"),
            ("G-Eval judge", "Ctl", "Geval", "row")]),
    ]
    ys, labels, styles, y = [], [], [], 0.0
    trf = blend(fig.transFigure, ax.transData)
    COLS = ((0.448, "falls", FALL), (0.508, "rises", RISE))
    for x, lab, c in COLS:
        ax.text(x, -1.05, lab, transform=trf, ha="right", va="center", fontsize=FS, color=INK2)
        ax.add_patch(plt.Rectangle((x - 0.054, -1.3), 0.007, 0.5, transform=trf, color=c,
                                   linewidth=0, clip_on=False))
    ax.add_patch(plt.Rectangle((40, -1.3), 8, 0.5, color=LIGHT, linewidth=0, clip_on=False))
    ax.text(51, -1.05, r"$\leq\tau$", va="center", fontsize=FS, color=INK2)
    for head, ds, _g, members in groups:
        ys.append(y); labels.append(head); styles.append("head")
        y += 1
        for lab, grp, meth, st in members:
            key = f"rn{meth}{ds}{grp}" if meth in ("Cs", "Cl") else f"rc{ds}{grp}{meth}"
            n = M[key + "Fall"] + M[key + "Tie"] + M[key + "Rise"]
            f, r = 100 * M[key + "Fall"] / n, 100 * M[key + "Rise"] / n
            t = 100 - f - r
            for left, width, col in ((0, f, FALL), (f, t, LIGHT), (f + t, r, RISE)):
                ax.barh(y, width, left=left, color=col, height=0.74, edgecolor="white", linewidth=0.8)
            for (x, _lab, _c), v in zip(COLS, (f, r)):
                ax.text(x, y, f"{v:.0f}%", transform=trf, ha="right", va="center", fontsize=FS,
                        color=INK, fontweight="bold" if st == "ours" else "normal")
            ys.append(y); labels.append(f"{lab} ({int(n)})"); styles.append(st)
            y += 1
        y += 0.3
    ylabels(ax, ys, labels, styles)
    ax.set_ylim(y - 0.6, -1.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    ax.set_xlabel("share of pairs", fontsize=FS)
    frame(ax)

    # dot-and-interval panels with a right-aligned value column ---------------------
    def dots(ax, rows, xlim, xticks, xlabel, sep_after=None):
        n = len(rows)
        tr = blend(ax.transAxes, ax.transData)
        for i, (lab, v, lo, hi, kind) in enumerate(rows):
            # kind: True = LCS, "variant" = a simpler variant of LCS, False = a comparison
            ours = kind is True
            c, lc = ((BLUE, LBLUE) if ours else (GREEN, LGREEN) if kind == "variant"
                     else (GRAY, LGRAY))
            if lo is not None:
                ax.plot([lo, hi], [i, i], color=lc, lw=3.2, solid_capstyle="round", zorder=2)
            ax.plot(v, i, "o", ms=6.2, color=c, mec="white", mew=0.8, zorder=3)
            ax.text(1.17, i, f"{(0.0 if abs(v) < 0.005 else v):+.2f}", transform=tr, ha="right", va="center", fontsize=FS,
                    color=INK if ours else INK2, fontweight="bold" if ours else "normal")
        ylabels(ax, range(n), [r[0] for r in rows],
                ["ours" if r[4] is True else "variant" if r[4] == "variant" else "row" for r in rows])
        if sep_after is not None:
            ax.axhline(sep_after + 0.5, color=GRID, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(n - 0.5, -0.6)
        ax.set_xlabel(xlabel, fontsize=FS)
        frame(ax)

    g = lambda k: (M[k], M.get(k + "Lo"), M.get(k + "Hi"))
    dots(ax_b, [
        ("G-Eval judge", M["extSeJudgeRhoCoh"], None, None, False),
        ("CS, all summaries", *g("rnSeCsRho"), True),
        ("LCS, all summaries", *g("extSeRhoCohGpt"), "variant"),
        (r"$\Lambda^{\mathrm{cl}}$, all summaries", *g("rnSeClRho"), "variant"),
        ("LCS, with a relation", *g("extSeNonEmptyRhoCohGpt"), "variant"),
        ("number of restatements", *g("extSeCountRestateRhoCohGpt"), False),
        ("LCS, restatements dropped", *g("extSeNoRestateNonEmptyRhoCohGpt"), "variant"),
    ], (-0.45, 0.8), [-0.4, 0, 0.4, 0.8], r"Spearman $\rho$ with expert ratings", sep_after=0)

    # (d) essays ------------------------------------------------------------------------
    dots(ax_d, [
        ("CS", *g("rnAsCsPar"), True),
        ("LCS", *g("asapParLcsAsserted"), "variant"),
        (r"$\Lambda^{\mathrm{cl}}$ (clause evidence)", *g("asapParLinAsserted"), "variant"),
        ("relation count", *g("asapParRelations"), False),
        ("G-Eval judge", *g("asapParJudgeGevalGptSixSol"), False),
        ("claim count", *g("asapParClaims"), False),
        ("LCS, count also removed", *g("asapRobWordsRelations"), "variant"),
    ], (-0.35, 0.7), [-0.3, 0, 0.3, 0.6], r"partial $\rho$ with the score, length removed",
        sep_after=5)

    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    if args.png:
        fig.savefig(args.png, dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
