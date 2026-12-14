"""Figure 3 of the coherence paper: LCS on natural text (Sec. 3.2), one panel per question.

    uv run --with matplotlib python scripts/arr_natural_figure.py \\
        --tex docs/arr2027/coherence --out docs/arr2027/coherence/figures/fig_natural.pdf

Every number is read from the paper's own macro files (numbers_ext.tex, numbers_appext.tex,
asap_numbers.tex), which scripts/ext_eval.py, scripts/arr_appendix_ext.py and scripts/asap_lcs.py
write, so the figure and the text cannot disagree. GPT-6 graph-level miner, every claim true.

(a) Contradictions: falls / no change / rises of LCS when a sentence is added, at the threshold tau
    (a change of at most tau is no change), split by whether the miner found the contradiction,
    with ChatProtect's consistent second sentences as the control.
(b) SummEval: Spearman rho with expert coherence ratings, with 95% bootstrap intervals.
(c) Order, matched designs: share of texts kept within tau when the unchanged text is mined (or
    judged) again, and when its paragraphs are permuted. The gap is the order effect.
(d) ASAP 2.0 essays: partial Spearman rho with the human score after removing length (last row:
    length and the relation count both removed).
Palette: LCS in categorical slot 1 (blue), its simpler variants in green, other comparisons in
muted gray, as in Figure 2.
"""

from __future__ import annotations

import argparse
import os
import re

BLUE, ORANGE = "#2a78d6", "#eb6834"
GREEN = "#1baf7a"          # LCS's simpler variants, as in Figure 2
GRAY, LIGHT = "#898781", "#d9d8d1"
INK, INK2 = "#0b0b0b", "#52514e"
GRID, AXIS = "#e1e0d9", "#c3c2b7"


def load_macros(texdir: str) -> dict[str, float]:
    """Numeric \\newcommand values of the macro files, with \\ensuremath and $+$/$-$ stripped."""
    out: dict[str, float] = {}
    for name in ("numbers_ext.tex", "numbers_appext.tex", "asap_numbers.tex"):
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
    W, H = 6.3, 3.6
    fig = plt.figure(figsize=(W, H))
    # Explicit layout: a label column, a plot and (for dot panels) a value column per panel.
    LEFT, RIGHT = (0.215, 0.455), (0.735, 0.935)
    A_RIGHT = 0.375            # panel (a) bars end here; its value table follows
    TOP, BOT = (0.6, 0.845), (0.075, 0.345)
    ax_a = fig.add_axes([LEFT[0], TOP[0], A_RIGHT - LEFT[0], TOP[1] + 0.045 - TOP[0]])
    ax_b = fig.add_axes([RIGHT[0], TOP[0], RIGHT[1] - RIGHT[0], TOP[1] - TOP[0]])
    ax_c = fig.add_axes([LEFT[0], BOT[0], LEFT[1] - LEFT[0], BOT[1] - BOT[0]])
    ax_d = fig.add_axes([RIGHT[0], BOT[0], RIGHT[1] - RIGHT[0], BOT[1] - BOT[0]])
    LBLUE, LGRAY, LGREEN = "#a9cdf5", "#cfcec7", "#a6dfc8"

    def title(x, y, head, finding):
        fig.text(x, y, head, fontsize=FT, fontweight="bold", color=INK, va="bottom")
        fig.text(x, y - 0.012, finding, fontsize=FS + 0.3, color=INK2, va="top")

    title(0.0, TOP[1] + 0.112, "(a) Adding a contradicting sentence",
          "LCS falls when the miner finds the contradiction")
    title(0.52, TOP[1] + 0.112, "(b) Rated discourse coherence (SummEval)",
          "LCS is not a proxy for it")
    title(0.0, BOT[1] + 0.095, "(c) Permuting paragraphs",
          "LCS moves little more than re-mining; G-Eval far more")
    title(0.52, BOT[1] + 0.095, "(d) Essay quality beyond length (ASAP 2.0)",
          "LCS tracks the score, about as well as a relation count")

    def frame(ax):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)

    def ylabels(ax, ys, labels, styles):
        ax.set_yticks(ys, labels, fontsize=FS)
        for t, st in zip(ax.get_yticklabels(), styles):
            t.set_color(INK if st in ("ours", "head") else INK2)
            if st == "head":
                t.set_fontweight("bold")

    # (a) contradictions: grouped rows, split bars ----------------------------------
    ax = ax_a
    groups = [
        ("Contradiction found", [("ContraDoc", "aeCdFound"), ("ChatProtect", "aeCpFound")]),
        ("Contradiction missed", [("ContraDoc", "aeCdMissed"), ("ChatProtect", "aeCpMissed")]),
        ("Control: consistent sentence", [("ChatProtect", "aeCpCtl")]),
    ]
    ys, labels, styles, y = [], [], [], 0.0
    # The shares are printed in a two-column table to the right of the bars, never inside them.
    trf = blend(fig.transFigure, ax.transData)
    COLS = ((0.426, "falls", BLUE), (0.488, "rises", ORANGE))
    for x, lab, c in COLS:
        ax.text(x, -1.05, lab, transform=trf, ha="right", va="center", fontsize=FS, color=INK2)
        ax.add_patch(plt.Rectangle((x - 0.052, -1.3), 0.008, 0.5, transform=trf, color=c,
                                   linewidth=0, clip_on=False))
    ax.add_patch(plt.Rectangle((0, -1.3), 8, 0.5, color=LIGHT, linewidth=0, clip_on=False))
    ax.text(11, -1.05, r"no change ($\leq\tau$)", va="center", fontsize=FS, color=INK2)
    for head, members in groups:
        ys.append(y); labels.append(head); styles.append("head"); head_y = y
        y += 1
        for lab, key in members:
            n = M[key + "NGpt"]
            f, r = 100 * M[key + "LcsTauDecGpt"] / n, 100 * M[key + "LcsTauIncGpt"] / n
            t = 100 - f - r
            for left, width, col in ((0, f, BLUE), (f, t, LIGHT), (f + t, r, ORANGE)):
                ax.barh(y, width, left=left, color=col, height=0.78, edgecolor="white", linewidth=1.0)
            for (x, _lab, _c), v in zip(COLS, (f, r)):
                ax.text(x, y, f"{v:.0f}%", transform=trf, ha="right", va="center", fontsize=FS,
                        color=INK, fontweight="bold" if v >= 50 else "normal")
            ys.append(y); labels.append(f"{lab} ({int(n)})"); styles.append("row")
            y += 1
        y += 0.25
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
            ax.text(1.17, i, f"{v:+.2f}", transform=tr, ha="right", va="center", fontsize=FS,
                    color=INK if ours else INK2, fontweight="bold" if ours else "normal")
        ylabels(ax, range(n), [r[0] for r in rows], ["ours" if r[4] else "row" for r in rows])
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
        ("LCS, all summaries", *g("extSeRhoCohGpt"), True),
        ("LCS, with a relation", *g("extSeNonEmptyRhoCohGpt"), True),
        ("number of restatements", *g("extSeCountRestateRhoCohGpt"), False),
        ("LCS, restatements dropped", *g("extSeNoRestateNonEmptyRhoCohGpt"), True),
    ], (-0.45, 0.8), [-0.4, 0, 0.4, 0.8], r"Spearman $\rho$ with expert ratings", sep_after=0)

    # (c) order: dumbbells -------------------------------------------------------------
    ax = ax_c
    od = [
        ("LCS, LoCoBench", M["extLmNoiseInvGpt"], M["extLmPermInvGpt"], True),
        ("LCS, ContraDoc", M["extSecNoiseInvGpt"], M["extSecPermInvGpt"], True),
        ("G-Eval, LoCoBench", M["extLmJudgeNoiseInv"], M["extLmJudgePermInv"], False),
        ("G-Eval, ContraDoc", M["extSecJudgeNoiseInv"], M["extSecJudgePermInv"], False),
    ]
    for i, (lab, again, perm, ours) in enumerate(od, start=1):
        c, lc = (BLUE, LBLUE) if ours else (GRAY, LGRAY)
        ax.plot([perm, again], [i, i], color=lc, lw=3.2, zorder=2, solid_capstyle="round")
        ax.plot(again, i, "o", ms=6.2, mfc="white", mec=c, mew=1.4, zorder=3)
        ax.plot(perm, i, "o", ms=6.2, color=c, mec="white", mew=0.8, zorder=4)
        ax.text(min(perm, again) - 4, i, f"{perm:.0f}", ha="right", va="center", fontsize=FS,
                color=INK if ours else INK2, fontweight="bold" if ours else "normal")
        ax.text(max(perm, again) + 4, i, f"{again:.0f}", ha="left", va="center", fontsize=FS,
                color=INK if ours else INK2, fontweight="bold" if ours else "normal")
    ylabels(ax, range(1, len(od) + 1), [r[0] for r in od], ["ours" if r[3] else "row" for r in od])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    ax.set_ylim(len(od) + 0.5, -0.4)
    ax.plot(2, 0, "o", ms=6, color=INK2, mec="white", clip_on=False)
    ax.text(6, 0, "permuted", fontsize=FS, va="center", color=INK2)
    ax.plot(46, 0, "o", ms=6, mfc="white", mec=INK2, mew=1.4, clip_on=False)
    ax.text(50, 0, "same text again", fontsize=FS, va="center", color=INK2)
    ax.set_xlabel(r"texts whose score moves by at most $\tau$", fontsize=FS)
    frame(ax)

    # (d) essays ------------------------------------------------------------------------
    dots(ax_d, [
        ("LCS", *g("asapParLcsAsserted"), True),
        (r"$\Lambda^{\mathrm{cl}}$ (clause evidence)", *g("asapParLinAsserted"), "variant"),
        ("relation count", *g("asapParRelations"), False),
        ("G-Eval judge", *g("asapParJudgeGevalGptSixSol"), False),
        ("claim count", *g("asapParClaims"), False),
        ("LCS, count also removed", *g("asapRobWordsRelations"), True),
    ], (-0.35, 0.7), [-0.3, 0, 0.3, 0.6], r"partial $\rho$ with the score, length removed",
        sep_after=4)

    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    if args.png:
        fig.savefig(args.png, dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
