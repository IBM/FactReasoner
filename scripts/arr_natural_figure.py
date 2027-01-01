"""Figure 3 of the coherence paper: what CS does on natural text (Sec. 3.2), one takeaway per panel.

    uv run --with matplotlib python scripts/arr_natural_figure.py \\
        --tex docs/arr2027/coherence --out docs/arr2027/coherence/figures/fig_natural.pdf

Every number is read from the paper's own macro files, so the figure and the text cannot disagree.
GPT-6 graph-level miner, every claim read as true. The three members, CS (blue), LCS (green) and
CES (open green), against the reference methods (gray).

(a) Contradictions: share of pairs on which a score falls by more than tau when a sentence is added,
    for CS also on the pairs where the miner found the contradiction, a direct GPT-6 contradiction
    prompt read as a yes/no flag and G-Eval; on ChatProtect's consistent second sentences a fall is a
    false alarm (numbers_r8_contra.tex, numbers_r9_natural.tex).
(b) Order: share of texts on which a score stays within tau when the paragraphs are permuted (bars),
    against re-mining the same text (ticks; G-Eval: re-judging), in the matched designs of App. C.4:
    paragraph permutations of LoCoBench bottom rungs and whole-section permutations of clean ContraDoc Wikipedia documents
    (numbers_cs_natural.tex, numbers_ext.tex).
(c) Rated quality: Spearman rho with SummEval's expert coherence ratings and partial rho with the
    ASAP 2.0 essay score after removing length, with 95% bootstrap intervals (SummEval G-Eval:
    rnSeJudgeRho, the value of extSeJudgeRhoCoh with the family bootstrap of the other rows).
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
                 "numbers_r9_natural.tex", "numbers_cs_natural.tex"):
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
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.labelsize": 7.5, "pdf.fonttype": 42,
    })
    FS, FT = 7.5, 8.2          # labels and values; panel titles
    fig = plt.figure(figsize=(6.3, 3.3))
    # (a) on the left; (b) and (c) stacked on the right. [left, bottom, width, height]
    ax_a = fig.add_axes([0.205, 0.09, 0.245, 0.765])
    ax_b = fig.add_axes([0.715, 0.57, 0.235, 0.285])
    ax_c = fig.add_axes([0.715, 0.09, 0.235, 0.285])
    LBLUE, LGRAY, LGREEN = "#a9cdf5", "#cfcec7", "#a6dfc8"

    def title(x, y, head, finding):
        fig.text(x, y, head, fontsize=FT, fontweight="bold", color=INK, va="bottom")
        fig.text(x, y - 0.012, finding, fontsize=FS, color=INK2, va="top")

    title(0.0, 0.962, "(a) Adding a contradicting sentence",
          "CS falls when the miner finds it, never on consistent text")
    title(0.52, 0.962, "(b) Permuting the paragraphs",
          "CS stays within $\\tau$ about as often as when re-mined")
    title(0.52, 0.462, "(c) Rated quality",
          "CS ignores it; support credit tracks essay scores")

    def frame(ax):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)

    # Member styles: CS blue, LCS green, CES open green (the palette of the other figures).
    STYLE = {"CS": dict(color=BLUE, lw=0), "LCS": dict(color=GREEN, lw=0),
             "CES": dict(color="white", edgecolor=GREEN, lw=0.8), None: dict(color=LGRAY, lw=0)}
    LABEL = {"CS": BLUE, "LCS": GREEN, "CES": GREEN, "head": INK, None: INK2}

    def bars(ax, groups, xlabel, value_fmt="{:.0f}%", h=0.72):
        """Grouped horizontal bars: member rows colored, reference rows gray; group heads in bold.
        A row may carry a fourth value, drawn as a tick (the re-mined reference in panel b)."""
        ys, labels, kinds, y = [], [], [], 0.0
        for head, rows in groups:
            ys.append(y); labels.append(head); kinds.append("head"); y += 1
            for lab, v, member, *tick in rows:
                st = STYLE[member]
                ax.barh(y, v, height=h, color=st["color"], edgecolor=st.get("edgecolor", "none"),
                        linewidth=st["lw"])
                right = v
                if tick:
                    ax.plot([tick[0]] * 2, [y - 0.42, y + 0.42], color=INK, lw=0.9, zorder=4,
                            solid_capstyle="butt")
                    # the value sits after the bar, or after the tick when the tick is too close
                    right = tick[0] if v <= tick[0] < v + 22 else v
                ax.text(right + 2, y, value_fmt.format(v), va="center", ha="left", fontsize=FS,
                        color=INK if member else INK2, fontweight="bold" if member else "normal")
                ys.append(y); labels.append(lab); kinds.append(member); y += 1
            y += 0.25
        ax.set_yticks(ys, labels, fontsize=FS)
        for t, k in zip(ax.get_yticklabels(), kinds):
            t.set_color(LABEL[k])
            if k == "head":
                t.set_fontweight("bold")
        ax.set_ylim(y - 0.6, -0.6)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_xlabel(xlabel, fontsize=FS, labelpad=1.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        frame(ax)

    def fall(key):
        n = M[key + "Fall"] + M[key + "Tie"] + M[key + "Rise"]
        return 100 * M[key + "Fall"] / n

    # (a) contradictions -------------------------------------------------------------------
    bars(ax_a, [
        ("ContraDoc insertions", [
            ("CS, miner found it", fall("rnCsCdFound"), "CS"),
            ("CS, all pairs", fall("rnCsCdAll"), "CS"),
            ("LCS, all pairs", fall("rnLcsCdAll"), "LCS"),
            ("CES, all pairs", fall("rnClCdAll"), "CES"),
            ("contradiction prompt", fall("rcCdAllDetFlag"), None),
            ("G-Eval judge", fall("rcCdAllGeval"), None)]),
        ("ChatProtect insertions", [
            ("CS, miner found it", fall("rnCsCpFound"), "CS"),
            ("CS, all pairs", fall("rnCsCpAll"), "CS"),
            ("LCS, all pairs", fall("rnLcsCpAll"), "LCS"),
            ("CES, all pairs", fall("rnClCpAll"), "CES"),
            ("contradiction prompt", fall("rcCpAllDetFlag"), None),
            ("G-Eval judge", fall("rcCpAllGeval"), None)]),
        ("Consistent sentence: false alarms", [
            ("CS", fall("rnCsCpCtl"), "CS"),
            ("LCS", fall("rnLcsCpCtl"), "LCS"),
            ("CES", fall("rnClCpCtl"), "CES"),
            ("contradiction prompt", fall("rcCpCtlDetFlag"), None),
            ("G-Eval judge", fall("rcCpCtlGeval"), None)]),
    ], "share of pairs on which the score falls")

    # (b) order: bar = permuted, tick = re-mined (G-Eval: re-judged) ----------------------------
    bars(ax_b, [
        ("LoCoBench texts", [
            ("CS", M["ormLmPermInvCsGpt"], "CS", M["ormLmNoiseInvCsGpt"]),
            ("LCS", M["extLmPermInvGpt"], "LCS", M["extLmNoiseInvGpt"]),
            ("CES", M["ormLmPermInvClGpt"], "CES", M["ormLmNoiseInvClGpt"]),
            ("G-Eval", M["extLmJudgePermInv"], None, M["extLmJudgeNoiseInv"])]),
        ("ContraDoc texts", [
            ("CS", M["ormSecPermInvCsGpt"], "CS", M["ormSecNoiseInvCsGpt"]),
            ("LCS", M["extSecPermInvGpt"], "LCS", M["extSecNoiseInvGpt"]),
            ("CES", M["ormSecPermInvClGpt"], "CES", M["ormSecNoiseInvClGpt"]),
            ("G-Eval", M["extSecJudgePermInv"], None, M["extSecJudgeNoiseInv"])]),
    ], r"kept within $\tau$ (bar: permuted; tick: re-mined)", h=0.62)

    # (c) rated quality: dots with 95% intervals ---------------------------------------------
    # LCS (green) added for the one natural-text result where support credit pays off (ASAP).
    rows = [("SummEval coherence", None), ("CS", "rnSeCsRho"), ("LCS", "extSeRhoCohGpt"),
            ("CES", "rnSeClRho"), ("G-Eval judge", "rnSeJudgeRho"),
            ("ASAP essays", None), ("CS", "rnAsCsPar"), ("LCS", "asapParLcsAsserted"),
            ("CES", "rnAsClPar"), ("G-Eval judge", "asapParJudgeGevalGptSixSol")]
    ys, labels, kinds, y = [], [], [], 0.0
    for lab, key in rows:
        if key is None:
            if ys:
                y += 0.25
            ys.append(y); labels.append(lab); kinds.append("head"); y += 1
            continue
        ours = lab in ("CS", "LCS", "CES")
        v, lo, hi = M[key], M.get(key + "Lo"), M.get(key + "Hi")
        c, lc = {"CS": (BLUE, LBLUE), "LCS": (GREEN, LGREEN), "CES": (GREEN, LGREEN)}.get(lab, (GRAY, LGRAY))
        if lo is not None:
            ax_c.plot([lo, hi], [y, y], color=lc, lw=3.0, solid_capstyle="round", zorder=2)
        if lab == "CES":
            ax_c.plot(v, y, "o", ms=4.6, color="white", mec=GREEN, mew=1.1, zorder=3)
        else:
            ax_c.plot(v, y, "o", ms=5.2, color=c, mec="white", mew=0.7, zorder=3)
        ax_c.text(max(v, hi if hi is not None else v) + 0.05, y, f"{(0.0 if abs(v) < 0.005 else v):+.2f}",
                  va="center", ha="left", fontsize=FS, color=INK if ours else INK2,
                  fontweight="bold" if ours else "normal")
        ys.append(y); labels.append(lab); kinds.append(lab if ours else "row"); y += 1
    ax_c.set_yticks(ys, labels, fontsize=FS)
    for t, k in zip(ax_c.get_yticklabels(), kinds):
        t.set_color(BLUE if k == "CS" else GREEN if k in ("LCS", "CES") else INK if k == "head" else INK2)
        if k == "head":
            t.set_fontweight("bold")
    ax_c.set_ylim(y - 0.6, -0.6)
    ax_c.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax_c.set_xlim(-0.2, 0.9)
    ax_c.set_xticks([0, 0.4, 0.8])
    ax_c.set_xlabel(r"Spearman $\rho$ (ASAP: partial, beyond length)", fontsize=FS, labelpad=1.5)
    frame(ax_c)

    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    if args.png:
        fig.savefig(args.png, dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
