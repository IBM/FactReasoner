"""Reference-results figure of the LoCoBench paper, from ``locobench_reference.py all`` output.

Four bar panels sharing the rows (the systems of the main-text reference table): Increase pairs
on which the score rises, Invariance pairs it keeps, separation, and the joint pass rate of the
increasing ladders (all three pairs rise). Whiskers are 95% cluster-bootstrap intervals (``Boot`` in ``locobench_reference.py``).
Colour follows the kind of system: text baselines in the de-emphasis gray, shortcut composites
orange, LLM judges of one response aqua, LLM judges of two rungs purple, graph scores (LCS) blue
-- the coherence paper's palette plus a purple, validated with the dataviz skill on all pairs
(aqua is below 3:1 contrast, so every bar carries its value as text).

    uv run --with matplotlib python scripts/locobench_figures.py
"""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_IN = os.path.join(REPO, "results", "arr2027_slot3_test", "reference.json")
OUT = os.path.join(REPO, "docs", "arr2027", "locobench", "figures")

BLUE, AQUA, ORANGE, PURPLE = "#2a78d6", "#1baf7a", "#eb6834", "#8141a4"
BASE = "#c6c5be"
INK, INK2 = "#0b0b0b", "#52514e"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
FILL = {"text": BASE, "composite": ORANGE, "single": AQUA, "pairwise": PURPLE, "graph": BLUE}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6,
    "ytick.major.width": 0, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

#: (field, title, reference line or None, its label)
PANELS = [("inc", "(a) Increases: rise", None, None),
          ("inv", "(b) Invariances: kept", None, None),
          ("sep", "(c) Separation", 50, "constant"),
          ("joint", "(d) Joint pass", None, None)]


def fig_reference(rows, out, name="fig_reference.pdf", compact=False):
    n = len(rows)
    sweep = name.startswith("fig_sweep")
    size = (7.0, 0.17 * n + 0.6) if sweep else (6.3, 0.126 * n + 0.6)
    fig, axes = plt.subplots(1, 4, figsize=size, sharey=True,
                             gridspec_kw={"wspace": 0.13 if sweep else 0.1})
    if sweep:
        # Reserve label space inside the figure, avoiding tiny text after TeX scaling.
        fig.subplots_adjust(left=0.30, right=0.995)
    H = 0.66
    panels = ([ ("sep", "(a) Separation", 50, "constant"),
                ("joint", "(b) Joint pass", None, None),
                ("inc", "(c) Increase: rise", None, None),
                ("inv", "(d) Invariance: kept", None, None)] if compact else PANELS)
    for ax, (field, title, ref, ref_label) in zip(axes, panels):
        for y, r in enumerate(rows):
            if "header" in r or "subheader" in r:
                continue
            p, lo, hi = r[field]
            note = ("n/a" if p is None or math.isnan(p) else
                    None)
            if note:
                ax.text(1.5, y, note, va="center", ha="left", fontsize=6.4, color=INK2,
                        style="italic")
                continue
            ax.barh(y, p, height=H, color=FILL[r["kind"]], linewidth=0, zorder=2)
            ax.plot([lo, min(hi, 100)], [y, y], color=INK2, lw=0.8, zorder=3,
                    solid_capstyle="butt")
            ax.text(max(hi, p) + 2.0, y, f"{p:.0f}", va="center", ha="left", fontsize=6.3,
                    color=INK2 if r["kind"] == "text" else INK)
        ax.set_xlim(0, 116)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.6)
        ax.set_title(title, fontsize=7.0 if sweep else 7.4, color=INK, loc="left", pad=4, fontweight="bold")
        if ref is not None:
            ax.axvline(ref, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
            ax.text(ref + 1.5, 0, ref_label, ha="left", va="center", fontsize=6.2, color=INK2)
    ax0 = axes[0]
    ax0.set_ylim(n - 0.4, -0.6)
    ax0.set_yticks(range(n))
    def label(r):
        text = r.get("header") or r.get("subheader") or r["label"]
        return text + (r" $\circ$" if r.get("truth") else "")

    ax0.set_yticklabels([label(r) for r in rows], fontsize=6.8)
    for tick, r in zip(ax0.get_yticklabels(), rows):
        if "header" in r:
            tick.set_fontweight("bold")
            tick.set_color(INK)
        elif "subheader" in r:
            tick.set_style("italic")
            tick.set_color(INK)
        else:
            tick.set_color(INK2 if r["kind"] == "text" else INK)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=JSON_IN)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    report = json.load(open(args.json))
    fig_reference(report["figure"], args.out)
    if "compact_figure" in report:
        fig_reference(report["compact_figure"], args.out, "fig_reference_compact.pdf", compact=True)
    # Split the dense sweep into independently legible protocol blocks.
    for protocols, name in [(('geval','direct','absverd'), 'fig_sweep_single.pdf'),
                            (('pair','pairverd'), 'fig_sweep_pairwise.pdf')]:
        rows=[]
        for proto in protocols:
            label={'geval':'G-Eval / text', 'direct':'Direct rating / text',
                   'absverd':'Truth-aware rating', 'pair':'Pairwise / text',
                   'pairverd':'Pairwise / truth-aware'}[proto]
            rows.append({'header':label})
            rows.extend(r for r in report['figure'] if r.get('key','').startswith('sw:'+proto+':'))
        fig_reference(rows, args.out, name)
    print("wrote reference figures to", args.out)


if __name__ == "__main__":
    main()
