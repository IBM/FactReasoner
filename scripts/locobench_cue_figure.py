"""Forest plot of the surface-cue contrasts (LoCoBench paper, App. F.1, Figure fig:cues).

Reads docs/arr2027/locobench/reference_cues.json, written by
``scripts/locobench_reference.py all``; no model calls or score recomputation.

    .venv/bin/python scripts/locobench_cue_figure.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/locobench-matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from locobench_model_names import SWEEP_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/locobench"
DATA = PAPER / "reference_cues.json"
OUT = PAPER / "figures" / "fig_cues.pdf"

BLUE, ORANGE, GREEN, PURPLE, GRAY = "#2166ac", "#c65b1b", "#16826b", "#784594", "#737373"
#: Single-response protocols of Figure fig:ref-main, with their row offsets.
PROTOCOLS = [("geval", "G-Eval", GRAY, -.25), ("direct", "Direct", ORANGE, 0.0),
             ("absverd", "Truth-aware", GREEN, .25)]
#: Panels: contrast key and title (cell a vs. cell b of locobench_reference.CUE_CONTRASTS).
PANELS = [("chainmark", "CHAIN: the added link\ncarries a marker"),
          ("signlen", "SIGN: the higher version\nis longer"),
          ("signmark", "SIGN: the edit drops an inference\nor adds an incompatibility marker")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 8,
                     "ytick.major.size": 0, "pdf.fonttype": 42, "ps.fonttype": 42})


def main():
    data = json.loads(DATA.read_text())
    rows = {(r["contrast"], r["key"]): r for r in data["rows"]}
    models = list(SWEEP_NAMES.items())
    lcs = [("lcsgpt", "LCS / GPT-6"), ("lcsoss", "LCS / gpt-oss")]
    model_y = {m: 2 + i for i, (m, _) in enumerate(models)}
    pair_y = 2 + len(models)
    labels = [n for _, n in lcs] + [n for _, n in models] + ["Pairwise GPT-6 control"]
    lo = min(r["lo"] for (c, k), r in rows.items() if c in dict(PANELS))
    hi = max(r["hi"] for (c, k), r in rows.items() if c in dict(PANELS))
    pad = 3

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.9), sharey=True, layout="constrained")

    def point(ax, r, y, color, size=3.6):
        sig = r["lo"] > 0 or r["hi"] < 0
        ax.hlines(y, r["lo"], r["hi"], color=color, linewidth=.9, alpha=.85, zorder=3)
        ax.plot(r["d"], y, "o", color=color, markersize=size, zorder=4,
                markerfacecolor=color if sig else "white", markeredgewidth=.9)

    for ax, (contrast, title) in zip(axes, PANELS):
        na, nb = data["n"][contrast]
        ax.set_title(f"{title}\n({na:.0f} vs. {nb:.0f} pairs)", loc="left", pad=6)
        for y, (key, _) in enumerate(lcs):
            point(ax, rows[(contrast, key)], y, BLUE, 4.2)
        for model, _ in models:
            for proto, _l, color, off in PROTOCOLS:
                r = rows.get((contrast, f"sw:{proto}:{model}"))
                if r is not None:
                    point(ax, r, model_y[model] + off, color)
        point(ax, rows[(contrast, "pairverd")], pair_y, PURPLE, 4.2)
        ax.axvline(0, color=GRAY, linewidth=.8, linestyle="--", zorder=1)
        for b in (1.5, pair_y - .5):
            ax.axhline(b, color="#cccccc", linewidth=.7)
        ax.grid(axis="x", color="#e5e5e5", linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel("difference in rise rate (points)")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - .4, -.6)
    items = [("LCS", BLUE)] + [(l, c) for _p, l, c, _o in PROTOCOLS] + [("Pairwise GPT-6 control", PURPLE)]
    handles = [Line2D([0], [0], color=c, marker="o", linewidth=.9, markersize=3.6) for _, c in items]
    handles.append(Line2D([0], [0], color=GRAY, marker="o", linewidth=0, markersize=3.6,
                          markerfacecolor="white"))
    fig.legend(handles, [l for l, _ in items] + ["interval includes 0"],
               loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(.5, 1.07),
               handlelength=1.4, columnspacing=1.0, fontsize=7)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=.07)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
