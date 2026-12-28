"""Figure 2 of the coherence paper (Option A): every score on LoCoBench, with the 540 Increase
pairs split by what they change on the gold graphs.

(a) the 300 *violation* increases (a conflict is removed: CONFLICT, SIGN 0->1 and 0->2): rises (%);
(b) the 240 *support* increases (only support is added: CHAIN, SIGN 1->2): rises (%);
(c) the 888 invariances: kept (%).

Rows are read from ``results/arr2027_review9/consistency/pair_rows.json`` (written by
``scripts/arr_review9_consistency.py``); decisions as ``arr_slot3_eval.pair_rows`` (relative tie;
the dark part of a member's bar rises by more than tau on that score's own scale). Whiskers: 95%
family-bootstrap intervals (``arr_slot3_figures.boot_share``). Our three members (CS, LCS, clause
evidence) each get one row with two bars coloured by miner: graph-level GPT-6 blue, pairwise gpt-oss
green (gold and the other miners: ``arr_ladders_miners_figure.py``). The two counts are ablations
(mined relations, no score) and orange, the baselines gray, the pairwise control pink; every bar
carries its value.

    uv run --with matplotlib python scripts/arr_review9_fig_ladders.py \\
        --out docs/arr2027/coherence/figures/fig_ladders.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_slot3_figures as SF  # noqa: E402

plt = SF.plt
PAIRS = os.path.join(REPO, "results", "arr2027_review9", "consistency", "pair_rows.json")

# Our three members, each drawn for two miners: one bar per miner, coloured by miner.
MINERS = [("graph_gpt6", "graph-level miner, GPT-6"), ("pair_gptoss", "pairwise miner, gpt-oss")]
MEMBERS = [("Linf", r"CS ($\alpha\to\infty$)"), ("lcs", r"LCS ($\alpha=1$)"),
           ("L0", r"clause evidence $\Lambda^{\mathrm{cl}}$ ($\alpha=0$)")]
ROWS = [("header", "Our coherence scores", None)]
ROWS += [(f"member:{m}", label, "ours") for m, label in MEMBERS]
ROWS += [
    ("header", "Ablations: counts over the GPT-6 graphs", None),
    ("arm:graph_gpt6:ccount", "conflict count", "ablation"),
    ("arm:graph_gpt6:count", "signed count (supports minus conflicts)", "ablation"),
    ("header", "Baselines (rate one response)", None),
    ("base:judge_geval@gpt-6-sol", "LLM judge, G-Eval, GPT-6", "other"),
    ("base:judge_direct@gpt-6-sol", "LLM judge, 1–5 rating, GPT-6", "other"),
    ("fair:absolute__gpt-6-sol", "LLM judge, 1–5 rating with verdicts, GPT-6", "other"),
    ("e6:gpt6:5", "LLM judge, 0–100 rating with verdicts, GPT-6", "other"),
    ("base:discourse_rc", "discourse cohesion proxy (DiscoScore RC)", "other"),
    ("base:control_markers_full", "discourse-marker count", "other"),
    ("base:control_precision", "factual precision (stance-aware)", "other"),
    ("base:control_length", "response length", "other"),
    ("header", "Control (compares both responses)", None),
    ("fair:pairwise_verdicts__gpt-6-sol", "LLM judge, pairwise with verdicts, GPT-6", "control"),
]
# Miner hues: categorical slots 1 and 3 (validated adjacent: CVD dE 23.1, normal 24.0); the pale
# tint of each extends its own bar (rises within tau), so it is not a separate category.
MINER_COLORS = {"graph_gpt6": (SF.BLUE, SF.LIGHT_BLUE), "pair_gptoss": ("#1baf7a", "#a3e2cb")}
# The count ablations take the next categorical slot (orange); validated against both miner hues,
# their tints, the baseline gray and the control pink (all-pairs CVD dE >= 9.2, normal >= 20.7).
ABLATION = SF.ORANGE
BASELINE = "#c6c5be"


def keys_of(key):
    """The pair_rows keys drawn on one row, with their (dark, pale) colours or None."""
    if key.startswith("member:"):
        m = key.split(":")[1]
        return [(f"arm:{arm}:{m}", MINER_COLORS[arm]) for arm, _l in MINERS]
    return [(key, None)]


def is_viol(r):
    return r["type"] == "CONFLICT" or (r["type"] == "SIGN" and tuple(r["pair"]) in ((0, 1), (0, 2)))


def is_supp(r):
    return r["type"] == "CHAIN" or (r["type"] == "SIGN" and tuple(r["pair"]) == (1, 2))


def select(P, key, group):
    rows = P.get(key, [])
    if group == "viol":
        return [r for r in rows if is_viol(r)]
    if group == "supp":
        return [r for r in rows if is_supp(r)]
    return [r for r in rows if r["type"] in ("ORDER", "CONTROL")]


def draw(P, out):
    FS = 6.7
    # Row layout in y units: a member row holds two bars (one per miner), other rows one.
    ys, y = [], 0.0
    for key, _l, kind in ROWS:
        step = 2.15 if kind == "ours" else 1.0
        ys.append(y + (step - 1) / 2)
        y += step
    n = y
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 0.108 * n + 0.86), sharey=True,
                             gridspec_kw={"wspace": 0.1, "width_ratios": [1.0, 1.0, 1.0]})
    fig.subplots_adjust(left=0.375, right=0.976, top=0.85, bottom=0.06)
    nv, ns, ni = (len(select(P, "arm:gold:Linf", g)) for g in ("viol", "supp", "inv"))
    panels = [("viol", f"(a) {nv} conflict-removing\nincreases: rises (%)"),
              ("supp", f"(b) {ns} support-only\nincreases: rises (%)"),
              ("inv", f"(c) {ni} invariances\nkept (%)")]
    for ax, (group, title) in zip(axes, panels):
        for yc, (key, label, kind) in zip(ys, ROWS):
            if key == "header":
                continue
            parts = keys_of(key)
            H = 0.84 if len(parts) > 1 else 0.66
            for i, (k, cols) in enumerate(parts):
                yy = yc + (i - (len(parts) - 1) / 2) * 1.0 if len(parts) > 1 else yc
                rr = select(P, k, group)
                st = SF.boot_share(rr, "ok")
                p, lo, hi = (100 * v for v in st)
                hi = min(hi, 100)
                if cols is not None:
                    dark, pale = cols
                    if group != "inv":
                        pt = 100 * SF.boot_share(rr, "ok_tol")[0]
                        ax.barh(yy, p, height=H, color=pale, linewidth=0, zorder=2)
                        ax.barh(yy, pt, height=H, color=dark, linewidth=0, zorder=2)
                        if pt >= 12 and p - pt >= 0:
                            ax.text(pt - 1.5, yy, f"{pt:.0f}", va="center", ha="right", fontsize=FS - 0.7,
                                    color="white", fontweight="bold", zorder=4)
                    else:
                        ax.barh(yy, p, height=H, color=dark, linewidth=0, zorder=2)
                else:
                    fill = {"control": SF.PINK, "ablation": ABLATION}.get(kind, BASELINE)
                    ax.barh(yy, p, height=H, color=fill, linewidth=0, zorder=2)
                ax.plot([lo, hi], [yy, yy], color=SF.INK2, lw=0.8, zorder=3, solid_capstyle="butt")
                ours = cols is not None
                ax.text(max(hi, p) + 2, yy, f"{p:.0f}", va="center", ha="left", fontsize=FS,
                        color=SF.INK if ours else SF.INK2, fontweight="bold" if ours else "normal")
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=SF.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=FS, pad=1.5)
        ax.set_title(title, fontsize=7.6, color=SF.INK, loc="left", pad=3, fontweight="bold")
    ax0 = axes[0]
    ax0.set_ylim(n - 0.3, -0.6)
    ax0.set_yticks(ys)
    ax0.set_yticklabels([label for _k, label, _kind in ROWS], fontsize=FS)
    for tick, (key, _l, kind) in zip(ax0.get_yticklabels(), ROWS):
        if key == "header":
            tick.set_fontweight("bold")
            tick.set_color(SF.INK)
        else:
            tick.set_color(SF.INK if kind == "ours" else SF.INK2)
    # Legend: one entry per miner (dark | pale = rises by > tau | <= tau), then the gray and pink rows.
    from matplotlib.legend_handler import HandlerTuple
    R = lambda c: plt.Rectangle((0, 0), 1, 1, color=c, linewidth=0)
    handles = [(R(d), R(l)) for d, l in (MINER_COLORS[a] for a, _ in MINERS)]
    labels = [lab for _a, lab in MINERS]
    handles += [R(ABLATION), R(BASELINE), R(SF.PINK)]
    labels += ["ablations", "baselines", "pairwise control"]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc="upper left", bbox_to_anchor=(0.0, 1.005), ncol=5, frameon=False, fontsize=FS,
               handlelength=2.2, handletextpad=0.5, columnspacing=1.3, borderaxespad=0.2)
    fig.text(0.012, 0.938, r"Miner bars: dark = rises by $>\tau$ on the score's own scale (the number inside),"
             r" pale = by $\leq\tau$.", fontsize=FS, color=SF.INK2, va="center")
    fig.savefig(out)
    if out.endswith(".pdf"):
        fig.savefig(out[:-4] + "_preview.png", dpi=170)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "arr2027", "coherence", "figures",
                                                  "fig_ladders.pdf"))
    a = ap.parse_args()
    P = json.load(open(PAIRS))
    missing = [k for key, _l, _kind in ROWS if key != "header" for k, _c in keys_of(key) if k not in P]
    if missing:
        raise SystemExit(f"missing rows: {missing}")
    draw(P, a.out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
