"""Figure 2 of the coherence paper (Option A): every score on LoCoBench, with the 540 Increase
pairs split by what they change on the gold graphs.

(a) the 300 *violation* increases (a conflict is removed: CONFLICT, SIGN 0->1 and 0->2): rises (%);
(b) the 240 *support* increases (only support is added: CHAIN, SIGN 1->2): rises (%);
(c) the 888 invariances: kept (%).

Rows are read from ``results/arr2027_review9/consistency/pair_rows.json`` (written by
``scripts/arr_review9_consistency.py``); decisions as ``arr_slot3_eval.pair_rows`` (relative tie;
the dark part of a CS bar rises by more than tau on the CS scale). Whiskers: 95% family-bootstrap
intervals (``arr_slot3_figures.boot_share``). Palette as Figure 2 before: the primary score in
blue, the family members that credit support in green, counts / baselines in gray, the pairwise
control in pink; every bar carries its value.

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

ROWS = [
    ("header", "Our score: CS at the verdict world", None),
    ("arm:gold:Linf", "gold graphs", "ours"),
    ("arm:graph_gpt6:Linf", "graph-level miner, GPT-6", "ours"),
    ("arm:graph_gptoss:Linf", "graph-level miner, gpt-oss", "ours"),
    ("arm:pair_gptoss:Linf", "pairwise miner, gpt-oss", "ours"),
    ("arm:pair_llama:Linf", "pairwise miner, Llama 3.3", "ours"),
    ("header", "Members that credit support, GPT-6 graphs (Sec. 2.6)", None),
    ("arm:graph_gpt6:lcs", r"LCS ($\alpha=1$)", "variant"),
    ("arm:graph_gpt6:L0", r"$\Lambda^{\mathrm{cl}}$ (clause evidence, $\alpha=0$)", "variant"),
    ("header", "Counts over the same GPT-6 graphs", None),
    ("arm:graph_gpt6:ccount", "conflict count", "other"),
    ("arm:graph_gpt6:count", "signed count (supports minus conflicts)", "other"),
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
    n = len(ROWS)
    FS = 6.7
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 0.108 * n + 0.70), sharey=True,
                             gridspec_kw={"wspace": 0.1, "width_ratios": [1.0, 1.0, 1.0]})
    fig.subplots_adjust(left=0.375, right=0.976, top=0.91, bottom=0.07)
    nv, ns, ni = (len(select(P, "arm:gold:Linf", g)) for g in ("viol", "supp", "inv"))
    panels = [("viol", f"(a) {nv} conflict-removing\nincreases: rises (%)"),
              ("supp", f"(b) {ns} support-only\nincreases: rises (%)"),
              ("inv", f"(c) {ni} invariances\nkept (%)")]
    H = 0.66
    for ax, (group, title) in zip(axes, panels):
        for y, (key, label, kind) in enumerate(ROWS):
            if key == "header":
                continue
            rr = select(P, key, group)
            st = SF.boot_share(rr, "ok")
            if st is None:
                continue
            p, lo, hi = (100 * v for v in st)
            hi = min(hi, 100)
            ours = kind == "ours"
            if ours and group != "inv":
                pt = 100 * SF.boot_share(rr, "ok_tol")[0]
                ax.barh(y, p, height=H, color=SF.LIGHT_BLUE, linewidth=0, zorder=2)
                ax.barh(y, pt, height=H, color=SF.BLUE, linewidth=0, zorder=2)
                if pt >= 12:
                    ax.text(pt - 1.5, y, f"{pt:.0f}", va="center", ha="right", fontsize=FS,
                            color="white", fontweight="bold", zorder=4)
            else:
                fill = (SF.BLUE if ours else SF.AQUA if kind == "variant" else
                        SF.PINK if kind == "control" else "#c6c5be")
                ax.barh(y, p, height=H, color=fill, linewidth=0, zorder=2)
            ax.plot([lo, hi], [y, y], color=SF.INK2, lw=0.8, zorder=3, solid_capstyle="butt")
            ax.text(max(hi, p) + 2, y, f"{p:.0f}", va="center", ha="left", fontsize=FS,
                    color=SF.INK if ours else SF.INK2, fontweight="bold" if ours else "normal")
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=SF.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=FS, pad=1.5)
        ax.set_title(title, fontsize=7.6, color=SF.INK, loc="left", pad=3, fontweight="bold")
        if group == "viol":
            hdr = [i for i, r in enumerate(ROWS) if r[0] == "header"]
            for x0, c, lab in ((1, SF.BLUE, r"by $>\tau$"), (57, SF.LIGHT_BLUE, r"by $\leq\tau$")):
                ax.add_patch(plt.Rectangle((x0, hdr[0] - 0.3), 5, 0.6, color=c, linewidth=0))
                ax.text(x0 + 7, hdr[0], lab, va="center", fontsize=FS, color=SF.INK2)
    ax0 = axes[0]
    ax0.set_ylim(n - 0.3, -0.6)
    ax0.set_yticks(range(n))
    ax0.set_yticklabels([label for _k, label, _kind in ROWS], fontsize=FS)
    for tick, (key, _l, kind) in zip(ax0.get_yticklabels(), ROWS):
        if key == "header":
            tick.set_fontweight("bold")
            tick.set_color(SF.INK)
        else:
            tick.set_color(SF.INK if kind in ("ours", "variant") else SF.INK2)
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
    missing = [k for k, _l, kind in ROWS if k != "header" and k not in P]
    if missing:
        raise SystemExit(f"missing rows: {missing}")
    draw(P, a.out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
