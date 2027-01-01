"""Figures for the ARR coherence paper from `scripts/arr_slot3_eval.py --json` output.

Three static vector figures, one job each, emphasis form (our score in the accent hue, every
other score in the de-emphasis gray), 95% intervals from a family-level bootstrap:

* ``fig_ladders.pdf``  -- per score, the share of declared increases on which it rises and on
  which it falls, and of invariances it keeps (exactly, up to its tie tolerance): the
  headline comparison.
LCS is the score, and its rises, falls and ties are decided on LCS itself, with the relative
tie tolerance of ``arr_slot3_eval.REL_TIE``; ``rows["dlcs"]`` is the LCS step and
``rows["dl"]`` the same step in nats (descriptive only).

* ``fig_ladders_miners.pdf`` -- expanded appendix comparison, delegated to
  ``arr_ladders_miners_figure.py``: separate miner colors and the ten-model judge sweep.
  Use ``--json results/arr2027_slot3_test/eval_open.json`` for this figure.
* ``fig_dominance.pdf`` -- the five graph-level and five pairwise miners of Figure 5,
  split by how the extracted graphs compare in the coherence order. Use ``eval_open.json``.
* ``fig_sign.pdf``     -- the SIGN ladder rung by rung on gold graphs, CS, LCS and CES (columns)
  at the verdict and the asserted world (rows): only at the verdict world does the derivation
  lower a score (CS ties on the support-only refute step, by design).

Palette: the dataviz skill's reference palette (validated: blue/aqua/orange pass every gate;
aqua sits below 3:1 contrast, so its segments carry direct labels).

Run (matplotlib is not a project dependency)::

    uv run --with matplotlib python scripts/arr_slot3_figures.py \\
        --json results/arr2027_slot3_test/eval.json --out docs/arr2027/coherence/figures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, AQUA, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"   # categorical slots 1, 3, 2
# Outcome colours (Figs. 3-5, 7): blue is reserved for LCS and never marks an outcome. The good
# outcome is a dark neutral, ties / "about equal" a light gray, the bad outcome orange.
GOOD, GOOD2, TIE = "#3f3e3a", "#8f8d86", "#d9d8d1"   # GOOD2: a second good outcome (dominance)
GRAY = "#898781"                                       # de-emphasis / muted ink
PINK = "#f5b0cc"   # a light tint of categorical slot 5 (magenta #ee7fac): the truth-aware pairwise judge
                   # (validated with blue/green: CVD 7.7 vs green,
                   # legal with the direct value labels every bar carries; never adjacent to green)
INK, INK2 = "#0b0b0b", "#52514e"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6,
    "ytick.major.width": 0, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

#: (key, label, kind): kind 'ours' rows are drawn in the accent hue, 'variant' rows (LCS's simpler
#: variants) in green, 'other' rows (baselines) in the de-emphasis gray, and the 'control' row (the
#: pairwise judge given verdicts, which sees both rungs) in light pink, in its own group at the bottom.
ROWS = [
    ("header", "Our score: LCS at the verdict world", None),
    ("arm:gold:lambda", "gold graphs", "ours"),
    ("arm:graph_gpt6:lambda", "graph-level miner, GPT-6", "ours"),
    ("arm:graph_gptoss:lambda", "graph-level miner, gpt-oss", "ours"),
    ("arm:pair_gptoss:lambda", "pairwise miner, gpt-oss", "ours"),
    ("arm:pair_llama:lambda", "pairwise miner, Llama 3.3", "ours"),
    ("header", "Other scores over the same GPT-6 graphs (Sec. 2.6)", None),
    ("arm:graph_gpt6:lin", r"CES (clause evidence score)", "variant"),
    ("arm:graph_gpt6:indep", r"$\Lambda^{\perp}$ (independent evidence)", "variant"),
    ("arm:graph_gpt6:wsum", r"$\Sigma_{\pm}$ (signed sum)", "variant"),
    ("arm:graph_gpt6:count", "signed count (supports minus conflicts)", "other"),
    ("header", "Baselines (rate one response)", None),
    ("base:judge_geval@gpt-6-sol", "LLM judge, G-Eval, GPT-6", "other"),
    ("base:judge_direct@gpt-6-sol", "LLM judge, 1–5 rating, GPT-6", "other"),
    ("fair:absolute__gpt-6-sol", "LLM judge, 1–5 rating with verdicts, GPT-6", "other"),
    ("e6:gpt6:5", "LLM judge, 0–100 rating with verdicts, GPT-6", "other"),
    ("base:discourse_rc", "discourse cohesion proxy (DiscoScore RC)", "other"),
    ("base:control_markers_full", "discourse-marker count", "other"),
    ("base:control_precision", "factual precision (stance-aware)", "other"),
    ("base:discourse_entity_graph", "entity proxy", "other"),
    ("base:control_length", "response length", "other"),
    ("header", "Control (compares both responses)", None),
    ("fair:pairwise_verdicts__gpt-6-sol", "LLM judge, pairwise with verdicts, GPT-6", "control"),
]
# NLI contradiction and ROSCOE read only the claims, which every rung shares, so they tie on
# every pair by construction (review M8); they stay in the appendix table, not in the figure.


#: Baselines that read only the claims, which are identical across a family's rungs.
TRIVIAL = {"base:control_claim_count", "base:nli_contradiction", "base:roscoe_sc"}


def _flag(r, key):
    if key == "falls":  # an Increase pair the score moves the wrong way on (not a tie)
        return not r["ok"] and not r["tie"]
    return bool(r[key])


def boot_share(rows, key, n=2000, seed=0):
    """Share of rows with flag ``key``, and a 95% family-level bootstrap interval."""
    if not rows:
        return None
    by = {}
    for r in rows:
        by.setdefault(r["family"], []).append(_flag(r, key))
    fams = list(by)
    point = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        ok = tot = 0
        for _f in range(len(fams)):
            v = by[fams[rng.randrange(len(fams))]]
            ok += sum(v)
            tot += len(v)
        stats.append(ok / tot)
    stats.sort()
    return point, stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def boot_mean(values, n=2000, seed=0):
    rng = random.Random(seed)
    m = sum(values) / len(values)
    st = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values)
                for _ in range(n))
    return m, st[int(0.025 * n)], st[int(0.975 * n) - 1]


def rows_for(d, key, group):
    src, *rest = key.split(":")
    if src == "arm":
        arm, ro = rest
        rows = d["pairs"].get(arm, {}).get(ro, [])
    elif src == "fair":  # the fairer judges (scripts/run_fair_judges.py eval)
        rows = d.get("fair_pairs", {}).get(rest[0], [])
    elif src == "e6":  # fine-scale judges (scripts/arr_review8_judges.py pair_rows.json)
        rows = d.get("r8_pairs", {}).get(key, [])
    else:
        rows = d["pairs_baseline"].get(rest[0], [])
    inc = ("CONFLICT", "CHAIN", "SIGN")
    return [r for r in rows if (r["type"] in inc) == (group == "inc")]


def partial(d, arm, label):
    """Mark an arm that has not scored every response (e.g. a run still in progress)."""
    n = d["arms"].get(arm, {}).get("n_items", d["n_items"])
    return label if n >= d["n_items"] else f"{label} (partial: {n} of {d['n_items']})"


def fig_ladders_miners(json_path, out):
    """Keep the legacy entry point on the current appendix presentation."""
    from arr_ladders_miners_figure import PAPER, collect, draw, model_table
    data = collect(Path(json_path).resolve())
    draw(data, Path(out))
    (Path(out) / "ladders_miners_figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    model_table(PAPER)


LIGHT_BLUE = "#9dc8f7"  # sequential blue, step 200: the rises that stay within tau


def fig_ladders(d, out, spec=None, name="fig_ladders.pdf"):
    """Three bar panels sharing the rows: increases risen, increases fallen, invariances kept.

    Every bar starts at zero. In the first panel an LCS bar is split in two: the dark part is the
    share that rises by more than tau (a resolved increase), the light part the further share that
    rises by at most tau. Whiskers are 95% family-bootstrap intervals of the full share.
    """
    rows = [(k, partial(d, k.split(":")[1], lab) if k.startswith("arm:") else lab, kind)
            for k, lab, kind in (spec or ROWS)]
    n = len(rows)
    # Drawn at its printed size (text width 6.3 in, scale 1), so every font size below is the
    # printed size: at least 7 pt.
    FS = 7.0
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 0.122 * n + 0.74), sharey=True,
                             gridspec_kw={"wspace": 0.1, "width_ratios": [1.0, 0.6, 1.0]})
    fig.subplots_adjust(left=0.375, right=0.976, top=0.91, bottom=0.07)
    n_inc, n_inv = (len(rows_for(d, "arm:gold:lambda", g)) for g in ("inc", "inv"))
    panels = [("inc", "ok", f"(a) {n_inc} increases:\nscore rises (%)"),
              ("inc", "falls", "(b) Increases:\nfalls (%)"),
              ("inv", "ok", f"(c) {n_inv} invariances\nkept (%)")]
    H = 0.66
    for ax, (group, okkey, title) in zip(axes, panels):
        span = 62 if okkey == "falls" else 100
        for y, (key, label, kind) in enumerate(rows):
            if key == "header":
                continue
            rr = rows_for(d, key, group)
            st = boot_share(rr, okkey)
            if st is None:
                continue
            p, lo, hi = (100 * v for v in st)
            hi = min(hi, 100)
            ours = kind == "ours"
            col = BLUE if ours else GRAY
            split = ours and group == "inc" and okkey == "ok"
            if split:
                pt = 100 * boot_share(rr, "ok_tol")[0]
                ax.barh(y, p, height=H, color=LIGHT_BLUE, linewidth=0, zorder=2)
                ax.barh(y, pt, height=H, color=BLUE, linewidth=0, zorder=2)
                if pt >= 12:
                    ax.text(pt - 1.5, y, f"{pt:.0f}", va="center", ha="right", fontsize=FS,
                            color="white", fontweight="bold", zorder=4)
            else:
                fill = (col if ours else AQUA if kind == "variant" else PINK if kind == "control"
                        else "#c6c5be")
                ax.barh(y, p, height=H, color=fill, linewidth=0, zorder=2)
            ax.plot([lo, hi], [y, y], color=INK2, lw=0.8, zorder=3, solid_capstyle="butt")
            ax.text(max(hi, p) + 0.02 * span, y, f"{p:.0f}", va="center", ha="left",
                    fontsize=FS, color=INK if ours else INK2,
                    fontweight="bold" if ours else "normal")
        ax.set_xlim(0, 62 if okkey == "falls" else 112)
        ax.set_xticks([0, 25, 50] if okkey == "falls" else [0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=FS, pad=1.5)
        ax.set_title(title, fontsize=7.6, color=INK, loc="left", pad=3, fontweight="bold")
        if group == "inc" and okkey == "ok":
            ax.axvline(50, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
            hdr = [i for i, r in enumerate(rows) if r[0] == "header"]
            base_hdr = next(i for i, r in enumerate(rows)
                            if r[0] == "header" and r[1].startswith("Baselines"))
            ax.text(51.5, base_hdr, "random score", ha="left", va="center", fontsize=FS, color=INK2)
            # legend for the split LCS bar, in the empty header row above the LCS rows
            for x0, c, lab in ((1, BLUE, r"by $>\tau$"), (57, LIGHT_BLUE, r"by $\leq\tau$")):
                ax.add_patch(plt.Rectangle((x0, hdr[0] - 0.3), 5, 0.6, color=c, linewidth=0))
                ax.text(x0 + 7, hdr[0], lab, va="center", fontsize=FS, color=INK2)
    ax0 = axes[0]
    ax0.set_ylim(n - 0.3, -0.6)
    ax0.set_yticks(range(n))
    ax0.set_yticklabels([label for _k, label, _kind in rows], fontsize=FS)
    for tick, (key, _l, kind) in zip(ax0.get_yticklabels(), rows):
        if key == "header":
            tick.set_fontweight("bold")
            tick.set_color(INK)
        else:
            tick.set_color(INK if kind in ("ours", "variant") else INK2)
    fig.savefig(os.path.join(out, name))
    plt.close(fig)


DOMINANCE_GROUPS = [
    ("Graph-level miners", [("graph_gpt6", "GPT-6"), ("graph_deepseek", "DeepSeek"),
                            ("graph_muse", "Muse"), ("graph_gptoss", "gpt-oss"),
                            ("graph_llama", "Llama 3.3")]),
    ("Pairwise miners", [("pair_deepseek", "DeepSeek"), ("pair_muse", "Muse"),
                         ("pair_glm", "GLM"),
                         ("pair_gptoss", "gpt-oss"), ("pair_llama", "Llama 3.3")]),
]


#: The three members of Figure 4, coloured by miner type as Figures 2, 5 and 6 (graph-level miners
#: blue, pairwise miners green, each with its pale tint for ordered ties); members are named on the
#: axis. CS and clause-evidence outcomes by class come from scripts/arr_review10_cs.py
#: (results/arr2027_review10/cs_dominance.json).
MEMBER_GREEN = "#1baf7a"
MINER_DOM = {"Graph-level miners": (BLUE, "#a9cdf5"), "Pairwise miners": (MEMBER_GREEN, "#a6dfc8")}
MEMBERS_DOM = [("CS", "CS"), ("LCS", "LCS"), ("Cl", "CES")]
CS_DOMINANCE = Path(__file__).resolve().parents[1] / "results/arr2027_review10/cs_dominance.json"


def fig_dominance(d, out, source=None):
    """The ten Figure 5 miners: CS, LCS and clause evidence by the order of the mined graphs."""
    segs = [("ordered", GOOD, "Ordered as declared: LCS rises*"),
            ("incomp_ok", GOOD2, "Incomparable: LCS rises"),
            ("incomp_bad", ORANGE, "Incomparable: LCS does not rise"),
            ("backward", TIE, "Equal or reversed: LCS ties or falls")]
    arms = [arm for _, group in DOMINANCE_GROUPS for arm, _ in group]
    complete = {arm for arm, meta in d["arms"].items()
                if arm.startswith(("graph_", "pair_")) and meta["n_items"] == d["n_items"]}
    if not set(arms) <= complete:
        raise ValueError("Figure 4 needs the ten completed Figure 5 miners; use eval_open.json")
    ledger = {"rows": [], "numerical_ties": [], "n_items_per_arm": d["n_items"],
              "segments": [{"key": k, "label": label, "color": color} for k, color, label in segs]}
    for title, group in DOMINANCE_GROUPS:
        for arm, label in group:
            rows = d["dominance_rows"][arm]
            assert len(rows) == 540, f"Incomplete Increase pairs: {arm}"
            counts = dict.fromkeys([key for key, _, _ in segs], 0)
            for r in rows:
                if r["kind"] == "forward":
                    counts["ordered"] += 1
                    assert r["dlcs"] > 0, f"{arm}: LCS did not rise on an ordered pair"
                    if not r["rises"]:
                        assert not r["falls"]
                        ledger["numerical_ties"].append({"arm": arm, **r})
                elif r["kind"] == "incomparable":
                    counts["incomp_ok" if r["rises"] else "incomp_bad"] += 1
                elif r["kind"] in ("equal", "backward"):
                    counts["backward"] += 1
                    ok = (not r["rises"] and not r["falls"] if r["kind"] == "equal" else r["dlcs"] < 0)
                    assert ok, f"{arm}: LCS moved against the order on a {r['kind']} pair"
                else:
                    raise ValueError(f"Unknown order relation: {r['kind']}")
            assert sum(counts.values()) == 540
            ledger["rows"].append({"arm": arm, "label": label, "group": title, "counts": counts,
                                   "percentages": {key: 100*n/540 for key, n in counts.items()}})
    assert len(ledger["numerical_ties"]) == 1 and ledger["numerical_ties"][0]["arm"] == "pair_llama"
    # The three members on the same classes: ordered rise / ordered tie / incomparable rise /
    # incomparable tie or fall / equal or reversed (tie or fall, as the theorem requires).
    msegs = [("ord_rise", None, "Ordered as declared: rises"),
             ("ord_tie", "tint", "Ordered as declared: ties (only support added)"),
             ("inc_rise", GOOD2, "Incomparable: rises"),
             ("inc_miss", ORANGE, "Incomparable: ties or falls"),
             ("rev", TIE, "Equal or reversed: ties or falls")]
    cs_dom = json.loads(CS_DOMINANCE.read_text())
    ledger["member_segments"] = [{"key": k, "label": label} for k, _, label in msegs]
    ledger["members"] = {}
    for arm in arms:
        lrow = next(r for r in ledger["rows"] if r["arm"] == arm)["counts"]
        nt = sum(t["arm"] == arm for t in ledger["numerical_ties"])
        per = {"LCS": {"ord_rise": lrow["ordered"] - nt, "ord_tie": nt, "inc_rise": lrow["incomp_ok"],
                       "inc_miss": lrow["incomp_bad"], "rev": lrow["backward"]}}
        for key, src in (("CS", "dominance"), ("Cl", "dominance_cl")):
            c = cs_dom[src][arm]
            assert c["OrdFall"] == 0 and c["RevRise"] == 0, (arm, key)
            per[key] = {"ord_rise": c["OrdRise"], "ord_tie": c["OrdTie"], "inc_rise": c["IncRise"],
                        "inc_miss": c["IncTie"] + c["IncFall"], "rev": c["RevN"]}
        for key, c in per.items():
            assert sum(c.values()) == 540, (arm, key)
            # Same graphs, so the class sizes agree across members.
            assert c["ord_rise"] + c["ord_tie"] == lrow["ordered"] and c["rev"] == lrow["backward"]
        ledger["members"][arm] = per
    H, STEP = .27, .3   # bar height and pitch within a miner; miners 1.18 apart
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 4.9), sharex=True, gridspec_kw={"wspace": .5})
    fig.subplots_adjust(left=.155, right=.995, top=.80, bottom=.11)
    for ax, (title, group), panel in zip(axes, DOMINANCE_GROUPS, ("(a)", "(b)")):
        ticks, tlabels, centers = [], [], []
        for g, (arm, label) in enumerate(group):
            base = g * 1.18
            centers.append(base + STEP)
            mcolor, mtint = MINER_DOM[title]
            for k, (mkey, mlabel) in enumerate(MEMBERS_DOM):
                y = base + k * STEP
                ticks.append(y)
                tlabels.append(mlabel)
                counts = ledger["members"][arm][mkey]
                left = 0.
                for skey, scolor, _ in msegs:
                    color = mcolor if scolor is None else mtint if scolor == "tint" else scolor
                    width = 100 * counts[skey] / 540
                    if width <= 0:
                        continue
                    ax.barh(y, width, left=left, height=H, color=color, edgecolor="white",
                            linewidth=.5, zorder=2)
                    if width >= 8:
                        ax.text(left+width/2, y, str(counts[skey]), ha="center", va="center",
                                fontsize=6.5, color="white" if skey in ("ord_rise", "inc_rise", "inc_miss") else INK,
                                zorder=3)
                    left += width
        ax.set_yticks(ticks)
        ax.set_yticklabels(tlabels, fontsize=7)
        ax.tick_params(axis="y", pad=2)
        for c, (arm, label) in zip(centers, group):
            ax.text(-.2, c, label + (" *" if arm == "pair_llama" else ""), transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8.5, color=INK)
        ax.set_ylim(4 * 1.18 + 2 * STEP + .3, -.3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("Increase pairs (%)", fontsize=8)
        ax.set_title(f"{panel} {title}", loc="left", fontsize=9, fontweight="bold", pad=7)
        ax.grid(axis="x", color=GRID, linewidth=.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    from matplotlib.legend_handler import HandlerTuple
    (gdark, gtint), (pdark, ptint) = MINER_DOM.values()
    handles = [(plt.Rectangle((0, 0), 1, 1, color=gdark), plt.Rectangle((0, 0), 1, 1, color=pdark)),
               (plt.Rectangle((0, 0), 1, 1, color=gtint), plt.Rectangle((0, 0), 1, 1, color=ptint)),
               plt.Rectangle((0, 0), 1, 1, color=GOOD2), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, color=TIE)]
    labels = [label for _, _, label in msegs]
    order = [0, 2, 4, 1, 3]   # matplotlib fills columns first; read the stack row by row
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
               bbox_to_anchor=(.55, .995), handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               title="Extracted-graph order and outcome (graph-level miners blue; pairwise miners green)",
               title_fontsize=8.5, ncol=2, frameon=False, fontsize=8, handlelength=2.2,
               columnspacing=1.6, labelspacing=.45)
    fig.text(.02, .01, "* One ordered Llama 3.3 pair is a numerical tie of LCS under the relative tolerance.",
             fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_dominance.{ext}"), dpi=200)
    plt.close(fig)
    ledger["sources"] = {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         str(CS_DOMINANCE): hashlib.sha256(CS_DOMINANCE.read_bytes()).hexdigest()}
    if source is not None:
        ledger["sources"][str(source)] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    Path(out, "dominance_figure_data.json").write_text(json.dumps(ledger, indent=2) + "\n")


def sign_member_rungs(d):
    """CS, LCS and CES on the gold SIGN ladders, rung by rung, at both worlds.

    From ``arr_cs_locobench_supp.item_scores`` (the scorer of tab:ladders; saved gold graphs, no
    model calls); its LCS must reproduce ``d["sign_rungs"]`` (the eval json) ladder by ladder."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    import arr_cs_locobench_supp as C
    import arr_slot3_eval as E
    from fact_reasoner.lcs.variants import ces_from_l0
    repo = Path(__file__).resolve().parents[1]
    E.DATA, E.ROOT = str(repo / "data/locobench-slot3-test"), str(repo / "results/arr2027_slot3_test")
    items, _fams, ladders = E.load()
    out = {k: [] for k in ("cs", "lcs", "ces", "cs_assert", "lcs_assert", "ces_assert")}
    for lad in ladders:
        if lad["type"] != "SIGN":
            continue
        sc = [C.item_scores(items[i], E.gold_relations(items[i])) for i in lad["item_ids"]]
        for w, suf in (("v", ""), ("a", "_assert")):
            out["cs" + suf].append([x[f"cs_{w}"] for x in sc])
            out["lcs" + suf].append([x[f"lcs_{w}"] for x in sc])
            out["ces" + suf].append([ces_from_l0(x[f"lin_{w}"]) for x in sc])
    for ro in ("lcs", "lcs_assert"):
        assert out[ro] == d["sign_rungs"][ro], f"{ro}: recomputed SIGN rungs differ from the json"
    return out


def _sign_step(name, lad, k):
    """How rung k compares with the unlinked rung 1 across the ladders, in words."""
    n = len(lad)
    up, down = sum(l[k] > l[1] for l in lad), sum(l[k] < l[1] for l in lad)
    c = {"raises it": up, "lowers it": down, "ties": n - up - down}
    word, top = max(c.items(), key=lambda kv: kv[1])
    return f"{name} {word}" if top == n else f"{name} {word} on {top}/{n}"


def fig_sign(d, out):
    """Each SIGN ladder's change from its unlinked rung, averaged, with 95% intervals: the three
    members (columns) at the verdict world (top row) and the asserted world (bottom row)."""
    rungs = sign_member_rungs(d)
    members = [("cs", "CS"), ("lcs", "LCS"), ("ces", "CES")]
    worlds = [("", "verdict world", BLUE), ("_assert", "asserted world", GRAY)]
    xs = [0, 1, 2]
    names = ["derives\nthe falsehood", "no link", "refutes\nthe falsehood"]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0),
                             gridspec_kw={"wspace": 0.4, "hspace": 1.05})
    for r, (suf, wname, col) in enumerate(worlds):
        for c, (key, mname) in enumerate(members):
            ax = axes[r][c]
            lad = rungs[key + suf]
            stats = [boot_mean([l[k] - l[1] for l in lad], seed=k) for k in xs]
            m = [s[0] for s in stats]
            ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
            for x, (mean, lo, hi) in zip(xs, stats):
                if x != 1:
                    ax.plot([x, x], [lo, hi], color=col, lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(xs, m, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(xs, m, s=30, color=col, edgecolor="white", linewidth=1.0, zorder=3)
            verdict = f"{_sign_step('derivation', lad, 0)},\n{_sign_step('refutation', lad, 2)}"
            ax.set_title(f"{mname} at the {wname}\n{verdict}", fontsize=7.0, color=INK,
                         loc="left", pad=3)
            ax.set_xticks(xs)
            ax.set_xticklabels(names, fontsize=6.3, color=INK2)
            ax.set_xlim(-0.3, 2.3)
            lim = max(abs(v) for st in stats for v in st) * 1.15 or 1
            ax.set_ylim(-lim, lim)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=6.3, colors=INK2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[r][0].set_ylabel("change from the\nunlinked rung", fontsize=6.5)
    fig.savefig(os.path.join(out, "fig_sign.pdf"))
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["ladders", "ladders_miners", "dominance", "sign"],
                    help="draw only these figures (default: all)")
    args = ap.parse_args()
    d = json.load(open(args.json))
    fair = os.path.join(os.path.dirname(args.json), "fair_judges", "eval.json")
    if os.path.exists(fair):
        d["fair_pairs"] = json.load(open(fair))["pairs"]
    r8 = os.path.join(os.path.dirname(os.path.dirname(args.json)), "arr2027_review8", "judges",
                      "pair_rows.json")
    if os.path.exists(r8):
        d["r8_pairs"] = json.load(open(r8))
    os.makedirs(args.out, exist_ok=True)
    todo = {"ladders": lambda: fig_ladders(d, args.out),
            "ladders_miners": lambda: fig_ladders_miners(args.json, args.out),
            "dominance": lambda: fig_dominance(d, args.out, args.json),
            "sign": lambda: fig_sign(d, args.out)}
    for k in args.only or todo:
        todo[k]()
    print(f"wrote {', '.join(args.only or todo)} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
