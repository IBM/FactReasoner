"""Appendix Figures 5 (our scores on every miner) and 6 (ten-model judge sweep), from saved scores
only (no model calls).

    MPLCONFIGDIR=/private/tmp/coherence-mpl .venv/bin/python scripts/arr_ladders_miners_figure.py

Keep the main-paper figure and its reference judge sampling unchanged. This
appendix figure uses the companion LoCoBench paper's ten-model rating sweep.
All intervals here use the coherence paper's family bootstrap, including the
sweep rows; their point estimates are checked against the companion report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

from arr_slot3_figures import boot_share, rows_for
import locobench_reference as reference
from locobench_model_names import MODEL_NAMES, SWEEP_NAMES

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/coherence"
RESULTS = ROOT / "results/arr2027_slot3_test"
# The paper's score palette (Figure 2, arr_slot3_figures): LCS blue on every miner, its variants
# green, baselines gray, the pairwise control pink. The single-response judges are baselines, so
# their three protocols are three grays; orange is kept for bad outcomes (Figures 3-5, 7).
BLUE, LIGHT_BLUE = "#2a78d6", "#9dc8f7"
GREEN, GRAY = "#1baf7a", "#c6c5be"
LIGHT_GREEN = "#a3e2cb"  # pale part of an LCS bar: further rises <= tau (as LIGHT_BLUE for CS)
# Since review 10 the primary score CS is blue on every miner and LCS, a family member, green,
# as in the main-text Figure 2 (scripts/arr_review9_fig_ladders.py).
CS_ROWS = ROOT / "results/arr2027_review9/consistency/pair_rows.json"
CS_MACROS = PAPER / "numbers_r9_consistency.tex"
CS_TAG = {"gold": "Gold", "graph_gpt6": "GraphGpt", "graph_deepseek": "GraphDeepseek",
          "graph_muse": "GraphMuse", "graph_gptoss": "GraphOss", "graph_llama": "GraphLlama",
          "pair_deepseek": "PairDeepseek", "pair_muse": "PairMuse", "pair_glm": "PairGlm",
          "pair_gptoss": "PairOss", "pair_llama": "PairLlama"}
# Since the redesign of Figure 2 the coherence scores are coloured by miner type: graph-level
# miners blue (as GPT-6 in Figure 2), pairwise miners green (as gpt-oss), gold graphs dark neutral;
# the pale tint of each extends its own bar (rises within tau). Other scores turn gray.
GOLD, GRAY_INK = "#3f3e3a", "#8f8d86"
PALE = {BLUE: LIGHT_BLUE, GREEN: LIGHT_GREEN, GOLD: "#bab8b0"}
KEY = {"cs": lambda a: f"cs:{a}", "arm": lambda a: f"arm:{a}:lambda", "cl": lambda a: f"cl:{a}"}
MEMBER_BLOCKS = [("cs", r"CS ($\alpha\to\infty$)"), ("arm", r"LCS ($\alpha=1$)"),
                 ("cl", r"Clause evidence $\Lambda^{\mathrm{cl}}$ ($\alpha=0$)")]
PINK = "#f5b0cc"  # the pairwise control, as in Figure 2 (arr_slot3_figures.PINK)
INK, GRID = "#252525", "#e3e3df"
PROTOCOLS = [("geval", "G-Eval", "#45443f"),
             ("direct", "Direct 1–5", "#8f8d86"),
             ("absverd", "1–5 with verdicts", "#cfcdc5")]
GRAPH = [("graph_gpt6", "GPT-6"), ("graph_deepseek", "DeepSeek"),
         ("graph_muse", "Muse"), ("graph_gptoss", "gpt-oss"), ("graph_llama", "Llama 3.3")]
PAIR = [("pair_deepseek", "DeepSeek"), ("pair_muse", "Muse"), ("pair_glm", "GLM"),
        ("pair_gptoss", "gpt-oss"), ("pair_llama", "Llama 3.3")]


def collect(eval_path):
    d = json.loads(eval_path.read_text())
    fair_path = RESULTS / "fair_judges/eval.json"
    d["fair_pairs"] = json.loads(fair_path.read_text())["pairs"]
    report_path = ROOT / "docs/arr2027/locobench/reference_results.json"
    saved = json.loads(report_path.read_text())["rates"]
    families_path = ROOT / "data/locobench-slot3-test/families.json"
    families = json.loads(families_path.read_text())["families"]
    ladders = [dict(lad, family_id=f["family_id"]) for f in families for lad in f["ladders"]]
    baseline_rows = reference.E.load_baselines()
    cs_rows = json.loads(CS_ROWS.read_text())
    cs_macros = dict(__import__("re").findall(r"\\newcommand\{\\(rq[A-Za-z]+)\}\{([^}]*)\}", CS_MACROS.read_text()))
    sources = {eval_path, fair_path, report_path, families_path, Path(__file__).resolve(), CS_ROWS, CS_MACROS,
               ROOT / "scripts/arr_slot3_figures.py", ROOT / "scripts/locobench_reference.py",
               ROOT / "scripts/locobench_model_names.py", ROOT / "configs/locobench_sweep.json"}
    sources.update((RESULTS / "baselines").glob("*.jsonl"))
    rows = []

    def add(key, label, kind, pairs, **metadata):
        inc = [r for r in pairs if r["type"] in reference.INC]
        inv = [r for r in pairs if r["type"] in reference.INV]
        assert inc and inv, f"Missing results: {key}"
        metrics = {name: [100*x for x in boot_share(population, flag)]
                   for name, population, flag in [("rise", inc, "ok"), ("fall", inc, "falls"),
                                                   ("kept", inv, "ok")]}
        row = dict(key=key, label=label, kind=kind, metrics=metrics,
                   n_increase=len(inc), n_invariance=len(inv), **metadata)
        if kind.split("_")[-1] in ("gold", "graph", "pair"):
            row["resolved_rise"] = 100 * sum(r["ok_tol"] for r in inc) / len(inc)
        rows.append(row)
        return row

    for arm, label in [("gold", "Gold graphs"), *GRAPH, *PAIR]:
        assert d["arms"][arm]["n_items"] == d["n_items"] == 1192, f"Incomplete miner: {arm}"
        kind = "gold" if arm == "gold" else arm.split("_")[0]
        lcs = add(f"arm:{arm}:lambda", label, kind, d["pairs"][arm]["lambda"])
        # LCS on the same pair decisions as CS and clause evidence (pair_rows ``lcs``): identical.
        lcs_pr = cs_rows[f"arm:{arm}:lcs"]
        for field, population, flag in [("rise", reference.INC, "ok"), ("kept", reference.INV, "ok")]:
            rr = [r for r in lcs_pr if r["type"] in population]
            assert abs(100*sum(r[flag] for r in rr)/len(rr) - lcs["metrics"][field][0]) < 1e-9, (arm, field)
        cs = add(f"cs:{arm}", label, "cs_" + kind, cs_rows[f"arm:{arm}:Linf"], arm=arm)
        tag = CS_TAG[arm]
        for field, macro in [("rise", "RiseAll"), ("kept", "Kept")]:
            assert abs(cs["metrics"][field][0] - float(cs_macros[f"rq{tag}Cs{macro}"])) < .051, (arm, field)
        # Clause evidence (alpha = 0), the third member, on the same graphs (pair_rows ``L0``).
        cl = add(f"cl:{arm}", label, "cl_" + kind, cs_rows[f"arm:{arm}:L0"], arm=arm)
        for field, macro in [("rise", "RiseAll"), ("kept", "Kept")]:
            assert abs(cl["metrics"][field][0] - float(cs_macros[f"rq{tag}Cl{macro}"])) < .051, (arm, field)
    for readout, label in [("indep", r"$\Lambda^{\perp}$ (independent evidence)"),
                           ("wsum", r"$\Sigma_{\pm}$ (signed sum)")]:
        add(f"arm:graph_gpt6:{readout}", label, "variant", d["pairs"]["graph_gpt6"][readout])
    for name, label in [("control_length", "Response length"),
                        ("control_markers_full", "Full marker count"), ("discourse_rc", "RC proxy"),
                        ("discourse_lc", "LC proxy"), ("discourse_entity_graph", "Entity proxy"),
                        ("control_precision", "Factual precision")]:
        add(f"base:{name}", label, "precision" if name == "control_precision" else "surface",
            d["pairs_baseline"][name])
    add("fair:pairwise_verdicts__gpt-6-sol", "LLM judge, pairwise with verdicts, GPT-6", "control",
        d["fair_pairs"]["pairwise_verdicts__gpt-6-sol"])

    for model, label in SWEEP_NAMES.items():
        for protocol, _, _ in PROTOCOLS:
            if model == "gpt-6-sol":
                if protocol == "absverd":
                    path = RESULTS / "fair_judges/absolute__gpt-6-sol.jsonl"
                    runs = {}
                    for r in reference.read_jsonl(path):
                        if r.get("ok"):
                            runs.setdefault(r["key"][0], {})[r["key"][1]] = r["rating"]
                    values = {iid: rr[min(rr)] for iid, rr in runs.items()}
                    sources.add(path)
                else:
                    values = {iid: r["diagnostics"]["ratings"][0]
                              for iid, r in baseline_rows[f"judge_{protocol}@gpt-6-sol"].items()}
            else:
                path = RESULTS / "sweep" / f"{protocol}__{model}.jsonl"
                values, _ = reference.fair_absolute(path)
                sources.add(path)
            decisions = reference.decide_single(values.get, ladders)
            pairs = []
            for lad, i, j in reference.pair_keys(ladders):
                outcome = decisions.get((lad["ladder_id"], i, j))
                if outcome is not None:
                    pairs.append(dict(family=lad["family_id"], type=lad["type"],
                                      ok=outcome == ("r" if lad["type"] in reference.INC else "t"),
                                      tie=outcome == "t"))
            key = f"sw:{protocol}:{model}"
            row = add(key, label, "judge", pairs, model=model, protocol=protocol,
                      runs_per_response=1 if model in list(SWEEP_NAMES)[:3] else 3)
            for field, saved_field in [("rise", "inc_rise"), ("fall", "inc_fall"), ("kept", "inv_kept")]:
                assert abs(row["metrics"][field][0] - saved[key][saved_field]) < 1e-10, key
            assert (row["n_increase"], row["n_invariance"]) == (saved[key]["inc_n"], saved[key]["inv_n"])
    # Check shared values against the main paper's original evaluation, too.
    main_path = RESULTS / "eval.json"
    main = json.loads(main_path.read_text())
    sources.add(main_path)
    for row in rows:
        if row["key"].startswith("arm:"):
            arm = row["key"].split(":")[1]
            if main["arms"].get(arm, {}).get("n_items", 0) != d["n_items"]:
                continue
        if row["kind"] not in ("judge", "control"):
            for group, field, flag in [("inc", "rise", "ok"), ("inc", "fall", "falls"), ("inv", "kept", "ok")]:
                rr = rows_for(main, row["key"], group)
                if rr:
                    point = 100 * sum((not r["ok"] and not r["tie"]) if flag == "falls" else r[flag] for r in rr) / len(rr)
                    assert abs(point - row["metrics"][field][0]) < 1e-10, row["key"]
    return {"rows": rows, "bootstrap": {"unit": "family", "resamples": 2000, "seed": 0},
            "model_names": MODEL_NAMES, "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                       for p in sorted(sources)}}


def draw(data, out, part):
    """Figure 5 (``part="miners"``): our three coherence scores on every miner, one block per member,
    coloured by miner type. Figure 6 (``part="sweep"``): the baselines, the ten-model judge sweep and
    the pairwise control, under the three members on GPT-6 graphs for reference."""
    # Drawn at its printed size (text width 6.3 in), so every font size is printed: >= 7 pt.
    FS = 7.0
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": FS,
                         "pdf.fonttype": 42, "axes.edgecolor": "#bdbdb7"})
    rows = data["rows"]
    by_key = {r["key"]: r for r in rows}
    # First pass: lay the rows out in y units; draw once the figure height is known.
    y, ticks, labels, headers, ops = 0., [], [], [], []

    def header(label, color=INK):
        nonlocal y
        y += .3
        headers.append((y, label, color))
        y += .85

    def row_at(row, pos, height=.49, color=None, inner=True):
        ops.append((row, pos, height, color, inner))

    def group(title, kinds, color=INK):
        nonlocal y
        header(title, color)
        for row in rows:
            if row["kind"] in ([kinds] if isinstance(kinds, str) else kinds):
                ticks.append(y); labels.append(row["label"])
                row_at(row, y)
                y += .72

    if part == "miners":
        # One block per member (CS, LCS, clause evidence), as the rows of Figure 2. Each model has a
        # graph-level bar (blue, top) and a pairwise bar (green, bottom), coloured by miner type as
        # the two miners of Figure 2; a model without that miner leaves its slot empty ("–").
        graph, pair = dict(GRAPH), dict(PAIR)
        models = list(dict.fromkeys([*graph.values(), *pair.values()]))
        for member, title in MEMBER_BLOCKS:
            header(title)
            ticks.append(y); labels.append("Gold graphs")
            row_at(by_key[KEY[member]("gold")], y, height=.42, color=GOLD, inner=False)
            y += .62
            for model in models:
                y += .5
                ticks.append(y); labels.append(model)
                for offset, arms, color in ((-.245, graph, BLUE), (.245, pair, GREEN)):
                    arm = next((a for a, m in arms.items() if m == model), None)
                    if arm is None:
                        ops.append(("dash", y + offset))
                        continue
                    row_at(by_key[KEY[member](arm)], y + offset, height=.42, color=color, inner=False)
                y += .92
        group("Other scores on the GPT-6 graphs (Sec. 2.6)", "variant")
        unit = .158
    else:
        header("Our scores, GPT-6 graph-level miner")
        for member, title in MEMBER_BLOCKS:
            ticks.append(y); labels.append(title.replace("Clause evidence ", ""))
            row_at(by_key[KEY[member]("graph_gpt6")], y, color=BLUE)
            y += .72
        group("Baselines (rate one response)", ("surface", "precision"))
        header("Single-response LLM judges")
        for model, label in SWEEP_NAMES.items():
            y += .36
            ticks.append(y); labels.append(label + (" *" if model == "claude-haiku-5-5" else ""))
            for offset, (protocol, _, _) in zip((-.45, 0, .45), PROTOCOLS):
                row_at(by_key[f"sw:{protocol}:{model}"], y + offset, height=.32)
            y += 1.13
        # The pairwise judge compares both rungs (an easier task): a control, kept apart as in Figure 2.
        group("Control (compares both responses)", "control")
        unit = .1826
    top_in, bottom_in = (.42 if part == "miners" else .7), .5
    height = y * unit + top_in + bottom_in
    fig, axes = plt.subplots(1, 3, figsize=(6.3, height), sharey=True,
                             gridspec_kw={"width_ratios": [1, .65, 1], "wspace": .14})
    fig.subplots_adjust(left=.27, right=.975, top=1 - top_in / height, bottom=bottom_in / height)

    def plot_row(row, pos, height, color, inner):
        if color is None:
            color = {"variant": GRAY, "surface": GRAY, "precision": GRAY, "control": PINK,
                     "judge": dict((p, c) for p, _, c in PROTOCOLS).get(row.get("protocol"))}[row["kind"]]
        for ax, field in zip(axes, ("rise", "fall", "kept")):
            value, lo, hi = row["metrics"][field]
            if field == "rise" and "resolved_rise" in row:
                ax.barh(pos, value, height=height, color=PALE[color], zorder=2)
                resolved = row["resolved_rise"]
                ax.barh(pos, resolved, height=height, color=color, zorder=2)
                if inner and resolved >= 12:
                    ax.text(resolved-1.4, pos, f"{resolved:.0f}", ha="right", va="center", fontsize=FS-.8,
                            color="white", zorder=4)
            else:
                ax.barh(pos, value, height=height, color=color, zorder=2)
            ax.hlines(pos, lo, hi, color=INK, linewidth=.6, zorder=3)
            ax.text(max(value, hi)+1.6, pos, f"{value:.0f}", va="center", fontsize=FS, color=INK)

    for op in ops:
        if op[0] == "dash":
            for ax in axes:
                ax.text(1.2, op[1], "–", va="center", fontsize=FS, color=GRAY_INK)
        else:
            plot_row(*op)
    for ax, title in zip(axes, ("(a) Increases: rise (%)", "(b) Fall (%)", "(c) Invariances kept (%)")):
        ax.set_xlim(0, 68 if ax is axes[1] else 113)
        ax.set_xticks([0, 25, 50] if ax is axes[1] else [0, 25, 50, 75, 100])
        ax.set_ylim(y-.2, -.5)
        ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left", pad=6)
        ax.tick_params(axis="both", length=0, labelsize=FS)
        ax.grid(axis="x", color=GRID, linewidth=.45)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        for pos, _, _ in headers:
            ax.axhline(pos-.4, color=GRID, linewidth=.55)
    axes[0].set_yticks(ticks, labels, fontsize=FS)
    for pos, label, color in headers:
        axes[0].text(-.34, pos, label, transform=axes[0].get_yaxis_transform(),
                     ha="left", va="center", fontsize=FS, color=color, fontweight="bold", clip_on=False)
    pair = lambda dark, pale: (Patch(facecolor=dark), Patch(facecolor=pale))
    tau = r"dark = rises by $>\tau$ on each score's own scale, pale = by $\leq\tau$"
    if part == "miners":
        fig.legend([pair(BLUE, LIGHT_BLUE), pair(GREEN, LIGHT_GREEN), pair(GOLD, PALE[GOLD]), Patch(facecolor=GRAY)],
                   ["graph-level miner (top bar)", "pairwise miner (bottom bar)", "gold graphs", "other scores"],
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower left",
                   bbox_to_anchor=(.0, -.004), ncol=4, frameon=False, fontsize=FS, handlelength=2.2,
                   columnspacing=1.1, title=tau + r"; – = no such miner.  Whiskers: 95% family bootstrap.",
                   title_fontsize=FS)
    else:
        fig.legend([Patch(facecolor=c) for _, _, c in PROTOCOLS], [label for _, label, _ in PROTOCOLS],
                   loc="upper center", bbox_to_anchor=(.62, 1.0 + .02 / height), ncol=3, frameon=False,
                   fontsize=FS, title="Single-response judges: top / middle / bottom bar", title_fontsize=FS)
        fig.legend([pair(BLUE, LIGHT_BLUE), Patch(facecolor=GRAY), Patch(facecolor=PINK)],
                   ["our scores, GPT-6 graphs", "baselines", "pairwise control"],
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower left",
                   bbox_to_anchor=(.0, -.004), ncol=3, frameon=False, fontsize=FS, handlelength=2.2,
                   columnspacing=1.1, title=tau + r".  Whiskers: 95% family bootstrap.", title_fontsize=FS)
    out.mkdir(parents=True, exist_ok=True)
    name = {"miners": "fig_ladders_miners", "sweep": "fig_ladders_sweep"}[part]
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=190, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def model_table(paper):
    lines = ["% Generated by scripts/arr_ladders_miners_figure.py; same mapping as LoCoBench.",
             r"\begin{table*}[t]", r"\centering\small",
             r"\begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}X@{}}",
             r"\toprule", r"Short name & Full model name \\", r"\midrule"]
    lines += [short + " & " + full + r" \\" for short, full in MODEL_NAMES.items()]
    lines += [r"\bottomrule", r"\end{tabularx}",
              r"\caption{Models used in the evaluation. Temperature: $0.7$ for graph-level "
              r"miners except GPT-6, default otherwise.}",
              r"\label{tab:model-ids}", r"\end{table*}"]
    (paper / "tab_model_names.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=RESULTS / "eval_open.json")
    parser.add_argument("--out", type=Path, default=PAPER / "figures")
    args = parser.parse_args()
    data = collect(args.json.resolve())
    for part in ("miners", "sweep"):
        draw(data, args.out, part)
    (args.out / "ladders_miners_figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    model_table(PAPER)
    print(f"Wrote Figures 5-6 ({len(data['rows'])} series) and the shared model-name mapping.")


if __name__ == "__main__":
    main()
