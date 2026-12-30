"""Render the benchmark paper's focused figures and tables from saved results.

No model calls or score recomputation. Run with a Python environment containing
matplotlib, e.g. /private/tmp/coherence-figure-env/bin/python.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/locobench-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from locobench_model_names import MODEL_NAMES, PANEL_NAMES, SWEEP_NAMES

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/locobench"
RESULTS = ROOT / "results/locobench_arr_experiments_20261209"
FIGURES = PAPER / "figures"
MODELS = list(PANEL_NAMES)
LABELS = list(PANEL_NAMES.values())
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#2166ac", "#c65b1b", "#16826b", "#784594", "#737373"
SOURCES = [PAPER / "reference_results.json", PAPER / "review_followup.json", RESULTS / "analysis.json"]
REF, REVIEW, EX = [json.loads(p.read_text()) for p in SOURCES]
AUDIT = {"sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
         "figures": {}}
SURFACE_DATA = PAPER / "figure3_surface_data.json"
SURFACE_NAMES = [("discrc", "RC proxy"), ("markersfull", "Discourse-marker count"),
                 ("precision", "Factual precision"), ("disceg", "Entity proxy"),
                 ("length", "Response length")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelsize": 8, "axes.titlesize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 8,
                     "ytick.major.size": 0, "pdf.fonttype": 42, "ps.fonttype": 42})


def point(ax, x, y, color, marker="o", label=None):
    """Plot a saved estimate; never derive an interval from displayed percentages."""
    if isinstance(x, dict):
        value, lo, hi = (x.get(k) for k in ("value", "lo", "hi"))
    else:
        value, lo, hi = x
    assert value is not None
    if lo is not None and hi is not None:
        assert lo <= hi
        ax.hlines(y, lo, hi, color=color, linewidth=1.1, alpha=.8)
    ax.plot(value, y, marker, color=color, markersize=4, label=label)


def axis(ax, title, labels=LABELS, limit=None, zero=False):
    ax.set_title(title, loc="left", pad=10)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.45, -.65)
    ax.grid(axis="x", color="#e5e5e5", linewidth=.6)
    ax.set_axisbelow(True)
    if limit is not None:
        ax.set_xlim(*limit)
    if zero:
        ax.axvline(0, color=GRAY, linewidth=.8, linestyle="--")


def save(fig, name, data):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / (name+".pdf"), bbox_inches="tight", pad_inches=.07)
    plt.close(fig)
    AUDIT["figures"][name] = data


def panel_legend(ax, items, columns=None, title_pad=25):
    """Explain each panel's colors and markers; optional fourth item sets the fill."""
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=title_pad)
    handles = [Line2D([0], [0], color=c, marker=m, linewidth=1, markersize=4,
                      markerfacecolor=face[0] if face else c, markeredgecolor=c)
               for label, c, m, *face in items]
    ax.legend(handles, [item[0] for item in items],
              loc="lower left", bbox_to_anchor=(0, 1.005), ncol=columns or len(items),
              frameon=False, fontsize=7, borderaxespad=0, handlelength=1.6,
              columnspacing=1.2, handletextpad=.5)


def refresh_surface_data():
    """Recover the omitted entity row's intervals using the reference bootstrap.

    The other four rows reuse saved estimates verbatim. No model calls are made.
    """
    import locobench_reference as reference

    items, families, ladders = reference.E.load()
    family_clusters, _ = reference.clusters(items, families)
    score_files = sorted((ROOT / "results/arr2027_slot3_test/baselines").glob("discourse.*.jsonl"))
    scores = {}
    for path in score_files:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["name"] == "discourse_entity_graph" and row.get("score") is not None:
                if row["item_id"] in scores:
                    assert scores[row["item_id"]] == row["score"]
                scores[row["item_id"]] = row["score"]
    assert set(items) == set(scores), "Entity scores must cover all released responses"
    decisions = reference.decide_single(scores.get, ladders)
    boot = reference.Boot(family_clusters, seed=0)
    entity = dict(key="disceg", kind="text", label="entity proxy", truth=False,
                  joint=list(boot.share(ladders, reference.joint_pass(decisions))),
                  inc=list(boot.share(ladders, reference.inc_rise(decisions))),
                  inv=list(boot.share(ladders, reference.inv_kept_ok(decisions))),
                  sep=list(reference.boot_separation(boot, scores, ladders)))
    for field, saved in [("joint", "joint"), ("inc", "inc_rise"), ("inv", "inv_kept"), ("sep", "sep")]:
        assert abs(entity[field][0] - REF["rates"]["disceg"][saved]) < 1e-10
    rows = {row["key"]: row for row in REF["figure"] if "key" in row}
    rows["disceg"] = entity
    source_files = [PAPER / "reference_results.json", ROOT / "data/locobench-slot3-test/items.jsonl",
                    ROOT / "data/locobench-slot3-test/families.json",
                    ROOT / "scripts/locobench_reference.py", *score_files]
    data = {"rows": [rows[key] for key, _ in SURFACE_NAMES],
            "sources": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in source_files},
            "entity_intervals": {"method": "reference question-cluster percentile bootstrap",
                                 "resamples": reference.N_BOOT, "seed": 0,
                                 "responses": len(scores), "families": len(families),
                                 "question_clusters": len(set(family_clusters.values())),
                                 "relative_tie_tolerance": reference.E.REL_TIE},
            "note": "Four rows reuse saved reference intervals; entity intervals are computed offline from saved scores."}
    SURFACE_DATA.write_text(json.dumps(data, indent=2) + "\n")


def main_comparison():
    rows = {r["key"]: r for r in REF["figure"] if "key" in r}
    rows.update({r["key"]: r for r in REF["compact_figure"] if "key" in r})
    models = list(SWEEP_NAMES.items())
    surface = json.loads(SURFACE_DATA.read_text())
    surface_rows = surface["rows"]
    assert [row["key"] for row in surface_rows] == [key for key, _ in SURFACE_NAMES]
    for row in surface_rows:
        if row["key"] != "disceg":
            assert row == rows[row["key"]]
    # Controls: LCS on the gold graphs (checks the implementation) and the pairwise judge
    # (an easier task); both sit apart from the single-response evaluators.
    gold_y = 2 + len(models)
    pair_y = gold_y + 1
    surface_y = [pair_y + 1.05 + .65*i for i in range(len(surface_rows))]
    positions = list(range(pair_y + 1)) + surface_y
    labels = (["LCS / GPT-6", "LCS / gpt-oss"] + [n for _, n in models]
              + ["LCS / gold graphs", "GPT-6 pair control"] + [name for _, name in SURFACE_NAMES])
    data = []
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 5.25), layout="constrained")
    # The palette of the appendix version (main_comparison_full), validated with the dataviz
    # script: lighter prompt tints (all-pairs CVD-safe), LCS a muted navy in its own block, pink
    # controls in their own block, light-gray surface baselines.
    lcs_fill, control_fill, surface_fill = "#4a74b0", "#e36fa6", "#d9d9d9"
    protocols = [("geval", "#f79c6e", -.25), ("direct", "#4ccdb4", 0),
                 ("absverd", "#66a4e9", .25)]
    halo = [pe.Stroke(linewidth=2.0, foreground="white"), pe.Normal()]

    def bar(ax, estimate, y, color, height=.21):
        """Keep saved asymmetric endpoints, including collapsed intervals at zero."""
        value, lo, hi = estimate
        assert 0 <= lo <= value <= hi <= 100
        ax.barh(y, value, left=0, height=height, color=color,
                edgecolor="white", linewidth=.5, zorder=2)
        # Draw intervals above the fills (white halo for dark fills); caps show zero-length ones.
        ax.hlines(y, lo, hi, color="#191919", linewidth=.8, zorder=4, path_effects=halo)
        ax.vlines([lo, hi], y-.065, y+.065, color="#191919", linewidth=.8, zorder=4,
                  path_effects=halo)

    # Panels follow the order of the measures in Section 5.1: joint pass, rise, kept, separation.
    for a, metric, title in zip(axes, ["joint", "inc", "inv", "sep"],
                               ["Joint pass (%)", "Rise (%)", "Kept (%)", "Separation (%)"]):
        axis(a, title, labels if a is axes[0] else [""]*len(labels), (-3, 103))
        a.set_yticks(positions, labels if a is axes[0] else [""]*len(labels))
        a.set_ylim(surface_y[-1] + .5, -.65)
        for y, key in enumerate(["lcsgpt", "lcsoss"]):
            bar(a, rows[key][metric], y, lcs_fill, height=.48)
        for y, (model, _) in enumerate(models, 2):
            for protocol, color, offset in protocols:
                key = f"sw:{protocol}:{model}"
                bar(a, rows[key][metric], y+offset, color)
                if a is axes[0]:
                    data.append(rows[key])
        bar(a, rows["lcsgold"][metric], gold_y, control_fill, height=.48)
        bar(a, rows["pairverd"][metric], pair_y, control_fill, height=.48)
        for y, row in zip(surface_y, surface_rows):
            bar(a, row[metric], y, surface_fill, height=.42)
        for boundary in [1.5, gold_y-.5, pair_y+.5]:
            a.axhline(boundary, color="#cccccc", linewidth=.7)
        a.set_xticks([0, 25, 50, 75, 100])
        if metric == "sep":
            a.axvline(50, color=GRAY, linewidth=.7, linestyle=":")
    swatches = [("LCS", lcs_fill), ("G-Eval", protocols[0][1]),
                ("Direct", protocols[1][1]), ("Truth-aware", protocols[2][1]),
                ("Controls", control_fill), ("Surface baselines", surface_fill)]
    fig.legend([Patch(facecolor=color, edgecolor="white", linewidth=.5)
                for _, color in swatches], [label for label, _ in swatches],
               loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(.5, 1.06),
               handlelength=1.3, columnspacing=1.0)
    AUDIT["sources"][str(SURFACE_DATA.relative_to(ROOT))] = hashlib.sha256(SURFACE_DATA.read_bytes()).hexdigest()
    save(fig, "fig_benchmark_evaluators",
         [rows["lcsgpt"], rows["lcsoss"], *data, rows["lcsgold"], rows["pairverd"], *surface_rows])


def main_comparison_full():
    """Appendix version of Figure 3: the same rows and saved estimates, thicker bars, lighter
    fills and the value printed past each interval; the two controls in pink."""
    rows = {r["key"]: r for r in REF["figure"] if "key" in r}
    rows.update({r["key"]: r for r in REF["compact_figure"] if "key" in r})
    models = list(SWEEP_NAMES.items())
    surface_rows = json.loads(SURFACE_DATA.read_text())["rows"]
    assert [row["key"] for row in surface_rows] == [key for key, _ in SURFACE_NAMES]
    # One bar thickness for every row: single-bar rows are spaced like the bars of a judge's
    # three prompts (STEP), and judges keep one unit per model.
    STEP, H, GAP = .3, .26, .55
    lcs_y = [0, STEP]
    judge_y = [lcs_y[-1] + GAP + STEP + k for k in range(len(models))]
    gold_y = judge_y[-1] + STEP + GAP
    pair_y = gold_y + STEP
    surface_y = [pair_y + GAP + i*STEP for i in range(len(surface_rows))]
    positions = lcs_y + judge_y + [gold_y, pair_y] + surface_y
    labels = (["LCS / GPT-6", "LCS / gpt-oss"] + [n for _, n in models]
              + ["LCS / gold graphs", "GPT-6 pair control"] + [name for _, name in SURFACE_NAMES])
    # Lighter steps of Figure 3's hues (30% toward white), validated with the dataviz script:
    # the three prompts pass all-pairs (CVD dE >= 10.5, normal >= 15.9); the pink controls sit in
    # their own labeled block (CVD 7.0 against Direct, legal with the row labels and values).
    lcs_fill, control_fill, surface_fill = "#4a74b0", "#e36fa6", "#d9d9d9"
    protocols = [("geval", "#f79c6e", -.3), ("direct", "#4ccdb4", 0), ("absverd", "#66a4e9", .3)]
    assert protocols[2][2] == .3  # equals STEP below, so every bar sits on the same pitch
    ink = "#191919"
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 7.4), layout="constrained")

    def bar(ax, estimate, y, color, height):
        value, lo, hi = estimate
        assert 0 <= lo <= value <= hi <= 100
        ax.barh(y, value, left=0, height=height, color=color, edgecolor="white",
                linewidth=.6, zorder=2)
        ax.hlines(y, lo, hi, color=ink, linewidth=.7, zorder=4)
        ax.vlines([lo, hi], y-.06, y+.06, color=ink, linewidth=.7, zorder=4)
        ax.text(hi + 1.8, y, f"{value:.0f}", va="center", ha="left", fontsize=5.8,
                color=ink, zorder=5)

    for a, metric, title in zip(axes, ["joint", "inc", "inv", "sep"],
                               ["Joint pass (%)", "Rise (%)", "Kept (%)", "Separation (%)"]):
        a.set_title(title, loc="left", pad=6)
        a.set_yticks(positions, labels if a is axes[0] else [""]*len(labels))
        a.set_ylim(surface_y[-1] + .35, -.35)
        a.grid(axis="x", color="#e7e7e7", linewidth=.6)
        a.set_axisbelow(True)
        a.set_xlim(0, 119)
        a.set_xticks([0, 25, 50, 75, 100])
        a.spines["bottom"].set_bounds(0, 100)
        for y, key in zip(lcs_y, ["lcsgpt", "lcsoss"]):
            bar(a, rows[key][metric], y, lcs_fill, H)
        for y, (model, _) in zip(judge_y, models):
            for protocol, color, offset in protocols:
                bar(a, rows[f"sw:{protocol}:{model}"][metric], y + offset, color, H)
        bar(a, rows["lcsgold"][metric], gold_y, control_fill, H)
        bar(a, rows["pairverd"][metric], pair_y, control_fill, H)
        for y, row in zip(surface_y, surface_rows):
            bar(a, row[metric], y, surface_fill, H)
        for boundary in [lcs_y[-1] + GAP/2 + STEP/2, gold_y - GAP/2 - STEP/2,
                         pair_y + GAP/2]:
            a.axhline(boundary, color="#c2c2c2", linewidth=.7)
        if metric == "sep":
            a.axvline(50, color=GRAY, linewidth=.7, linestyle=":", zorder=3)
    swatches = [("LCS", lcs_fill), ("G-Eval", protocols[0][1]), ("Direct", protocols[1][1]),
                ("Truth-aware", protocols[2][1]), ("Controls", control_fill),
                ("Surface baselines", surface_fill)]
    fig.legend([Patch(facecolor=c, edgecolor="white", linewidth=.5) for _, c in swatches],
               [label for label, _ in swatches], loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(.5, 1.035), handlelength=1.3, columnspacing=1.0)
    save(fig, "fig_benchmark_evaluators_full",
         [rows["lcsgpt"], rows["lcsoss"],
          *[rows[f"sw:{p}:{m}"] for m, _ in models for p, _c, _o in protocols],
          rows["lcsgold"], rows["pairverd"], *surface_rows])


def surface():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4), layout="constrained")
    specs = [("matched_short", "matched_long", "Matched pairs: ordering (%)", "increase", "r"),
             ("length_invariance", "marker_paraphrase", "Same graph: exact kept (%)", "invariant", "t")]
    data = {}
    for ax, (left, right, title, group, outcome) in zip(axes[0], specs):
        labels = []
        for i, (model, name) in enumerate(zip(MODELS, LABELS)):
            s = EX["e1"]["systems"][model+"/lcs"]
            a, b = s[left][group][outcome], s[right][group][outcome]
            labels.append(f"{name} ({a['n']}/{b['n']})")
            point(ax, a, i-.12, BLUE, "o"); point(ax, b, i+.12, ORANGE, "s")
            data[model+"/"+left] = a; data[model+"/"+right] = b
        axis(ax, title, labels, (-3, 103))
        names = ("Matched short", "Matched long") if group=="increase" else ("Length change", "Paraphrase")
        panel_legend(ax, [(names[0], BLUE, "o"), (names[1], ORANGE, "s")])
    for ax, key, title in zip(axes[1],
            ["matched_long-minus-matched_short", "length_favors_later-minus-length_favors_earlier"],
            ["Long minus short: rise difference", "Later-long minus earlier-long: rise difference"]):
        labels = []
        for i, (model, name) in enumerate(zip(MODELS, LABELS)):
            x = EX["e1"]["paired_crossings"][model+"/lcs"][key]
            labels.append(f"{name} (N={x['n']})")
            point(ax, x, i, BLUE)
            data[model+"/"+key] = x
        axis(ax, title, labels, (-45, 45), True); ax.set_xlabel("Percentage points; shared pairs only")
        panel_legend(ax, [("Paired difference", BLUE, "o")])
    save(fig, "fig_controls_surface", data)


def repeats():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.5), layout="constrained")
    data = {}
    for row, score, title in [(0, "lcs", "LCS"), (1, "rating_truth_5", "Truth-aware rating")]:
        left, right = axes[row]
        counts = []
        for i, (model, name) in enumerate(zip(MODELS, LABELS)):
            ts = EX["e2"][model+"/"+score]["transformations"]
            counts.append(f"{name} ({ts['ORDER']['complete_pairs']}/{ts['CONTROL']['complete_pairs']})")
            for typ, offset, color in [("ORDER", -.12, BLUE), ("CONTROL", .12, ORANGE)]:
                x = ts[typ]; y=i+offset
                same, edit = x["same_mad"]["value"], x["transformed_mad"]["value"]
                left.plot([same,edit],[y,y], color=color, linewidth=1)
                left.plot(same,y,"o",mfc="white",mec=color,markersize=4)
                left.plot(edit,y,"s",color=color,markersize=3.5)
                v=x["excess_mad"]
                point(right, [v["value"], v["nested_lo"], v["nested_hi"]], y, color)
                data[model+"/"+score+"/"+typ] = x
        axis(left,title+": same text / edited text", counts, (-.008,.18))
        axis(right,title+": excess change", [""]*7, (-.06,.12), True)
        panel_legend(left, [("ORDER: identical", BLUE, "o", "white"),
                            ("ORDER: edited", BLUE, "s"),
                            ("CONTROL: identical", ORANGE, "o", "white"),
                            ("CONTROL: edited", ORANGE, "s")], columns=2, title_pad=37)
        panel_legend(right, [("ORDER", BLUE, "o"), ("CONTROL", ORANGE, "o")], title_pad=37)
        left.set_xlabel("Mean absolute score change")
        right.set_xlabel("Edited minus same; nested intervals")
    save(fig,"fig_controls_repeats",data)


def resolution():
    fig, axes = plt.subplots(1,3,figsize=(7.1,2.8),layout="constrained")
    data={}
    for ax, group, title in zip(axes, ["increase","ORDER","CONTROL"],
            ["Increasing pairs: rise", "ORDER: exact kept", "CONTROL: exact kept"]):
        for i, model in enumerate(MODELS):
            d=EX["e3"]["paired_differences"][model]["rating_truth_101-minus-rating_truth_5"][group]
            point(ax,d,i,BLUE if group=="increase" else ORANGE)
            data[model+"/"+group]=d
        axis(ax,title,LABELS if ax is axes[0] else [""]*7,(-80,45),True)
        panel_legend(ax, [("Change in rise", BLUE, "o")] if group=="increase"
                     else [("Change in exact kept", ORANGE, "o")])
        ax.set_xlabel("0–100 minus 1–5 (points)")
    save(fig,"fig_controls_resolution",data)


def resolution_main():
    """Section 5.4 candidate: the rise and CONTROL-kept panels of fig_controls_resolution, one column."""
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.35), layout="constrained")
    data = {}
    for ax, group, title, color, limit in zip(
            axes, ["increase", "CONTROL"], ["Rise", "CONTROL kept"], [BLUE, ORANGE],
            [(-15, 42), (-66, 6)]):
        for i, model in enumerate(MODELS):
            d = EX["e3"]["paired_differences"][model]["rating_truth_101-minus-rating_truth_5"][group]
            point(ax, d, i, color)
            data[model + "/" + group] = d
        axis(ax, title, LABELS if ax is axes[0] else [""] * len(LABELS), limit, True)
        ax.title.set_fontsize(8.5)
        ax.set_xlabel("Change (points)", fontsize=7.5)
    save(fig, "fig_resolution_main", data)


def information():
    fig, axes=plt.subplots(2,2,figsize=(7.1,5),layout="constrained")
    data={}
    for row, scale in enumerate(["5","101"]):
        for col, (new,old,title) in enumerate([("claims","text","Add claims"),("truth","claims","Add truth labels")]):
            ax=axes[row,col]
            for i, model in enumerate(MODELS):
                key=f"rating_{new}_{scale}-minus-rating_{old}_{scale}"
                d=EX["e3"]["paired_differences"][model][key]["increase"]
                point(ax,d,i,BLUE if col==0 else GREEN);data[model+"/"+key]=d
            axis(ax,f"{title} / "+("1–5" if scale=="5" else "0–100"),
                 LABELS if col==0 else [""]*7,(-30,32),True)
            panel_legend(ax, [("Text + claims − text only", BLUE, "o")] if col==0
                         else [("Labeled − unlabeled claims", GREEN, "o")])
            ax.set_xlabel("Change in rise (percentage points)")
    save(fig,"fig_controls_information",data)


def table(filename, label, caption, headers, rows, spec):
    lines = ["% Generated by scripts/locobench_presentation.py.", r"\begin{table*}[t]",
             r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}"+spec+r"@{}}", r"\toprule", " & ".join(headers)+r" \\",
             r"\midrule"]
    lines += [" & ".join(map(str,row))+r" \\" for row in rows]
    lines += [r"\bottomrule",r"\end{tabular}",r"\caption{"+caption+"}",r"\label{"+label+"}",r"\end{table*}"]
    (PAPER/filename).write_text("\n".join(lines)+"\n")


def tables():
    rows=[]
    for m,n in zip(MODELS,LABELS):
        def rate(sc,g,o):
            x=EX["e3"]["systems"][m+"/"+sc][g][o]
            return f"{x['value']:.1f} ({x['n']})"
        rows.append([n,rate("lcs","increase","r"),rate("lcs","ORDER","t"),rate("lcs","CONTROL","t"),
                     rate("rating_truth_5","increase","r"),rate("rating_truth_101","increase","r")])
    table("tab_presentation_panel.tex","tab:panel-results",
          r"Results on the seven-model subset (\%, available pairs in parentheses). LCS uses the first five-call graph aggregate; ratings use three-call means. Eligible counts are 108 increasing, 36 ORDER and 144 CONTROL pairs. GLM's graph results use only its available pairs; comparisons of scores use shared pairs.",
          ["Model","LCS rise","LCS ORDER","LCS CONTROL","Rating 1--5 rise","Rating 0--100 rise"],rows,"lrrrrr")
    rows=[]
    for m,n in zip(MODELS,LABELS):
        gs=[(k,v) for k,v in EX["coverage"]["groups"].items() if k.split("/")[0]==m]
        valid=sum(v["valid"] for k,v in gs);planned=sum(v["expected"] for k,v in gs)
        def graph(pop):
            g=[v for k,v in gs if k.split("/")[1:3]==[pop,"graph"]]
            return f"{sum(v['valid'] for v in g)}/{sum(v['expected'] for v in g)}"
        rows.append([n,f"{valid}/{planned}",graph("core"),graph("extension"),
                     EX["e2"][m+"/lcs"]["complete_responses"]])
    table("tab_presentation_coverage.tex","tab:ex-coverage",
          r"Completed collection and graph coverage. Total valid/planned includes all recorded evaluator conditions. Graph columns count individual calls; the last column counts responses with all 15 calls needed for three complete graph repeats (240 eligible). Exhausted calls remain missing.",
          ["Model","All valid/planned","Core graph","Surface graph","Complete repeats"],rows,"lrrrr")
    rows=[]
    for key,name in [("lcs","LCS"),("weighted","Signed sum"),("count","Unweighted count")]:
        d=REVIEW["graphs"]["graph_gpt6"][key]
        rows.append([name,*[f"{d[k]:.1f}" for k in ["inc_rise","joint","inv_kept"]]])
    table("tab_presentation_variants.tex","tab:variants-brief",
          r"Brief scoring comparison on the same GPT-6 graphs from the full release (\%; 540 increasing pairs, 180 increasing ladders, 888 invariance pairs). The signed sum is the companion paper's weighted variant; the unweighted count is an additional baseline. This table does not evaluate clause or independent evidence anew.",
          ["Score","Rise","Joint pass","Kept"],rows,"lrrr")
    rows=[]
    keys=[("length","Length"),("markersfull","Full marker count"),("compplus","Post-hoc composite"),
          ("nli","Response-sentence NLI"),("lcsgpt","LCS / graph GPT-6"),("lcsoss","LCS / graph gpt-oss"),
          ("lcspaiross","LCS / claim-pair gpt-oss"),("lcspairllama","LCS / claim-pair Llama 3.3"),
          ("pairverd","GPT-6 pairwise control")]
    for k,n in keys:
        d=REF["rates"][k]
        rows.append([n,*[f"{d[t]:.1f}" for t in ["CONFLICT_rise","CHAIN_rise","SIGN_rise","ORDER_kept","CONTROL_kept"]]])
    table("tab_presentation_types.tex","tab:ref-types",
          r"Selected reference results by ladder type (\%). Increasing types report rise; ORDER and CONTROL report exact kept. CONFLICT, CHAIN, SIGN and ORDER contribute 180 pairs each; CONTROL contributes 708. The single pairwise control reports net ties. Gold results are 100 throughout by construction.",
          ["Evaluator","CONFLICT","CHAIN","SIGN","ORDER","CONTROL"],rows,"lrrrrr")


def model_key():
    lines = ["% Generated by scripts/locobench_presentation.py.",
             r"\begingroup\centering\small",
             r"\captionsetup{type=table}",
             r"\begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}Xll@{}}",
             r"\toprule", r"Short name & Full model name & Weights & Calls \\",
             r"\midrule"]
    # Frontier judges make one sweep call per prompt; open-weight judges average three.
    frontier = {"GPT-6", "GPT-6 Luna", "Haiku 5.5"}
    for short, full in MODEL_NAMES.items():
        kind, calls = (("closed", r"\dzSweepFrontierRunsWord{}") if short in frontier
                       else ("open", r"\dzSweepOpenRunsWord{}"))
        lines.append(f"{short} & {full} & {kind} & {calls} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}",
              r"\caption{Judge model names used throughout the paper and appendix. Calls: sweep "
              r"calls per prompt and response; closed-weight (frontier) judges make one and "
              r"open-weight judges average several; sweep judges run at the provider's default temperature, and GLM with low "
              r"reasoning effort. Pairwise protocols make one call per presentation order.}",
              r"\label{tab:model-ids}", r"\endgroup"]
    (PAPER/"tab_model_names.tex").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure3-only", action="store_true",
                        help="Update Figure 3 and its provenance without rewriting other paper assets.")
    parser.add_argument("--resolution-main", action="store_true",
                        help="Update only the one-column rating-resolution figure and its provenance.")
    parser.add_argument("--refresh-surface-data", action="store_true",
                        help="Rebuild surface-baseline data offline from saved reference scores.")
    args = parser.parse_args()
    if args.refresh_surface_data:
        refresh_surface_data()
    if args.resolution_main:
        resolution_main()
        path = PAPER / "presentation_data.json"
        saved = json.loads(path.read_text())
        saved["figures"].update(AUDIT["figures"])
        path.write_text(json.dumps(saved, indent=2) + "\n")
        print("Updated the one-column resolution figure; other presentation assets preserved.")
        return
    if args.figure3_only:
        main_comparison()
        main_comparison_full()
        path = PAPER / "presentation_data.json"
        saved = json.loads(path.read_text())
        saved["sources"].update(AUDIT["sources"])
        saved["figures"].update(AUDIT["figures"])
        path.write_text(json.dumps(saved, indent=2) + "\n")
        print("Updated Figure 3 with five surface baselines; other presentation assets preserved.")
        return
    main_comparison();main_comparison_full();surface();repeats();resolution();resolution_main();information();tables();model_key()
    (PAPER/"presentation_data.json").write_text(json.dumps(AUDIT,indent=2)+"\n")
    print("Rendered five figures, four result tables and the model-name key from saved results.")


if __name__=="__main__":
    main()
