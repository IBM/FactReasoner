"""Render the incompatibility appendix from the completed Figure 3a experiment.

Offline: .venv/bin/python scripts/arr_incompatibility_appendix.py
Writes the consolidated appendix's figures, numeric sources and TeX macros.
The historical main-paper Figure 3 and earlier draft assets are left unchanged.
The plots use identical available populations across arms.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import arr_review9_natural as N  # noqa: E402  (CS exactly as the main text)
DEFAULT_RESULTS = ROOT / "results/incompatibility_v2_figure3a_20261212"
DEFAULT_PAPER = ROOT / "docs/arr2027/coherence"
DEFAULT_REPAIRS = ROOT / "results/contradoc_repairs_20261212"
ARMS = ("original", "augment_strict", "augment_combined", "replace_combined")
MAIN_ARMS = ARMS[:3]
LABELS = ("Original", "+ strict", "+ strict/contextual")
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
LIGHT, GREEN, INK = "#d9d8d1", "#1baf7a", "#0b0b0b"


def percentage(count, n):
    return str((Decimal(100) * Decimal(count) / Decimal(n)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def extract(results):
    path = results / "comparison.json"
    report = json.loads(path.read_text())
    validation = json.loads((results / "validation.json").read_text())
    assert validation["passed"] and not validation["budget"]["inflight"]
    populations = (("Cp", "chatprotect", "positive"), ("Cd", "contradoc", "positive"),
                   ("Ctl", "chatprotect", "control"))
    scores = {name: report["scores"][f"0.72:independent_background:{ds}:{label}"]
              for name, ds, label in populations}
    detection = {name: report["detection"]["groups"][key] for name, key in (
        ("CpPos", "chatprotect:positive:all"), ("CpClean", "chatprotect:control:all"),
        ("CdAll", "contradoc:positive:all"), ("CdIns", "contradoc:positive:Insert"),
        ("CdRep", "contradoc:positive:Replace"), ("CdClean", "contradoc:control:all"))}
    macros = {}
    for name, arms in scores.items():
        n = arms["original"]["common_n"]
        macros[f"ic{name}N"] = n
        macros[f"ic{name}Clusters"] = arms["augment_combined"]["clusters"]
        for arm, suffix in zip(ARMS, ("Original", "Strict", "Combined", "Replace")):
            r = arms[arm]
            assert r["common_n"] == r["common_lcs"]["n"] == n
            s = r["common_lcs"]
            assert sum(s[k] for k in ("fall", "tie", "rise")) == n
            macros[f"ic{name}{suffix}Falls"] = s["fall"]
            macros[f"ic{name}{suffix}Pct"] = percentage(s["fall"], n)
            macros[f"ic{name}{suffix}Gain"] = f"{100 * r['paired_fall_difference']:.1f}"
            for bound, v in zip(("Lo", "Hi"), r["paired_fall_difference_ci95"]):
                macros[f"ic{name}{suffix}Gain{bound}"] = f"{100 * v:.1f}"
    for name, r in detection.items():
        macros[f"ic{name}N"] = r["complete"]
        macros[f"ic{name}Planned"] = r["planned"]
        metrics = {"Original": r["original_matched"], "Raw": r["combined"]["raw_target"],
                   "Mapped": r["combined"]["mapped_target"], "Union": r["combined"]["augmented_target"],
                   "Proposed": r["combined"]["proposed_target"]}
        for metric, value in metrics.items():
            macros[f"ic{name}{metric}"] = value
            macros[f"ic{name}{metric}Pct"] = percentage(value, r["complete"])
        macros[f"ic{name}StrictUnion"] = r["strict"]["augmented_target"]
    for name in ("CdIns", "CdRep"):
        r = detection[name]
        c = r["combined"]
        macros[f"ic{name}NoProposal"] = r["complete"] - c["proposed_target"]
        macros[f"ic{name}Rejected"] = c["proposed_target"] - c["raw_target"]
        macros[f"ic{name}MappingLoss"] = c["raw_target"] - c["mapped_target"]
    # Robustness of the gains (appendix "Control costs and robustness"): the fixed old-claim
    # background, the new-edge weight sweep, and the full-population bounds on ContraDoc.
    for name, ds in (("Cp", "chatprotect"), ("Cd", "contradoc")):
        fixed = report["scores"][f"0.72:fixed_background:{ds}:positive"]
        for arm, suffix in (("original", "Original"), ("augment_combined", "Combined")):
            macros[f"ic{name}Fixed{suffix}Falls"] = fixed[arm]["common_lcs"]["fall"]
        for weight, suffix in (("0.5", "WLo"), ("0.72", "WMid"), ("0.9", "WHi")):
            swept = report["scores"][f"{weight}:independent_background:{ds}:positive"]
            macros[f"ic{name}CombinedFalls{suffix}"] = swept["augment_combined"]["common_lcs"]["fall"]
    assert macros["icCpCombinedFallsWMid"] == macros["icCpCombinedFalls"]
    cd = scores["Cd"]
    for bound, v in zip(("Lo", "Hi"), cd["augment_combined"]["full_sample_fall_bounds"]):
        macros[f"icCdCombinedBound{bound}"] = percentage(Decimal(str(v)) * cd["augment_combined"]["planned_n"],
                                                       cd["augment_combined"]["planned_n"])
    for arm, suffix in (("original", "Original"), ("augment_combined", "Combined")):
        found = cd[arm]["subsets"]["found"]["lcs"]
        macros[f"icCdFound{suffix}FallPct"] = percentage(found["fall"], found["n"])
    combined = detection["CdAll"]["combined"]
    macros["icCdAllRawDocument"] = combined["raw_document"]
    macros["icCdAllReferenceN"] = combined["reference_n"]
    macros["icCdAllMappedReference"] = combined["mapped_reference"]
    macros["icCalls"] = f"{report['budget']['attempts']:,}".replace(",", "{,}")
    macros["icTokensM"] = f"{report['budget']['reported_tokens'] / 1e6:.2f}"
    macros["icFilteredJobs"] = validation["counts"]["failed_jobs"]
    assert scores["Cd"]["original"]["common_n"] == detection["CdIns"]["complete"]
    data = {"source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "scores": scores,
            "detection": detection, "macros": macros}
    return data


def extract_repairs(results):
    path = results / "comparison.json"
    report = json.loads(path.read_text())
    validation = json.loads((results / "validation.json").read_text())
    assert validation["passed"] and report["run_status"]["finished"]
    macros = {"crPlanned": report["planned"], "crMissing": len(report["unavailable"]),
              "crFidelity": report["fidelity"]["unique_repaired_verifications"],
              "crRetries": report["fidelity"]["semantic_repairs"],
              "crReviewDocs": report["review_documents"],
              "crReviewOK": validation["counts"]["successful_evidence_audits"],
              "crReviewFailed": validation["counts"]["failed_audits_with_manual_followup"]}
    for population, short in (("Replace", "Rep"), ("Insert", "Ins"), ("Clean", "Ctl")):
        section = report["populations"][population]
        for level, level_name in (("raw", "Raw"), ("mapped", "Mapped")):
            row = section[level]
            macros[f"cr{short}{level_name}N"] = row["n"]
            for arm, suffix in (("v2", "Base"), ("verification", "Verify"),
                                ("proposal", "Proposal"), ("both", "Both")):
                stats = row["arms"][arm]["combined"]
                assert row["arms"][arm]["strict"]["hits"] <= stats["hits"] <= row["n"]
                macros[f"cr{short}{level_name}{suffix}"] = stats["hits"]
        for arm, suffix in (("v2", "Base"), ("proposal", "Proposal")):
            cov = section["raw"]["coverage"][arm]
            for key, name in (("candidate_reference", "Reference"), ("reference_n", "ReferenceN"),
                              ("candidate_target", "Target"), ("candidate_count", "Pairs")):
                macros[f"cr{short}{suffix}{name}"] = cov[key]
    return {"source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "populations": report["populations"], "macros": macros}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6,
        "xtick.labelsize": 7.5, "ytick.labelsize": 8, "text.color": INK,
        "axes.labelcolor": "#52514e", "pdf.fonttype": 42,
        "xtick.major.size": 2.5, "ytick.major.size": 0,
    })
    return plt


def save_figure(fig, paper, name):
    for suffix in ("pdf", "png"):
        fig.savefig(paper / "figures" / f"{name}.{suffix}", dpi=220,
                    bbox_inches="tight", pad_inches=0.03)




def sensitivity_plot(data, paper, plt, results=DEFAULT_RESULTS):
    """Supplement sensitivity comparison: the three members side by side on the same pairs.

    CS and clause evidence come from scripts/incompat_cs_numbers.py (member_scores.json), whose
    LCS counts equal ``data`` (asserted). Never overwrites main-paper Figure 3.
    """
    from matplotlib.patches import Patch
    members = json.loads((results / "member_scores.json").read_text())
    groups = (("Cp", "ChatProtect: contradictions"), ("Cd", "ContraDoc: insertions"),
              ("Ctl", "ChatProtect: consistent additions"))
    scores = (("cs", "CS"), ("lcs", "LCS"), ("cl", "CES"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75), sharey=True,
                             gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(left=0.215, right=0.985, top=0.83, bottom=0.2)
    ys, labels, heads = [], [], []
    y = 0
    for name, title in groups:
        heads.append((y, title))
        for label in LABELS:
            y += 1
            ys.append(y)
            labels.append(label)
        y += 1.5
    for ax, (key, title) in zip(axes, scores):
        yy = iter(ys)
        for name, _title in groups:
            m = members[f"0.72:independent_background:{name}"]
            n = m["n"]
            assert n == data["scores"][name]["original"]["common_n"]
            for arm in MAIN_ARMS:
                row = next(yy)
                r = m[arm][key]
                if key == "lcs":
                    assert r["fall"] == data["scores"][name][arm]["common_lcs"]["fall"]
                parts = (r["fall"], n - r["fall"] - r["rise"], r["rise"])
                left = 0
                for count, color in zip(parts, (BLUE, LIGHT, ORANGE)):
                    width = count / n * 100
                    ax.barh(row, width, left=left, height=0.68, color=color,
                            edgecolor="white", linewidth=0.5)
                    left += width
                ax.text(101.5, row, f"{r['fall']}/{n}", ha="left", va="center", fontsize=7)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.3)
    axes[0].set_yticks(ys, labels, fontsize=7.5)
    axes[0].set_ylim(y - 1, -0.8)
    for row, title in heads:
        axes[0].text(-0.62, row, title, transform=axes[0].get_yaxis_transform(), fontsize=7.6,
                     fontweight="bold", va="center", ha="left")
    fig.text(0.6, 0.065, "Share of matched pairs (labels: falls / pairs)", ha="center",
             fontsize=7.5, color="#52514e")
    fig.legend([Patch(color=c) for c in (BLUE, LIGHT, ORANGE)],
               ["falls by more than 0.01", "within 0.01", "rises by more than 0.01"], ncol=3,
               loc="upper left", bbox_to_anchor=(0.005, 1.0), frameon=False, fontsize=7.3,
               handlelength=0.8, columnspacing=1.2)
    save_figure(fig, paper, "fig_incompatibility_sensitivity")
    plt.close(fig)


def repair_plot(data, paper, plt):
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), sharey=True)
    fig.subplots_adjust(left=0.225, right=0.995, top=0.78, bottom=0.28, wspace=0.15)
    arms = ("v2", "verification", "proposal", "both")
    labels = ("Frozen detector", "Fidelity verification", "Expanded proposals", "Both repairs")
    for ax, pop, title in zip(axes, ("Replace", "Insert", "Clean"),
                              ("(a) Replacement targets", "(b) Insertion targets", "(c) Clean-document alarms")):
        section = data["populations"][pop]["raw"]
        n = section["n"]
        for y, arm in enumerate(arms):
            row = section["arms"][arm]
            strict, combined = (row[k]["hits"] for k in ("strict", "combined"))
            ax.barh(y, 100 * strict / n, height=0.7, color=BLUE)
            ax.barh(y, 100 * (combined - strict) / n, left=100 * strict / n,
                    height=0.7, color="#a9cdf5")
            ax.text(103, y, f"{combined}/{n}", fontsize=7.2, va="center")
        ax.set_title(title, fontweight="bold", fontsize=8)
        ax.set_xlim(0, 151)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_xlabel("Raw target hits" if pop != "Clean" else "Documents alerted")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 100)
    axes[0].set_yticks(range(4), labels)
    axes[0].set_ylim(3.6, -0.6)
    fig.legend([Patch(color=c) for c in (BLUE, "#a9cdf5")],
               ["Strict", "Additional contextual"], ncol=2, frameon=False,
               loc="lower center", bbox_to_anchor=(0.58, 0.0), fontsize=8)
    save_figure(fig, paper, "fig_incompatibility_repairs")
    plt.close(fig)


def graph_examples(results, paper, plt):
    """Two saved full graphs; source text and factors are exported for audit. Each state is
    labelled with the three members of its displayed graph: CS, LCS and CES = sigma(Lambda_0)."""
    from matplotlib.patches import Circle
    members = json.loads((results / "inputs/members.json").read_text())
    selections = (
        ("cp-c_c_glm0.00-3279-d1", "logical_incompatibility",
         "(a) Different locations: strict", "Bailey–Thompson House (ChatProtect)",
         "$a_0$: historic home located in\n      Tallahassee, Florida.\n$a_1$: located in Talladega, Alabama.",
         "Same named house; conflicting locations."),
        ("cp-reconciled-not-verified-chatgpt-nver-15746-d1", "contextual_incompatibility",
         "(b) Different dates: contextual", "Gordon Gollob (ChatProtect)",
         "$a_0$: Austrian fighter pilot and ace\n      during World War II.\n$a_1$: joined the Luftwaffe in 1936 …\n$a_2$: joined the Luftwaffe in 1937 …",
         "Condition: both dates describe\nthe same joining event."),
    )
    fig = plt.figure(figsize=(7.1, 3.85))
    records = []
    columns = (0.375, 0.59, 0.805)
    for x, label in zip(columns, LABELS):
        fig.text(x + 0.09, 0.98, label, ha="center", va="top", fontsize=9, fontweight="bold")
    for row, (uid, verdict, title, subtitle, excerpt, note) in enumerate(selections):
        member = members[uid]
        scored_path = results / "scored" / (uid + ".json")
        detection_path = results / "detections" / (member["job"] + ".json")
        scored = json.loads(scored_path.read_text())["weights"]["0.72"]
        finding, = json.loads(detection_path.read_text())["detector"]["findings"]
        assert finding["verdict"] == verdict
        assert scored["original"]["graph"] == member["original"] == []
        endpoints = tuple(int(member["expected"][k][1:]) for k in ("s_atom", "s2_atom"))
        edge = [*endpoints, "contradiction", 0.72]
        assert scored["augment_combined"]["graph"] == [edge]
        assert scored["augment_strict"]["graph"] == ([edge] if row == 0 else [])
        assert len(member["atoms"]) == (2 if row == 0 else 3)
        top = 0.865 - row * 0.455
        fig.text(0.01, top, title, fontsize=9, fontweight="bold", va="top")
        fig.text(0.01, top - 0.06, subtitle, fontsize=7.5, color="#52514e", va="top")
        fig.text(0.01, top - 0.12, excerpt, fontsize=8, va="top", linespacing=1.45)
        fig.text(0.01, top - (0.30 if row == 0 else 0.34), note, fontsize=7.5,
                 va="top", color="#52514e", linespacing=1.2)
        positions = ({0: (0.18, 0.52), 1: (0.82, 0.52)} if row == 0 else
                     {0: (0.5, 0.84), 1: (0.18, 0.35), 2: (0.82, 0.35)})
        for x, arm in zip(columns, MAIN_ARMS):
            ax = fig.add_axes([x, top - 0.31, 0.18, 0.31])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.axis("off")
            graph = scored[arm]["graph"]
            if graph:
                (x1, y1), (x2, y2) = (positions[i] for i in endpoints)
                color = BLUE if row == 0 else ORANGE
                ax.plot([x1, x2], [y1, y2], linestyle="--", color=color, lw=1.8, zorder=1)
                ax.text(0.5, y1 - 0.19, "strict, 0.72" if row == 0 else "contextual, 0.72",
                        fontsize=7.3, ha="center", color=color)
            else:
                ax.text(0.5, 0.12, "No conflict factor", ha="center", fontsize=7.2, color="#52514e")
            for i, (xnode, ynode) in positions.items():
                ax.add_patch(Circle((xnode, ynode), 0.12, facecolor="white", edgecolor="#52514e", zorder=2))
                ax.text(xnode, ynode, f"$a_{i}$", ha="center", va="center", fontsize=9, zorder=3)
            rels = [tuple(r) for r in scored[arm]["graph"]]
            cs, ces = N.cs(member["n"], rels), N.cl(member["n"], rels)  # CES = sigma(Lambda_0)
            fig.text(x + 0.09, top - 0.335,
                     f"CS = {cs:.2f}   LCS = {scored[arm]['scores']['lcs']:.3f}\nCES = {ces:.3f}",
                     ha="center", va="top", fontsize=8, linespacing=1.35)
        records.append({"id": uid, "atoms": member["atoms"], "prefix": member["evaluation"]["context"],
                        "finding": finding, "display_summary": excerpt, "display_note": note,
                        "arms": {a: scored[a] for a in MAIN_ARMS},
                        "source_hashes": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in (scored_path, detection_path)}})
    save_figure(fig, paper, "fig_incompatibility_graph_examples")
    plt.close(fig)
    (paper / "figures/incompatibility_graph_examples.json").write_text(json.dumps(records, indent=2) + "\n")


def diagnostic_plot(data, paper, plt):
    fig, (ax, funnel) = plt.subplots(1, 2, figsize=(6.8, 2.65))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.21, wspace=0.49)
    positive, control = (data["detection"][name] for name in ("CdAll", "CdClean"))
    configs = (("Original", "original_matched", None, GRAY, "o", (7, -4)),
               ("+ strict", "augmented_target", "strict", "#77a6d8", "s", (7, -5)),
               ("+ strict/contextual", "augmented_target", "combined", BLUE, "D", (-7, 8)))
    for label, field, policy, color, marker, offset in configs:
        counts = [r[policy][field] if policy else r[field] for r in (control, positive)]
        x, y = [100 * count / r["complete"] for count, r in zip(counts, (control, positive))]
        ax.scatter(x, y, s=42, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", va="center",
                    ha="right" if offset[0] < 0 else "left", fontsize=7.5, color=color)
    ax.set_title("(a) ContraDoc: recovery and alarms", loc="left", fontweight="bold")
    ax.set_xlabel("Clean documents flagged (%)")
    ax.set_ylabel("Annotated targets recovered (%)")
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 55)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 20, 40])
    ax.grid(color="#e1e0d9", linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    for name, label, color, marker in (("CdIns", "Insert", BLUE, "o"), ("CdRep", "Replace", ORANGE, "s")):
        r = data["detection"][name]
        n = r["complete"]
        counts = [r["combined"][field] for field in ("proposed_target", "raw_target", "mapped_target")]
        values = [100 * count / n for count in counts]
        assert counts == sorted(counts, reverse=True)
        funnel.plot(range(3), values, color=color, marker=marker, ms=5, lw=1.6, label=f"{label} (n={n})")
        for i, (count, v) in enumerate(zip(counts, values)):
            funnel.annotate(str(count), (i, v), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=7.6, color=color)
    funnel.set_title("(b) ContraDoc: detection stages", loc="left", fontweight="bold")
    funnel.set_xticks(range(3), ["Proposed", "Verified", "Mapped"])
    funnel.set_ylabel("Annotated targets recovered (%)")
    funnel.set_ylim(0, 116)
    funnel.set_yticks([0, 25, 50, 75, 100])
    funnel.set_xlim(-0.15, 2.15)
    funnel.grid(axis="y", color="#e1e0d9", linewidth=0.6)
    funnel.spines[["top", "right"]].set_visible(False)
    funnel.spines["left"].set_bounds(0, 100)
    funnel.legend(loc="lower left", frameon=False, fontsize=7.5, borderaxespad=0,
                  handlelength=1.5)
    save_figure(fig, paper, "fig_incompatibility_diagnostics")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--paper", type=Path, default=DEFAULT_PAPER)
    ap.add_argument("--repairs", type=Path, default=DEFAULT_REPAIRS)
    args = ap.parse_args()
    data = extract(args.results)
    repairs = extract_repairs(args.repairs)
    (args.paper / "figures").mkdir(parents=True, exist_ok=True)
    (args.paper / "figures/incompatibility_data.json").write_text(json.dumps(data, indent=2) + "\n")
    lines = ["% Generated by scripts/arr_incompatibility_appendix.py; do not edit numbers manually.",
             "% Source SHA-256: " + data["source_sha256"]]
    lines.extend(f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(data["macros"].items()))
    (args.paper / "numbers_incompatibility.tex").write_text("\n".join(lines) + "\n")
    (args.paper / "figures/incompatibility_repair_data.json").write_text(json.dumps(repairs, indent=2) + "\n")
    repair_lines = ["% Generated by scripts/arr_incompatibility_appendix.py.",
                    "% Source SHA-256: " + repairs["source_sha256"]]
    repair_lines.extend(f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(repairs["macros"].items()))
    (args.paper / "numbers_contradoc_repairs.tex").write_text("\n".join(repair_lines) + "\n")
    plt = setup()
    sensitivity_plot(data, args.paper, plt)
    diagnostic_plot(data, args.paper, plt)
    graph_examples(args.results, args.paper, plt)
    print("Generated three appendix figures and their numeric sources; repair details remain archived.")


if __name__ == "__main__":
    main()
