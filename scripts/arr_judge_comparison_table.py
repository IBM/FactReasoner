"""Build coherence Table 16 from the saved Figure 5 judge configurations.

    .venv/bin/python scripts/arr_judge_comparison_table.py

No model calls or graph scoring. Checks all shared point estimates and coverage
against the Figure 5 ledger, including its one-/three-run sampling convention.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import locobench_reference as reference
from locobench_model_names import SWEEP_NAMES

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/coherence"
RESULTS = ROOT / "results/arr2027_slot3_test"
FIGURE = PAPER / "figures/ladders_miners_figure_data.json"
MEMBER_ROWS = ROOT / "results/arr2027_review9/consistency/pair_rows.json"
PROTOCOLS = {
    "geval": "G-Eval: response only",
    "direct": "Direct 1--5: response only",
    "absverd": "1--5 with claims and verdicts",
}
BASELINES = {
    "control_claim_count": "Claim count",
    "control_length": "Response length",
    "control_markers": "Marker count, short",
    "control_markers_full": "Marker count, full",
    "control_precision": "Factual precision",
    "discourse_rc": "RC proxy",
    "discourse_lc": "LC proxy",
    "discourse_entity_graph": "Entity proxy",
    "nli_contradiction": "NLI contradiction",
    "roscoe_sc": "ROSCOE SC",
}


def summarize(pairs, tolerant=True):
    inc = [r for r in pairs if r["type"] in reference.INC]
    inv = [r for r in pairs if r["type"] in reference.INV]
    assert inc and inv

    def metric(rows, field):
        n = sum((not r["ok"] and not r["tie"]) if field == "fall" else r[field] for r in rows)
        return {"count": n, "n": len(rows), "percent": 100 * n / len(rows)}

    return {
        "rise": metric(inc, "ok"),
        **{kind.lower(): metric([r for r in inc if r["type"] == kind], "ok")
           for kind in ("CONFLICT", "CHAIN", "SIGN")},
        "fall": metric(inc, "fall"),
        "kept": metric(inv, "ok"),
        "kept_tol": metric(inv, "ok_tol") if tolerant else None,
    }


def collect():
    ev_path = RESULTS / "eval_open.json"
    reference_eval_path = RESULTS / "eval.json"
    fair_path = RESULTS / "fair_judges/eval.json"
    report_path = ROOT / "docs/arr2027/locobench/reference_results.json"
    families_path = ROOT / "data/locobench-slot3-test/families.json"
    ev = json.loads(ev_path.read_text())
    reference_eval = json.loads(reference_eval_path.read_text())
    report = json.loads(report_path.read_text())["rates"]
    fair = json.loads(fair_path.read_text())
    figure = json.loads(FIGURE.read_text())
    figure_rows = {r["key"]: r for r in figure["rows"]}
    families = json.loads(families_path.read_text())["families"]
    ladders = [dict(lad, family_id=f["family_id"]) for f in families for lad in f["ladders"]]
    baseline_rows = reference.E.load_baselines()
    sources = {ev_path, reference_eval_path, fair_path, report_path, FIGURE, families_path, Path(__file__).resolve(),
               ROOT / "scripts/locobench_reference.py", ROOT / "scripts/arr_slot3_eval.py",
               ROOT / "scripts/locobench_model_names.py"}
    sources.update((RESULTS / "baselines").glob("*.jsonl"))
    rows = []

    def add(key, label, group, pairs, **metadata):
        metrics = summarize(pairs, tolerant=not key.startswith("fair:"))
        row = dict(key=key, label=label, group=group, metrics=metrics, **metadata)
        if key in figure_rows:
            saved = figure_rows[key]
            for field in ("rise", "fall", "kept"):
                assert abs(metrics[field]["percent"] - saved["metrics"][field][0]) < 1e-10, (key, field)
            assert (metrics["rise"]["n"], metrics["kept"]["n"]) == (saved["n_increase"], saved["n_invariance"])
            row["figure5_match"] = True
        rows.append(row)

    for name, label in BASELINES.items():
        assert ev["pairs_baseline"][name] == reference_eval["pairs_baseline"][name], name
        add(f"base:{name}", label, "Surface and claim baselines", ev["pairs_baseline"][name])

    for protocol, group in PROTOCOLS.items():
        for model, label in SWEEP_NAMES.items():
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
                    delta = (values[lad["item_ids"][j]] - values[lad["item_ids"][i]]) / 4
                    pairs.append(dict(family=lad["family_id"], type=lad["type"],
                                      ok=outcome == ("r" if lad["type"] in reference.INC else "t"),
                                      tie=outcome == "t", ok_tol=abs(delta) <= reference.E.TOL))
            key = f"sw:{protocol}:{model}"
            add(key, label, group, pairs, model=model, protocol=protocol,
                runs_per_response=figure_rows[key]["runs_per_response"])

    add("fair:pairwise_verdicts__gpt-6-sol", "GPT-6 pairwise judge, with verdicts",
        "Reference comparators", fair["pairs"]["pairwise_verdicts__gpt-6-sol"])
    # The three members on the same graphs: CS and clause evidence are the Linf and L0 rows of
    # scripts/arr_review9_consistency.py (same tie rule; tau on each score's (0, 1) scale, CES for clause evidence).
    members = json.loads(MEMBER_ROWS.read_text())
    sources.add(MEMBER_ROWS)
    for arm, where in [("gold", "gold graphs"), ("graph_gpt6", "GPT-6 graph miner")]:
        add(f"cs:{arm}", rf"$\CS$, {where}", "Reference comparators", members[f"arm:{arm}:Linf"])
        add(f"arm:{arm}:lambda", rf"$\LCS$, {where}", "Reference comparators", ev["pairs"][arm]["lambda"])
        add(f"cl:{arm}", rf"$\CES$, {where}", "Reference comparators", members[f"arm:{arm}:L0"])
    judges = [r for r in rows if r["key"].startswith("sw:")]
    assert len(judges) == 30
    assert {r["key"] for r in judges} == {r["key"] for r in figure["rows"] if r["kind"] == "judge"}
    assert all(r["figure5_match"] for r in judges)
    assert all(r["metrics"]["kept"] == r["metrics"]["kept_tol"] for r in judges)
    for row in judges:
        saved = report[row["key"]]
        for kind in ("CONFLICT", "CHAIN", "SIGN"):
            metric = row["metrics"][kind.lower()]
            assert abs(metric["percent"] - saved[f"{kind}_rise"]) < 1e-10
            assert metric["n"] == saved[f"{kind}_n"]
    return {"rows": rows, "new_model_calls": 0, "figure5_judge_configurations_matched": 30,
            "per_type_rates_and_coverage_match_companion_report": True,
            "original_baseline_pair_decisions_preserved": True,
            "sampling": "One sampled integer rating for frontier models (first saved call for GPT-6); means of three for open-weight models. Same saved scores as Figure 5.",
            "tie_tolerance": reference.E.REL_TIE, "effect_size_tolerance": reference.E.TOL,
            "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(sources)}}


def render(data):
    lines = ["% Generated by scripts/arr_judge_comparison_table.py; same judges as the ten-model sweep figure (fig:ladders-sweep).",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
             r"\toprule",
             r"& \multicolumn{4}{c}{Increase: rise (\%)} & Increase: fall & Inv. & Inv.$_\tau$ \\",
             r"\cmidrule(lr){2-5}",
             r"Score / judge model & all & \cp{conflict} & \cp{chain} & \cp{sign} & (\%) & (\%) & (\%) \\"]
    group = None
    for row in data["rows"]:
        if row["group"] != group:
            group = row["group"]
            lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{group}}}}} \\"]
        label = row["label"] + (r"$^*$" if row.get("model") == "claude-haiku-5-5" else "")
        cells = [label]
        for field in ("rise", "conflict", "chain", "sign", "fall", "kept", "kept_tol"):
            value = row["metrics"][field]
            cells.append(f"{value['percent']:.1f}" if value is not None else "--")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (PAPER / "tab_judge_comparison.tex").write_text("\n".join(lines) + "\n")


def pct(value):
    """A percentage rounded to the nearest integer, as the appendix prose quotes it."""
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def sweep_macros(data):
    """The ranges the appendix quotes for the ten-model sweep (prefix js), with the claims checked."""
    judges = {(r["protocol"], r["model"]): r["metrics"] for r in data["rows"] if r["key"].startswith("sw:")}
    models = list(SWEEP_NAMES)

    def values(protocol, field):
        return [judges[(protocol, m)][field]["percent"] for m in models]

    def span(name, protocol, field):
        vs = values(protocol, field)
        return {f"js{name}Lo": pct(min(vs)), f"js{name}Hi": pct(max(vs))}

    macros = {}
    for protocol, name in (("geval", "Geval"), ("direct", "Direct"), ("absverd", "Verd")):
        macros.update(span(f"{name}Rise", protocol, "rise"))
    macros.update(span("VerdFall", "absverd", "fall"))
    macros.update(span("VerdKept", "absverd", "kept"))
    for kind in ("conflict", "chain", "sign"):
        macros.update(span(f"Verd{kind.capitalize()}", "absverd", kind))
    # "Giving the claims and verdicts improves recovery for every model."
    assert all(judges[("absverd", m)]["rise"]["percent"] >
               max(judges[(p, m)]["rise"]["percent"] for p in ("geval", "direct")) for m in models)
    # "DeepSeek has the highest verdict-aware recovery."
    best = max(models, key=lambda m: judges[("absverd", m)]["rise"]["percent"])
    assert best == "deepseek-v4.1-flash-think", best
    macros["jsVerdRiseBest"] = pct(judges[("absverd", best)]["rise"]["percent"])
    llama = judges[("direct", "llama-3.3-70b")]
    macros["jsLlamaDirectKept"] = pct(llama["kept"]["percent"])
    macros["jsLlamaDirectRise"] = pct(llama["rise"]["percent"])
    macros["jsGptVerdOneCallRise"] = pct(judges[("absverd", "gpt-6-sol")]["rise"]["percent"])
    lines = ["% Generated by scripts/arr_judge_comparison_table.py; do not edit numbers manually."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (PAPER / "numbers_judgesweep.tex").write_text("\n".join(lines) + "\n")
    return macros


def main():
    data = collect()
    render(data)
    sweep_macros(data)
    (PAPER / "judge_comparison_data.json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote Table 16: {len(data['rows'])} rows, all 30 Figure 5 judge configurations matched.")
    for r in data["rows"]:
        if r["key"].startswith("sw:absverd:"):
            print(r["label"], {k: round(v["percent"], 1) for k, v in r["metrics"].items()})


if __name__ == "__main__":
    main()
