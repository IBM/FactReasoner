"""Expand coherence Tables 12/13 to the ten Figure 4 miners, offline.

    .venv/bin/python scripts/arr_miner_comparison_tables.py

Reads frozen pair decisions, without mining or scoring again. The original four
arms retain their bootstrap RNG order and reproduce every saved equivalence
interval and exact-test value. Additional arms follow in Figure 4 order.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np

from arr_review7 import ARMS as ORIGINAL_ARMS, BOOT, MARGIN, MEMBERS, SEED, half
from arr_phaseb import _rows, family_sign, mcnemar_exact, pfmt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/coherence"
EVAL = ROOT / "results/arr2027_slot3_test/eval_open.json"
SELECTION = PAPER / "figures/dominance_figure_data.json"
INCREASE = {"CONFLICT", "CHAIN", "SIGN"}
SCORES = ("lambda", "indep", "lin", "wsum", "count")
# CS = exp(Lambda_inf) comes from scripts/arr_review9_consistency.py, which decides pairs with the same
# rule; its columns are written as that script's macros so that the two tables cannot drift apart.
RQ_TAG = {"gold": "Gold", "graph_gpt6": "GraphGpt", "graph_deepseek": "GraphDeepseek",
          "graph_muse": "GraphMuse", "graph_gptoss": "GraphOss", "graph_llama": "GraphLlama",
          "pair_deepseek": "PairDeepseek", "pair_muse": "PairMuse", "pair_glm": "PairGlm",
          "pair_gptoss": "PairOss", "pair_llama": "PairLlama"}


def macros(path):
    return dict(re.findall(r"^\\newcommand\{\\([^}]+)\}\{(.*)\}$", path.read_text(), re.M))


def number(value):
    return rf"\ensuremath{{{value:+.1f}}}"


def equivalence(ev, arms):
    """The existing paired family bootstrap, extended after the original arms."""
    rng = random.Random(SEED)
    estimates = {}
    for arm in arms:
        base = {(r["ladder"], tuple(r["pair"])): (r["family"], half(r))
                for r in ev["pairs"][arm]["lambda"] if r["type"] in INCREASE}
        estimates[arm] = {}
        for score in MEMBERS:
            other = {(r["ladder"], tuple(r["pair"])): half(r)
                     for r in ev["pairs"][arm][score] if r["type"] in INCREASE}
            assert base.keys() == other.keys() and len(base) == 540
            by = defaultdict(list)
            for key, (family, value) in base.items():
                by[family].append(value - other[key])
            families = sorted(by)
            assert len(families) == 180 and all(len(v) == 3 for v in by.values())
            point = float(100 * np.mean([v for f in families for v in by[f]]))
            draws = []
            for _ in range(BOOT):
                sample = [v for f in (rng.choice(families) for _ in families) for v in by[f]]
                draws.append(100 * np.mean(sample))
            ci90 = np.percentile(draws, [5, 95]).tolist()
            ci95 = np.percentile(draws, [2.5, 97.5]).tolist()
            estimates[arm][score] = {"difference_pp": point, "ci90": ci90, "ci95": ci95,
                                    "equivalent": -MARGIN < ci90[0] and ci90[1] < MARGIN}
    return estimates


CS_ROWS = ROOT / "results/arr2027_review9/consistency/pair_rows.json"


def equivalence_cs(ev, arms):
    """LCS minus CS = exp(Lambda_inf), the third member, on the same bootstrap design.

    CS decisions are the ``Linf`` rows of ``scripts/arr_review9_consistency.py``. A separate RNG
    (``SEED + 1``) leaves every pre-existing interval unchanged."""
    cs_rows = json.loads(CS_ROWS.read_text())
    rng = random.Random(SEED + 1)
    estimates = {}
    for arm in arms:
        base = {(r["ladder"], tuple(r["pair"])): (r["family"], half(r))
                for r in ev["pairs"][arm]["lambda"] if r["type"] in INCREASE}
        other = {(r["ladder"], tuple(r["pair"])): half(r)
                 for r in cs_rows[f"arm:{arm}:Linf"] if r["type"] in INCREASE}
        assert base.keys() == other.keys() and len(base) == 540
        by = defaultdict(list)
        for key, (family, value) in base.items():
            by[family].append(value - other[key])
        families = sorted(by)
        assert len(families) == 180 and all(len(v) == 3 for v in by.values())
        point = float(100 * np.mean([v for f in families for v in by[f]]))
        draws = []
        for _ in range(BOOT):
            sample = [v for f in (rng.choice(families) for _ in families) for v in by[f]]
            draws.append(100 * np.mean(sample))
        ci90 = np.percentile(draws, [5, 95]).tolist()
        ci95 = np.percentile(draws, [2.5, 97.5]).tolist()
        estimates[arm] = {"difference_pp": point, "ci90": ci90, "ci95": ci95,
                          "equivalent": -MARGIN < ci90[0] and ci90[1] < MARGIN}
    return estimates


def collect():
    ev = json.loads(EVAL.read_text())
    selection = json.loads(SELECTION.read_text())["rows"]
    selected = [r["arm"] for r in selection]
    assert len(selected) == len(set(selected)) == 10
    computation_order = list(ORIGINAL_ARMS) + [a for a in selected if a not in ORIGINAL_ARMS]
    assert set(computation_order) == set(selected)
    eq = equivalence(ev, computation_order)
    eq_cs = equivalence_cs(ev, computation_order)
    old_eq = macros(PAPER / "numbers_review7.tex")
    old_tests = macros(PAPER / "numbers_phaseb_paired.tex")
    for arm, tag in ORIGINAL_ARMS.items():
        for score, score_tag in MEMBERS.items():
            d = eq[arm][score]
            values = {"": number(d["difference_pp"]), "Lo": number(d["ci90"][0]),
                      "Hi": number(d["ci90"][1]), "LoNf": number(d["ci95"][0]),
                      "HiNf": number(d["ci95"][1]), "Equiv": "yes" if d["equivalent"] else "no"}
            for suffix, value in values.items():
                key = f"rvEq{tag}{score_tag}{suffix}"
                assert value == old_eq[key], (key, value, old_eq[key])
    rows = []
    for spec in [{"arm": "gold", "label": "Gold", "group": "Gold"}, *selection]:
        arm = spec["arm"]
        assert ev["arms"][arm]["n_items"] == 1192
        row = {key: spec[key] for key in ("arm", "label", "group")}
        row["scores"] = {}
        base_keys = set(_rows(ev, arm, "lambda"))
        for score in SCORES:
            pairs = ev["pairs"][arm][score]
            assert len(pairs) == len(base_keys) == 1428
            assert set(_rows(ev, arm, score)) == base_keys
            counts = {}
            for group, population in [("increase", [r for r in pairs if r["type"] in INCREASE]),
                                      ("invariance", [r for r in pairs if r["type"] not in INCREASE])]:
                n = len(population)
                ok = sum(r["ok"] for r in population)
                assert n == (540 if group == "increase" else 888)
                field = "inc" if group == "increase" else "inv"
                assert [ok, n] == ev["arms"][arm][score][field]
                counts[group] = {"ok": ok, "n": n, "percent": 100*ok/n}
            row["scores"][score] = counts
        # Deduplicating this graph leaves the signed-sum decisions unchanged.
        assert ev["pairs"][arm]["wsum"] == ev["pairs"][arm]["dsum"]
        if arm != "gold":
            graph = ev["arms"][arm]
            lcs, summed = graph["dominance"]["incomparable"], graph["dominance_wsum"]["incomparable"]
            assert lcs[1] == summed[1]
            assert lcs[0] == spec["counts"]["incomp_ok"]
            assert lcs[1] == spec["counts"]["incomp_ok"] + spec["counts"]["incomp_bad"]
            row["incomparable"] = {"n": lcs[1], "lcs_rises": lcs[0], "sum_rises": summed[0]}
            row["equivalence"] = eq[arm]
            row["equivalence_cs"] = eq_cs[arm]
            a, b = _rows(ev, arm, "lambda"), _rows(ev, arm, "wsum")
            for key, function, prefix in [("pair_test", mcnemar_exact, ""), ("family_test", family_sign, "Fam")]:
                wins, losses, p = function(a, b, INCREASE)
                row[key] = {"lcs_only": wins, "sum_only": losses, "p": p}
                if arm in ORIGINAL_ARMS:
                    tag = ORIGINAL_ARMS[arm]
                    for suffix, value in [("B", str(wins)), ("C", str(losses)), ("P", pfmt(p))]:
                        assert value == old_tests[f"mcTotal{tag}{prefix}{suffix}"]
        rows.append(row)
    files = [EVAL, SELECTION, CS_ROWS, Path(__file__), ROOT / "scripts/arr_review7.py", ROOT / "scripts/arr_phaseb.py",
             PAPER / "numbers_review7.tex", PAPER / "numbers_phaseb_paired.tex"]
    return {"rows": rows, "bootstrap": {"unit": "family", "n_families": 180, "resamples": BOOT,
                                         "seed": SEED, "computation_order": computation_order,
                                         "equivalence_margin_pp": MARGIN, "confidence": .90},
            "tests": "Two-sided exact McNemar by pair; exact sign test on net family discordance. Unadjusted per-comparison p-values.",
            "original_four_arms_reproduced": True, "new_model_calls": 0,
            "sources": {str(p.resolve().relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def render(data):
    scores = ["% Generated by scripts/arr_miner_comparison_tables.py.",
              r"\begin{tabular}{@{}lrrrrrrrrrrrrrrr@{}}", r"\toprule",
              r"& \multicolumn{6}{c}{Increase (\%)} & \multicolumn{6}{c}{Invariance (\%)} & \multicolumn{3}{c}{Incomparable} \\",
              r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}\cmidrule(l){14-16}",
              r"Miner & $\CS$ & $\LCS$ & $\Lambda^{\perp}$ & $\Llin$ & $\Ssum$ & count & $\CS$ & $\LCS$ & $\Lambda^{\perp}$ & $\Llin$ & $\Ssum$ & count & $n$ & $\LCS$ & $\Ssum$ \\",
              r"\midrule"]
    tests = ["% Generated by scripts/arr_miner_comparison_tables.py.",
             r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"& \multicolumn{4}{c}{Paired difference, $\LCS$ minus \ldots{} (pp, 90\% interval)} & \multicolumn{2}{c}{Exact test, $\LCS$ vs $\Ssum$} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
             r"Miner & $\CS$ & $\Llin$ & $\Lambda^{\perp}$ & $\Ssum$ & pairs: $b:c$, $p$ & families: $b:c$, $p$ \\"]
    current = "Gold"
    for row in data["rows"]:
        if row["group"] != current:
            current = row["group"]
            for output, ncols in [(scores, 16), (tests, 7)]:
                output.extend([r"\midrule", rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\emph{{{current}}}}} \\"])
        cells = [row["label"]]
        tag = RQ_TAG[row["arm"]]
        for g, suffix in (("increase", "RiseAll"), ("invariance", "Kept")):
            cells.append(rf"\rq{tag}Cs{suffix}")
            cells += [f"{row['scores'][s][g]['percent']:.1f}" for s in SCORES]
        inc = row.get("incomparable")
        cells += [str(inc[k]) for k in ("n", "lcs_rises", "sum_rises")] if inc else ["--"]*3
        scores.append(" & ".join(cells) + r" \\")
        if row["arm"] == "gold":
            continue
        cells = [row["label"]]
        for d in (row["equivalence_cs"], *(row["equivalence"][s] for s in ("lin", "indep", "wsum"))):
            cell = rf"${d['difference_pp']:+.1f}\;[{d['ci90'][0]:+.2f},{d['ci90'][1]:+.2f}]$"
            cells.append(cell + (r" $\checkmark$" if d["equivalent"] else ""))
        for key in ("pair_test", "family_test"):
            t = row[key]
            cells.append(f"{t['lcs_only']}:{t['sum_only']}, {pfmt(t['p'])}")
        tests.append(" & ".join(cells) + r" \\")
    for output, name in [(scores, "tab_miner_scores.tex"), (tests, "tab_miner_equivalence.tex")]:
        output.extend([r"\bottomrule", r"\end{tabular}"])
        (PAPER / name).write_text("\n".join(output) + "\n")


def main():
    data = collect()
    render(data)
    (PAPER / "miner_comparison_data.json").write_text(json.dumps(data, indent=2) + "\n")
    for r in data["rows"][1:]:
        print(r["arm"], {s: (round(v["difference_pp"], 2), [round(x, 2) for x in v["ci90"]], v["equivalent"])
                         for s, v in r["equivalence"].items()}, "family p", round(r["family_test"]["p"], 4))
    print("Wrote Tables 12/13 for ten miners; original four arms reproduced exactly.")


if __name__ == "__main__":
    main()
