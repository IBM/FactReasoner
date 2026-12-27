"""Offline weight sensitivity and scoring cost for the coherence review revision.

Uses the released test items and saved main-arm graphs; never calls a model.
Example: .venv/bin/python scripts/arr_review_followup.py --out /tmp/arr-followup
Timing excludes loading, mining, verification and network calls. Sensitivity uses
log-space enumeration with flat priors; timings use exact variable elimination.
Existing pair decisions at beta=1 must agree with the stored evaluation before
tables are written. Use --render-report to regenerate tables and macros from a
saved report without repeating machine-dependent timings. Use --time-cs REPORT to add the CS
timing (U(R) - C(x*), the code of scripts/arr_review8_family.py) to a saved report on the same
graphs and protocol; it re-times LCS in the same session as a comparability check and refuses a
report from another platform. Use --weight-family REPORT to add the weight sensitivity of CS and
the clause evidence (offline, no timing) to a saved report, then render: CS scales as
Lambda_inf(beta w) = beta Lambda_inf(w), the clause evidence as beta Lambda^cl; both are decided with
the same relative tie, and CS at beta = 1 must reproduce arr_review9_consistency's saved decisions.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
from pathlib import Path
import statistics
import sys
from functools import lru_cache
from time import perf_counter

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from fact_reasoner.exteval.exact import VIOLATED, lambda_exact
import arr_review8_family as F  # noqa: E402  (CS: U(R) - C(x*))

ARMS = {"gold": "Gold", "graph_gpt6": "Graph, GPT-6",
        "graph_gptoss": "Graph, gpt-oss", "pair_gptoss": "Pair, gpt-oss",
        "pair_llama": "Pair, Llama 3.3"}
BETAS = (0.5, 1.0, 1.5)
INCREASE = {"CONFLICT", "CHAIN", "SIGN"}
TIE = 1e-10


def lcs(lam, n):
    # Proposition 2, stable for the score range in these saved graphs.
    u0 = 2.0 ** -n
    t = math.exp(lam)
    return t * (1 - u0) / (1 + t * (1 - 2 * u0))


def clause(rels, world):
    return math.fsum(-math.log1p(-p) * (len(VIOLATED[k]) / 4
                    - ((world[s], world[t]) in VIOLATED[k])) for s, t, k, p in rels)


@lru_cache(maxsize=None)
def assignments(n):
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)


def scaled_lambda(n, rels, world, beta):
    # Enumerate the small (12--14 claim) graphs in log space. Scale log penalties
    # directly: forming 1-p_beta and subtracting it from one loses precision at
    # near-certain weights and can turn ties into spurious changes.
    xx = assignments(n)
    lp = np.zeros(len(xx))
    committed = []
    for s, t, kind, p in rels:
        violated = np.zeros(len(xx), dtype=bool)
        for a, b in VIOLATED[kind]:
            violated |= (xx[:, s] == a) & (xx[:, t] == b)
        penalty = beta * math.log1p(-p)
        lp += penalty * violated
        if (world[s], world[t]) in VIOLATED[kind]:
            committed.append(penalty)
    shift = float(lp.max())
    return math.fsum(committed) - shift - math.log(float(np.exp(lp - shift).mean()))


def decision(a, b):
    eps = TIE * max(abs(a), abs(b))
    return 1 if b - a > eps else (-1 if a - b > eps else 0)


def pairs(ladders, scores):
    out = {}
    for ladder in ladders:
        for i, j in itertools.combinations(range(3), 2):
            ids = ladder["item_ids"]
            key = (ladder["family"], ladder["type"], i, j)
            out[key] = decision(scores[ids[i]], scores[ids[j]])
    return out


def stats(values):
    return {"median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
            "max": max(values), "n": len(values)}


def render_report(report, out):
    sensitivity, costs = [], []
    for arm, label in ARMS.items():
        result = report["arms"][arm]
        by_beta = {float(k): v for k, v in result["sensitivity"].items()}
        fmt = [f"{100 * by_beta[b]['increases'] / 540:.1f}" for b in BETAS]
        flips = [str(by_beta[b]["changed_increase_decisions"]) for b in (0.5, 1.5)]
        fam = result.get("sensitivity_family")
        if fam is None:
            sensitivity.append(label + " & " + " & ".join(fmt + flips) + r" \\")
        else:
            # One row per member, in the order CS, LCS, clause evidence (--weight-family).
            def frow(d):
                d = {float(k): v for k, v in d.items()}
                return ([f"{100 * d[b]['increases'] / 540:.1f}" for b in BETAS]
                        + [str(d[b]["changed_increase_decisions"]) for b in (0.5, 1.5)])
            if sensitivity:
                sensitivity.append(r"\midrule")
            sensitivity.append(r"\multirow{3}{*}{" + label + r"} & $\CS$ & " + " & ".join(frow(fam["cs"])) + r" \\")
            sensitivity.append(r" & $\LCS$ & " + " & ".join(fmt + flips) + r" \\")
            sensitivity.append(r" & $\Llin$ & " + " & ".join(frow(fam["lin"])) + r" \\")
        # CS columns first (member order CS, LCS, clause evidence) once --time-cs has added them.
        timed = (["cs_ms"] if all("cs_ms" in report["arms"][a] for a in ARMS) else []) + ["exact_ms", "clause_ms"]
        costs.append(label + " & " + str(result["width"]["max"]) + " & " +
                     " & ".join(f"{result[k][s]:.3f}" for k in timed
                                for s in ["median", "p95"]) + r" \\")
    macros = ["% Generated by scripts/arr_review_followup.py from review_followup.json."]
    for arm, prefix in [("graph_gpt6", "rfGpt"), ("graph_gptoss", "rfOss")]:
        usage = report["arms"][arm]["fresh_mining"]
        values = {"MineMedian": f"{usage['elapsed_s']['median']:.1f}"}
        for field, key in [("Input", "prompt_tokens"), ("Output", "completion_tokens")]:
            value = usage[key]["median"]
            values[field] = (f"{value:,.0f}" if value.is_integer() else f"{value:,.1f}").replace(",", "{,}")
        # Weight sensitivity quoted in the appendix prose: the range of the increase rate over the
        # betas, and the most decisions any rescaling changes.
        by_beta = {float(k): v for k, v in report["arms"][arm]["sensitivity"].items()}
        rates = [100 * by_beta[b]["increases"] / 540 for b in BETAS]
        values["SensIncMin"] = f"{min(rates):.1f}"
        values["SensIncMax"] = f"{max(rates):.1f}"
        values["SensChangedMax"] = str(max(by_beta[b]["changed_increase_decisions"] for b in (0.5, 1.5)))
        for field, value in values.items():
            macros.append("\\newcommand{\\" + prefix + field + "}{" + value + "}")
    if all("exact_ms_recheck" in report["arms"][a] for a in ARMS):
        # CS was timed in a later session: the largest drift of the LCS median re-timed beside it.
        drift = max(abs(report["arms"][a]["exact_ms_recheck"]["median"] / report["arms"][a]["exact_ms"]["median"] - 1)
                    for a in ARMS)
        macros.append("\\newcommand{\\rfCsRetimeDriftPct}{" + f"{100 * drift:.0f}" + "}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_weight_sensitivity.tex").write_text("\n".join(sensitivity) + "\n" + r"\bottomrule" + "\n")
    (out / "tab_scoring_cost.tex").write_text("\n".join(costs) + "\n" + r"\bottomrule" + "\n")
    (out / "numbers_followup.tex").write_text("\n".join(macros) + "\n")


def cs_score(n, rels, x):
    """CS = exp(U(R) - C(x*)) as the paper's evaluation computes it (scripts/arr_review8_family.py:
    U by enumeration of each connected component, min-sum variable elimination above 16 claims)."""
    return math.exp(F.intrinsic_inconsistency(n, rels) - F.committed_cost(rels, x))


def load_inputs():
    data = REPO / "data/locobench-slot3-test"
    root = REPO / "results/arr2027_slot3_test"
    items = {r["id"]: r for r in map(json.loads, (data / "items.jsonl").read_text().splitlines())}
    atoms = {iid: sorted(it["atoms"], key=lambda a: a["pos"]) for iid, it in items.items()}
    worlds = {iid: [int(a["factual"]) for a in aa] for iid, aa in atoms.items()}
    indices = {iid: {a["id"]: i for i, a in enumerate(aa)} for iid, aa in atoms.items()}
    return data, root, items, worlds, indices


def arm_graphs(arm, root, items, indices):
    """The saved graphs of one arm (gold: band midpoints), the records and their digest."""
    graph, recs, digest = {}, [], hashlib.sha256()
    if arm == "gold":
        for iid, it in items.items():
            graph[iid] = [(indices[iid][r["source_id"]], indices[iid][r["target_id"]],
                           r["level1_coupling"], sum(r["strength_range"]) / 2)
                          for r in it["relations"] if r["level1_coupling"] in VIOLATED]
    else:
        for path in sorted((root / "arms" / arm / "records").glob("*.json")):
            raw = path.read_bytes(); digest.update(path.name.encode()); digest.update(raw)
            r = json.loads(raw)
            if r.get("error"):
                continue
            iid = r["item_id"]
            assert iid not in graph, (arm, iid, "duplicate record")
            graph[iid] = [(indices[iid][e["source"]], indices[iid][e["target"]],
                           e["type"], float(e["probability"]))
                          for e in r.get("relations", []) if e["type"] in VIOLATED]
            recs.append(r)
    assert set(graph) == set(items), (arm, len(graph))
    return graph, recs, digest


def family_sensitivity(ladders, graph, worlds, arm):
    """CS and clause-evidence decisions under w -> beta w, on the verdict world. Lambda_inf and the
    clause evidence are both linear in the weights, so each is beta times its beta = 1 value; CS =
    exp(beta Lambda_inf) is decided on its [0, 1] value with the relative tie TIE, as LCS is."""
    linf = {iid: math.log(cs_score(len(worlds[iid]), rels, worlds[iid])) for iid, rels in graph.items()}
    cl = {iid: clause(rels, worlds[iid]) for iid, rels in graph.items()}
    out = {}
    for key, base, read in (("cs", linf, lambda v, b: math.exp(b * v)), ("lin", cl, lambda v, b: b * v)):
        dec = {b: pairs(ladders, {iid: read(v, b) for iid, v in base.items()}) for b in BETAS}
        out[key] = {b: {"increases": sum(v == 1 for k, v in dec[b].items() if k[1] in INCREASE),
                        "invariances": sum(v == 0 for k, v in dec[b].items() if k[1] not in INCREASE),
                        "changed_increase_decisions": sum(v != dec[1.0][k] for k, v in dec[b].items()
                                                          if k[1] in INCREASE)}
                    for b in BETAS}
        if key == "lin":
            assert all(dec[b] == dec[1.0] for b in BETAS), "clause rankings must be scale-free"
        else:  # beta = 1 against the paper's CS decisions (arr_review9_consistency)
            rows = json.loads((REPO / "results/arr2027_review9/consistency/pair_rows.json")
                              .read_text())[f"arm:{arm}:Linf"]
            for r in rows:
                d = dec[1.0][(r["family"], r["type"], *r["pair"])]
                assert (d == 0) == r["tie"], (arm, "cs", r["ladder"], r["pair"], "tie mismatch")
                assert (d == 1 if r["type"] in INCREASE else d == 0) == r["ok"], (arm, "cs", r["ladder"])
    return out


def weight_family(report_path, out):
    """Add CS and clause-evidence weight sensitivity to a saved report (same inputs), then render."""
    report = json.loads(report_path.read_text())
    data, root, items, worlds, indices = load_inputs()
    for p in [data / "items.jsonl", data / "families.json"]:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == report["input_sha256"][str(p.relative_to(REPO))], p
    families = json.loads((data / "families.json").read_text())["families"]
    ladders = [dict(l, family=f["family_id"]) for f in families for l in f["ladders"]]
    for arm in ARMS:
        graph, _recs, digest = arm_graphs(arm, root, items, indices)
        assert (digest.hexdigest() if _recs else None) == report["arms"][arm]["records_sha256"], arm
        fam = family_sensitivity(ladders, graph, worlds, arm)
        report["arms"][arm]["sensitivity_family"] = fam
        print(arm, {k: [v[b]["increases"] for b in BETAS] + [v[b]["changed_increase_decisions"] for b in (0.5, 1.5)]
                    for k, v in fam.items()}, flush=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    render_report(report, out)


def time_cs(report_path, repeats, out):
    """Add CS timings to a saved report: same graphs, same per-graph protocol (warm-up, median of
    `repeats` runs), and LCS re-timed alongside so the two sessions can be compared."""
    report = json.loads(report_path.read_text())
    here = {"machine": platform.machine(), "platform": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__}
    for k, v in here.items():
        assert report[k] == v, (k, report[k], v, "timings would not be comparable")
    assert repeats == report["timing_repeats"], (repeats, report["timing_repeats"])
    data, root, items, worlds, indices = load_inputs()
    for p in [data / "items.jsonl", data / "families.json", root / "eval_open.json"]:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == report["input_sha256"][str(p.relative_to(REPO))], p
    for arm in ARMS:
        graph, _recs, digest = arm_graphs(arm, root, items, indices)
        assert (digest.hexdigest() if _recs else None) == report["arms"][arm]["records_sha256"], arm
        first = min(graph)
        lambda_exact(len(worlds[first]), graph[first], worlds[first])
        cs_score(len(worlds[first]), graph[first], worlds[first])
        tcs, tlcs = [], []
        for iid in sorted(graph):
            x, rels = worlds[iid], graph[iid]
            n = len(x)
            ref = F.family(n, rels, np.array(x), alphas=(F.INF,))[0][F.INF]
            assert abs(math.log(cs_score(n, rels, x)) - ref) < 1e-9, (arm, iid, "CS mismatch")
            tc, tl = [], []
            for _ in range(repeats):
                start = perf_counter(); cs_score(n, rels, x)
                tc.append(1000 * (perf_counter() - start))
                start = perf_counter(); lcs(lambda_exact(n, rels, x)["lambda"], n)
                tl.append(1000 * (perf_counter() - start))
            tcs.append(statistics.median(tc)); tlcs.append(statistics.median(tl))
        a = report["arms"][arm]
        a["cs_ms"] = stats(tcs)
        a["exact_ms_recheck"] = stats(tlcs)
        print(arm, "CS median ms", f"{a['cs_ms']['median']:.4f}", "p95", f"{a['cs_ms']['p95']:.4f}",
              "| LCS saved", f"{a['exact_ms']['median']:.4f}", "re-timed",
              f"{a['exact_ms_recheck']['median']:.4f}", flush=True)
    report["cs_timing"] = dict(here, repeats=repeats)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    render_report(report, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timing-repeats", type=int, default=3)
    ap.add_argument("--render-report", type=Path,
                    help="Regenerate tables and macros from saved JSON; do not recompute scores or timings")
    ap.add_argument("--time-cs", type=Path,
                    help="Add CS timings to this saved report (same platform), then render")
    ap.add_argument("--weight-family", type=Path,
                    help="Add CS and clause-evidence weight sensitivity to this saved report, then render")
    args = ap.parse_args()
    if args.weight_family:
        weight_family(args.weight_family, args.out)
        return
    if args.time_cs:
        time_cs(args.time_cs, args.timing_repeats, args.out)
        return
    if args.render_report:
        render_report(json.loads(args.render_report.read_text()), args.out)
        return
    assert args.timing_repeats >= 1
    data, root, items, worlds, indices = load_inputs()
    families = json.loads((data / "families.json").read_text())["families"]
    ladders = [dict(l, family=f["family_id"]) for f in families for l in f["ladders"]]
    cached = json.loads((root / "eval_open.json").read_text())
    report = {"beta": BETAS, "tie": TIE, "timing_repeats": args.timing_repeats,
              "machine": platform.machine(), "platform": platform.platform(),
              "python": platform.python_version(), "numpy": np.__version__, "arms": {}}
    report["input_sha256"] = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [data / "items.jsonl", data / "families.json", root / "eval_open.json"]}
    for arm, label in ARMS.items():
        graph, recs, digest = arm_graphs(arm, root, items, indices)
        by_beta = {}
        widths, sizes, times_exact, times_clause = [], [], [], []
        # Warm the inference path before the measured calls.
        first = min(graph)
        lambda_exact(len(worlds[first]), graph[first], worlds[first])
        for beta in BETAS:
            exact, linear = {}, {}
            for iid in sorted(graph):
                x = worlds[iid]
                rels = graph[iid]
                n = len(x)
                lam = scaled_lambda(n, rels, x, beta)
                exact[iid] = lcs(lam, n)
                linear[iid] = beta * clause(rels, x)
                if beta == 1:
                    result = lambda_exact(n, rels, x)
                    assert abs(lam - result["lambda"]) < 1e-10, (arm, iid, "enumeration/VE mismatch")
                    widths.append(result["max_induced_width"])
                    sizes.append(max(result["component_sizes"], default=0))
                    te, tc = [], []
                    for _ in range(args.timing_repeats):
                        start = perf_counter()
                        lcs(lambda_exact(n, rels, x)["lambda"], n)
                        te.append(1000 * (perf_counter() - start))
                        start = perf_counter(); clause(rels, x)
                        tc.append(1000 * (perf_counter() - start))
                    times_exact.append(statistics.median(te))
                    times_clause.append(statistics.median(tc))
            pd = pairs(ladders, exact); pc = pairs(ladders, linear)
            by_beta[beta] = {"decisions": pd, "clause_decisions": pc,
                             "increases": sum(v == 1 for k, v in pd.items() if k[1] in INCREASE),
                             "invariances": sum(v == 0 for k, v in pd.items() if k[1] not in INCREASE)}
        for key, score in [("lambda", "decisions"), ("lin", "clause_decisions")]:
            for r in cached["pairs"][arm][key]:
                k = (r["family"], r["type"], *r["pair"])
                d = by_beta[1.0][score][k]
                assert (d == 0) == r["tie"], (arm, key, k, "tie mismatch")
                assert (d == 1 if k[1] in INCREASE else d == 0) == r["ok"], (arm, key, k)
        baseline = by_beta[1.0]["decisions"]
        baseline_clause = by_beta[1.0]["clause_decisions"]
        for beta, b in by_beta.items():
            b["changed_increase_decisions"] = sum(v != baseline[k] for k, v in b["decisions"].items() if k[1] in INCREASE)
            assert b["clause_decisions"] == baseline_clause, "uniform log-weight scaling must preserve clause rankings"
            del b["decisions"]; del b["clause_decisions"]
        fresh = [r for r in recs if (r.get("graph_fresh_usage") or {}).get("prompt_tokens", 0) > 0]
        arm_report = {"sensitivity": by_beta, "exact_ms": stats(times_exact), "clause_ms": stats(times_clause),
                      "width": stats(widths), "largest_component": stats(sizes), "graphs": len(graph),
                      "records_sha256": digest.hexdigest() if recs else None}
        if fresh:
            arm_report["fresh_mining"] = {"n": len(fresh), "elapsed_s": stats([r["elapsed_s"] for r in fresh]),
                "prompt_tokens": stats([r["graph_fresh_usage"]["prompt_tokens"] for r in fresh]),
                "completion_tokens": stats([r["graph_fresh_usage"]["completion_tokens"] for r in fresh])}
        arm_report["sensitivity_family"] = family_sensitivity(ladders, graph, worlds, arm)
        report["arms"][arm] = arm_report
        fmt = [f"{100 * by_beta[b]['increases'] / 540:.1f}" for b in BETAS]
        flips = [str(by_beta[b]["changed_increase_decisions"]) for b in (0.5, 1.5)]
        print(arm, "increases", fmt, "changed", flips, "exact median ms", arm_report["exact_ms"]["median"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "review_followup.json").write_text(json.dumps(report, indent=2) + "\n")
    render_report(report, args.out)
    print("Baseline decisions match; clause rankings unchanged. Wrote", args.out)


if __name__ == "__main__":
    main()
