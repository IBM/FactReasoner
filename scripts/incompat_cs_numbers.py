"""The three members on the incompatibility-detector graphs (supplement, Dedicated Incompatibility
Detection; the Contradictions paragraph of the main text's Sec. 4.2).

Offline: reads the saved, scored graphs of results/incompatibility_v2_figure3a_20261212 and scores
CS = exp(Lambda_inf) at the all-true world exactly as scripts/arr_review9_natural.py does for the
main-text natural-text tests; LCS and clause evidence are the deltas scripts/figure3a_analysis.py
saved (tau = 0.01 on each score's (0, 1) scale; clause evidence as CES = sigma(Lambda_0)). Pairs, arms, weights,
designs, common populations and the cluster bootstrap follow scripts/figure3a_analysis.py; its
LCS counts (numbers_incompatibility.tex) are reproduced as a check.

    uv run python scripts/incompat_cs_numbers.py

Writes docs/arr2027/coherence/numbers_incompat_members.tex (macros ``im...``) and
results/incompatibility_v2_figure3a_20261212/member_scores.json.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import arr_review9_natural as N  # noqa: E402
from fact_reasoner.exteval.augmentation import fixed_background  # noqa: E402

RES = ROOT / "results/incompatibility_v2_figure3a_20261212"
MACROS = ROOT / "docs/arr2027/coherence/numbers_incompat_members.tex"
ARMS = ("original", "augment_strict", "augment_combined", "replace_strict", "replace_combined")
MAIN = ("original", "augment_strict", "augment_combined")
SUFFIX = dict(zip(MAIN, ("Original", "Strict", "Combined")))
POPS = (("Cp", "chatprotect", True), ("Ctl", "chatprotect", False), ("Cd", "contradoc", True))
TAU, SEED = N.TAU, 20261216


def pct(k, n):
    return str((Decimal(100) * Decimal(k) / Decimal(n)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def bootstrap(entries):
    """figure3a_analysis.bootstrap: resample clusters, ratio of summed differences."""
    grouped = defaultdict(list)
    for group, value in entries:
        grouped[group].append(value)
    totals = [(sum(v), len(v)) for _, v in sorted(grouped.items())]
    rng, est = random.Random(SEED), []
    for _ in range(2000):
        s = rng.choices(totals, k=len(totals))
        est.append(sum(a for a, _ in s) / sum(n for _, n in s))
    est.sort()
    return est[49], est[1949]


def main() -> int:
    manifest = {p["id"]: p for p in json.loads((RES / "manifest.json").read_text())["pairs"]}
    members = json.loads((RES / "inputs/members.json").read_text())
    paired = json.loads((RES / "paired_scores.json").read_text())
    cache = {}

    def graph(uid, weight, arm):
        if uid not in cache:
            cache[uid] = json.loads((RES / "scored" / f"{uid}.json").read_text())["weights"]
        return [tuple(r) for r in cache[uid][weight][arm]["graph"]]

    def cs(uid, rels):
        return N.cs(members[uid]["n"], list(rels))

    def member_delta(p, weight, arm, design, f):
        ga, gb = graph(p["a"], weight, arm), graph(p["b"], weight, arm)
        if design == "fixed_background":
            mapping = {int(k): v for k, v in p["mapping"].items()}
            gb = [tuple(r) for r in fixed_background([list(r) for r in ga], [list(r) for r in gb],
                                                       mapping, p["inserted"])]
        return f(members[p["b"]]["n"], list(gb)) - f(members[p["a"]]["n"], list(ga))

    def cs_delta(p, weight, arm, design):
        return member_delta(p, weight, arm, design, N.cs)

    def ces_delta(p, weight, arm, design):
        """CES = sigma(Lambda_0) (Def. def:ces): tau on (0, 1), as for CS and LCS."""
        return member_delta(p, weight, arm, design, N.cl)

    def l0_delta(p, weight, arm, design):
        return member_delta(p, weight, arm, design, N.lambda0)

    macros, out = {}, {}
    for weight in ("0.72", "0.5", "0.9"):
        for design in ("independent_background", "fixed_background"):
            rows = [r for r in paired if r["weight"] == weight and r["design"] == design]
            for name, ds, label in POPS:
                by_arm = {a: {r["id"]: r for r in rows if r["dataset"] == ds and r["label"] == label
                              and r["arm"] == a and "lcs" in r["delta"]} for a in ARMS}
                common = sorted(set.intersection(*(set(v) for v in by_arm.values())))
                n = len(common)
                res = {"n": n}
                falls = {}
                for arm in MAIN:
                    d = {"cs": [cs_delta(manifest[i], weight, arm, design) for i in common],
                         "lcs": [by_arm[arm][i]["delta"]["lcs"] for i in common],
                         "cl": [ces_delta(manifest[i], weight, arm, design) for i in common]}
                    # the stored nats delta must match the graphs these CES deltas come from
                    for i in common[:25]:
                        assert abs(l0_delta(manifest[i], weight, arm, design)
                                   - by_arm[arm][i]["delta"]["clause"]) < 1e-6, (i, weight, arm, design)
                    found = [by_arm[arm][i]["found"] for i in common]
                    falls[arm] = [v < -TAU for v in d["cs"]]
                    r = {m: {"fall": sum(v < -TAU for v in vals), "rise": sum(v > TAU for v in vals)}
                         for m, vals in d.items()}
                    r["found_n"] = sum(bool(f) for f in found)
                    r["cs_found_fall"] = sum(f and v < -TAU for f, v in zip(found, d["cs"]))
                    res[arm] = r
                gain = [(manifest[i]["group"], int(falls["augment_combined"][k]) - int(falls["original"][k]))
                        for k, i in enumerate(common)]
                res["cs_combined_gain"] = sum(v for _, v in gain) / n
                res["cs_combined_gain_ci"] = bootstrap(gain)
                out[f"{weight}:{design}:{name}"] = res

    main_ = {name: out[f"0.72:independent_background:{name}"] for name, _, _ in POPS}
    for name, res in main_.items():
        n = res["n"]
        macros[f"im{name}N"] = n
        for arm in MAIN:
            for m, t in (("cs", "Cs"), ("lcs", "Lcs"), ("cl", "Cl")):
                k = res[arm][m]["fall"]
                macros[f"im{t}{name}{SUFFIX[arm]}Falls"] = k
                macros[f"im{t}{name}{SUFFIX[arm]}Pct"] = pct(k, n)
                macros[f"im{t}{name}{SUFFIX[arm]}Rises"] = res[arm][m]["rise"]
            if name != "Ctl":
                f = res[arm]["found_n"]
                macros[f"im{name}{SUFFIX[arm]}FoundN"] = f
                macros[f"imCs{name}Found{SUFFIX[arm]}Falls"] = res[arm]["cs_found_fall"]
                macros[f"imCs{name}Found{SUFFIX[arm]}FallPct"] = pct(res[arm]["cs_found_fall"], f)
        macros[f"imCs{name}CombinedGain"] = f"{100 * res['cs_combined_gain']:.1f}"
        lo, hi = res["cs_combined_gain_ci"]
        macros[f"imCs{name}CombinedGainLo"] = f"{100 * lo:.1f}"
        macros[f"imCs{name}CombinedGainHi"] = f"{100 * hi:.1f}"
        fixed = out[f"0.72:fixed_background:{name}"]
        for arm in ("original", "augment_combined"):
            macros[f"imCs{name}Fixed{SUFFIX[arm]}Falls"] = fixed[arm]["cs"]["fall"]
        macros[f"imCs{name}FixedN"] = fixed["n"]
        for w, t in (("0.5", "WLo"), ("0.72", "WMid"), ("0.9", "WHi")):
            macros[f"imCs{name}CombinedFalls{t}"] = out[f"{w}:independent_background:{name}"]["augment_combined"]["cs"]["fall"]

    # Check: the published LCS counts (numbers_incompatibility.tex) are reproduced exactly.
    pub = {}
    for line in (ROOT / "docs/arr2027/coherence/numbers_incompatibility.tex").read_text().splitlines():
        if line.startswith("\\newcommand{\\ic"):
            key, val = line[len("\\newcommand{\\"):].split("}{", 1)
            pub[key] = val.rstrip("}")
    for name in ("Cp", "Cd", "Ctl"):
        assert int(pub[f"ic{name}N"]) == main_[name]["n"]
        for arm in MAIN:
            assert int(pub[f"ic{name}{SUFFIX[arm]}Falls"]) == main_[name][arm]["lcs"]["fall"], (name, arm)

    lines = ["% Generated by scripts/incompat_cs_numbers.py -- do not edit by hand.",
             "% CS, LCS and clause evidence on the incompatibility-detector graphs (all-true world, tau = 0.01).",
             "% LCS counts equal numbers_incompatibility.tex (checked)."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    MACROS.write_text("\n".join(lines) + "\n")
    (RES / "member_scores.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in sorted(macros.items()):
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
