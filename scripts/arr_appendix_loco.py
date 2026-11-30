"""Numbers for the coherence paper's LoCoBench appendix (App. H) that no other script emits. Offline.

Every value is computed from the released test split (``data/locobench-slot3-test``, with the
relabelled exhaustive alternatives) and the existing mined records; nothing calls a model.

* Data: the gold relations (with a factor; supports and conflicts at the verdicts), the relabelled
  alternatives (committee agreement, the relation signs that change) and the smallest step in
  Lambda between neighbouring rungs of an increase ladder on the corrected gold graphs.
* Resolution on gold graphs: the increases whose LCS rises by at most tau, where they lie on the
  LCS scale and how large their steps in Lambda are.
* Pinned scores: on the pairwise arms, the increase pair with the largest step in Lambda among
  those an absolute tie tolerance of 1e-9 on LCS would call ties; and the pairs ordered as declared
  on which LCS rises by less than the relative tie tolerance.
* Half credit (rise 1, tie 1/2, fall 0) of LCS and its variants on every arm.
* The worked SIGN ladder (f003): the clause evidence on gold and GPT-6 graphs and stance-aware
  factual precision, per rung.
* Invariance pairs on which a graph-level miner returned the identical graph for both rungs.
* Counts behind the constructed edits (the graphs on which the premise-doubt edit of
  scripts/arr_z_stress.py can be built) and the non-sequitur control.

    .venv/bin/python scripts/arr_appendix_loco.py --macros docs/arr2027/coherence/numbers_apploco.tex
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import arr_coherence_eval as A  # noqa: E402
import arr_slot3_eval as E  # noqa: E402

DATA = os.path.join(REPO, "data", "locobench-slot3-test")
ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
EVAL = os.path.join(ROOT, "eval.json")
NONSEQ = os.path.join(REPO, "data", "ext", "loco-nonseq", "items.jsonl")
ABS_TIE = 1e-9
EXAMPLE = "f003-SIGN"
ARMS = {"gold": "Gold", "graph_gpt6": "Gpt", "graph_gptoss": "Oss", "pair_gptoss": "PairOss",
        "pair_llama": "PairLlama"}
SCORES = {"lambda": "Lcs", "indep": "Indep", "lin": "Lin", "wsum": "Wsum"}


def jl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def thousands(k):
    return f"{k:,}".replace(",", "{,}")


def sci(v):
    """A positive number as a LaTeX power of ten with one significant digit, e.g. 5\\times10^{-12}."""
    e = math.floor(math.log10(v))
    m = round(v / 10 ** e)
    if m == 10:
        m, e = 1, e + 1
    return f"10^{{{e}}}" if m == 1 else f"{m}\\times10^{{{e}}}"


def data_stats(items, M):
    rel = fac = sup = con = 0
    for it in items.values():
        x = {a["id"]: int(a["factual"]) for a in it["atoms"]}
        for r in it["relations"]:
            rel += 1
            ty = r["level1_coupling"]
            if ty not in A.VIOLATED:
                continue
            fac += 1
            ok = (x[r["source_id"]], x[r["target_id"]]) not in A.VIOLATED[ty]
            sup += ok
            con += not ok
    M["alGoldRels"] = thousands(rel)
    M["alGoldFactor"] = thousands(fac)
    M["alGoldSup"] = thousands(sup)
    M["alGoldCon"] = thousands(con)
    nf = [sum(not a["factual"] for a in it["atoms"]) for it in items.values()]
    nc = [len(it["atoms"]) for it in items.values()]
    M["alClaimsMin"], M["alClaimsMax"] = min(nc), max(nc)
    M["alFalseMin"], M["alFalseMax"] = min(nf), max(nf)


def relabel_stats(items, M):
    # The alternative relabel alone: its output is the pre-repair release (the 2026-11-28 label
    # and stance repair is counted separately, by repair_stats).
    pre = os.path.join(DATA, "superseded", "items.pre-repair.jsonl")
    if os.path.exists(pre):
        items = {x["id"]: x for x in jl(pre)}
    rl = json.load(open(os.path.join(DATA, "alt_relabel.json")))["families"]
    how = Counter(v["how"] for v in rl.values())
    M["alRelabelFams"] = len(rl)
    M["alRelabelUnanimous"] = how["unanimous"]
    M["alRelabelNoDissent"] = how["unanimous"] + how["agreed"]
    M["alRelabelManual"] = how["manual"]
    old = {x["id"]: x for x in jl(os.path.join(DATA, "superseded", "items.pre-alt-fix.jsonl"))}
    tot = chg = 0
    kinds = Counter()
    for iid, it in items.items():
        fam = iid.split("-")[-2]
        if fam not in rl:
            continue
        xn = {a["id"]: int(a["factual"]) for a in it["atoms"]}
        xo = {a["id"]: int(a["factual"]) for a in old[iid]["atoms"]}
        for r in it["relations"]:
            ty = r["level1_coupling"]
            if ty not in A.VIOLATED:
                continue
            tot += 1
            sn = (xn[r["source_id"]], xn[r["target_id"]]) not in A.VIOLATED[ty]
            so = (xo[r["source_id"]], xo[r["target_id"]]) not in A.VIOLATED[ty]
            if sn != so:
                chg += 1
                kinds[("exc" if ty == "exclusive" else "other", sn)] += 1
    M["alRelabelSigns"] = chg
    M["alRelabelSignsTotal"] = thousands(tot)
    M["alRelabelExc"] = kinds[("exc", True)]
    M["alRelabelSameWay"] = kinds[("other", True)]
    M["alRelabelToConflict"] = kinds[("other", False)] + kinds[("exc", False)]
    assert kinds[("exc", False)] == 0


def repair_stats(items, M):
    """The 2026-11-28 label and stance repair (LoCoBench review): counts from its logs."""
    lr = json.load(open(os.path.join(DATA, "label_repairs.json")))
    ch = lr["changes"]
    M["alRepLabels"] = len(ch)
    M["alRepLabelFams"] = len({c["family"] for c in ch})
    M["alRepTrueFalse"] = sum(c["old"] and not c["new"] for c in ch)
    M["alRepFalseTrue"] = sum(c["new"] and not c["old"] for c in ch)
    M["alRepAttrRels"] = len(lr["relations"])
    M["alRepAttrFams"] = len({r.get("family") or r.get("family_id") for r in lr["relations"]})
    M["alRepAttrInst"] = lr["relation_instances"]
    ent, ret = set(), set()
    n_ent = n_ret = 0
    for iid, it in items.items():
        fam = iid.split("-")[-2]
        for a in it["atoms"]:
            if a.get("stance") == "entertained":
                ent.add((fam, a["text"]))
                n_ent += 1
            elif a.get("stance") == "retracted":
                ret.add((fam, a["text"]))
                n_ret += 1
    M["alRepEntInst"] = thousands(n_ent)
    M["alRepRetInst"] = thousands(n_ret)
    M["alRepEntClaims"] = len(ent)
    M["alRepRetClaims"] = len(ret)
    M["alRepEntFams"] = len({f for f, _ in ent})
    M["alRepRetFams"] = len({f for f, _ in ret})


def gold_steps(items, ladders, gold, M):
    """Smallest neighbouring-rung step in Lambda on the corrected gold graphs, and the increases
    that gold LCS does not resolve (rise <= tau on the LCS scale)."""
    smallest = math.inf
    unres = []
    for lad in ladders:
        if lad["type"] not in E.INCREASE:
            continue
        s = [gold[i] for i in lad["item_ids"]]
        for i, j in ((0, 1), (1, 2)):
            smallest = min(smallest, s[j]["lambda"] - s[i]["lambda"])
        for i, j in itertools.combinations(range(3), 2):
            if s[j]["lcs"] - s[i]["lcs"] <= E.TOL:
                unres.append((s[i]["lcs"], s[j]["lcs"], s[j]["lambda"] - s[i]["lambda"]))
    M["alGoldMinStep"] = f"{smallest:.2f}"
    M["alGoldUnres"] = len(unres)
    low = [u for u in unres if u[1] < 0.5]
    high = [u for u in unres if u[0] >= 0.5]
    assert len(low) + len(high) == len(unres)
    M["alGoldUnresLow"] = len(low)
    M["alGoldUnresHigh"] = len(high)
    M["alGoldUnresLcsLo"] = f"{math.ceil(100 * max(u[1] for u in low)) / 100:.2f}" if low else "---"
    M["alGoldUnresLcsHi"] = f"{math.floor(100 * min(u[0] for u in high)) / 100:.2f}" if high else "---"
    steps = [u[2] for u in unres]
    M["alGoldUnresStepMin"] = f"{min(steps):.2f}"
    M["alGoldUnresStepMax"] = f"{max(steps):.2f}"
    return unres


def pinned(items, ladders, M):
    """The pairwise arms' increase pair with the largest step in Lambda that an absolute tolerance
    of 1e-9 on LCS would turn into a tie (the relative rule counts it as a rise)."""
    best = None
    near_ties = []
    for arm in ("pair_gptoss", "pair_llama"):
        mined = E.mined_relations(arm)
        cache = {}

        def sc(i):
            if i not in cache:
                cache[i] = E.score_item(items[i], mined[i])
            return cache[i]
        for lad in ladders:
            if lad["type"] not in E.INCREASE or any(i not in mined for i in lad["item_ids"]):
                continue
            for i, j in itertools.combinations(range(3), 2):
                a, b = sc(lad["item_ids"][i]), sc(lad["item_ids"][j])
                d = b["lcs"] - a["lcs"]
                # a pair ordered as declared on which LCS rises only below the relative tie
                if (0 < d <= E.REL_TIE * max(a["lcs"], b["lcs"])
                        and A.dominates(b["graph"], a["graph"], b["xv"]) == "strict"):
                    near_ties.append((arm, lad["ladder_id"], d / max(a["lcs"], b["lcs"])))
                if 0 < d <= ABS_TIE and d > E.REL_TIE * max(a["lcs"], b["lcs"]):
                    step = b["lambda"] - a["lambda"]
                    if best is None or step > best[0]:
                        best = (step, a["lcs"], d, arm, lad["ladder_id"], (i, j))
    step, lo, d, arm, lad, pr = best
    print("pinned example:", best)
    print("ordered pairs that rise below the tie tolerance:", near_ties)
    M["alDomNearTies"] = len(near_ties)
    M["alDomNearTieRel"] = f"\\ensuremath{{{sci(max(r for *_x, r in near_ties))}}}" if near_ties else "---"
    M["alPinArm"] = {"pair_gptoss": "gpt-oss-120b", "pair_llama": "Llama-3.3-70B"}[arm]
    M["alPinLcsLow"] = f"\\ensuremath{{{sci(lo)}}}"
    M["alPinStep"] = f"{step:.0f}"
    M["alPinFactor"] = f"\\ensuremath{{{sci(math.exp(step))}}}"
    M["alPinDelta"] = f"\\ensuremath{{{sci(d)}}}"


def half_credit(ev, M):
    for arm, at in ARMS.items():
        for key, kt in SCORES.items():
            P = [r for r in ev["pairs"][arm][key] if r["type"] in E.INCREASE]
            h = 100 * np.mean([1.0 if r["ok"] else (0.5 if r["tie"] else 0.0) for r in P])
            s = 100 * np.mean([float(r["ok"]) for r in P])
            M[f"alHalf{at}{kt}"] = f"{h:.0f}"
            M[f"alHalf{at}{kt}One"] = f"{h:.1f}"
            M[f"alStrict{at}{kt}One"] = f"{s:.1f}"


def example(items, ladders, gold, M):
    lad = next(l for l in ladders if l["ladder_id"] == EXAMPLE)
    mined = E.mined_relations("graph_gpt6")
    names = ("A", "B", "C")
    for k, i in enumerate(lad["item_ids"]):
        g = gold[i] if i in gold else E.score_item(items[i], E.gold_relations(items[i]))
        m = E.score_item(items[i], mined[i])
        M[f"alExLinGold{names[k]}"] = f"{g['lin']:.2f}"
        M[f"alExLinGpt{names[k]}"] = f"{m['lin']:.2f}"
        M[f"alExPrec{names[k]}"] = f"{E.precision_score(items[i]):.3f}"


def counts(items, ladders, M):
    fams = {l["family_id"]: l["type"] for l in ladders if l["type"] in E.INCREASE}
    M["alIncFamilies"] = len(fams)
    per_type = {t: 3 * sum(l["type"] == t for l in ladders) for t in E.INCREASE}
    assert len(set(per_type.values())) == 1
    M["alPairsPerType"] = per_type["CONFLICT"]
    M["alChainFamilies"] = sum(t == "CHAIN" for t in fams.values())
    ns = jl(NONSEQ)
    M["alNsBuilt"] = sum(x["expected"]["check"] == "nonseq" for x in ns)
    M["alNvBuilt"] = sum(x["expected"]["check"] == "valid" for x in ns)
    # The premise-doubt edit needs a true premise and two further true claims, no pair of the
    # three joined by a gold relation (scripts/arr_z_stress.py); the other graphs are excluded.
    M["alZsItems"] = thousands(len(items))
    found = 0
    for it in items.values():
        atoms = sorted(it["atoms"], key=lambda a: a["pos"])
        x = [1 if a["factual"] else 0 for a in atoms]
        touched = {frozenset((E._idx(r["source"]), E._idx(r["target"]))) for r in E.gold_relations(it)}
        T = [i for i in range(len(atoms)) if x[i] == 1]
        for s_ in T:
            others = [u for u in T if u != s_ and frozenset((s_, u)) not in touched]
            if len(others) >= 2 and frozenset(others[:2]) not in touched:
                found += 1
                break
    M["alZsDoubtN"] = thousands(found)
    M["alZsDoubtExcluded"] = thousands(len(items) - found)


def same_graphs(ladders, ev, M):
    """Invariance pairs on which a graph-level miner returned the identical consensus graph for
    both rungs, and the pairs on which LCS ties although the graphs differ."""
    for arm, tag in (("graph_gpt6", "Gpt"), ("graph_gptoss", "Oss")):
        mined = E.mined_relations(arm)
        tie = {(r["ladder"], tuple(r["pair"])): r["ok"] for r in ev["pairs"][arm]["lambda"]
               if r["type"] in E.INVARIANCE}

        def canon(i):
            return sorted((r["source"], r["target"], r["type"], round(float(r["probability"]), 9))
                          for r in mined[i])
        same = tie_other = 0
        for lad in ladders:
            if lad["type"] not in E.INVARIANCE:
                continue
            for i, j in itertools.combinations(range(3), 2):
                a, b = lad["item_ids"][i], lad["item_ids"][j]
                if a not in mined or b not in mined:
                    continue
                eq = canon(a) == canon(b)
                same += eq
                tie_other += (not eq) and tie[(lad["ladder_id"], (i, j))]
        M[f"al{tag}SameGraph"] = same
        M[f"al{tag}TieOtherGraph"] = tie_other


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default=None)
    args = ap.parse_args()
    E.DATA, E.ROOT = DATA, ROOT
    items, _fams, ladders = E.load()
    ev = json.load(open(EVAL))
    M = {}
    data_stats(items, M)
    relabel_stats(items, M)
    repair_stats(items, M)
    inc_items = {i for l in ladders if l["type"] in E.INCREASE for i in l["item_ids"]}
    gold = {i: E.score_item(items[i], E.gold_relations(items[i])) for i in sorted(inc_items)}
    unres = gold_steps(items, ladders, gold, M)
    print("unresolved gold increases:", [(round(a, 4), round(b, 4), round(s, 3)) for a, b, s in unres])
    pinned(items, ladders, M)
    half_credit(ev, M)
    example(items, ladders, gold, M)
    counts(items, ladders, M)
    same_graphs(ladders, ev, M)
    for k, v in M.items():
        print(f"{k:28s} {v}")
    if args.macros:
        L = ["% Generated by scripts/arr_appendix_loco.py -- do not edit by hand."]
        L += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
        open(args.macros, "w").write("\n".join(L) + "\n")
        print(f"wrote {args.macros}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
