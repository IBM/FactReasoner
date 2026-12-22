"""SIGN-ladder diagnostics behind the cue explanation of App. F.1 (Figure fig:cues).

Reads the saved GPT-6 and gpt-oss graphs of the reference evaluation; no model calls.

1. Slot detection: does the mined graph carry exactly the gold relation on the SIGN slot pair
   (derivation, none, refutation) at each rung?
2. Misses: for SIGN pairs that fail to rise, split by the cue cells of locobench_reference, is the
   failure due to the slot pair (scored alone) or to relations elsewhere in the graph?
3. Churn: mean number of relations outside the slot pair that differ between the two versions,
   by step and cue cell, with CONTROL ladders (one entailment reworded) as a noise reference.

    .venv/bin/python scripts/locobench_sign_diagnostics.py
"""
from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "src")]

import arr_slot3_eval as E  # noqa: E402
import locobench_reference as R  # noqa: E402

MINERS = {"GPT-6": ("graph_gpt6", "lcsgpt"), "gpt-oss": ("graph_gptoss", "lcsoss")}
STEPS = ((0, 1), (0, 2), (1, 2))
CUES = (("markers", "f", "marker count falls"), ("length", "r", "higher version longer"))


def up(r):
    return frozenset((r["source"], r["target"]))


def edges(rels, skip=None):
    return {(up(r), r["type"]) for r in rels if up(r) != skip}


def decide(a, b):
    if abs(b - a) <= E._thr(a, b, E.REL_TIE, True):
        return "t"
    return "r" if b > a else "f"


def main():
    res = R.compute()
    S, items, ladders = res["S"], res["items"], res["ladders"]
    mined = {m: E.mined_relations(arm) for m, (arm, _k) in MINERS.items()}
    lcs = lambda iid, rels: E.score_item(items[iid], rels)["lcs"]  # noqa: E731

    sign = []
    for lad in (l for l in ladders if l["type"] == "SIGN"):
        g = [{up(r): r["type"] for r in E.gold_relations(items[i])} for i in lad["item_ids"]]
        diff = (set(g[0].items()) ^ set(g[1].items())) | (set(g[1].items()) ^ set(g[2].items()))
        pairs = {p for p, _t in diff}
        assert len(pairs) == 1, lad["ladder_id"]
        p = next(iter(pairs))
        sign.append((lad, p, [gi.get(p) for gi in g]))

    print("1. Slot relation detected exactly (derivation / none / refutation)")
    for m in MINERS:
        cells = []
        for rung in range(3):
            got = [sorted({r["type"] for r in mined[m][lad["item_ids"][rung]] if up(r) == p})
                   == ([gold[rung]] if gold[rung] else [])
                   for lad, p, gold in sign if lad["item_ids"][rung] in mined[m]]
            cells.append(f"{sum(got)}/{len(got)}")
        print(f"  {m:8s} " + "  ".join(cells))

    print("\n2. Missed SIGN pairs: (slot change alone, rest of graph) outcomes")
    churn = defaultdict(list)
    for m, (_arm, key) in MINERS.items():
        miss = {c: Counter() for c in ("a", "b")}
        for lad, p, _gold in sign:
            for i, j in STEPS:
                k = (lad["ladder_id"], i, j)
                ii, jj = lad["item_ids"][i], lad["item_ids"][j]
                mi, mj = mined[m].get(ii), mined[m].get(jj)
                if mi is None or mj is None:
                    continue
                n_changed = len(edges(mi, p) ^ edges(mj, p))
                for cue, cell_a, _l in CUES:
                    c = "a" if S[cue].get(k) == cell_a else "b"
                    churn[(m, cue, (i, j), c)].append((n_changed, S[key].get(k) == "r"))
                if S[key].get(k) != "r":
                    hyb = [r for r in mi if up(r) != p] + [r for r in mj if up(r) == p]
                    c = "a" if S["markers"].get(k) == "f" else "b"
                    miss[c][(decide(lcs(ii, mi), lcs(jj, hyb)),
                             decide(lcs(jj, hyb), lcs(jj, mj)))] += 1
        for c, lab in (("a", "marker count falls"), ("b", "otherwise")):
            print(f"  {m:8s} {lab:20s} misses {sum(miss[c].values()):3d}: {dict(miss[c])}")

    print("\n3. Relations outside the slot pair that change: mean [rise %] (n)")
    for m in MINERS:
        for cue, _a, lab in CUES:
            for st in STEPS:
                out = []
                for c in "ab":
                    v = churn.get((m, cue, st, c), [])
                    out.append(f"{c}: {np.mean([x for x, _ in v]):.2f} "
                               f"[{100 * np.mean([y for _, y in v]):.0f}%] (n={len(v)})"
                               if v else f"{c}: -")
                print(f"  {m:8s} {lab:22s} step {st}: " + "   ".join(out))
        ch = [len(edges(mined[m][lad["item_ids"][i]]) ^ edges(mined[m][lad["item_ids"][j]]))
              for lad in ladders if lad["type"] == "CONTROL" for i, j in STEPS
              if lad["item_ids"][i] in mined[m] and lad["item_ids"][j] in mined[m]]
        print(f"  {m:8s} CONTROL pairs: mean {np.mean(ch):.2f} changed relations, "
              f"{100 * np.mean([c > 0 for c in ch]):.1f}% with any change")


if __name__ == "__main__":
    main()
