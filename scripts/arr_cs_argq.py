"""CS = exp(Lambda_inf) on the argument-quality (Webis) and fallacy (Touché) checks of the coherence paper.

No model calls. ``scripts/arg_lcs.py score`` wrote LCS and clause evidence (results/ext/*/eval.json);
this adds the third family member, CS, read at the same committed worlds (all-true and verdict) from
the same saved graphs, with the same measures and the same bootstrap draws (the draws are built from
SEED exactly as arg_lcs.py builds them, so every scorer is resampled alike; no existing interval is
recomputed or changed). As a check on the pairing, LCS and clause evidence are recomputed beside CS
and must reproduce eval.json exactly.

On Touché it also writes, for CS and clause evidence (whose AUC is that of CES = sigma(Lambda_0)),
the verdict-world AUC difference from factual precision that arg_lcs.py writes for LCS
(diff_lcs_precision, recomputed here as a check).

Writes results/ext/webis_w4/eval_cs.json and results/ext/touche_tall/eval_cs.json, shaped like
eval.json; scripts/arg_paper.py merges them into its tables and macros.

    .venv/bin/python scripts/arr_cs_argq.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arg_lcs as G  # noqa: E402
from arr_review9_natural import cs as cs_inf  # noqa: E402
from fact_reasoner.exteval.exact import VIOLATED  # noqa: E402

ARMS = ("graph_gpt6", "graph_deepseek")
RUNS = (("webis", "w4"), ("touche", "tall"))
CHECK = ("lcs_asserted", "lcs_verdict", "lin_asserted", "lin_verdict")
NEW = ("cs_asserted", "cs_verdict")
NEW_DIFF = ("diff_cs_precision", "diff_lin_precision")  # Touché: CS and CES (Lambda_0 ranks) - precision


def rows_with_cs(ds, tag, arm):
    """arg_lcs.score_rows plus CS at the asserted and verdict worlds (same relations, same worlds)."""
    rows = G.score_rows(ds, tag, arm)
    data, root = G.paths(ds, tag)
    recs = {}
    for path in sorted(glob.glob(os.path.join(root, "arms", arm, "records", "*.json"))):
        rec = json.load(open(path))
        recs[rec["item_id"]] = rec
    verdicts = defaultdict(dict)
    for r in G.jsonl(os.path.join(data, "verdicts.jsonl")):
        verdicts[r["item_id"]][r["atom_id"]] = r["majority"]
    for row in rows:
        rec, n = recs[row["id"]], row["claims"]
        rels = [(int(x["source"][1:]), int(x["target"][1:]), x["type"], float(x["probability"]))
                for x in rec.get("relations") or [] if x["type"] in VIOLATED]
        lab = [verdicts.get(row["id"], {}).get(f"a{k}") for k in range(n)]
        X = {"asserted": [1] * n, "verdict": [0 if l == "false" else 1 for l in lab]}
        for w, x in X.items():
            row[w]["cs"] = cs_inf(n, rels, x)
    return rows


def scorers():
    out = {f"lcs_{w}": (lambda w: lambda r: r[w]["lcs"])(w) for w in ("asserted", "verdict")}
    out.update({f"lin_{w}": (lambda w: lambda r: r[w]["lin"])(w) for w in ("asserted", "verdict")})
    out.update({f"cs_{w}": (lambda w: lambda r: r[w]["cs"])(w) for w in ("asserted", "verdict")})
    return out


def webis(rows):
    """As arg_lcs.analyze_webis (all arguments): pair accuracy, length-matched accuracy, partial rho."""
    by_key = {r["id"].split("-", 1)[1]: r for r in rows}
    P = []
    for a, b, c in G.webis_pairs("logical"):
        if a in by_key and b in by_key and c in ("A", "B"):
            P.append((by_key[a], by_key[b]) if c == "A" else (by_key[b], by_key[a]))
    matched = [p for p in P if abs(math.log(p[0]["words"] / p[1]["words"])) < 0.2]
    rng = random.Random(G.SEED)
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["family_id"]].append(r["id"])
    draws = [Counter(rng.choice(ids) for ids in by_t.values() for _ in ids) for _ in range(G.BOOT)]
    wts = lambda Q, c: [c[a["id"]] * c[b["id"]] for a, b in Q]  # noqa: E731
    out = {}
    for name, f in scorers().items():
        res = {"acc": G.pair_acc(P, f), "acc_matched": G.pair_acc(matched, f),
               "partial": G.topic_partial(rows, f, "logical")}
        bs = defaultdict(list)
        for c in draws:
            bs["acc"].append(G.pair_acc(P, f, wts(P, c)))
            bs["acc_matched"].append(G.pair_acc(matched, f, wts(matched, c)))
            bs["partial"].append(G.topic_partial([r for r in rows for _ in range(c[r["id"]])], f, "logical"))
        for k, v in bs.items():
            res[f"{k}_ci"] = G._pct(v)
        out[name] = res
    return {"all": {"scorers": out}}


def touche(rows):
    """As arg_lcs.analyze_touche: within-type AUC by fallacy group, bootstrap within type and label."""
    rng = random.Random(G.SEED)
    cells = defaultdict(list)
    for k, r in enumerate(rows):
        cells[(r["stratum"], r["fallacy"])].append(k)
    draws = []
    for _ in range(G.BOOT):
        c = Counter(rng.choice(ks) for ks in cells.values() for _ in ks)
        draws.append([c[k] for k in range(len(rows))])
    key = lambda r: r["stratum"]  # noqa: E731
    out = {}
    for g, types in list(G.GROUPS.items()) + [("all", G.TYPES)]:
        idx = [k for k, r in enumerate(rows) if r["stratum"] in types]
        R = [rows[k] for k in idx]
        out[g] = {name: {"auc": G.strat_auc(R, f, key),
                         "auc_ci": G._pct([G.strat_auc(R, f, key, [d[k] for k in idx]) for d in draws])}
                  for name, f in scorers().items()}
        # Each member at the verdict world against claim truth alone, as arg_lcs's diff_lcs_precision.
        prec = lambda r: r["precision"]  # noqa: E731
        for m in ("lcs", "lin", "cs"):
            f = scorers()[f"{m}_verdict"]
            dif = lambda w=None, f=f: G.strat_auc(R, f, key, w) - G.strat_auc(R, prec, key, w)  # noqa: E731
            out[g][f"diff_{m}_precision"] = {"value": dif(), "ci": G._pct([dif([d[k] for k in idx]) for d in draws])}
    return {"groups": out}


def main() -> int:
    for ds, tag in RUNS:
        _, root = G.paths(ds, tag)
        ref = json.load(open(os.path.join(root, "eval.json")))
        res = {}
        for arm in ARMS:
            rows = rows_with_cs(ds, tag, arm)
            R = webis(rows) if ds == "webis" else touche(rows)
            # Pairing check: LCS and clause evidence must match eval.json to the last bit.
            if ds == "webis":
                for name in CHECK:
                    for k, v in R["all"]["scorers"][name].items():
                        e = ref[arm]["all"]["scorers"][name].get(k)
                        if e is not None:
                            assert list(v) == list(e) if isinstance(v, tuple) else v == e, (arm, name, k, v, e)
                res[arm] = {"all": {"scorers": {k: R["all"]["scorers"][k] for k in NEW}}}
            else:
                for g, S in R["groups"].items():
                    for name in CHECK:
                        e = ref[arm]["groups"][g][name]
                        assert S[name]["auc"] == e["auc"], (arm, g, name)
                        if "auc_ci" in e:
                            assert list(S[name]["auc_ci"]) == list(e["auc_ci"]), (arm, g, name)
                    e, d = ref[arm]["groups"][g]["diff_lcs_precision"], S["diff_lcs_precision"]
                    assert d["value"] == e["value"] and list(d["ci"]) == list(e["ci"]), (arm, g, "diff")
                res[arm] = {"groups": {g: {k: S[k] for k in NEW + NEW_DIFF} for g, S in R["groups"].items()}}
            ties = sum(r["asserted"]["cs"] == 1.0 for r in rows)
            print(f"{ds} {arm}: {len(rows)} items, CS = 1 at the all-true world on {ties}; LCS/Lcl reproduced")
        path = os.path.join(root, "eval_cs.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
