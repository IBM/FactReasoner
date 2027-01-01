"""Analysis of the coherence paper's human study (design v2), fixed before annotation.

Design: ``docs/arr2027/coherence/HUMAN_STUDY.md``, section 9.6. Reads the answer key
(``artifacts/coherence_study/key.json``, checked against ``docs/arr2027/coherence/study/key.sha256``,
a digest of the key without ``annotator_status``) and the Label Studio JSON exports
``<exports>/annotator_<k>/{blockA0,blockA,blockB1,blockB2}.json``.

``judge``     The comparison judges: the pairwise GPT-6 judge with verdicts on every Block A0 and
              Block A pair (both orders), and the absolute verdict-aware judge (3 runs) on the
              Block B answers. G-Eval on ExpertQA is run by ``scripts/run_expertqa_geval.sh``.
``simulate``  Synthetic exports (annotators who follow LCS on the gold graph with noise), to test
              this script end to end before the real data exist. Never used for results.
``analyze``   Blocks A0 and A, per type: preference shares, the item-level majority, sign tests
              (H1-H5, Holm across the five confirmatory types), pooled judgments with an
              item-cluster bootstrap, Krippendorff's alpha (nominal), and the agreement of each
              method with the human majority (ties count as half): LCS, the clause evidence
              (S_KL), the signed sum on gold and GPT-6 graphs, stance-aware factual precision, the
              pairwise verdict judge, G-Eval if run. A0 vs A on the shared types. Results per
              annotator status group, and the primary analysis on non-authors only when there are
              at least 3. Block B: Spearman correlations of the mean logical-coherence rating with
              LCS, S_KL (verdict world), LCS (asserted world), the signed sum, relation count,
              expert precision, G-Eval, the verdict-aware judge and length, under both
              conventions for unsure claims; incremental validity (partial rho after precision and
              length, and after organization too); discriminant validity (rho with the logical
              rating minus rho with the organization rating, paired bootstrap); alpha (ordinal).
              Block B2: relation precision, type accuracy, distractor rate, sign agreement.

    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/coherence_study_analyze.py judge
    .venv/bin/python scripts/coherence_study_analyze.py simulate --out /tmp/coh_sim
    .venv/bin/python scripts/coherence_study_analyze.py analyze \\
        --exports docs/arr2027/coherence/study/exports --macros docs/arr2027/coherence/numbers_human.tex
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import arr_coherence_eval as A  # noqa: E402
import asap_lcs as S  # noqa: E402
import coherence_study_build as B  # noqa: E402
import ext_eval as X  # noqa: E402

KEY = os.path.join(B.KEY_DIR, "key.json")
JUDGE_A = os.path.join(REPO, "results", "ext", "coh-blocka", "judge_pairwise_verdicts__gpt-6-sol.jsonl")
JUDGE_B = os.path.join(REPO, "results", "ext", "expertqa", "absolute_verdicts__gpt-6-sol.jsonl")
GEVAL = "judge_geval@gpt-6-sol"
BOOT, SEED = 2000, 20261129
BLOCKS = ("blockA0", "blockA", "blockB1", "blockB2")
HNAME = {"repetition": "H1", "premise": "H2", "padding": "H3", "sign_derive": "H4", "selfcon": "H5"}
KIND = {B.KIND_OPTIONS[0]: "support", B.KIND_OPTIONS[1]: "conflict", B.KIND_OPTIONS[2]: "neither"}
MINER_KIND = {"entailment": "support", "equivalence": "support", "contradiction": "conflict",
              "exclusive": "conflict", "co_necessity": "neither"}
SIDE = {o: s for opts in (B.PREFERENCE_OPTIONS, B.NAIVE_OPTIONS) for o, s in zip(opts, "A=B")}


ADDENDUM = os.path.join(B.KEY_DIR, "key_annotator5.json")
#: Valid reading per block (a screen whose required answer is missing does not count).
VALID = {"blockA0": "preference", "blockA": "preference", "blockB1": "rating", "blockB2": "asserted"}


def load_key():
    key = json.load(open(KEY))
    want = open(os.path.join(B.OUT, "key.sha256")).read().split()[0]
    if B.canonical_digest(key) != want:
        raise SystemExit(f"key {KEY} does not match docs/arr2027/coherence/study/key.sha256")
    key["registered"] = list(key["annotators"])
    if os.path.exists(ADDENDUM):  # deviation 16: annotator 5, an addendum to the frozen key
        add = json.load(open(ADDENDUM))
        add_want = open(os.path.join(B.OUT, "key_annotator5.sha256")).read().split()[0]
        if B.canonical_digest(add) != add_want or add["base_key_digest"] != want:
            raise SystemExit(f"{ADDENDUM} does not match key_annotator5.sha256 or the key")
        key["annotators"] = key["registered"] + add["annotators"]
        key["annotator_status"].update(add["annotator_status"])
        key["assignment"].update(add["assignment"])
    return key


# The headline analysis uses every annotator's readings, all five treated alike (as in the
# LoCoBench study, D16); False restores the rater set of deviation 16 (annotators 1-4, annotator 5
# only as a substitute).
PRIMARY_ALL = True


def registered_view(key, E, excluded):
    """The headline rater set: every annotator (``PRIMARY_ALL``), or, with ``PRIMARY_ALL`` off,
    deviation 16's primary rater set. Registered raters' readings are kept; an extra
    rater's reading of an item is kept only where the item has fewer valid readings from its
    registered, non-excluded raters than it was assigned (``annotators`` of the item, or
    ``b2_annotators`` for relation checks)."""
    reg = set(key["registered"])
    out = {a: {blk: dict(v) for blk, v in E[a].items()} for a in E}
    n_sub = Counter()
    if PRIMARY_ALL:
        return out, {}
    for x in E:
        if x in reg:
            continue
        for blk in BLOCKS:
            for tid in list(out[x][blk]):
                rec = key[blk].get(tid)
                if rec is None:
                    continue
                assigned = [a for a in rec["annotators"] if a in reg]
                have = sum(1 for a in assigned if a not in excluded and a in E
                           and VALID[blk] in E[a][blk].get(tid, {}))
                if have >= len(assigned):
                    del out[x][blk][tid]
                elif VALID[blk] in out[x][blk][tid]:
                    n_sub[blk] += 1
    return out, dict(n_sub)


def statuses(key, exports=None):
    """{annotator: status}. Synthetic exports carry their own (``simulated_status.json``)."""
    st = {int(a): s for a, s in key["annotator_status"].items()}
    sim = os.path.join(exports or "", "simulated_status.json")
    if exports and os.path.exists(sim):
        print(f"note: using the synthetic annotator status in {sim}", file=sys.stderr)
        st = {int(a): s for a, s in json.load(open(sim)).items()}
    return {a: s if s in B.STATUS_VALUES else "unrecorded" for a, s in st.items()}


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def alpha(units, metric="nominal"):
    """Krippendorff's alpha. ``units``: list of lists of values (one list per unit, the values
    of the raters who coded it). Units with fewer than two values are not pairable."""
    units = [u for u in units if len(u) >= 2]
    vals = sorted({v for u in units for v in u})
    if len(vals) < 2:
        return float("nan")
    ix = {v: k for k, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[ix[a], ix[b]] += 1 / (m - 1)
    nc = o.sum(1)
    n = nc.sum()
    if metric == "nominal":
        d = 1 - np.eye(len(vals))
    elif metric == "interval":
        v = np.array(vals, float)
        d = (v[:, None] - v[None, :]) ** 2
    else:  # ordinal
        d = np.zeros((len(vals), len(vals)))
        for a in range(len(vals)):
            for b in range(len(vals)):
                lo, hi = min(a, b), max(a, b)
                d[a, b] = (nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2) ** 2
    do = (o * d).sum() / n
    de = (np.outer(nc, nc) * d).sum() / (n * (n - 1))
    return float(1 - do / de) if de else float("nan")


def sign_p(k, n):
    """One-sided exact binomial P(X >= k | n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else float("nan")


def sign_p2(k, n):
    """Two-sided exact binomial test of k of n against 1/2."""
    return min(1.0, 2 * min(sign_p(k, n), sign_p(n - k, n))) if n else float("nan")


def holm(ps):
    """Holm-adjusted p-values for {name: p}."""
    items = sorted((p, k) for k, p in ps.items() if not math.isnan(p))
    out, run = {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * p))
        out[k] = run
    return out


def ci(vals):
    vals = sorted(v for v in vals if v is not None and not math.isnan(v))
    if not vals:
        return (float("nan"), float("nan"))
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


# ---------------------------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------------------------
def read_export(path):
    """Label Studio JSON export -> {task_id: {from_name: value, ...}} (last submitted annotation)."""
    out = {}
    if not os.path.exists(path):
        return out
    for t in json.load(open(path)):
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        res = {"lead_time": anns[-1].get("lead_time")}
        for r in anns[-1].get("result", []):
            v = r.get("value", {})
            if "choices" in v and v["choices"]:
                res[r["from_name"]] = v["choices"][0]
            elif "hypertextlabels" in v or "labels" in v:
                res.setdefault(r["from_name"], []).append(v.get("text", ""))
        out[t["data"]["task_id"]] = res
    return out


def read_all(exports, annotators):
    return {a: {blk: read_export(os.path.join(exports, f"annotator_{a}", f"{blk}.json"))
                for blk in BLOCKS} for a in annotators}


def side_to_version(pref, v):
    p = SIDE[pref]
    return v["A"] if p == "A" else v["B"] if p == "B" else "tie"


# ---------------------------------------------------------------------------------------------
# Automatic methods on Blocks A0 and A
# ---------------------------------------------------------------------------------------------
def mined_scores():
    """{mined item id: {"lcs", "lin", "wsum"}} on the GPT-6 graph mines, at the verdict world."""
    its = X.items("coh-blocka")
    recs, _ = X.records("coh-blocka", "graph_gpt6")
    out = {}
    for iid, it in its.items():
        if iid not in recs:
            continue
        n = it["num_atoms"]
        r = X.rels_of(recs[iid])
        x = [1 if a["factual"] else 0 for a in sorted(it["atoms"], key=lambda a: a["pos"])]
        out[iid] = {"lcs": X.lcs_at(n, r, x)[0], "lin": X.lin_sum(n, r, x),
                    "wsum": X.signed_sum(n, r, x)}
    return out


def judge_votes():
    """{task_id: net preference of the pairwise verdict judge for version A of the key (+1/-1/0)}."""
    votes = defaultdict(list)
    for r in X.jsonl(JUDGE_A) if os.path.exists(JUDGE_A) else []:
        if not r.get("ok"):
            continue
        tid, order = r["key"]
        first = "A" if order == "ab" else "B"
        v = 0 if r["choice"] == "=" else (1 if (r["choice"] == "A") == (first == "A") else -1)
        votes[tid].append(v)
    return {t: sum(v) for t, v in votes.items() if len(v) == 2}


def method_prefs(v, mined, jv, geval):
    """{method: version or "tie"} for one pair."""
    g, p = v["gold_scores"], {}
    for m, k in (("lcs_gold", "lcs_gold"), ("lin_gold", "lin_gold"), ("wsum_gold", "wsum_gold"),
                 ("precision", "precision")):
        p[m] = B.prefers(g["A"][k], g["B"][k], v["A"], v["B"])
    ma, mb = mined.get(v["mined_items"]["A"]), mined.get(v["mined_items"]["B"])
    if ma and mb:
        for m in ("lcs", "lin", "wsum"):
            p[f"{m}_mined"] = B.prefers(ma[m], mb[m], v["A"], v["B"])
    tid = v["_tid"]
    if tid in jv:
        p["judge"] = v["A"] if jv[tid] > 0 else v["B"] if jv[tid] < 0 else "tie"
    ga, gb = geval.get(v["mined_items"]["A"]), geval.get(v["mined_items"]["B"])
    if ga is not None and gb is not None:
        p["geval"] = B.prefers(ga, gb, v["A"], v["B"])
    return p


def agreement(method, human):
    """1 if they agree, 1/2 if exactly one of them is a tie, 0 if they pick opposite versions."""
    if method == human:
        return 1.0
    return 0.5 if "tie" in (method, human) else 0.0


# ---------------------------------------------------------------------------------------------
# simulate (tests only)
# ---------------------------------------------------------------------------------------------
def _pair_choice(v, rng, naive=False):
    g = v["gold_scores"]
    diff = g["A"]["lcs_gold"] - g["B"]["lcs_gold"]
    if v["type"] == "attention":
        z = (1 if v["A"] == "base" else -1) * 2 + rng.gauss(0, 0.5)
    else:
        z = (np.sign(diff) if abs(diff) > 1e-9 else 0) * (0.6 if naive else 1.0) + rng.gauss(0, 0.8)
    opts = B.NAIVE_OPTIONS if naive else B.PREFERENCE_OPTIONS
    return opts[0 if z > 0.5 else 2 if z < -0.5 else 1]


def cmd_simulate(args):
    key = load_key()
    rng = random.Random(1)
    os.makedirs(args.out, exist_ok=True)
    st = {str(a): ("non-author" if a <= 3 else "locobench-author") for a in key["annotators"]}
    json.dump(st, open(os.path.join(args.out, "simulated_status.json"), "w"))
    for a in key["annotators"]:
        d = os.path.join(args.out, f"annotator_{a}")
        os.makedirs(d, exist_ok=True)
        asg = key["assignment"][str(a)]
        out = defaultdict(list)
        for blk, fname, naive in (("blockA0", "blockA0_pairs.json", True),
                                  ("blockA", "blockA_pairs.json", False)):
            for tid in asg[fname]:
                pref = _pair_choice(key[blk][tid], rng, naive)
                out[blk].append({"data": {"task_id": tid}, "annotations": [{"result": [
                    {"from_name": "preference", "value": {"choices": [pref]}},
                    {"from_name": "confidence", "value": {"choices": ["2"]}}],
                    "lead_time": rng.uniform(25, 60)}]})
        for tid in asg["blockB1_ratings.json"]:
            v = key["blockB1"][tid]
            r = int(min(7, max(1, round(1 + 6 * v["lcs_v"] + rng.gauss(0, 1.2)))))
            o = int(min(7, max(1, round(5 - (v["words"] - 220) / 80 + rng.gauss(0, 1.2)))))
            out["blockB1"].append({"data": {"task_id": tid}, "annotations": [{"result": [
                {"from_name": "rating", "value": {"choices": [str(r)]}},
                {"from_name": "confidence", "value": {"choices": ["2"]}},
                {"from_name": "organization", "value": {"choices": [str(o)]}}],
                "lead_time": rng.uniform(60, 120)}]})
        for tid in asg["blockB2_relations.json"]:
            v = key["blockB2"][tid]
            yes = rng.random() < (0.15 if v["distractor"] else 0.7)
            res = [{"from_name": "asserted", "value": {"choices": ["Yes" if yes else "No"]}}]
            if yes:
                res.append({"from_name": "kind", "value": {"choices": [B.KIND_OPTIONS[0]]}})
            out["blockB2"].append({"data": {"task_id": tid},
                                   "annotations": [{"result": res, "lead_time": rng.uniform(20, 40)}]})
        for blk in BLOCKS:
            json.dump(out[blk], open(os.path.join(d, f"{blk}.json"), "w"))
    print(f"wrote synthetic exports to {args.out}")
    return 0


# ---------------------------------------------------------------------------------------------
# analyze: Blocks A0 and A
# ---------------------------------------------------------------------------------------------
def majority(vals):
    c = Counter(vals).most_common()
    if not c or (len(c) > 1 and c[0][1] == c[1][1]):
        return None
    return c[0][0]


def judgments(key, E, blk, who):
    jud = defaultdict(dict)  # tid -> annotator -> version
    for a in who:
        for tid, res in E[a][blk].items():
            if tid in key[blk] and "preference" in res:
                jud[tid][a] = side_to_version(res["preference"], key[blk][tid])
    return jud


def reference(key, typ):
    """(the version a type's statistics are oriented to, the test): the human hypothesis where
    there is one, else the version LCS prefers (H5 and the exploratory ff_derive: two-sided)."""
    t = key["types"][typ]
    h = t["human_predicts"]
    if h is None:
        return t["lcs_predicts"], "two-sided"
    if h.startswith("not:"):
        return h[4:], "not"
    return h, "tie" if h == "tie" else "one-sided"


def per_type(key, blk, jud, rng, extras=None, types=None):
    out = {}
    tids_all = [t for t in key[blk] if jud.get(t)]
    for typ in types or B.TYPE_NAMES:
        tids = sorted(t for t in tids_all if key[blk][t]["type"] == typ)
        if not tids:
            continue
        ref, test = reference(key, typ)
        other = {t: next((x for x in (key[blk][t]["A"], key[blk][t]["B"]) if x != ref), None)
                 for t in tids}
        maj = {t: majority(list(jud[t].values())) for t in tids}
        nj = sum(len(jud[t]) for t in tids)
        r = {"items": len(tids), "judgments": nj, "reference": ref, "test": test,
             "maj_ref": sum(maj[t] == ref for t in tids),
             "maj_other": sum(maj[t] is not None and maj[t] not in ("tie", ref) for t in tids),
             "maj_tie": sum(maj[t] == "tie" for t in tids),
             "maj_none": sum(maj[t] is None for t in tids),
             "share_ref": sum(v == ref for t in tids for v in jud[t].values()) / nj,
             "share_tie": sum(v == "tie" for t in tids for v in jud[t].values()) / nj}
        r["share_other"] = 1 - r["share_ref"] - r["share_tie"]
        n = r["maj_ref"] + r["maj_other"]
        if test == "one-sided":
            r["p"] = sign_p(r["maj_ref"], n)
            r["holds"] = r["p"] < 0.05
        elif test == "two-sided":
            r["p"] = sign_p2(r["maj_ref"], n)
            r["direction"] = (ref if r["maj_ref"] > r["maj_other"] else other[tids[0]]
                              if r["maj_other"] > r["maj_ref"] else "none")
        elif test == "not":  # H3: humans do not prefer the padded version on >= 50% of items
            k = len(tids) - r["maj_ref"] - r["maj_none"]
            m = len(tids) - r["maj_none"]
            r["share_items_not_ref"] = k / m if m else float("nan")
            r["p"] = sign_p(k, m)
            r["holds"] = r["share_items_not_ref"] >= 0.5
        else:  # "tie": "About equal" is predicted
            r["share_items_tie"] = r["maj_tie"] / len(tids)
        if test != "tie":
            def pooled(ts):
                return (sum(v == ref for t in ts for v in jud[t].values())
                        - sum(v == other[t] for t in ts for v in jud[t].values())) / max(
                    1, sum(len(jud[t]) for t in ts))
            r["pooled_diff"] = pooled(tids)
            r["pooled_ci"] = ci([pooled([rng.choice(tids) for _ in tids]) for _ in range(BOOT)])
        r["alpha"] = alpha([list(jud[t].values()) for t in tids])
        if extras and typ != "attention":
            # attention items check the annotators; a claim asserted and then denied is not a
            # relation between two claims, so the gold graphs cannot score them
            agree = defaultdict(list)
            for t in tids:
                if maj[t] is None:
                    continue
                v = dict(key[blk][t], _tid=t)
                for m, p in method_prefs(v, *extras).items():
                    agree[m].append(agreement(p, maj[t]))
            r["agree"] = {m: float(np.mean(x)) for m, x in agree.items() if x}
            r["agree_n"] = {m: len(x) for m, x in agree.items()}
        out[typ] = r
    return out


def attention_fails(key, E):
    fails = {}
    for a in E:
        f = n = 0
        for tid, res in E[a]["blockA"].items():
            v = key["blockA"].get(tid)
            if v and v["type"] == "attention" and "preference" in res:
                n += 1
                f += side_to_version(res["preference"], v) != "base"
        fails[a] = (f, n)
    return fails


def confirmatory(res):
    ps = {t: res[t]["p"] for t in B.CONFIRMATORY if t in res and "p" in res[t]}
    adj = holm(ps)
    return {HNAME[t]: {"type": t, "p": ps[t], "p_holm": adj.get(t, float("nan")),
                       **({"holds": res[t]["holds"]} if "holds" in res[t] else
                          {"direction": res[t].get("direction")})}
            for t in ps}


def a0_vs_a(key, ja0, ja, rng):
    """Per shared type: the share of judgments for the reference version in A0 and in A, and
    the difference, with an item bootstrap of each block."""
    out = {}
    for typ, _ in B.TYPES_A0:
        ref, _ = reference(key, typ)
        ta = [t for t in ja0 if key["blockA0"][t]["type"] == typ]
        tb = [t for t in ja if key["blockA"][t]["type"] == typ]
        if not ta or not tb:
            continue

        def share(J, ts):
            v = [x for t in ts for x in J[t].values()]
            return sum(x == ref for x in v) / max(1, len(v))
        d = share(ja0, ta) - share(ja, tb)
        boots = [share(ja0, [rng.choice(ta) for _ in ta]) - share(ja, [rng.choice(tb) for _ in tb])
                 for _ in range(BOOT)]
        out[typ] = {"reference": ref, "share_a0": share(ja0, ta), "share_a": share(ja, tb),
                    "diff": d, "diff_ci": ci(boots),
                    "maj_ref_a0": sum(majority(list(ja0[t].values())) == ref for t in ta) / len(ta),
                    "maj_ref_a": sum(majority(list(ja[t].values())) == ref for t in tb) / len(tb)}
    return out


def timing(E):
    """Median seconds per screen, per block and annotator (the timing pilot's check)."""
    out = {}
    for a, blocks in E.items():
        out[a] = {blk: float(np.median([r["lead_time"] for r in res.values() if r.get("lead_time")]))
                  for blk, res in blocks.items() if any(r.get("lead_time") for r in res.values())}
    return out


# ---------------------------------------------------------------------------------------------
# analyze: Block B
# ---------------------------------------------------------------------------------------------
B_PREDS = ["lcs_v", "lin_v", "lcs_a", "wsum", "n_rel", "precision", "geval", "judge", "words"]
B_PREDS_UT = ["lcs_v_ut", "lin_v_ut", "wsum_ut", "precision_ut"]


def block_b(key, E, who, rng):
    coh, org = defaultdict(dict), defaultdict(dict)
    for a in who:
        for tid, res in E[a]["blockB1"].items():
            if tid not in key["blockB1"]:
                continue
            if "rating" in res:
                coh[tid][a] = int(res["rating"])
            if "organization" in res:
                org[tid][a] = int(res["organization"])
    tids = sorted(t for t in coh if coh[t])
    if len(tids) < 5:
        return {}
    base = X.baselines("expertqa").get(GEVAL, {})
    absj = defaultdict(list)
    for r in X.jsonl(JUDGE_B) if os.path.exists(JUDGE_B) else []:
        if r.get("ok"):
            absj[r["key"][0]].append(r["rating"])
    rows = []
    for t in tids:
        v = key["blockB1"][t]
        row = {k: v[k] for k in B_PREDS + B_PREDS_UT if k in v}
        row.update(human=float(np.mean(list(coh[t].values()))),
                   org=float(np.mean(list(org[t].values()))) if org.get(t) else None,
                   geval=base.get(v["id"]),
                   judge=float(np.mean(absj[v["id"]])) if absj.get(v["id"]) else None)
        rows.append(row)
    out = {"answers": len(rows)}

    def stat(rs, p, ctrl=(), y="human"):
        rs = [r for r in rs if r.get(p) is not None and r.get(y) is not None
              and all(r.get(c) is not None for c in ctrl)]
        if len(rs) < 5:
            return float("nan")
        xs, ys = [r[p] for r in rs], [r[y] for r in rs]
        if ctrl:
            return S.partial_spearman(xs, ys, [[r[c] for r in rs] for c in ctrl])
        return S.spearman(xs, ys)

    boots = [[rng.choice(rows) for _ in rows] for _ in range(BOOT)]

    def put(name, fn):
        out[name] = fn(rows)
        out[name + "_ci"] = ci([fn(b) for b in boots])

    for p in B_PREDS + B_PREDS_UT:
        put(f"rho_{p}", lambda rs, p=p: stat(rs, p))
        if p != "words":
            put(f"rho_{p}_after_words", lambda rs, p=p: stat(rs, p, ("words",)))
        put(f"rho_org_{p}", lambda rs, p=p: stat(rs, p, y="org"))
    # incremental validity: after expert precision and length, then after organization too
    for p, prec in (("lcs_v", "precision"), ("lin_v", "precision"), ("lcs_v_ut", "precision_ut"),
                    ("lin_v_ut", "precision_ut")):
        put(f"inc_{p}", lambda rs, p=p, q=prec: stat(rs, p, (q, "words")))
        put(f"inc_org_{p}", lambda rs, p=p, q=prec: stat(rs, p, (q, "words", "org")))
    # discriminant validity: rho(LCS, logical) - rho(LCS, organization), paired bootstrap
    for p in ("lcs_v", "lin_v"):
        f = lambda rs, p=p: stat(rs, p) - stat(rs, p, y="org")  # noqa: E731
        put(f"disc_{p}", f)
        out[f"disc_{p}_p"] = float(np.mean([f(b) <= 0 for b in boots]))
    # exploratory: LCS vs the other scores, partial rho after precision and length
    for p in ("lin_v", "lcs_a", "wsum", "n_rel", "geval", "judge"):
        put(f"diff_{p}", lambda rs, p=p: stat(rs, "lcs_v", ("precision", "words"))
            - stat(rs, p, ("precision", "words")))
    out["alpha_coherence"] = alpha([list(coh[t].values()) for t in tids], "ordinal")
    out["alpha_organization"] = alpha([list(org[t].values()) for t in tids if org.get(t)], "ordinal")
    out["rho_coh_org"] = stat(rows, "org")
    return out


def block_b2(key, E, who):
    """Relation checks: precision of the miner's relations, type accuracy, distractor rate,
    and agreement of the miner's sign at the expert verdicts with the annotators' reading."""
    eq = X.items("expertqa")
    J = defaultdict(dict)
    for a in who:
        for tid, res in E[a]["blockB2"].items():
            if tid in key["blockB2"] and "asserted" in res:
                J[tid][a] = (res["asserted"], KIND.get(res.get("kind")))
    if not J:
        return {}
    mined = [t for t in J if not key["blockB2"][t]["distractor"]]
    dis = [t for t in J if key["blockB2"][t]["distractor"]]
    js = lambda ts: [j for t in ts for j in J[t].values()]  # noqa: E731
    out = {"mined_checks": len(mined), "distractor_checks": len(dis)}
    out["precision_yes"] = float(np.mean([j[0] == "Yes" for j in js(mined)]))
    out["precision_yes_partly"] = float(np.mean([j[0] in ("Yes", "Partly") for j in js(mined)]))
    out["distractor_yes_partly"] = (float(np.mean([j[0] in ("Yes", "Partly") for j in js(dis)]))
                                    if dis else float("nan"))
    typed = [(t, j) for t in mined for j in J[t].values() if j[0] in ("Yes", "Partly") and j[1]]
    out["type_correct"] = (float(np.mean([MINER_KIND[key["blockB2"][t]["miner"]] == j[1]
                                          for t, j in typed])) if typed else float("nan"))
    agree = []
    for t, j in typed:
        v = key["blockB2"][t]
        it = eq[v["answer"]]
        x = [1 if a["factual"] else 0 for a in sorted(it["atoms"], key=lambda a: a["pos"])]
        s, tt = int(v["x"][1:]), int(v["y"][1:])
        miner_sign = A.is_support((s, tt, v["miner"], 1.0), x)
        if j[1] == "neither":
            continue
        ty = {"support": "entailment" if v["miner"] == "entailment" else "equivalence",
              "conflict": "contradiction"}[j[1]]
        agree.append(miner_sign == A.is_support((s, tt, ty, 1.0), x))
    out["sign_agree"] = float(np.mean(agree)) if agree else float("nan")
    out["sign_n"] = len(agree)
    out["alpha_asserted"] = alpha([[j[0] for j in J[t].values()] for t in J])
    return out


# ---------------------------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------------------------
def analyze_blocks(key, E, who, rng, extras):
    ja0 = judgments(key, E, "blockA0", who)
    ja = judgments(key, E, "blockA", who)
    a = per_type(key, "blockA", ja, rng, extras)
    a0 = per_type(key, "blockA0", ja0, rng, extras, types=[t for t, _ in B.TYPES_A0])
    return {"blockA": a, "blockA_alpha": alpha([list(v.values()) for v in ja.values()]),
            "hypotheses": confirmatory(a), "blockA0": a0,
            "blockA0_alpha": alpha([list(v.values()) for v in ja0.values()]),
            "a0_vs_a": a0_vs_a(key, ja0, ja, rng)}


def cmd_analyze(args):
    key = load_key()
    ann = key["annotators"]
    E = read_all(args.exports, ann)
    st = statuses(key, args.exports)
    rng = random.Random(SEED)
    fails = attention_fails(key, E)
    excluded = {a for a, (f, n) in fails.items() if f > 2}
    who = [a for a in ann if a not in excluded]
    geval = X.baselines("coh-blocka").get(GEVAL, {})
    extras = (mined_scores(), judge_votes(), geval)
    # primary: the registered raters, annotator 5 only where a registered reading is missing
    Ep, n_sub = registered_view(key, E, excluded)
    res = {"attention_fails": fails, "excluded": sorted(excluded), "status": st,
           "substituted": n_sub,
           **analyze_blocks(key, Ep, who, rng, extras),
           "blockB": block_b(key, Ep, who, rng), "blockB2": block_b2(key, Ep, who),
           "timing_median_s": timing(E)}
    if set(ann) != set(key["registered"]):
        # secondary (deviation 16): every non-excluded rater, annotator 5 included
        r = analyze_blocks(key, E, who, rng, extras)
        res["all_raters"] = {"annotators": who, "hypotheses": r["hypotheses"],
                             "blockA_alpha": r["blockA_alpha"], "blockA0_alpha": r["blockA0_alpha"],
                             "blockB": block_b(key, E, who, rng), "blockB2": block_b2(key, E, who)}
    # per status group (shares and tests only), and the primary analysis on non-authors
    groups = defaultdict(list)
    for a in who:
        groups[st[a]].append(a)
    res["by_status"] = {g: {"annotators": m, "hypotheses": confirmatory(
        per_type(key, "blockA", judgments(key, E, "blockA", m), rng, types=B.CONFIRMATORY))}
        for g, m in groups.items()}
    if len(groups.get("non-author", [])) >= 3:
        na = groups["non-author"]
        r = analyze_blocks(key, E, na, rng, extras)
        res["non_authors"] = {"annotators": na, "hypotheses": r["hypotheses"],
                              "blockA": r["blockA"], "a0_vs_a": r["a0_vs_a"],
                              "blockB": block_b(key, E, na, rng)}
    print(json.dumps(res, indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
    if args.macros:
        write_macros(args.macros, res)
        print(f"wrote {args.macros}")
    return 0


def camel(s):
    return "".join(w[:1].upper() + w[1:] for w in str(s).replace("-", "_").split("_"))


NUM = {"H1": "HOne", "H2": "HTwo", "H3": "HThree", "H4": "HFour", "H5": "HFive"}


def fmt(v, pct=False, signed=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if pct:
        return f"{100 * v:.0f}"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def fmt_p(p):
    return "--" if p is None or math.isnan(p) else f"{p:.3f}" if p >= 1e-3 else "<0.001"


def write_macros(path, res):
    L = ["% Generated by scripts/coherence_study_analyze.py analyze -- do not edit by hand."]
    m = lambda k, v: L.append(f"\\newcommand{{\\hs{k}}}{{{v}}}")  # noqa: E731
    m("Excluded", len(res["excluded"]))
    m("AlphaA", fmt(res["blockA_alpha"]))
    m("AlphaNaive", fmt(res["blockA0_alpha"]))
    for pre, blk in (("", "blockA"), ("Naive", "blockA0")):
        for typ, r in res[blk].items():
            T = pre + camel(typ)
            for k in ("items", "maj_ref", "maj_other", "maj_tie", "maj_none"):
                m(f"{T}{camel(k)}", r[k])
            for k in ("share_ref", "share_tie", "share_other", "share_items_not_ref",
                      "share_items_tie"):
                if k in r:
                    m(f"{T}{camel(k)}", fmt(r[k], pct=True))
            m(f"{T}Alpha", fmt(r["alpha"]))
            if "p" in r:
                m(f"{T}P", fmt_p(r["p"]))
            if "pooled_diff" in r:
                m(f"{T}Pooled", fmt(r["pooled_diff"], signed=True))
                m(f"{T}PooledLo", fmt(r["pooled_ci"][0], signed=True))
                m(f"{T}PooledHi", fmt(r["pooled_ci"][1], signed=True))
            for meth, v in r.get("agree", {}).items():
                m(f"{T}Agree{camel(meth)}", fmt(v, pct=True))
    for h, r in res["hypotheses"].items():
        m(f"{NUM[h]}P", fmt_p(r["p"]))
        m(f"{NUM[h]}PHolm", fmt_p(r["p_holm"]))
        if "holds" in r:
            m(f"{NUM[h]}Holds", fmt(r["holds"]))
    for typ, r in res["a0_vs_a"].items():
        T = "NaiveVsA" + camel(typ)
        m(f"{T}ShareNaive", fmt(r["share_a0"], pct=True))
        m(f"{T}ShareA", fmt(r["share_a"], pct=True))
        m(f"{T}Diff", fmt(r["diff"], signed=True))
        m(f"{T}DiffLo", fmt(r["diff_ci"][0], signed=True))
        m(f"{T}DiffHi", fmt(r["diff_ci"][1], signed=True))
    for k, v in res["blockB"].items():
        if k.endswith("_ci"):
            m(f"B{camel(k[:-3])}Lo", fmt(v[0], signed=True))
            m(f"B{camel(k[:-3])}Hi", fmt(v[1], signed=True))
        elif k.endswith("_p"):
            m(f"B{camel(k)}", fmt_p(v))
        elif isinstance(v, float):
            m(f"B{camel(k)}", fmt(v, signed=not k.startswith("alpha")))
        else:
            m(f"B{camel(k)}", v)
    for k, v in res["blockB2"].items():
        pct = k.startswith(("precision", "distractor", "type", "sign_agree"))
        m(f"K{camel(k)}", fmt(v, pct=pct) if isinstance(v, float) else v)
    al = res.get("all_raters")
    if al:  # deviation 16: every rater, annotator 5 included
        m("AllAlphaA", fmt(al["blockA_alpha"]))
        for h, r in al["hypotheses"].items():
            m(f"All{NUM[h]}P", fmt_p(r["p"]))
            m(f"All{NUM[h]}PHolm", fmt_p(r["p_holm"]))
        if al.get("blockB"):
            m("AllBIncLcsV", fmt(al["blockB"]["inc_lcs_v"], signed=True))
    na = res.get("non_authors")
    m("NonAuthors", len(na["annotators"]) if na else 0)
    for h, r in (na or {}).get("hypotheses", {}).items():
        m(f"NonAuthor{NUM[h]}P", fmt_p(r["p"]))
        m(f"NonAuthor{NUM[h]}PHolm", fmt_p(r["p_holm"]))
    if na and na.get("blockB"):
        m("NonAuthorBIncLcsV", fmt(na["blockB"]["inc_lcs_v"], signed=True))
    # macro names must be unique
    names = [l.split("}")[0] for l in L[1:]]
    assert len(names) == len(set(names)), [n for n, c in Counter(names).items() if c > 1]
    open(path, "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------------------------
def cmd_judge(args):
    import run_fair_judges as F
    key = load_key()
    gen = F.make_generate(args.model)
    its = X.items("coh-blocka")
    jobs = []
    for blk in ("blockA0", "blockA"):
        for tid, v in sorted(key[blk].items()):
            a, b = its[v["mined_items"]["A"]], its[v["mined_items"]["B"]]
            for order in ("ab", "ba"):
                jobs.append({"key": [tid, order], "a": a, "b": b, "order": order})

    def worker(job):
        x, y = (job["a"], job["b"]) if job["order"] == "ab" else (job["b"], job["a"])
        text = gen(F.PAIRWISE_V.format(construct=F.CONSTRUCT, claims=F.claims_block(job["a"]),
                                       a=x["response"].strip(), b=y["response"].strip()))
        m = F._CHOICE.findall(text)
        return {"key": job["key"], "ok": bool(m), "choice": m[-1] if m else None,
                "tail": text[-300:]}

    F.run_jobs(jobs, JUDGE_A, worker, args.workers)
    eq = X.items("expertqa")
    jobs = [{"key": [v["id"], s], "iid": v["id"]} for v in key["blockB1"].values() for s in range(3)]

    def worker_b(job):
        it = eq[job["iid"]]
        text = gen(F.ABSOLUTE.format(construct=F.CONSTRUCT, claims=F.claims_block(it),
                                     response=it["response"].strip()))
        m = F._DIGIT.findall(text)
        r = int(m[-1]) if m and int(m[-1]) <= 5 else None
        return {"key": job["key"], "ok": r is not None, "rating": r, "tail": text[-300:]}

    F.run_jobs(jobs, JUDGE_B, worker_b, args.workers)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--model", default="gpt-6-sol")
    j.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("simulate")
    s.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--exports", default=os.path.join(B.OUT, "exports"))
    a.add_argument("--macros", default=None)
    args = ap.parse_args()
    return {"judge": cmd_judge, "simulate": cmd_simulate, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
