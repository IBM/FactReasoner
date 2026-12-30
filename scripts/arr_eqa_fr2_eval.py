"""Step 3 of docs/arr2027/coherence/FACTREASONER_EQA_PLAN_20261229.md: FR2 verdicts on ExpertQA.

No model calls. Inputs: the FR2 run on the unedited answers (results/ext/eqa-verdict/fr2/<model>/
fr2_orig.jsonl, from ``scripts/arr_eqa_fr2_run.py run``), and everything ``arr_optb_eqa_eval.py``
reads (the GPT-6 mined graphs, the GPT-6 verifier). That script is imported, not changed, so the
``rb`` macros stay as they are.

Worlds, all read on the unedited answer and applied to its dfalse/dtrue edits:
  ``fr2``           x_i = 1 iff FR2's posterior P(a_i true) > 0.5 (the assessor's "S");
  ``fr2_halftrue``  sensitivity: posterior >= 0.5 counts as true (atoms with no evidence stay 0.5);
  ``fr2_soft``      soft verdicts: every score is its exact expectation over x ~ prod Bernoulli(eta_i)
                    (enumerated on the same grid as the family scores);
  ``expert``, ``pipeline`` (GPT-6) recomputed on the same answers, for side-by-side numbers.

Predictions P5-P8 are evaluated as fixed in the plan, on the answers both verifiers cover.

    .venv/bin/python scripts/arr_eqa_fr2_eval.py --macros docs/arr2027/coherence/numbers_eqa_fr2.tex
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.special import expit

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_optb_eqa_eval as Q  # noqa: E402
from fact_reasoner.exteval import adapters as AD  # noqa: E402

A, F, E = Q.A, Q.F, Q.E
TAU, BOOT, SEED = Q.TAU, Q.BOOT, 20261229
PREFIX = "fq"
RAW = os.path.join(REPO, "data", "ext", "expertqa", "raw", "r2_compiled_anon.jsonl")
SCORES = ("cs", "lcs", "cl", "ccount")


def fr2_records(model):
    p = os.path.join(Q.ROOT, "fr2", model, "fr2_orig.jsonl")
    return {r["id"]: r for r in Q.jsonl(p)}


def eta_of(it, rec):
    atoms = sorted(it["atoms"], key=lambda a: a["pos"])
    return np.array([rec["p_true"][a["id"]] for a in atoms], float)


def soft_scores(n, g, eta):
    """E_eta of CS, LCS, clause evidence and the conflict count, exactly (Lambda_a = log Phi + K_a)."""
    X = A.World.grid(n)
    lp = F.log_phi(X, g)
    lpi = A.log_prior_mass(X, np.full(n, 0.5))
    w = np.exp(A.log_prior_mass(X, np.clip(eta, 1e-6, 1 - 1e-6)))
    w /= w.sum()
    k_inf = -lp.max() if g else 0.0
    k1 = -A.logsumexp(lpi + lp)
    k0 = -float((np.exp(lpi) * lp).sum())
    lam1 = lp + k1
    log_u0 = -n * math.log(2)
    log_u = np.minimum(log_u0 + lam1, -1e-15)

    def logit(a):
        return a - np.log(-np.expm1(a))

    lcs = 1.0 / (1.0 + np.exp(-(logit(log_u) - logit(min(log_u0, -1e-15)))))
    viol = np.zeros(X.shape[0])
    for s, t, ty, _p in g:
        viol += A.violated_mask(X, s, t, ty)
    # Clause evidence is reported as CES = sigma(Lambda_0) (Def. def:ces); like CS and LCS here, its
    # soft-verdict value is the exact expectation E_eta[CES] over the enumerated worlds.
    return {"cs": float(w @ np.exp(lp + k_inf)), "lcs": float(w @ lcs), "cl": float(w @ expit(lp + k0)),
            "ccount": -float(w @ viol)}


def outcome(d, sc):
    thr = TAU if sc in ("cs", "lcs", "cl") else 1e-12
    return 1 if d > thr else (-1 if d < -thr else 0)


def rate(v, rng):
    return Q.boot(v, rng)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemotron")
    ap.add_argument("--macros", default=None)
    args = ap.parse_args()
    items, recs, err, ver, _absj, _pair = Q.load()
    fr = fr2_records(args.model)
    rng = np.random.default_rng(SEED)
    orig = {it["expected"]["orig_item"]: it for it in items.values() if it["expected"]["check"] == "orig"}
    raw = {}
    for qi, line in enumerate(open(RAW)):
        if line.strip():
            for system, a in json.loads(line)["answers"].items():
                raw[(qi, system)] = a

    subsets = {"common": [k for k, o in orig.items() if o["id"] in fr and o["id"] in ver],
               "fr2all": [k for k, o in orig.items() if o["id"] in fr]}
    res = {"n_orig": len(orig), "n_fr2": len(fr), "n_common": len(subsets["common"]),
           "n_graph_records": len(recs), "graph_errors": err}

    def world_vectors(it, o):
        eta = eta_of(o, fr[o["id"]])
        out = {"fr2": (eta > 0.5).astype(int), "fr2_halftrue": (eta >= 0.5).astype(int)}
        qw = Q.worlds(it, ver)
        out["expert"] = qw["expert"]
        if "pipeline" in qw:
            out["pipeline"] = qw["pipeline"]
        return out, eta

    S = {}
    for key in subsets["fr2all"]:
        o = orig[key]
        for kind in ("orig", "dfalse", "dtrue"):
            iid = o["id"] if kind == "orig" else f"{kind}-{key}"
            if iid not in recs:
                continue
            it, g = items[iid], Q.tup(recs[iid]["relations"])
            xs, eta = world_vectors(it, o)
            S[iid] = {w: Q.scores(g, x, it["num_atoms"]) for w, x in xs.items()}
            S[iid]["fr2_soft"] = soft_scores(it["num_atoms"], g, eta)
            S[iid]["_g"] = g

    pairs = {}
    for sub, keys in subsets.items():
        rows = defaultdict(list)
        for key in keys:
            o = orig[key]
            if o["id"] not in S:
                continue
            for kind in ("dfalse", "dtrue"):
                eid = f"{kind}-{key}"
                if eid not in S:
                    continue
                ex = items[eid]["expected"]
                s, t = E._idx(ex["premise_atom"]), E._idx(ex["conclusion_atom"])
                fnd = Q.found(S[eid]["_g"], s, t) if kind == "dfalse" else None
                for w in S[eid]:
                    if w == "_g" or w not in S[o["id"]]:
                        continue
                    for sc in SCORES:
                        out = outcome(S[eid][w][sc] - S[o["id"]][w][sc], sc)
                        rows[(kind, w, sc, "all")].append(out)
                        if kind == "dfalse":
                            rows[(kind, w, sc, "found" if fnd else "missed")].append(out)
        pairs[sub] = {"|".join(k): {"n": len(v), "fall": rate([x < 0 for x in v], rng),
                                    "tie": rate([x == 0 for x in v], rng),
                                    "rise": rate([x > 0 for x in v], rng)} for k, v in rows.items()}
    res["pairs"] = pairs

    # ---------------------------------------------------------------- the verifier itself
    ver_stats = {}
    for sub, keys in subsets.items():
        c = defaultdict(list)
        for key in keys:
            o = orig[key]
            eta = eta_of(o, fr[o["id"]])
            hard = eta > 0.5
            labels = o["expected"]["labels"]
            xe = Q.worlds(o, ver)["expert"]
            v = ver.get(o["id"])
            c["uniform"] += [int(abs(e - 0.5) < 1e-9) for e in eta]
            c["acc"] += [int(h == bool(y)) for h, y in zip(hard, xe)]
            c["false_recall"] += [int(not h) for h, l in zip(hard, labels) if l in AD.EQA_FALSE]
            c["true_recall"] += [int(h) for h, y in zip(hard, xe) if y]
            if v:
                c["agree_gpt6"] += [int(h == (x == "TRUE")) for h, x in zip(hard, v["verdicts"])]
            # F: the conclusion inserted in the dfalse edit (an expert-incorrect claim)
            ex = items.get(f"dfalse-{key}", {}).get("expected")
            if ex:
                atoms = sorted(o["atoms"], key=lambda a: a["pos"])
                f = [a["id"] for a in atoms].index(ex["conclusion_atom"])
                cl = raw[(o["meta"]["question_index"], ex["system"])]["claims"][f]
                flag = int(not hard[f])
                c["F_flag"].append(flag)
                c["F_flag_uniform"].append(int(abs(eta[f] - 0.5) < 1e-9))
                revised = cl["revised_claim"].strip() != cl["claim_string"].strip()
                c["F_flag_revised" if revised else "F_flag_unrevised"].append(flag)
                c["F_flag_" + cl["correctness"].split()[0].lower()].append(flag)
                if v:
                    c["F_flag_gpt6"].append(int(v["verdicts"][f] != "TRUE"))
        ver_stats[sub] = {k: {"n": len(v), "mean": rate(v, rng)} for k, v in c.items()}
        # CS at FR2 (hard / soft) vs CS at expert verdicts on the unedited answers
        a, b, s_ = [], [], []
        for key in keys:
            oid = orig[key]["id"]
            if oid in S:
                a.append(S[oid]["expert"]["cs"])
                b.append(S[oid]["fr2"]["cs"])
                s_.append(S[oid]["fr2_soft"]["cs"])
        ver_stats[sub]["cs_spearman_expert_fr2"] = Q.spearman(a, b) if len(a) > 5 else float("nan")
        ver_stats[sub]["cs_spearman_expert_fr2soft"] = Q.spearman(a, s_) if len(a) > 5 else float("nan")
    res["verifier"] = ver_stats

    # ---------------------------------------------------------------- where the falls come from
    # The inserted relation forbids (T true, conclusion false) only, so CS can fall only in that
    # cell. Per world, on the common subset: the four (T, conclusion) cells, the CS falls in each,
    # and, for T true / conclusion false without a fall, how many already had CS below tau.
    bd = {}
    for kind in ("dfalse", "dtrue"):
        for w in ("expert", "pipeline", "fr2"):
            c = defaultdict(int)
            for key in subsets["common"]:
                o, eid = orig[key], f"{kind}-{key}"
                if eid not in S or o["id"] not in S:
                    continue
                it, ex = items[eid], items[eid]["expected"]
                s, t = E._idx(ex["premise_atom"]), E._idx(ex["conclusion_atom"])
                x = world_vectors(it, o)[0][w]
                before, after = S[o["id"]][w]["cs"], S[eid][w]["cs"]
                cell = ("Tt" if x[s] else "Tf") + ("Ct" if x[t] else "Cf")
                c[cell + "N"] += 1
                c[cell + "Fall"] += int(after - before < -TAU)
                for sc in ("lcs", "cl"):  # these also move when the new relation is satisfied
                    c[cell + TAG[sc] + "Fall"] += int(outcome(S[eid][w][sc] - S[o["id"]][w][sc], sc) < 0)
                if cell == "TtCf" and after - before >= -TAU:
                    c["TtCfLowN"] += int(before < TAU)
            bd[f"{kind}|{w}"] = dict(c)
    res["breakdown"] = bd

    # ---------------------------------------------------------------- predictions (common subset)
    P, V = pairs["common"], ver_stats["common"]
    fall = lambda kind, w, sub="all": 100 * P[f"{kind}|{w}|cs|{sub}"]["fall"][0]  # noqa: E731
    recall_false = 100 * V["false_recall"]["mean"][0]
    f_flag = 100 * V["F_flag"]["mean"][0]
    p1 = fall("dfalse", "expert")
    res["predictions"] = {
        "P5a_false_recall_lt_50": {"value": recall_false, "held": recall_false < 50},
        "P5b_F_flag_revised_gt_unrevised": {
            "revised": 100 * V["F_flag_revised"]["mean"][0],
            "unrevised": 100 * V["F_flag_unrevised"]["mean"][0],
            "held": V["F_flag_revised"]["mean"][0] > V["F_flag_unrevised"]["mean"][0]},
        "P6_df_cs_fall_ge_bound": {"value": fall("dfalse", "fr2"), "bound": f_flag * p1 / 100 - 10,
                                   "F_flag": f_flag, "P1": p1,
                                   "held": fall("dfalse", "fr2") >= f_flag * p1 / 100 - 10},
        "P7_dt_cs_fall_le_15": {"value": fall("dtrue", "fr2"), "held": fall("dtrue", "fr2") <= 15},
        "P8_soft_fewer_false_alarms": {
            "dt_soft": fall("dtrue", "fr2_soft"), "dt_hard": fall("dtrue", "fr2"),
            "df_soft": fall("dfalse", "fr2_soft"), "df_hard": fall("dfalse", "fr2"),
            "held": fall("dtrue", "fr2_soft") < fall("dtrue", "fr2")
            and fall("dfalse", "fr2_soft") >= fall("dfalse", "fr2") - 5},
    }
    od = os.path.join(Q.ROOT, "fr2", args.model)
    json.dump(res, open(os.path.join(od, "eval.json"), "w"), indent=1)

    print(f"answers: orig {res['n_orig']}, FR2 {res['n_fr2']}, common {res['n_common']}")
    for sub in ("common", "fr2all"):
        print(f"\n== {sub}: CS / LCS / CL / count  fall-tie-rise (%)")
        for kind in ("dfalse", "dtrue"):
            for w in ("expert", "pipeline", "fr2", "fr2_halftrue", "fr2_soft"):
                cells = []
                for sc in SCORES:
                    k = f"{kind}|{w}|{sc}|all"
                    if k in pairs[sub]:
                        v = pairs[sub][k]
                        cells.append(f"{sc} {100 * v['fall'][0]:.1f}/{100 * v['tie'][0]:.1f}/"
                                     f"{100 * v['rise'][0]:.1f}")
                if cells:
                    print(f"  {kind:6s} {w:13s} n={pairs[sub][f'{kind}|{w}|cs|all']['n']:3d}  "
                          + "  ".join(cells))
        print("  verifier:", {k: (round(100 * v["mean"][0], 1), v["n"]) if isinstance(v, dict) else round(v, 3)
                              for k, v in ver_stats[sub].items()})
    print("\npredictions:", json.dumps(res["predictions"], indent=1))
    if args.macros:
        write_macros(args.macros, res)
    return 0


TAG = {"dfalse": "Df", "dtrue": "Dt", "expert": "Exp", "pipeline": "Pipe", "fr2": "Hard",
       "fr2_halftrue": "Half", "fr2_soft": "Soft", "cs": "Cs", "lcs": "Lcs", "cl": "Cl", "ccount": "Cc",
       "all": "", "found": "Found", "missed": "Missed"}


def write_macros(path, res):
    L = ["% Generated by scripts/arr_eqa_fr2_eval.py -- do not edit by hand.",
         "% FactReasoner (FR2, Serper, Nemotron direct NLI) verdicts on the ExpertQA verdict test."]
    m = lambda k, v: L.append(f"\\newcommand{{\\{PREFIX}{k}}}{{{v}}}")  # noqa: E731
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    m("NAnswers", res["n_fr2"])
    m("NCommon", res["n_common"])
    for sub, stag in (("common", ""), ("fr2all", "All")):
        for key, v in res["pairs"][sub].items():
            kind, w, sc, s = key.split("|")
            if w not in ("fr2", "fr2_halftrue", "fr2_soft"):
                continue
            tag = stag + TAG[kind] + TAG[w] + TAG[sc] + TAG[s]
            m(tag + "N", v["n"])
            for k in ("fall", "tie", "rise"):
                mean, lo, hi = v[k]
                m(tag + k.capitalize(), pct(mean))
                m(tag + k.capitalize() + "Lo", pct(lo))
                m(tag + k.capitalize() + "Hi", pct(hi))
        for k, v in res["verifier"][sub].items():
            name = stag + "Ver" + "".join(p.capitalize() for p in k.replace("fr2soft", "Soft")
                                          .replace("fr2", "Fr").replace("gpt6", "Gpt").split("_"))
            if isinstance(v, dict):
                m(name, pct(v["mean"][0]))
                m(name + "N", v["n"])
            else:
                m(name, f"{v:+.2f}")
    for key, c in res["breakdown"].items():
        kind, w = key.split("|")
        tag = "Bd" + TAG[kind] + TAG[w]
        for cell in ("TtCt", "TtCf", "TfCt", "TfCf"):
            m(tag + cell + "N", c.get(cell + "N", 0))
            m(tag + cell + "Fall", c.get(cell + "Fall", 0))
            for sc in ("Lcs", "Cl"):
                m(tag + cell + sc + "Fall", c.get(cell + sc + "Fall", 0))
        for sc in ("Lcs", "Cl"):
            m(tag + sc + "FallN", sum(c.get(x + sc + "Fall", 0) for x in ("TtCt", "TtCf", "TfCt", "TfCf")))
            m(tag + sc + "OtherFallN", sum(c.get(x + sc + "Fall", 0) for x in ("TtCt", "TfCt", "TfCf")))
        m(tag + "TtCfLowN", c.get("TtCfLowN", 0))
        m(tag + "AccN", c.get("TtCtN", 0) + c.get("TfCtN", 0))  # conclusion accepted
        m(tag + "RejTN", c.get("TfCtN", 0) + c.get("TfCfN", 0))  # premise rejected
        m(tag + "FlagN", c.get("TtCfN", 0) + c.get("TfCfN", 0))  # conclusion rejected
        m(tag + "FallN", sum(c.get(x + "Fall", 0) for x in ("TtCt", "TtCf", "TfCt", "TfCf")))
        m(tag + "OtherFallN", sum(c.get(x + "Fall", 0) for x in ("TtCt", "TfCt", "TfCf")))  # outside TtCf
        m(tag + "OtherN", sum(c.get(x + "N", 0) for x in ("TtCt", "TfCt", "TfCf")))
    for k, v in res["predictions"].items():
        name = {"P5a": "PFiveA", "P5b": "PFiveB", "P6": "PSix", "P7": "PSeven", "P8": "PEight"}[k.split("_")[0]]
        m("Pred" + name + "Held", "held" if v["held"] else "failed")
    m("PredPSixBound", f"{res['predictions']['P6_df_cs_fall_ge_bound']['bound']:.1f}")
    names = [line.split("}{")[0] for line in L if line.startswith("\\newcommand")]
    bad = [x for x in names if not x[len("\\newcommand{\\"):].isalpha()]
    assert not bad, bad  # LaTeX macro names: letters only
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {len(L) - 2} macros -> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
