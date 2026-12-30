"""Biography verdict test (pilot): the ExpertQA template edits on the labelled FActScore-style bios.

Plan: docs/arr2027/coherence/BIO_VERDICT_PILOT_PLAN_20261230.md. Data:
data/factuality/fr-bio-labeled-wiki-doc.jsonl (157 bios; atoms labelled S / NS; retrieved Wikipedia
contexts per atom).

``build``         pick the pilot bios (fixed seed) and write data/ext/bio-verdict/items.jsonl with,
                  per bio, ``orig`` / ``dfalse`` / ``dtrue`` exactly as scripts/arr_optb_eqa_build.py:
                  "That <F> follows from the fact that <T>." after F's sentence (F labelled NS, T
                  labelled S), or the same premise with an S conclusion whose word overlap with T is
                  closest to F's. The claims are the bio's atoms, unchanged.
``fr2``           FactReasoner FR2 on the unedited bios with their stored contexts (no retrieval),
                  Nemotron-3-Ultra (thinking off), direct NLI prompt, all pairs.
``check-scorer``  the Merlin scorer below against exhaustive enumeration on ExpertQA graphs.
``eval``          pair outcomes and the cell breakdown, as for ExpertQA.

Mining (between ``build`` and ``eval``):
    zsh scripts/run_ext_mined.sh data/ext/bio-verdict results/ext/bio-verdict graph_gpt6

Scoring. Bios have up to 55 claims, too many to enumerate. With flat priors every member is a
function of three numbers: the committed cost C(x*), U(R) = min_y C(y) and
log Z = log sum_y 2^-n exp(-C(y)):
    Lambda_inf = U - C(x*),  Lambda_1 = -C(x*) - log Z,  Lambda_0 = E_flat[C] - C(x*).
U (MAP) and log Z (PR) come from Merlin's exact inference (WMB with the i-bound above the induced
width; every call checks that Merlin reports exact inference). Soft verdicts: E_eta[CS] =
exp(U + log Z_eta), with eta as unary factors (one more PR), E_eta[Lambda_0] in closed form, and
E_eta[LCS] by Monte Carlo (common random numbers across the three versions of a bio).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

BIOS = os.path.join(REPO, "data", "factuality", "fr-bio-labeled-wiki-doc.jsonl")
DATA = os.path.join(REPO, "data", "ext", "bio-verdict")
ROOT = os.path.join(REPO, "results", "ext", "bio-verdict")
MERLIN = "/Users/radu/git/merlin/build_boost192/merlin"
SEED = 20261230
N_PILOT = 10
TAU = 0.01
MC = 20000


def jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


# ============================================================================ build
def cmd_build(args):
    import arr_optb_eqa_build as B
    from fact_reasoner.exteval import adapters as AD

    bios = jsonl(BIOS)
    rng = random.Random(SEED)
    pool = []
    for bi, b in enumerate(bios):
        atoms = b["atoms"]
        f = [i for i, a in enumerate(atoms) if a.get("label") == "NS" and B.eligible(a["text"])]
        t = [i for i, a in enumerate(atoms) if a.get("label") == "S" and B.eligible(a["text"])]
        if f and len(t) >= 2:
            pool.append(bi)
    pick = sorted(rng.sample(pool, args.n))
    print(f"{len(bios)} bios, {len(pool)} eligible, pilot: {pick}")

    openers = {"the", "a", "an", "after", "before", "in", "on", "during", "following", "as", "at",
               "by", "while", "when", "although", "since", "with", "from", "for", "throughout",
               "despite", "upon", "later", "early", "born", "known", "despite", "over", "under"}

    def restate(text, resp):
        """The claim as a clause. Bio claims mostly open with a name, whose case is kept; the first
        word is lowercased only if it is an article, preposition or similar opener."""
        t = text.strip().rstrip(".").strip()
        w0 = re.match(r"[A-Za-z'-]+", t)
        if w0 and w0.group(0).lower() in openers:
            t = t[0].lower() + t[1:]
        return t
        w0 = w0.group(0)
        proper = w0[:1].isupper() and re.search(rf"[a-z,;] {re.escape(w0)}\b", resp) is not None
        if w0.lower() in ("the", "a", "an") or not proper:
            t = t[0].lower() + t[1:]
        return t

    items, fr_inputs = [], []
    for bi in pick:
        b = bios[bi]
        atoms = b["atoms"]
        claims = [a["text"] for a in atoms]
        labels = [a["label"] for a in atoms]
        resp = b["output"]
        sents = AD.sentences(resp)
        # end offset of each sentence in the response
        ends, pos = [], 0
        for s in sents:
            m = re.compile(r"\s+".join(re.escape(w) for w in s.split())).search(resp, pos)
            ends.append(m.end() if m else None)
            pos = m.end() if m else pos

        def sent_end(i):
            ow = B.words(atoms[i].get("original") or atoms[i]["text"])
            k = max(range(len(sents)), key=lambda j: (len(ow & B.words(sents[j])), -j))
            return ends[k]

        fidx = [i for i, a in enumerate(atoms) if a["label"] == "NS" and B.eligible(a["text"])]
        tidx = [i for i, a in enumerate(atoms) if a["label"] == "S" and B.eligible(a["text"])]
        f, t = rng.choice(fidx), rng.choice(tidx)
        ov_f = len(B.words(claims[t]) & B.words(claims[f]))
        rest = [i for i in tidx if i != t]
        t2 = min(rest, key=lambda i: (abs(len(B.words(claims[t]) & B.words(claims[i])) - ov_f), rng.random()))
        iid = f"bio-{bi:03d}"
        common = dict(topic=b.get("topic"), cat=b.get("cat"), labels=labels, orig_item=iid,
                      premise_atom=f"a{t}", bio_index=bi)

        def make(kind, text, **extra):
            it = AD.item(f"{kind}-{iid}", text, claims, dataset="bio-verdict", check=kind, group=iid,
                         meta={"bio_index": bi}, **common, **extra)
            for at, lab in zip(it["atoms"], labels):
                at["factual"] = lab == "S"
            return it

        items.append(make("orig", resp))
        for kind, concl in (("dfalse", f), ("dtrue", t2)):
            sent = f" That {restate(claims[concl], resp)} follows from the fact that {restate(claims[t], resp)}."
            p = sent_end(concl)
            if p is None:
                p = len(resp)
            items.append(make(kind, resp[:p] + sent + resp[p:], conclusion_atom=f"a{concl}",
                              word_overlap=len(B.words(claims[t]) & B.words(claims[concl]))))
        fr_inputs.append({"id": f"orig-{iid}", **b})
    AD.write(os.path.join(DATA, "items.jsonl"), items)
    with open(os.path.join(DATA, "fr2_inputs.jsonl"), "w") as fh:
        for r in fr_inputs:
            fh.write(json.dumps(r) + "\n")
    n = [it["num_atoms"] for it in items if it["expected"]["check"] == "orig"]
    stats = {"bios": len(pick), "pool": len(pool), "items": len(items), "claims_min": min(n),
             "claims_max": max(n), "claims_median": sorted(n)[len(n) // 2], "bio_index": pick}
    open(os.path.join(DATA, "README.md"), "w").write(
        "# data/ext/bio-verdict\n\nPilot of the verdict test on labelled biographies "
        "(data/factuality/fr-bio-labeled-wiki-doc.jsonl), built by `scripts/arr_bio_verdict.py build` "
        f"(seed {SEED}). Per bio: `orig`, `dfalse`, `dtrue` as data/ext/eqa-verdict. "
        "`fr2_inputs.jsonl`: the unedited bios with their stored contexts, for FactReasoner.\n\n"
        f"{json.dumps(stats)}\n")
    print(json.dumps(stats))
    for it in items:
        if it["expected"]["check"] != "orig":
            ex = it["expected"]
            print(f"  {it['id']}: {ex['premise_atom']} -> {ex['conclusion_atom']}  "
                  f"| {it['response'][it['response'].find(' That ') + 1:][:160]}")


# ============================================================================ fr2
def cmd_fr2(args):
    import arr_eqa_fr2_run as RUN
    from fact_reasoner.runner import FactualityRunner

    od = os.path.join(ROOT, "fr2", args.model)
    os.makedirs(od, exist_ok=True)
    out_path = os.path.join(od, "fr2_orig.jsonl")
    done = {r["id"] for r in jsonl(out_path)}
    todo = [r for r in jsonl(os.path.join(DATA, "fr2_inputs.jsonl")) if r["id"] not in done]
    print(f"running {len(todo)} bios", flush=True)
    runner = FactualityRunner(
        RUN.nli_backend(args.model), pipeline="factreasoner", pipeline_version="v2",
        service_type="google", top_k=3, use_priors=False, use_summarizer=False,
        use_query_builder=False, merlin_path=MERLIN, nli_method="direct", nli_prompt="few_shot",
        nli_mode="all_pairs", nli_cache_dir=os.path.join(od, "nli_cache"))
    for n, b in enumerate(todo, 1):
        t0 = time.time()
        item = {k: b[k] for k in ("input", "output", "topic", "atoms", "contexts")}
        try:
            res, pipe = runner.assess_item_with_pipeline(item, retrieve_contexts=False)
        except Exception as e:  # noqa: BLE001
            print(f"[{n}/{len(todo)}] {b['id']} FAILED: {e!r}", flush=True)
            continue
        p_true = {var: v["score"] for d in res.get("factuality_score_per_atom", []) for var, v in d.items()}
        rels = [{"source": r.source.id, "target": r.target.id, "type": r.type,
                 "probability": r.probability, "link": r.link} for r in pipe.relations]
        rec = {"id": b["id"], "atoms": [a["id"] for a in b["atoms"]], "p_true": p_true,
               "num_contexts": len(pipe.contexts), "num_relations": len(rels), "relations": rels,
               "num_uniform_atoms": res.get("num_uniform_atoms"), "timing": res.get("timing"),
               "seconds": round(time.time() - t0, 1),
               "config": {"model": RUN.MODELS[args.model], "pipeline_version": "v2",
                          "contexts": "stored", "nli_method": "direct", "nli_mode": "all_pairs"}}
        with open(out_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        miss = sum(a not in p_true for a in rec["atoms"])
        print(f"[{n}/{len(todo)}] {b['id']} atoms {len(rec['atoms'])} ctx {rec['num_contexts']} "
              f"rel {len(rels)} uniform {rec['num_uniform_atoms']} missing_p {miss} {rec['seconds']}s",
              flush=True)


# ============================================================================ scorer
EPS = 1e-6
VIOLATED = {
    "entailment": ((1, 0),),
    "equivalence": ((0, 1), (1, 0)),
    "co_necessity": ((0, 0),),
    "contradiction": ((1, 1),),
    "exclusive": ((0, 0), (1, 1)),
}


def weight(p):
    return -math.log(1.0 - min(1.0 - EPS, max(EPS, float(p))))


def merlin_log(n, rels, unary, task):
    """Exact log sum (PR) or log max (MAP) over x of prod_i unary_i(x_i) prod_r exp(-w_r 1[viol])."""
    from fact_reasoner.inference import _load_merlin_json, _parse_partition
    from fact_reasoner.markov_network import MarkovNetwork

    net = MarkovNetwork()
    name = lambda i: f"x{i:03d}"  # noqa: E731  (zero-padded: name order = index order)
    for i in range(n):
        u = min(1 - EPS, max(EPS, float(unary[i])))
        net.add_factor([name(i)], [2], [1.0 - u, u])
    for s, t, ty, p in rels:
        w = weight(p)
        if s == t:
            v = [1.0, 1.0]
            for a, b in VIOLATED[ty]:
                if a == b:
                    v[a] *= math.exp(-w)
            net.add_factor([name(s)], [2], v)
            continue
        cells = VIOLATED[ty]
        if s > t:
            s, t, cells = t, s, tuple((b, a) for a, b in cells)
        v = [1.0, 1.0, 1.0, 1.0]  # row-major over (x_s, x_t), s < t
        for a, b in cells:
            v[2 * a + b] *= math.exp(-w)
        net.add_factor([name(s), name(t)], [2, 2], v)
    with tempfile.TemporaryDirectory() as td:
        uai = os.path.join(td, "m.uai")
        net.write_uai(uai)
        out = os.path.join(td, "o")
        proc = subprocess.run([MERLIN, "--input-file", uai, "--task", task, "--ibound", "40",
                               "--algorithm", "wmb", "--output-format", "json", "--output-file", out],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Merlin {task} failed: {proc.stderr[-300:]}")
        m = re.search(r"exact inference\s*:\s*(\w+)", proc.stdout)
        if not m or m.group(1).lower() != "yes":
            raise RuntimeError(f"Merlin {task} not exact: {m.group(0) if m else 'no line'}")
        raw = open(f"{out}.{task}.json").read()
    return _parse_partition(_load_merlin_json(raw), raw)["log_z"]


def viol_matrix(n, rels, X):
    """1[relation r violated] for every row of X (k x n) -> (k x R)."""
    V = np.zeros((X.shape[0], len(rels)))
    for j, (s, t, ty, _p) in enumerate(rels):
        for a, b in VIOLATED[ty]:
            V[:, j] += (X[:, s] == a) & (X[:, t] == b)
    return np.minimum(V, 1)


def p_viol(rels, eta):
    """P(relation violated) for independent x_i ~ Bernoulli(eta_i)."""
    out = []
    for s, t, ty, _p in rels:
        pr = lambda i, v: eta[i] if v == 1 else 1 - eta[i]  # noqa: E731
        out.append(sum(pr(s, a) if s == t else pr(s, a) * pr(t, b) for a, b in VIOLATED[ty]
                       if s != t or a == b))
    return np.array(out)


class Graph:
    """The world-independent quantities of one mined graph: U and log Z (Merlin), weights."""

    def __init__(self, n, rels):
        self.n, self.rels = n, rels
        self.w = np.array([weight(p) for *_, p in rels])
        half = np.full(n, 0.5)
        if rels:
            self.U = -merlin_log(n, rels, half, "MAP") - n * math.log(2)
            self.logZ = merlin_log(n, rels, half, "PR")
        else:
            self.U, self.logZ = 0.0, 0.0
        self.EC_flat = float(self.w @ p_viol(rels, half)) if rels else 0.0

    def hard(self, x):
        import arr_coherence_eval as A

        x = np.asarray(x)
        viol = viol_matrix(self.n, self.rels, x[None, :])[0] if self.rels else np.zeros(0)
        C = float(self.w @ viol) if self.rels else 0.0
        return {"cs": math.exp(self.U - C), "lcs": A.lcs_flat(-C - self.logZ, self.n),
                "cl": self.EC_flat - C, "ccount": -float(viol.sum()), "U": self.U}

    def soft(self, eta, X):
        import arr_coherence_eval as A

        logZ_eta = merlin_log(self.n, self.rels, eta, "PR") if self.rels else 0.0
        pv = p_viol(self.rels, eta) if self.rels else np.zeros(0)
        C = viol_matrix(self.n, self.rels, X) @ self.w if self.rels else np.zeros(X.shape[0])
        log_u0 = -self.n * math.log(2)
        lcs = np.array([A.odds_lcs(-c - self.logZ, log_u0) for c in C])
        return {"cs": math.exp(self.U + logZ_eta), "lcs": float(lcs.mean()),
                "cl": self.EC_flat - float(self.w @ pv), "ccount": -float(pv.sum())}


def cmd_check_scorer(args):
    """Merlin scorer vs exhaustive enumeration (arr_optb_eqa_eval / arr_eqa_fr2_eval) on ExpertQA."""
    import arr_eqa_fr2_eval as V

    Q = V.Q
    items, recs, *_ = Q.load()
    rng = np.random.default_rng(0)
    worst = defaultdict(float)
    for iid in list(recs)[: args.n]:
        it, g = items[iid], Q.tup(recs[iid]["relations"])
        n = it["num_atoms"]
        G = Graph(n, g)
        x = rng.integers(0, 2, n)
        h, ref = G.hard(x), Q.scores(g, x, n)
        for k in ("cs", "lcs", "cl", "ccount"):
            worst["hard_" + k] = max(worst["hard_" + k], abs(h[k] - ref[k]))
        eta = rng.uniform(0.05, 0.95, n)
        X = (rng.random((MC, n)) < eta).astype(int)
        s, sref = G.soft(eta, X), V.soft_scores(n, g, eta)
        for k in ("cs", "cl", "ccount"):
            worst["soft_" + k] = max(worst["soft_" + k], abs(s[k] - sref[k]))
        worst["soft_lcs_mc"] = max(worst["soft_lcs_mc"], abs(s["lcs"] - sref["lcs"]))
    print(f"checked {min(args.n, len(recs))} ExpertQA graphs; max |Merlin - enumeration|:")
    print(json.dumps({k: float(f"{v:.2e}") for k, v in worst.items()}, indent=1))


# ============================================================================ eval
def cmd_eval(args):
    import arr_optb_eqa_eval as Q

    E = Q.E
    items = {r["id"]: r for r in jsonl(os.path.join(DATA, "items.jsonl"))}
    recs = {}
    for p in sorted(os.listdir(os.path.join(ROOT, "arms", "graph_gpt6", "records"))):
        r = json.load(open(os.path.join(ROOT, "arms", "graph_gpt6", "records", p)))
        if not r.get("error"):
            recs[r["item_id"]] = r
    fr = {r["id"]: r for r in jsonl(os.path.join(ROOT, "fr2", args.model, "fr2_orig.jsonl"))}
    orig = {it["expected"]["orig_item"]: it for it in items.values() if it["expected"]["check"] == "orig"}
    print(f"bios {len(orig)}, mined records {len(recs)}, FR2 records {len(fr)}")

    def eta_of(o):
        """FR2 posteriors by claim. FactReasoner merges claims with identical text, so a merged
        claim takes its twin's posterior (else 0.5, no evidence)."""
        pt = fr[o["id"]]["p_true"]
        atoms = sorted(o["atoms"], key=lambda a: a["pos"])
        by_text = {a["text"]: pt[a["id"]] for a in atoms if a["id"] in pt}
        return np.array([pt.get(a["id"], by_text.get(a["text"], 0.5)) for a in atoms])

    worlds = lambda o, eta: {"expert": np.array([1 if a["factual"] else 0 for a in sorted(o["atoms"], key=lambda a: a["pos"])]),  # noqa: E731
                             "alltrue": np.ones(o["num_atoms"], dtype=int),
                             "fr2": (eta > 0.5).astype(int), "fr2_halftrue": (eta >= 0.5).astype(int)}
    rows = defaultdict(list)
    cells = defaultdict(lambda: defaultdict(int))
    per_bio = []
    for key, o in sorted(orig.items()):
        if o["id"] not in recs or o["id"] not in fr:
            continue
        eta = eta_of(o)
        W = worlds(o, eta)
        X = (np.random.default_rng(SEED).random((MC, o["num_atoms"])) < eta).astype(int)
        G = {}
        for kind in ("orig", "dfalse", "dtrue"):
            iid = o["id"] if kind == "orig" else f"{kind}-{key}"
            if iid in recs:
                G[kind] = Graph(items[iid]["num_atoms"], Q.tup(recs[iid]["relations"]))
        S = {kind: {w: g.hard(x) for w, x in W.items()} | {"fr2_soft": g.soft(eta, X)} for kind, g in G.items()}
        info = {"bio": key, "n": o["num_atoms"], "relations": len(G["orig"].rels), "U": round(G["orig"].U, 3)}
        for kind in ("dfalse", "dtrue"):
            if kind not in S:
                continue
            ex = items[f"{kind}-{key}"]["expected"]
            s, t = E._idx(ex["premise_atom"]), E._idx(ex["conclusion_atom"])
            info[kind + "_found"] = any({r[0], r[1]} == {s, t} for r in G[kind].rels)
            for w in S[kind]:
                for sc in ("cs", "lcs", "cl", "ccount"):
                    d = S[kind][w][sc] - S["orig"][w][sc]
                    thr = TAU if sc != "ccount" else 1e-12
                    out = 1 if d > thr else (-1 if d < -thr else 0)
                    rows[(kind, w, sc)].append(out)
                    if w in W:
                        x = W[w]
                        cell = ("Tt" if x[s] else "Tf") + ("Ct" if x[t] else "Cf")
                        cells[(kind, w, sc)][cell + "N"] += 1
                        cells[(kind, w, sc)][cell + "Fall"] += int(out < 0)
                info[f"{kind}_cs_{w}"] = round(S[kind][w]["cs"] - S["orig"][w]["cs"], 4)
            info[kind + "_eta_concl"] = round(float(eta[t]), 3)
            info[kind + "_eta_premise"] = round(float(eta[s]), 3)
        per_bio.append(info)
    # verifier
    xe_all, h_all, u_all = [], [], []
    for key, o in orig.items():
        if o["id"] in fr:
            eta = eta_of(o)
            xe_all += list(worlds(o, eta)["expert"])
            h_all += list(eta > 0.5)
            u_all += list(np.abs(eta - 0.5) < 1e-9)
    xe_all, h_all = np.array(xe_all), np.array(h_all)
    ver = {"claims": len(xe_all), "acc": float((h_all == xe_all.astype(bool)).mean()),
           "recall_NS": float((~h_all[xe_all == 0]).mean()), "recall_S": float(h_all[xe_all == 1].mean()),
           "uniform": float(np.mean(u_all))}
    res = {"bios": per_bio, "verifier": ver,
           "pairs": {"|".join(k): {"n": len(v), "fall": sum(x < 0 for x in v), "tie": sum(x == 0 for x in v),
                                   "rise": sum(x > 0 for x in v)} for k, v in rows.items()},
           "cells": {"|".join(k): dict(v) for k, v in cells.items()}}
    os.makedirs(os.path.join(ROOT, "fr2", args.model), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "fr2", args.model, "pilot_eval.json"), "w"), indent=1)

    print("\nverifier (FR2 vs S/NS labels):", {k: round(v, 3) if isinstance(v, float) else v for k, v in ver.items()})
    print("\npair outcomes (counts fall/tie/rise):")
    for kind in ("dfalse", "dtrue"):
        for w in ("expert", "alltrue", "fr2", "fr2_halftrue", "fr2_soft"):
            line = []
            for sc in ("cs", "lcs", "cl", "ccount"):
                v = res["pairs"].get(f"{kind}|{w}|{sc}")
                if v:
                    line.append(f"{sc} {v['fall']}/{v['tie']}/{v['rise']}")
            print(f"  {kind:6s} {w:13s} " + "  ".join(line))
    print("\ncells (T, conclusion) -> pairs / CS falls:")
    for kind in ("dfalse", "dtrue"):
        for w in ("expert", "fr2"):
            c = res["cells"].get(f"{kind}|{w}|cs", {})
            print(f"  {kind:6s} {w:7s} " + "  ".join(f"{cl}: {c.get(cl + 'N', 0)}/{c.get(cl + 'Fall', 0)}"
                                                  for cl in ("TtCf", "TtCt", "TfCt", "TfCf")))
    print("\nper bio:")
    for b in per_bio:
        print("  ", b)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build"); p.add_argument("--n", type=int, default=N_PILOT); p.set_defaults(func=cmd_build)  # noqa: E702
    p = sub.add_parser("fr2"); p.add_argument("--model", default="nemotron"); p.set_defaults(func=cmd_fr2)  # noqa: E702
    p = sub.add_parser("check-scorer"); p.add_argument("--n", type=int, default=40); p.set_defaults(func=cmd_check_scorer)  # noqa: E702
    p = sub.add_parser("eval"); p.add_argument("--model", default="nemotron"); p.set_defaults(func=cmd_eval)  # noqa: E702
    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
