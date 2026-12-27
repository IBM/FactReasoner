"""Review 8, item T2.19: baselines on the contradiction-insertion tests of the coherence paper.

Figure 3a / Table 9 of the coherence paper ask whether LCS (GPT-6 graph miner, every sentence a
claim, all-true world, flat priors) falls when a contradicting sentence is inserted: ContraDoc
insertion pairs (178; found / missed by the miner), ChatProtect pairs (717; found / missed) and the
ChatProtect consistent-sentence control (113). This script scores the original and the modified
text of exactly those pairs (rebuilt with the logic of scripts/arr_appendix_ext.py) with

* ``geval``   G-Eval discourse coherence, GPT-6 (src/fact_reasoner/coherence_baselines/judges.py).
              ContraDoc: the paper's existing three-run means (results/ext/contradoc/baselines),
              reused. ChatProtect: one run per text, new, on the control and a seeded random sample
              of the 717 pairs (the paid-call budget does not cover all of them; see ``plan``).
* ``detect``  a direct LLM contradiction detector, GPT-6, once per text at provider-default
              reasoning: the probability (0-100) that the text contradicts itself
              (CONTRA_PROB_PROMPT; exported as prompts/JUDGE_CONTRA_PROB.txt). score = 1 - p/100.
* ``nli``     a local NLI-pair detector, cross-encoder/nli-deberta-v3-base (as
              scripts/locobench_response_nli.py), SummaC-ZS style: every ordered pair of distinct
              sentences, score = 1 - max P(contradiction). Free.
* ``incompat`` (ContraDoc only, reused) the paper's exploratory incompatibility detector v2 in
              document mode on both members (results/incompatibility_v2_figure3a_20261212);
              score = -(number of accepted findings). On ChatProtect that detector ran in pair
              mode on the oracle sentence pair of the modified text only, so it has no per-text
              score of the original and cannot be reused there.
* ``lcs``     the paper's own LCS on the same pairs (offline, from the saved graphs), as a check
              that the pairs and counts reproduce Table 9.
* ``cs``, ``cl`` the other two members, CS = exp(Lambda_inf) and the clause evidence Lambda_0
              (nats; tau = 0.01 on its own scale), offline from the same graphs
              (scripts/arr_review9_natural.py); intervals from a separate stream (SEED + 1).

Every score is on [0, 1] (higher = more coherent) except ``incompat`` (integer counts), so the
paper's rule applies unchanged: a pair falls when score(modified) < score(original) - tau,
rises when score(modified) > score(original) + tau, tau = 0.01, else no change.

    .venv/bin/python scripts/arr_review8_contra.py pairs
    .venv/bin/python scripts/arr_review8_contra.py nli
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/arr_review8_contra.py run --method detect --shard 0 --of 8
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/arr_review8_contra.py run --method geval --shard 0 --of 8
    .venv/bin/python scripts/arr_review8_contra.py report \\
        --macros docs/arr2027/coherence/numbers_r8_contra.tex
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import itertools
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import ext_eval as X  # noqa: E402

OUT = os.path.join(REPO, "results", "arr2027_review8", "contra")
INCOMPAT = os.path.join(REPO, "results", "incompatibility_v2_figure3a_20261212")
ARM = "graph_gpt6"
CONF = {"contradiction", "exclusive"}
TAU = 0.01
BOOT, SEED = 2000, 20261226
MODEL = "gpt-6-sol"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
#: Paid-call budget of the whole item (both methods, every attempt, failures included).
BUDGET = 2500
#: Calls held back for retries of failed or unparseable completions.
RESERVE = 60

#: Direct contradiction detector. Minimal by design: no rubric, no examples, no reasoning request
#: (GPT-6 reasons at its provider default). The bracketed integer is the last one in the completion.
CONTRA_PROB_PROMPT = """
Read the following text and estimate the probability, from 0 to 100, that the text contradicts
itself, that is, that it contains two statements that cannot both be true.

Text:

{response}

Give the probability as a single integer from 0 to 100 in square brackets, for example [50].
"""

_PROB = re.compile(r"\[\s*(\d{1,3})\s*\]")


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def tid(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------- pairs

def build_pairs():
    """The pairs of Table 9 / Fig. 3a, as scripts/arr_appendix_ext.py builds them (GPT-6 arm)."""
    out = []
    cd = X.items("contradoc")
    recs, _ = X.records("contradoc", ARM)
    by = defaultdict(dict)
    for x in cd.values():
        if x["expected"]["check"] == "contradoc":
            by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
    for fam, V in sorted(by.items()):
        a, b = V.get("a"), V.get("b")
        if not a or not b or a["id"] not in recs or b["id"] not in recs:
            continue
        evi = {int(e[1:]) for e in b["expected"]["evidence_atoms"]}
        rb, ra = X.rels_of(recs[b["id"]]), X.rels_of(recs[a["id"]])
        found = any(r[2] in CONF and (r[0] in evi or r[1] in evi) for r in rb)
        out.append({"ds": "Cd", "pair": fam, "a": a["id"], "b": b["id"], "found": found,
                    "group": "Found" if found else "Missed", "cl": fam.split("_")[0],
                    "ta": a["response"], "tb": b["response"],
                    "lcs_a": X.lcs_at(a["num_atoms"], ra)[0], "lcs_b": X.lcs_at(b["num_atoms"], rb)[0]})
    cp = X.items("chatprotect")
    recs, _ = X.records("chatprotect", ARM)
    by = defaultdict(dict)
    for x in cp.values():
        by[x["expected"]["family_id"]][x["expected"]["variant"]] = x
    for fam, V in sorted(by.items()):
        d0, d1 = V.get("d0"), V.get("d1")
        if not d0 or not d1 or d0["id"] not in recs or d1["id"] not in recs:
            continue
        s, s2 = int(d1["expected"]["s_atom"][1:]), int(d1["expected"]["s2_atom"][1:])
        R1, R0 = X.rels_of(recs[d1["id"]]), X.rels_of(recs[d0["id"]])
        found = any(r[2] in CONF and {r[0], r[1]} == {s, s2} for r in R1)
        strong = d1["expected"]["label"] == "strong"
        out.append({"ds": "Cp", "pair": fam, "a": d0["id"], "b": d1["id"], "found": found,
                    "group": ("Found" if found else "Missed") if strong else "Ctl",
                    "cl": d1["expected"].get("target"), "ta": d0["response"], "tb": d1["response"],
                    "lcs_a": X.lcs_at(d0["num_atoms"], R0)[0], "lcs_b": X.lcs_at(d1["num_atoms"], R1)[0]})
    for p in out:
        p["ha"], p["hb"] = tid(p["ta"]), tid(p["tb"])
    return out


def load_pairs():
    return json.load(open(os.path.join(OUT, "pairs.json")))


def texts_of(pairs):
    T = {}
    for p in pairs:
        T[p["ha"]], T[p["hb"]] = p["ta"], p["tb"]
    return T


def geval_sample(pairs):
    """ChatProtect pairs G-Eval is run on: every control pair, then a seeded random order of the
    717 positive pairs, taken while the total stays within the budget (texts already scored by
    the detector plan count once per method)."""
    T_det = {h for p in pairs for h in (p["ha"], p["hb"])}
    left = BUDGET - RESERVE - len(T_det)
    cp = [p for p in pairs if p["ds"] == "Cp"]
    chosen, texts = [], set()
    rng = random.Random(SEED)
    pos = sorted([p for p in cp if p["group"] != "Ctl"], key=lambda p: p["pair"])
    rng.shuffle(pos)
    for p in [p for p in cp if p["group"] == "Ctl"] + pos:
        new = {p["ha"], p["hb"]} - texts
        if len(texts) + len(new) > left:
            if p["group"] == "Ctl":
                raise SystemExit("budget does not cover the control")
            break
        chosen.append(p["pair"])
        texts |= new
    return chosen, texts


def cmd_pairs(args):
    pairs = build_pairs()
    jdump(pairs, os.path.join(OUT, "pairs.json"))
    n = defaultdict(int)
    for p in pairs:
        n[(p["ds"], p["group"])] += 1
    print(dict(n))
    T = texts_of(pairs)
    chosen, gtexts = geval_sample(pairs)
    jdump({"budget": BUDGET, "reserve": RESERVE, "detect_texts": len(T),
           "geval_chatprotect_pairs": chosen, "geval_chatprotect_texts": len(gtexts),
           "seed": SEED}, os.path.join(OUT, "plan.json"))
    print(f"detect: {len(T)} texts; G-Eval ChatProtect: {len(chosen)} pairs, {len(gtexts)} texts;"
          f" total {len(T) + len(gtexts)} <= {BUDGET}")


# ----------------------------------------------------------------------------- NLI (local)

def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def cmd_nli(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pairs = load_pairs()
    T = texts_of(pairs)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(dev).eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    ci, ei = lab["contradiction"], lab["entailment"]
    S = {h: sentences(t) for h, t in T.items()}
    todo = sorted({(a, b) for ss in S.values() for a, b in itertools.permutations(ss, 2)},
                  key=lambda ab: len(ab[0]) + len(ab[1]))
    print(f"{len(T)} texts, {len(todo)} distinct ordered sentence pairs on {dev}", flush=True)
    probs, t0 = {}, time.time()
    with torch.no_grad():
        for k in range(0, len(todo), args.batch):
            chunk = todo[k:k + args.batch]
            enc = tok([a for a, _ in chunk], [b for _, b in chunk], padding=True, truncation=True,
                      max_length=256, return_tensors="pt").to(dev)
            pr = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            for ab, row in zip(chunk, pr):
                probs[ab] = (float(row[ei]), float(row[ci]))
            if (k // args.batch) % 500 == 0:
                print(f"  {k + len(chunk)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    out = {}
    for h, ss in S.items():
        ps = [probs[ab] for ab in itertools.permutations(ss, 2)]
        if not ps:  # one sentence: no pair can contradict
            out[h] = {"max": 1.0, "mean": 1.0, "n_sent": len(ss), "n_pairs": 0}
            continue
        e, c = np.array([x[0] for x in ps]), np.array([x[1] for x in ps])
        out[h] = {"max": float(1 - c.max()), "mean": float((1 + np.mean(e - c)) / 2),
                  "n_sent": len(ss), "n_pairs": len(ps)}
    jdump({"model": NLI_MODEL, "device": dev, "pairs": len(todo), "seconds": time.time() - t0,
           "max": "1 - max over ordered sentence pairs of P(contradiction)",
           "mean": "(1 + mean over ordered pairs of P(entailment) - P(contradiction)) / 2",
           "scores": out}, os.path.join(OUT, "nli_scores.json"))
    print(f"wrote {len(out)} NLI scores in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- paid runs

def _calls_file(method, shard):
    return os.path.join(OUT, "calls", f"{method}.shard{shard}.jsonl")


def _read_calls(method):
    rows = []
    for p in glob.glob(os.path.join(OUT, "calls", f"{method}.shard*.jsonl")):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


def attempts_total():
    return sum(len(_read_calls(m)) for m in ("detect", "geval"))


def parse_prob(text):
    m = _PROB.findall(text or "")
    if not m:
        return None
    v = int(m[-1])
    return v if 0 <= v <= 100 else None


def _backend():
    """The GPT-6 backend of run_slot3_baselines.py (configs/rits_models.json), at provider-default
    reasoning. The gateway host can be overridden with ANTHROPIC_BASE_URL (the .env credentials
    are valid on the internal host of the same LiteLLM gateway)."""
    from fact_reasoner.backends import build_backend
    from fact_reasoner.locoeval.models import load_model_specs

    spec = load_model_specs(os.path.join(REPO, "configs", "rits_models.json"))[MODEL]
    base = os.environ.get("ANTHROPIC_BASE_URL")
    base = base.rstrip("/") + "/v1" if base else spec.base_url
    return build_backend(spec.backend, model_id=spec.model_id, base_url=base)


def cmd_run(args):
    import run_slot3_baselines as RS  # loads .env, maps the gateway key
    from fact_reasoner import coherence_baselines as cb

    if not os.environ.get("LOCOBENCH_NO_CACHE"):
        raise SystemExit("set LOCOBENCH_NO_CACHE=1 (the gateway caches identical requests)")
    pairs = load_pairs()
    plan = json.load(open(os.path.join(OUT, "plan.json")))
    if args.method == "detect":
        T = texts_of(pairs)
    else:
        keep = set(plan["geval_chatprotect_pairs"])
        T = texts_of([p for p in pairs if p["ds"] == "Cp" and p["pair"] in keep])
    hs = sorted(T)
    mine = [h for i, h in enumerate(hs) if i % args.of == args.shard]
    done = {r["h"] for r in _read_calls(args.method) if r.get("score") is not None}
    tries = defaultdict(int)
    for r in _read_calls(args.method):
        tries[r["h"]] += 1
    todo = [h for h in mine if h not in done and tries[h] < args.max_tries]
    print(f"{args.method} shard {args.shard}/{args.of}: {len(mine)} texts, {len(todo)} to do", flush=True)
    gen = cb.make_backend_generate(_backend())
    judge = cb.GEvalCoherence(gen) if args.method == "geval" else None
    os.makedirs(os.path.join(OUT, "calls"), exist_ok=True)
    with open(_calls_file(args.method, args.shard), "a") as out:
        for h in todo:
            if attempts_total() >= BUDGET:
                print("budget reached; stopping", flush=True)
                break
            t0 = time.time()
            row = {"h": h, "model": MODEL, "method": args.method}
            if judge is not None:
                res = judge.score([], T[h])  # one run; ratings rescaled to [0, 1]
                row.update(score=res.score, diagnostics=res.diagnostics)
            else:
                try:
                    text, _ = gen(CONTRA_PROB_PROMPT.format(response=T[h].strip()))
                    p = parse_prob(text)
                    row.update(prob=p, score=None if p is None else 1 - p / 100,
                               completion=None if p is not None else text[:400])
                except Exception as e:  # noqa: BLE001 - a failed call is recorded, not a score
                    row.update(score=None, error=str(e)[:400])
            row["seconds"] = round(time.time() - t0, 2)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(h, row.get("score"), flush=True)


# ----------------------------------------------------------------------------- report

def method_scores(pairs):
    """{method: {text_hash or item_id: score}} and, per method, how a pair looks its sides up."""
    S = {}
    for m in ("detect", "geval"):
        S[m] = {}
        for r in _read_calls(m):
            if r.get("score") is not None:
                S[m][r["h"]] = r["score"]
    # the detector read as a yes/no flag: 0 when p >= 50, else 1
    S["detbin"] = {r["h"]: float(r["prob"] < 50) for r in _read_calls("detect") if r.get("prob") is not None}
    # ContraDoc G-Eval: the paper's existing three-run means, by item id
    gev = X.baselines("contradoc").get("judge_geval@gpt-6-sol", {})
    S["geval_cd"] = gev
    nli = json.load(open(os.path.join(OUT, "nli_scores.json")))
    S["nli"] = {h: v["max"] for h, v in nli["scores"].items()}
    S["nlimean"] = {h: v["mean"] for h, v in nli["scores"].items()}
    S.update(member_scores(pairs))
    # incompatibility detector v2, document mode, ContraDoc members
    man = json.load(open(os.path.join(INCOMPAT, "manifest.json")))["members"]
    for strict in (True, False):
        key = "incstrict" if strict else "inc"
        S[key] = {}
        for m in man:
            if m["dataset"] != "contradoc":
                continue
            p = os.path.join(INCOMPAT, "detections", f"{m['job']}.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p)).get("detector")
            if d is None:  # content-filtered job: unavailable, not a negative detection
                continue
            vc = d.get("verdict_counts") or {}
            n = vc.get("logical_incompatibility", 0)
            if not strict:
                n += vc.get("contextual_incompatibility", 0)
            S[key][m["id"]] = -float(n)
    return S


def member_scores(pairs):
    """CS = exp(Lambda_inf) and the clause evidence Lambda_0 (nats) of every pair member, offline from
    the saved GPT-6 graphs at the all-true world, with scripts/arr_review9_natural.py (Sec. 3.2)."""
    import arr_review9_natural as N
    want = {p[w] for p in pairs for w in ("a", "b")}
    S = {"cs": {}, "cl": {}}
    for ds in ("contradoc", "chatprotect"):
        it = X.items(ds)
        recs, _ = X.records(ds, ARM)
        for iid in want & set(recs):
            n, R = it[iid]["num_atoms"], X.rels_of(recs[iid])
            S["cs"][iid], S["cl"][iid] = N.cs(n, R), N.cl(n, R)
    return S


def side(S, m, p, which):
    if m == "lcs":
        return p[f"lcs_{which}"]
    if m in ("cs", "cl"):
        return S[m].get(p[which])
    if m == "geval":
        if p["ds"] == "Cd":
            return S["geval_cd"].get(p[which])
        return S["geval"].get(p["h" + which])
    if m in ("inc", "incstrict"):
        return S[m].get(p[which]) if p["ds"] == "Cd" else None
    return S[m].get(p["h" + which])


METHODS = {"lcs": "LCS (paper)", "geval": "G-Eval, GPT-6", "detect": "Direct detector, GPT-6",
           "detbin": "Direct detector, GPT-6, flag p>=50",
           "nli": "NLI max-contradiction", "nlimean": "NLI mean (variant)",
           "inc": "Incompatibility detector v2, strict+contextual",
           "incstrict": "Incompatibility detector v2, strict",
           "cs": "CS = exp(Lambda_inf) (paper)", "cl": "Clause evidence Lambda_0, nats (paper)"}
TAGS = {"lcs": "Lcs", "geval": "Geval", "detect": "Det", "detbin": "DetFlag", "nli": "Nli", "nlimean": "NliMean",
        "inc": "Inc", "incstrict": "IncStrict", "cs": "Cs", "cl": "Cl"}
#: Members added after the first report; they draw their intervals from a separate stream (SEED + 1)
#: so that every earlier interval is unchanged. tau = 0.01 on each score's own scale.
ADDED = ("cs", "cl")
GROUPS = {"Cd": ("All", "Found", "Missed"), "Cp": ("All", "Found", "Missed", "Ctl")}


def outcome(da, db, tau):
    return -1 if db < da - tau else (1 if db > da + tau else 0)


def summarize(diffs, rng):
    o = np.array(diffs)
    n = len(o)
    res = {"n": n}
    if n == 0:
        return res
    idx = rng.integers(0, n, size=(BOOT, n))
    bo = o[idx]
    for k, v in (("fall", -1), ("tie", 0), ("rise", 1)):
        c = int((o == v).sum())
        bs = (bo == v).mean(axis=1) * 100
        res[k] = c
        res[k + "_pct"] = 100 * c / n
        res[k + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


def cmd_report(args):
    pairs = load_pairs()
    plan = json.load(open(os.path.join(OUT, "plan.json")))
    S = method_scores(pairs)
    gsample = set(plan["geval_chatprotect_pairs"])
    rng = np.random.default_rng(SEED)
    rng_added = np.random.default_rng(SEED + 1)
    J = {"tau": TAU, "boot": BOOT, "seed": SEED, "nli_model": NLI_MODEL, "model": MODEL,
         "methods": METHODS, "results": {}, "missing": {}}
    def members(ds, g):
        return [p for p in pairs if p["ds"] == ds and (p["group"] == g or (g == "All" and p["group"] != "Ctl"))]

    # Every method on every subset; G-Eval on ChatProtect only exists on its sample, so the other
    # methods are also reported on that sample (key suffix ":gs") for a like-for-like comparison.
    jobs = [(m, ds, g, False) for m in METHODS for ds, groups in GROUPS.items() for g in groups]
    jobs += [(m, "Cp", g, True) for m in ("lcs", "detect", "detbin") for g in GROUPS["Cp"]]
    for m, ds, g, gs in jobs:
        P = members(ds, g)
        if (m == "geval" and ds == "Cp") or gs:
            P = [p for p in P if p["pair"] in gsample]
        rows = []
        for p in P:
            a, b = side(S, m, p, "a"), side(S, m, p, "b")
            if a is not None and b is not None:
                rows.append(outcome(a, b, TAU))
        if not (P and rows):
            continue
        key = f"{m}:{ds}:{g}" + (":gs" if gs else "")
        J["results"][key] = {**summarize(rows, rng_added if m in ADDED else rng), "planned": len(P), "population": len(members(ds, g)),
                             "sample": bool(gs or (m == "geval" and ds == "Cp"))}
        if len(rows) < len(P):
            J["missing"][key] = len(P) - len(rows)
    J["paid_attempts"] = {m: len(_read_calls(m)) for m in ("detect", "geval")}
    J["paid_failures"] = {m: sum(r.get("score") is None for r in _read_calls(m)) for m in ("detect", "geval")}
    J["detect_prob_hist"] = np.histogram([r["prob"] for r in _read_calls("detect") if r.get("prob") is not None],
                                         bins=[0, 1, 5, 10, 25, 50, 75, 90, 101])[0].tolist()
    jdump(J, os.path.join(OUT, "counts.json"))
    # table
    print(f"{'method':<46}{'set':<10}{'n':>5}  {'falls':>22}  {'no change':>22}  {'rises':>22}")
    for k, r in J["results"].items():
        m, ds, g = k.split(":")[:3]
        g += " (G-Eval sample)" if k.endswith(":gs") else ""
        cell = lambda t: f"{r[t]:>4} {r[t + '_pct']:5.1f}% [{r[t + '_ci'][0]:4.1f},{r[t + '_ci'][1]:5.1f}]"
        print(f"{METHODS[m]:<46}{ds + ' ' + g:<26}{r['n']:>5}  {cell('fall')}  {cell('tie')}  {cell('rise')}")
    print("missing:", J["missing"], "paid:", J["paid_attempts"], "failures:", J["paid_failures"])
    if args.macros:
        write_macros(J, args.macros)


def write_macros(J, path):
    lines = ["% Generated by scripts/arr_review8_contra.py report -- do not edit by hand.",
             "% Review 8, T2.19: baselines on the contradiction-insertion pairs (tau = 0.01, 95% pair bootstrap)."]
    dsn = {"Cd": "ContraDoc", "Cp": "ChatProtect"}
    gn = {"All": "all positive pairs", "Found": "pairs whose contradiction the miner finds",
          "Missed": "pairs whose contradiction the miner misses", "Ctl": "consistent-sentence control"}

    def add(name, val, doc):
        assert re.fullmatch(r"rc[A-Za-z]+", name), name
        lines.append(f"% {doc}")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    add("rcTau", f"{TAU:g}", "fall/rise threshold on the [0,1] scale of each score")
    add("rcNliModel", "\\texttt{cross-encoder/nli-deberta-v3-base}", "local NLI model")
    add("rcBoot", f"{BOOT:,}".replace(",", "{,}"), "bootstrap draws over pairs")
    add("rcPaidDet", J["paid_attempts"]["detect"], "paid GPT-6 calls of the direct detector (attempts)")
    add("rcPaidGeval", J["paid_attempts"]["geval"], "paid GPT-6 calls of G-Eval on ChatProtect (attempts)")
    add("rcPaidTotal", sum(J["paid_attempts"].values()), "paid GPT-6 calls in total")
    for k, r in J["results"].items():
        m, ds, g = k.split(":")[:3]
        gs = k.endswith(":gs")
        base = f"rc{ds}{g}{TAGS[m]}" + ("Gs" if gs else "")
        what = f"{METHODS[m]}, {dsn[ds]}, {gn[g]}" + (", on the G-Eval sample" if gs else "")
        add(base + "N", r["n"], f"{what}: pairs scored")
        if r["n"] < r["planned"] or r["planned"] < r["population"]:
            add(base + "Pop", r["population"], f"{what}: pairs in the population")
        for t, tn in (("fall", "Fall"), ("tie", "Tie"), ("rise", "Rise")):
            add(base + tn, r[t], f"{what}: {t} count")
            add(base + tn + "Pct", f"{r[t + '_pct']:.1f}", f"{what}: {t} percent")
            lo, hi = r[t + "_ci"]
            add(base + tn + "Ci", f"[{lo:.1f}, {hi:.1f}]", f"{what}: {t} percent, 95% bootstrap interval")
    names = [l.split("}")[0].split("{\\")[1] for l in lines if l.startswith("\\newcommand")]
    assert len(names) == len(set(names))
    # no clash with any macro defined elsewhere in the paper sources
    others = set()
    for p in glob.glob(os.path.join(REPO, "docs", "arr2027", "**", "*.tex"), recursive=True):
        if os.path.abspath(p) == os.path.abspath(path):
            continue
        others |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(p, encoding="utf-8", errors="ignore").read()))
    clash = set(names) & others
    assert not clash, clash
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(names)} macros to {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pairs")
    s = sub.add_parser("nli")
    s.add_argument("--batch", type=int, default=64)
    s = sub.add_parser("run")
    s.add_argument("--method", choices=("detect", "geval"), required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--of", type=int, default=1)
    s.add_argument("--max-tries", type=int, default=2)
    s = sub.add_parser("report")
    s.add_argument("--macros", default=None)
    args = ap.parse_args()
    {"pairs": cmd_pairs, "nli": cmd_nli, "run": cmd_run, "report": cmd_report}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
