"""LCS on argumentative text: argument quality (Webis-ArgQuality-20) and fallacies (Touché 2026).

Plan: .claude/plans/ext-webis-touche.md. The pipeline is the ASAP one (scripts/asap_lcs.py):
sample, atomize, mine (graph miner), check every claim with the committee against general
knowledge, add baselines, score. Every run is a DATASET and a TAG with its own directories,
data/ext/<dataset>-<tag> and results/ext/<dataset>_<tag>; a pilot tag comes before the held-out
one, and the held-out predictions are written in results/ext/<dataset>_<tag>/PREDICTIONS.md
before its mining.

    D=webis; T=wpilot     # then T=w4 with --topics 4 --exclude-tag wpilot
    python scripts/arg_lcs.py $D $T sample --topics 1
    python scripts/arg_lcs.py $D $T atomize
    zsh scripts/run_ext_mined.sh data/ext/$D-$T results/ext/${D}_$T graph_gpt6 graph_deepseek
    python scripts/arg_lcs.py $D $T verify
    python scripts/arg_lcs.py $D $T judge
    python scripts/run_slot3_baselines.py --data-dir data/ext/$D-$T \\
        --out-dir results/ext/${D}_$T/baselines --group controls     # discourse, judge:gpt-6-sol:geval
    python scripts/arg_lcs.py $D $T score

    D=touche; T=tpilot    # then T=tall with --all --exclude-tag tpilot
    python scripts/arg_lcs.py $D $T sample --per-cell 5
    python scripts/arg_lcs.py $D $T atomize
    python scripts/arg_lcs.py $D $T struct      # secondary input: data/ext/touche-<tag>s
    ...
    python scripts/arg_lcs.py $D $T diagnose    # why LCS misses fallacies -> diagnosis.json

Datasets (both CC BY 4.0; raw files in data/ext/<dataset>/raw/, gitignored):
  webis   Webis-ArgQuality-20 (Gienapp et al., ACL 2020; Zenodo 3780049). args.me premises on 20
          topics; crowd pairwise judgments of logical, rhetorical and dialectical quality, all
          within topic, and Bradley-Terry scores fitted from them. Sampled by WHOLE topic, so
          every judgment between sampled arguments is kept.
  touche  Touché 2026 fallacy detection (Zenodo 20671661 v2; Sahai et al., ACL 2021 labels).
          Reddit comments, fallacious (8 types) or a comment accused of a type and found
          non-fallacious (`resembles_fallacy`), so each type has matched negatives. text_raw is
          used, with the thread title as context only; text_enhanced is never used (it was
          written with the gold label in view).

Committed worlds (flat priors; Lambda exact, src/fact_reasoner/exteval/exact.py):
    asserted  x* = 1: every claim as the text asserts it
    verdict   x*_i = 0 iff a committee majority labels claim i "false"
    strict    x*_i = 0 also for "unverifiable" factual claims (robustness only)
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import glob
import json
import math
import os
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from asap_lcs import (_ask, clean, count_connectives, lcs_flat, partial_spearman,  # noqa: E402
                      spearman)
from fact_reasoner.exteval.exact import VIOLATED, lambda_exact  # noqa: E402

GATEWAY = "https://ete-litellm.ai-models.vpc-int.res.ibm.com/v1"
SEED = 20261207
BOOT = 2000
COMMITTEE = ("azure/gpt-6.1-sol", "gcp/gemini-3.1-pro-preview", "aws/claude-opus-5-5")
LABELS = ("true", "false", "unverifiable", "opinion")
WORLDS = ("asserted", "verdict", "strict")
RAW = {"webis": os.path.join(REPO, "data", "ext", "webis", "raw"),
       "touche": os.path.join(REPO, "data", "ext", "touche", "raw")}
DIMS = ("logical", "rhetorical", "dialectical")
TYPES = ("hasty_generalization", "blackwhite", "slippery_slope", "authority", "population",
         "natural", "tradition", "worse_problems")
#: Mechanism groups (plan, "What LCS predicts"): hasty generalization asserts a false
#: generalization supported by a true premise (a violated support); false dilemma and slippery
#: slope are exploratory; the relevance fallacies have a true premise and an irrelevant inference.
GROUPS = {"hasty": ("hasty_generalization",), "dilemma": ("blackwhite",),
          "slope": ("slippery_slope",),
          "relevance": ("authority", "population", "natural", "tradition", "worse_problems")}


def paths(ds: str, tag: str) -> tuple[str, str]:
    return (os.path.join(REPO, "data", "ext", f"{ds}-{tag}"),
            os.path.join(REPO, "results", "ext", f"{ds}_{tag}"))


def jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------- raw data

def webis_args() -> dict[str, dict]:
    topics = {r["Topic ID"]: r for r in csv.DictReader(open(os.path.join(RAW["webis"], "webis-argquality20-topics.csv")))}
    out = {}
    for r in csv.DictReader(open(os.path.join(RAW["webis"], "webis-argquality20-full.csv"), newline="")):
        if r["Is Argument?"].strip().lower() != "true":
            continue
        key = f'{r["Discussion ID"]}_{r["Argument ID"]}'
        text = clean(r["Premise"])
        out[key] = {"key": key, "topic": r["Topic ID"], "query": topics[r["Topic ID"]]["Long Query"].strip(),
                    "stance": r["Stance"], "text": text, "words": len(text.split()),
                    **{d: float(r[f"{d.capitalize()} Quality"]) for d in DIMS},
                    "combined": float(r["Combined Quality"])}
    return out


def webis_pairs(dim: str) -> list[tuple[str, str, str]]:
    path = os.path.join(RAW["webis"], f"webis-argquality20-pairwise-{dim}.csv")
    return [(f'{r["Discussion ID A"]}_{r["Argument ID A"]}', f'{r["Discussion ID B"]}_{r["Argument ID B"]}',
             r["Comparison"].strip()) for r in csv.DictReader(open(path, newline=""))]


def touche_rows() -> list[dict]:
    rows = [dict(r, split="train") for r in jsonl(os.path.join(RAW["touche"], "touchefallacy_2026_train.jsonl"))]
    labels = {r["id"]: r for r in jsonl(os.path.join(RAW["touche"], "touchefallacy_2026_test_labels.jsonl"))}
    for r in jsonl(os.path.join(RAW["touche"], "touchefallacy_2026_test_task.jsonl")):
        lab = labels[r["id"]]
        rows.append(dict(r, split="test", **{k: lab[k] for k in ("fallacy_exists", "fallacy_type",
                                                                    "resembles_fallacy")}))
    for r in rows:
        r["stratum"] = r["fallacy_type"] if r["fallacy_exists"] else r["resembles_fallacy"]
        assert r["stratum"] in TYPES, r["id"]
    return rows


# ---------------------------------------------------------------------------- sample

def cmd_sample(args) -> int:
    data, _ = paths(args.ds, args.tag)
    rng = random.Random(SEED)
    exclude = set()
    for t in args.exclude_tag:
        exclude |= {p.get("topic") if args.ds == "webis" else p["key"]
                    for p in jsonl(os.path.join(paths(args.ds, t)[0], "sample.jsonl"))}
    if args.ds == "webis":
        A = webis_args()
        topics = sorted({a["topic"] for a in A.values()} - exclude, key=int)
        pick = sorted(rng.sample(topics, args.topics), key=int)
        sample = [dict(A[k], id=f"webis-{k}") for k in sorted(A) if A[k]["topic"] in pick]
        print(f"topics {pick} (excluded {sorted(exclude)}): {len(sample)} arguments")
        for t in pick:
            w = [s["words"] for s in sample if s["topic"] == t]
            print(f"  topic {t} {A[next(k for k in A if A[k]['topic'] == t)]['query']!r}: "
                  f"n={len(w)}, words {min(w)}-{max(w)} (median {st.median(w):g})")
    else:
        rows = [r for r in touche_rows() if r["id"] not in exclude]
        if args.all:
            chosen = rows
        else:
            cells = defaultdict(list)
            for r in rows:
                if r["split"] == "train":
                    cells[(r["stratum"], r["fallacy_exists"])].append(r)
            chosen = [r for c in sorted(cells) for r in rng.sample(sorted(cells[c], key=lambda r: r["id"]), args.per_cell)]
        sample = []
        for r in chosen:
            text = clean(r["text_raw"])
            sample.append({"id": "touche-" + r["id"].split(":")[-1], "key": r["id"], "split": r["split"],
                           "fallacy": int(r["fallacy_exists"]), "type": r["fallacy_type"],
                           "stratum": r["stratum"], "title": clean(r["text_raw_title"] or ""),
                           "text": text, "words": len(text.split()), "argument_base": r["argument_base"]})
        c = Counter((s["stratum"], s["fallacy"]) for s in sample)
        print(f"{len(sample)} comments (excluded {len(exclude)}); per type (fallacious, negative):")
        for t in TYPES:
            print(f"  {t:22s} {c[(t, 1)]:4d} {c[(t, 0)]:4d}")
    write_jsonl(os.path.join(data, "sample.jsonl"), sample)
    return 0


# ---------------------------------------------------------------------------- atomize

#: Added to the atomizer's rules (as ASAP's essay rule). The context line carries the debate
#: topic (Webis) or the thread title (Touché) to resolve references; it is never atomized.
ARG_RULE = (
    "- The paragraph is an argument written by a person in an online discussion. State the "
    "writer's own claims, opinions and recommendations directly, as the writer asserts them; "
    "never introduce them with \"the author argues\", \"the writer believes\" or \"the commenter "
    "says\". Keep a conditional (\"if A then B\") or a disjunction (\"either A or B\") as one "
    "atomic unit.\n"
    "- If the paragraph starts with a line beginning \"CONTEXT:\", use that line only to resolve "
    "what the rest of the paragraph refers to; never produce atomic units from the CONTEXT line.\n")


def context_of(ds: str, p: dict) -> str:
    return f'Debate topic: {p["query"]}' if ds == "webis" else f'Thread title: {p["title"]}'


def item_for(ds: str, p: dict, atoms: list[str], atomizer: str) -> dict:
    items = [{"id": f"a{k}", "pos": k, "text": t.strip(), "factual": True, "stance": "asserted"}
             for k, t in enumerate(a for a in atoms if a.strip())]
    exp = ({"family_id": p["topic"], **{d: p[d] for d in DIMS}} if ds == "webis" else
           {"family_id": p["stratum"], "fallacy": p["fallacy"], "type": p["type"], "stratum": p["stratum"]})
    return {"id": p["id"], "name": f"{ds} {p['key']}", "source": {"webis": "Webis-ArgQuality-20 (CC BY 4.0)",
            "touche": "Touché 2026 fallacy detection (CC BY 4.0)"}[ds], "response": p["text"],
            "num_atoms": len(items), "atoms": items, "relations": [], "non_relations": [],
            "expected": exp, "meta": {"words": p["words"], "context": context_of(ds, p), "atomizer": atomizer,
                                      **({"topic": p["topic"]} if ds == "webis" else {"split": p["split"]})}}


def cmd_atomize(args) -> int:
    import fact_reasoner.core.atomizer as AT
    from fact_reasoner import build_backend

    data, _ = paths(args.ds, args.tag)
    anchor = "- Each atomic unit is standalone"
    if ARG_RULE not in AT.INSTRUCTION_ATOMIZER:
        assert anchor in AT.INSTRUCTION_ATOMIZER
        AT.INSTRUCTION_ATOMIZER = AT.INSTRUCTION_ATOMIZER.replace(anchor, ARG_RULE + anchor, 1)
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    atomizer = AT.Atomizer(build_backend("openai", model_id=args.model, base_url=GATEWAY, api_key=key),
                           raise_errors=True)
    sample = jsonl(os.path.join(data, "sample.jsonl"))
    out_path = os.path.join(data, "items.jsonl")
    done = {r["id"]: r for r in jsonl(out_path)}
    todo = [p for p in sample if p["id"] not in done]
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        outs = asyncio.run(atomizer.run_batch([f"CONTEXT: {context_of(args.ds, p)}\n{p['text']}" for p in chunk]))
        for p, atoms in zip(chunk, outs):
            it = item_for(args.ds, p, list(atoms.values()), args.model)
            if it["num_atoms"]:
                done[p["id"]] = it
            else:
                print(f"  {p['id']}: atomizer returned nothing; will retry on the next run")
        write_jsonl(out_path, (done[p["id"]] for p in sample if p["id"] in done))
        print(f"  atomized {min(i + args.batch, len(todo))}/{len(todo)}", flush=True)
    rows = jsonl(out_path)
    n = [r["num_atoms"] for r in rows]
    print(f"{len(rows)} items, claims {min(n)}-{max(n)} (median {st.median(n):g}, mean {st.mean(n):.1f})")
    # Leakage checks: claims about the writer, and claims copied from the context line.
    about = sum(bool(re.match(r"(?i)the (author|writer|commenter|poster)\b", a["text"]))
                for r in rows for a in r["atoms"])
    ctx = sum(1 for r in rows for a in r["atoms"]
              if _overlap(a["text"], r["meta"]["context"].split(":", 1)[1]) >= 0.8)
    print(f"claims starting 'The author/writer/commenter': {about}; claims copied from the context: {ctx}")
    return 0


def _overlap(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(wa & wb) / max(1, len(wa))


def cmd_struct(args) -> int:
    """Touché's secondary input: the dataset's own {claim, supports} as the claims."""
    assert args.ds == "touche"
    data, _ = paths(args.ds, args.tag)
    out = []
    for p in jsonl(os.path.join(data, "sample.jsonl")):
        arg = p["argument_base"]
        arg = ast.literal_eval(arg) if isinstance(arg, str) else arg
        atoms = [arg.get("claim") or ""] + list(arg.get("supports") or [])
        it = item_for(args.ds, p, [str(a) for a in atoms], "argument_base")
        if it["num_atoms"]:
            out.append(it)
    sdata = data + "s"
    os.makedirs(sdata, exist_ok=True)
    write_jsonl(os.path.join(sdata, "sample.jsonl"), jsonl(os.path.join(data, "sample.jsonl")))
    write_jsonl(os.path.join(sdata, "items.jsonl"), out)
    n = [r["num_atoms"] for r in out]
    print(f"{len(out)} items -> {sdata}; claims {min(n)}-{max(n)} (median {st.median(n):g})")
    return 0


# ---------------------------------------------------------------------------- verify

VERIFY_PROMPT = """You are fact-checking claims extracted from a text posted in an online discussion.
Below are the CONTEXT, the full TEXT and a numbered list of CLAIMS extracted from it. Label every
claim, as it is stated, using your general knowledge:

  "true"          a factual statement that is correct
  "false"         a factual statement that is wrong, including an over-broad generalization stated
                  as fact (for example "all X are Y" or "X never happens" when that does not hold)
  "unverifiable"  a factual statement you cannot check, such as the writer's personal experience
                  or a specific private event
  "opinion"       an evaluation, recommendation, value judgment, prediction or hypothetical

A generalization about a group of people or things stated as fact ("X regularly do Y", "anyone can
do Z", "most X are Y") is a factual statement even when it is worded with loaded or emotional
language: label it "true" or "false" by whether it holds in general. Label a claim "opinion" only
when it is the writer's own evaluation or recommendation.

Judge each claim on its own: do not judge whether it supports the writer's position.

Return ONLY a JSON list with one object per claim, in order:
  {{"id": "<claim id>", "label": "<one label>"}}

CONTEXT: {context}

TEXT:
\"\"\"{text}\"\"\"

CLAIMS:
{claims}
"""


def cmd_verify(args) -> int:
    from concurrent.futures import ThreadPoolExecutor

    data, _ = paths(args.ds, args.tag)
    items = jsonl(os.path.join(data, "items.jsonl"))
    import hashlib
    version = hashlib.sha1(VERIFY_PROMPT.encode()).hexdigest()[:8]
    cache_path = os.path.join(data, f"verdicts_raw_{version}.jsonl")
    cache = {(r["item_id"], r["model"]): r["out"] for r in jsonl(cache_path)}
    jobs = []
    for it in items:
        claims = "\n".join(f'{a["id"]}: {a["text"]}' for a in it["atoms"])
        prompt = VERIFY_PROMPT.format(context=it["meta"]["context"], text=it["response"], claims=claims)
        jobs += [(it["id"], m, prompt) for m in COMMITTEE if (it["id"], m) not in cache]
    print(f"prompt {version}: {len(jobs)} committee calls to make ({len(cache)} cached)")

    def run(job):
        iid, model, prompt = job
        try:
            return iid, model, _ask(model, prompt)
        except RuntimeError as e:
            print(f"  FAILED {iid} {model}: {e}")
            return iid, model, None

    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(cache_path, "a") as f:
        for k, (iid, model, out) in enumerate(ex.map(run, jobs)):
            if out is not None:
                cache[(iid, model)] = out
                f.write(json.dumps({"item_id": iid, "model": model, "out": out}) + "\n")
                f.flush()
            if k % 100 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
    rows = []
    for it in items:
        got = {m: {str(o.get("id")): str(o.get("label", "")).strip().lower()
                   for o in cache.get((it["id"], m)) or []} for m in COMMITTEE}
        for a in it["atoms"]:
            labels = {m: got[m].get(a["id"]) for m in COMMITTEE}
            top = Counter(v for v in labels.values() if v in LABELS).most_common(1)
            maj = top[0][0] if top and top[0][1] >= 2 else "unresolved"
            rows.append({"item_id": it["id"], "atom_id": a["id"], "text": a["text"], "labels": labels,
                         "majority": maj})
    write_jsonl(os.path.join(data, "verdicts.jsonl"), rows)
    missing = sum(v is None for r in rows for v in r["labels"].values())
    print("majority labels:", dict(Counter(r["majority"] for r in rows)),
          f"| claims {len(rows)}, missing individual labels {missing}")
    if args.ds == "touche":
        exp = {it["id"]: it["expected"] for it in items}
        anyf = defaultdict(list)
        for iid, rs in _by_item(rows).items():
            anyf[(exp[iid]["stratum"], exp[iid]["fallacy"])].append(any(r["majority"] == "false" for r in rs))
        print("share with >= 1 false claim (fallacious / negative):")
        for t in TYPES:
            f1, f0 = anyf.get((t, 1), []), anyf.get((t, 0), [])
            print(f"  {t:22s} {_share(f1)} {_share(f0)}")
    return 0


def _by_item(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["item_id"]].append(r)
    return out


def _share(v):
    return f"{100 * sum(v) / len(v):5.1f}% (n={len(v)})" if v else "   --"


# ---------------------------------------------------------------------------- judges

WEBIS_LOGIC = """You will rate the LOGICAL quality of an argument from an online debate.

A text of high logical quality has a clearly stated claim that is supported by relevant and
sufficient evidence combined in a plausible way. Judge only the logical structure: not the style
of writing, and not how useful the argument would be in a debate.

Debate topic: {context}

Argument:
\"\"\"{text}\"\"\"

Reason briefly, then give your rating from 1 (very poor logical quality) to 5 (excellent) as a
single digit in square brackets, for example [3]."""

TOUCHE_FALLACY = """You will read a comment from an online discussion and decide whether its
argument commits a logical fallacy, such as an appeal to authority, to popularity, to nature or
to tradition, an appeal to worse problems, a false dilemma, a hasty generalization or a slippery
slope. Many comments resemble a fallacy without committing one.

Thread title: {title}

Comment:
\"\"\"{text}\"\"\"

Reason briefly, then give the probability (0 to 100) that the comment commits a logical fallacy,
as a number in square brackets, for example [40]."""

_NUM = re.compile(r"\[\s*(\d{1,3})\s*\]")


def cmd_judge(args) -> int:
    from run_fair_judges import make_generate, run_jobs

    data, root = paths(args.ds, args.tag)
    items = {r["id"]: r for r in jsonl(os.path.join(data, "items.jsonl"))}
    sample = {p["id"]: p for p in jsonl(os.path.join(data, "sample.jsonl"))}
    gen = make_generate(args.model)
    name, hi = ("webislogic", 5) if args.ds == "webis" else ("fallacy", 100)
    raw = os.path.join(root, "baselines", "raw", f"{name}__{args.model}.jsonl")
    jobs = [{"key": [iid, s], "iid": iid} for iid in sorted(items) for s in range(args.seeds)]

    def worker(job):
        it, p = items[job["iid"]], sample[job["iid"]]
        prompt = (WEBIS_LOGIC.format(context=p["query"], text=it["response"]) if args.ds == "webis"
                  else TOUCHE_FALLACY.format(title=p["title"], text=it["response"]))
        text = gen(prompt)
        m = [int(x) for x in _NUM.findall(text) if 0 <= int(x) <= hi]
        r = m[-1] if m and (args.ds != "webis" or m[-1] >= 1) else None
        return {"key": job["key"], "ok": r is not None, "rating": r, "tail": text[-300:]}

    run_jobs(jobs, raw, worker, args.workers)
    by = defaultdict(list)
    for r in jsonl(raw):
        if r.get("ok"):
            by[r["key"][0]].append(r["rating"])
    # Scores point the same way as LCS: higher = better argument (the fallacy judge is negated).
    sign = 1 if args.ds == "webis" else -1
    write_jsonl(os.path.join(root, "baselines", f"judge__{args.model}__{name}.jsonl"),
                ({"item_id": iid, "name": f"judge_{name}@{args.model}", "score": sign * st.mean(v),
                  "diagnostics": {"runs": v}} for iid, v in sorted(by.items())))
    print(f"wrote {name} scores for {len(by)} items")
    return 0


# ---------------------------------------------------------------------------- score

def load_baselines(root):
    out = defaultdict(dict)
    for path in glob.glob(os.path.join(root, "baselines", "*.jsonl")):
        for r in jsonl(path):
            if r.get("score") is not None:
                out[r["name"]][r["item_id"]] = r["score"]
    return out


def score_rows(ds, tag, arm):
    import arr_coherence_eval as A

    data, root = paths(ds, tag)
    items = {r["id"]: r for r in jsonl(os.path.join(data, "items.jsonl"))}
    verdicts = defaultdict(dict)
    for r in jsonl(os.path.join(data, "verdicts.jsonl")):
        verdicts[r["item_id"]][r["atom_id"]] = r["majority"]
    base = load_baselines(root)
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "arms", arm, "records", "*.json"))):
        rec = json.load(open(path))
        it = items.get(rec["item_id"])
        if it is None or rec.get("error"):
            continue
        n = it["num_atoms"]
        rels = [(int(x["source"][1:]), int(x["target"][1:]), x["type"], float(x["probability"]))
                for x in rec.get("relations") or [] if x["type"] in VIOLATED]
        v = verdicts.get(it["id"], {})
        lab = [v.get(f"a{k}") for k in range(n)]
        X = {"asserted": [1] * n, "verdict": [0 if l == "false" else 1 for l in lab],
             "strict": [0 if l in ("false", "unverifiable") else 1 for l in lab]}
        nf, nt = sum(l == "false" for l in lab), sum(l == "true" for l in lab)
        row = {"id": it["id"], **it["expected"], "words": it["meta"]["words"], "claims": n,
               "relations": len(rels), "connectives": count_connectives(it["response"]),
               "types": dict(Counter(r[2] for r in rels)),
               **{l: sum(x == l for x in lab) for l in LABELS + ("unresolved",)},
               "precision": 1.0 - nf / (nf + nt) if nf + nt else 1.0, "any_false": int(nf > 0)}
        for w in WORLDS:
            ex = lambda_exact(n, rels, X[w])
            sup = sum(A.is_support(r, X[w]) for r in rels)
            row[w] = {"lambda": ex["lambda"], "lcs": lcs_flat(ex["lambda"], n), "supports": sup,
                      "violated": len(rels) - sup,
                      "violated_entail": sum(1 for r in rels if r[2] == "entailment" and not A.is_support(r, X[w])),
                      "wsum": float(sum(r[3] * (1 if A.is_support(r, X[w]) else -1) for r in rels)),
                      "indep": A.independent_evidence([0.5] * n, rels, X[w]),
                      "lin": A.linear_evidence([0.5] * n, rels, X[w])}
        for name, sc in base.items():
            if it["id"] in sc:
                row.setdefault("baselines", {})[name] = sc[it["id"]]
        rows.append(row)
    return rows


def scorers(rows):
    """name -> function(row) for every score compared (higher = better argument)."""
    out = {"words": lambda r: r["words"], "claims": lambda r: r["claims"],
           "relations": lambda r: r["relations"], "precision": lambda r: r["precision"]}
    for w in WORLDS:
        out[f"lcs_{w}"] = (lambda w: lambda r: r[w]["lcs"])(w)
        out[f"lpc_{w}"] = (lambda w: lambda r: r[w]["lambda"] / r["claims"])(w)
        for k in ("wsum", "indep", "lin"):
            out[f"{k}_{w}"] = (lambda w, k: lambda r: r[w][k])(w, k)
    for b in sorted({k for r in rows for k in r.get("baselines", {})}):
        out[b] = (lambda b: lambda r: r.get("baselines", {}).get(b, float("nan")))(b)
    return out


def _pct(vals):
    vals = sorted(v for v in vals if not math.isnan(v))
    if len(vals) < 100:
        return (float("nan"), float("nan"))
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


# --- Webis: pair accuracy, within-topic correlation, conditional logistic -------------------

def pair_acc(pairs, f, w=None):
    """Share of non-tie human preferences (winner, loser) the scorer orders the same way; a
    scorer tie counts 1/2. ``w`` weights each pair (bootstrap multiplicities)."""
    num = den = 0.0
    for k, (a, b) in enumerate(pairs):
        wk = 1.0 if w is None else w[k]
        if not wk:
            continue
        fa, fb = f(a), f(b)
        if math.isnan(fa) or math.isnan(fb):
            continue
        num += wk * (1.0 if fa > fb else 0.5 if fa == fb else 0.0)
        den += wk
    return num / den if den else float("nan")


def logit_beta(pairs, f, w=None):
    """P(winner beats loser) = sigma(b1 * dz(f) + b2 * dlog(words)), no intercept (each pair is
    entered in both orders). Returns b1 (per SD of f)."""
    import numpy as np
    vals = [f(r) for p in pairs for r in p]
    sd = st.pstdev(vals) or 1.0
    X, Y, W = [], [], []
    for k, (a, b) in enumerate(pairs):
        wk = 1.0 if w is None else w[k]
        if not wk:
            continue
        d = [(f(a) - f(b)) / sd, math.log(a["words"]) - math.log(b["words"])]
        X += [d, [-d[0], -d[1]]]
        Y += [1, 0]
        W += [wk, wk]
    X, Y, W = np.array(X), np.array(Y, float), np.array(W, float)
    beta = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ beta))
        g = X.T @ (W * (Y - p))
        H = (X * (W * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return float(beta[0])


def topic_partial(rows, f, dim, extra=()):
    """Within-topic partial Spearman of f with the BT score given words (and the scores in
    ``extra``), weighted by n."""
    by = defaultdict(list)
    for r in rows:
        by[r["family_id"]].append(r)
    ctl = lambda R: [[r["words"] for r in R]] + [[g(r) for r in R] for g in extra]  # noqa: E731
    vals = [(len(R), partial_spearman([f(r) for r in R], [r[dim] for r in R], ctl(R)))
            for R in by.values() if len(R) >= 10]
    vals = [(n, v) for n, v in vals if not math.isnan(v)]
    return sum(n * v for n, v in vals) / sum(n for n, _ in vals) if vals else float("nan")


def topic_rho(rows, f, dim):
    by = defaultdict(list)
    for r in rows:
        by[r["family_id"]].append(r)
    vals = [(len(R), spearman([f(r) for r in R], [r[dim] for r in R])) for R in by.values() if len(R) >= 10]
    vals = [(n, v) for n, v in vals if not math.isnan(v)]
    return sum(n * v for n, v in vals) / sum(n for n, _ in vals) if vals else float("nan")


def analyze_webis(rows, min_claims=1):
    rows = [r for r in rows if r["claims"] >= min_claims]
    by_key = {r["id"].split("-", 1)[1]: r for r in rows}
    F = scorers(rows)
    pairs = {}
    for dim in DIMS:
        P = []
        for a, b, c in webis_pairs(dim):
            if a in by_key and b in by_key and c in ("A", "B"):
                P.append((by_key[a], by_key[b]) if c == "A" else (by_key[b], by_key[a]))
        pairs[dim] = P
    matched = [p for p in pairs["logical"] if abs(math.log(p[0]["words"] / p[1]["words"])) < 0.2]
    # Ceiling: how often the fitted BT score itself agrees with the individual judgments.
    ceiling = pair_acc(pairs["logical"], lambda r: r["logical"])
    # Bootstrap: resample arguments within topic; a pair counts c(a) * c(b) times.
    rng = random.Random(SEED)
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["family_id"]].append(r["id"])
    draws = []
    for _ in range(BOOT):
        c = Counter(rng.choice(ids) for ids in by_t.values() for _ in ids)
        draws.append(c)

    def weights(P, c):
        return [c[a["id"]] * c[b["id"]] for a, b in P]

    def resample_rows(c):
        return [r for r in rows for _ in range(c[r["id"]])]

    out = {"n_args": len(rows), "n_pairs": {d: len(P) for d, P in pairs.items()}, "n_matched": len(matched),
           "ceiling": ceiling, "scorers": {}}
    for name, f in F.items():
        if all(math.isnan(f(r)) for r in rows):
            continue
        res = {"acc": pair_acc(pairs["logical"], f), "acc_matched": pair_acc(matched, f),
               "acc_rhet": pair_acc(pairs["rhetorical"], f), "acc_dial": pair_acc(pairs["dialectical"], f),
               "rho": topic_rho(rows, f, "logical"), "partial": topic_partial(rows, f, "logical"),
               "partial_rhet": topic_partial(rows, f, "rhetorical")}
        main = name.startswith(("lcs_", "lin_")) or name in ("words", "relations", "precision") or name.startswith("judge")
        if main:
            bs = defaultdict(list)
            for c in draws:
                bs["acc"].append(pair_acc(pairs["logical"], f, weights(pairs["logical"], c)))
                bs["acc_matched"].append(pair_acc(matched, f, weights(matched, c)))
                R = resample_rows(c)
                bs["partial"].append(topic_partial(R, f, "logical"))
                bs["disc"].append(topic_partial(R, f, "logical") - topic_partial(R, f, "rhetorical"))
                if name.startswith("lcs_"):
                    bs["beta"].append(logit_beta(pairs["logical"], f, weights(pairs["logical"], c)))
            for k, v in bs.items():
                res[f"{k}_ci"] = _pct(v)
            if name.startswith("lcs_"):
                res["beta"] = logit_beta(pairs["logical"], f)
            res["disc"] = res["partial"] - res["partial_rhet"]
        # Beyond length AND a judge (for LCS and its variants), or AND LCS (for the judges), on the
        # arguments every judge scored.
        J = {"geval": "judge_geval@gpt-6-sol", "defjudge": "judge_webislogic@gpt-6-sol"}
        RJ = [r for r in rows if all(j in r.get("baselines", {}) for j in J.values())]
        if name.startswith(("lcs_", "lin_", "indep_", "wsum_")) or name in J.values():
            others = ([("lcs", F["lcs_asserted"])] if name in J.values() else
                      [(k, (lambda j: lambda r: r["baselines"][j])(j)) for k, j in J.items()])
            if name not in J.values():
                others.append(("both", None))
            for k, g in others:
                ex = ([F[J["geval"]], F[J["defjudge"]]] if k == "both" else [g])
                fn = lambda R, ex=ex: topic_partial(R, f, "logical", ex)  # noqa: E731
                res[f"partial_w{k}"] = fn(RJ)
                if main:
                    rng2 = random.Random(SEED + 1)
                    byj = defaultdict(list)
                    for r in RJ:
                        byj[r["family_id"]].append(r)
                    res[f"partial_w{k}_ci"] = _pct([fn([rng2.choice(S) for S in byj.values() for _ in S])
                                                    for _ in range(BOOT)])
            res["n_judged"] = len(RJ)
        out["scorers"][name] = res
    return out


# --- Touché: stratified AUC ----------------------------------------------------------------

def strat_auc(rows, f, strata_key, w=None):
    """P(a negative outscores a fallacious comment of the same stratum), ties 1/2, pooled over
    strata by their number of (fallacious, negative) pairs. 0.5 = no separation."""
    by = defaultdict(list)
    for k, r in enumerate(rows):
        wk = 1.0 if w is None else w[k]
        if wk:
            v = f(r)
            if not math.isnan(v):
                by[strata_key(r)].append((v, r["fallacy"], wk))
    num = den = 0.0
    for S in by.values():
        S.sort(key=lambda t: t[0])
        tot_f = sum(wk for _, y, wk in S if y == 1)
        below_f = 0.0  # weighted fallacious strictly below the current value
        i = 0
        while i < len(S):
            j = i
            while j < len(S) and S[j][0] == S[i][0]:
                j += 1
            tie_f = sum(wk for _, y, wk in S[i:j] if y == 1)
            tie_n = sum(wk for _, y, wk in S[i:j] if y == 0)
            num += tie_n * (below_f + 0.5 * tie_f)
            den += tie_n * tot_f
            below_f += tie_f
            i = j
    return num / den if den else float("nan")


def analyze_touche(rows):
    F = scorers(rows)
    rng = random.Random(SEED)
    cells = defaultdict(list)
    for k, r in enumerate(rows):
        cells[(r["stratum"], r["fallacy"])].append(k)
    draws = []
    for _ in range(BOOT):
        c = Counter(rng.choice(ks) for ks in cells.values() for _ in ks)
        draws.append([c[k] for k in range(len(rows))])
    W = sorted(r["words"] for r in rows)
    cuts = (W[len(W) // 3], W[2 * len(W) // 3])
    tert = lambda r: 0 if r["words"] < cuts[0] else 1 if r["words"] < cuts[1] else 2  # noqa: E731
    out = {"n": len(rows), "cells": {f"{t}|{y}": len(v) for (t, y), v in sorted(cells.items())},
           "groups": {}, "diagnostics": {}}
    for g, types in list(GROUPS.items()) + [("all", TYPES)]:
        R_idx = [k for k, r in enumerate(rows) if r["stratum"] in types]
        R = [rows[k] for k in R_idx]
        res = {}
        for name, f in F.items():
            if all(math.isnan(f(r)) for r in R):
                continue
            e = {"auc": strat_auc(R, f, lambda r: r["stratum"]),
                 "auc_len": strat_auc(R, f, lambda r: (r["stratum"], tert(r)))}
            if name.startswith(("lcs_", "lin_")) or name in ("words", "relations", "precision") or name.startswith("judge"):
                e["auc_ci"] = _pct([strat_auc(R, f, lambda r: r["stratum"], [d[k] for k in R_idx]) for d in draws])
                e["auc_len_ci"] = _pct([strat_auc(R, f, lambda r: (r["stratum"], tert(r)), [d[k] for k in R_idx])
                                        for d in draws])
            res[name] = e
        # LCS against claim truth alone (T5): the verdict-world AUC difference.
        dif = lambda S, w=None: (strat_auc(S, F["lcs_verdict"], lambda r: r["stratum"], w)  # noqa: E731
                                 - strat_auc(S, F["precision"], lambda r: r["stratum"], w))
        res["diff_lcs_precision"] = {"value": dif(R), "ci": _pct([dif(R, [d[k] for k in R_idx]) for d in draws])}
        out["groups"][g] = res
    for t in TYPES:
        for y in (1, 0):
            R = [r for r in rows if r["stratum"] == t and r["fallacy"] == y]
            if not R:
                continue
            out["diagnostics"][f"{t}|{y}"] = {
                "n": len(R), "words": st.median(r["words"] for r in R), "claims": st.median(r["claims"] for r in R),
                "relations": st.mean(r["relations"] for r in R),
                "any_false": st.mean(r["any_false"] for r in R),
                "opinion_share": st.mean(r["opinion"] / r["claims"] for r in R),
                "violated_entail_verdict": st.mean(r["verdict"]["violated_entail"] > 0 for r in R),
                "exclusive": st.mean(r["types"].get("exclusive", 0) > 0 for r in R),
                "lcs_asserted": st.median(r["asserted"]["lcs"] for r in R),
                "lcs_verdict": st.median(r["verdict"]["lcs"] for r in R)}
    return out


# ---------------------------------------------------------------------------- diagnose (Touché)

ENDPOINT_LABELS = LABELS + (None,)
SENSES = ("Evidence", "Cause-Effect", "Restatement", "Refutation", "Alternative", "Disjunction")


def _touche_features(it, rec, v):
    """Everything the pipeline extracts from one comment: claim labels, the drawn graph, length.
    Feature blocks: 'labels' (the committee's label counts) and 'graph' (the relations, their
    endpoint labels, senses, strengths and shape, plus claim count and length)."""
    rels = rec.get("relations") or []
    ent = [x for x in rels if x["type"] == "entailment"]
    lab = Counter(v.get(a["id"]) for a in it["atoms"])
    ends = Counter((v.get(x["source"]), v.get(x["target"])) for x in ent)
    indeg, outdeg = Counter(x["target"] for x in rels), Counter(x["source"] for x in rels)
    graph = ([ends[(a, b)] for a in ENDPOINT_LABELS for b in ENDPOINT_LABELS]
             + [sum(x.get("sense") == s for x in rels) for s in SENSES]
             + [st.mean(x["probability"] for x in rels) if rels else 0.0, len(rels), it["num_atoms"],
                math.log(it["meta"]["words"]), max(indeg.values(), default=0), max(outdeg.values(), default=0),
                sum(x["target"] in outdeg for x in rels)])
    return {"labels": [lab[l] for l in ENDPOINT_LABELS], "graph": graph}


def _cv_strat_auc(R, X, repeats=5, folds=5):
    """Out-of-fold predictions of a logistic model (P(fallacious)), scored with the same
    within-type AUC as the paper; mean over repeated stratified folds."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = np.asarray(X, float), np.array([r["fallacy"] for r in R])
    strata = np.array([f'{r["stratum"]}|{r["fallacy"]}' for r in R])
    aucs = []
    for rep in range(repeats):
        pred = np.zeros(len(R))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=SEED + rep).split(X, strata):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000)).fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        # Higher score = better argument, as for every other scorer.
        aucs.append(strat_auc([dict(r, _s=-p) for r, p in zip(R, pred)], lambda r: r["_s"], lambda r: r["stratum"]))
    return st.mean(aucs)


def cmd_diagnose(args) -> int:
    """Why LCS cannot separate fallacies (Touché only): where the drawn supports end, and how well
    ANY model of the extracted representation could do (a cross-validated ceiling)."""
    if args.ds != "touche":
        raise SystemExit("diagnose: touche only")
    data, root = paths(args.ds, args.tag)
    items = {r["id"]: r for r in jsonl(os.path.join(data, "items.jsonl"))}
    sample = {p["id"]: p for p in jsonl(os.path.join(data, "sample.jsonl"))}
    parent = {r["id"]: bool(r.get("text_raw_parent")) for r in touche_rows()}
    V = defaultdict(dict)
    for r in jsonl(os.path.join(data, "verdicts.jsonl")):
        V[r["item_id"]][r["atom_id"]] = r["majority"]
    group_of = {t: g for g, ts in GROUPS.items() for t in ts}
    out = {"parent_share": st.mean(parent[sample[i]["key"]] for i in items),
           "parent_share_by_label": {str(y): st.mean(parent[sample[i]["key"]] for i, it in items.items()
                                                     if it["expected"]["fallacy"] == y) for y in (1, 0)},
           "arms": {}}
    for arm in args.arms:
        R, supports, strength, labels = [], defaultdict(Counter), defaultdict(list), defaultdict(Counter)
        for path in sorted(glob.glob(os.path.join(root, "arms", arm, "records", "*.json"))):
            rec = json.load(open(path))
            it = items.get(rec["item_id"])
            if it is None or rec.get("error"):
                continue
            v, e = V[it["id"]], it["expected"]
            g = group_of[e["stratum"]]
            for a in it["atoms"]:
                labels[f"{g}|{e['fallacy']}"][v.get(a["id"])] += 1
            for x in rec.get("relations") or []:
                if x["type"] == "entailment":
                    for key in ("all", g, f"{g}|{e['fallacy']}"):
                        supports[key][v.get(x["target"])] += 1
                    strength[str(e["fallacy"])].append(x["probability"])
            R.append({"stratum": e["stratum"], "fallacy": e["fallacy"], "group": g,
                      **_touche_features(it, rec, v)})
        if not R:
            continue
        ends = {k: {"n": sum(c.values()), **{str(l): c[l] / sum(c.values()) for l in ENDPOINT_LABELS}}
                for k, c in supports.items()}
        ceil = {}
        for g, types in list(GROUPS.items()) + [("all", TYPES)]:
            S = [r for r in R if r["stratum"] in types]
            onehot = lambda r: [r["stratum"] == t for t in types]  # noqa: E731
            ceil[g] = {"n": len(S),
                       "all": _cv_strat_auc(S, [r["labels"] + r["graph"] + onehot(r) for r in S]),
                       "labels": _cv_strat_auc(S, [r["labels"] + onehot(r) for r in S]),
                       "graph": _cv_strat_auc(S, [r["graph"] + onehot(r) for r in S])}
            print(f"{arm} {g:9s} n={len(S):4d} ceiling all={ceil[g]['all']:.3f} labels={ceil[g]['labels']:.3f} "
                  f"graph={ceil[g]['graph']:.3f}")
        print(f"{arm} supports into opinion {ends['all']['opinion']:.3f}, false {ends['all']['false']:.3f} "
              f"(n={ends['all']['n']})")
        out["arms"][arm] = {"support_targets": ends, "ceiling": ceil,
                            "support_strength": {y: st.mean(v) for y, v in strength.items()},
                            "claim_labels": {k: {str(l): c[l] / sum(c.values()) for l in ENDPOINT_LABELS}
                                             for k, c in sorted(labels.items())}}
    path = os.path.join(root, "diagnosis.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"parent share {out['parent_share']:.3f} -> {path}")
    return 0


def cmd_score(args) -> int:
    global BOOT
    BOOT = args.boot
    _, root = paths(args.ds, args.tag)
    report = {}
    for arm in args.arms:
        rows = score_rows(args.ds, args.tag, arm)
        if not rows:
            print(f"{arm}: no records")
            continue
        if args.ds == "webis":
            report[arm] = {"all": analyze_webis(rows), "min3": analyze_webis(rows, 3)}
            _print_webis(arm, report[arm]["all"])
        else:
            report[arm] = analyze_touche(rows)
            _print_touche(arm, report[arm])
    path = os.path.join(root, "eval.json")
    json.dump(report, open(path, "w"), indent=1, default=float)
    print(f"-> {path}")
    return 0


def _f(x, ci=None):
    s = f"{x:+.3f}" if not math.isnan(x) else "  nan "
    return s + (f" [{ci[0]:+.2f},{ci[1]:+.2f}]" if ci and not math.isnan(ci[0]) else "")


def _print_webis(arm, R):
    print(f"\n== {arm}: {R['n_args']} arguments, logical pairs {R['n_pairs']['logical']} "
          f"(length-matched {R['n_matched']}); BT-score ceiling {R['ceiling']:.3f}")
    keys = [k for k in R["scorers"] if k.startswith("lcs_") or k in ("words", "relations", "precision")
            or k.startswith("judge") or k.startswith("lpc_")]
    print(f"{'scorer':28s} {'pair acc':22s} {'matched acc':22s} {'rho':>7s} {'partial|words':22s} {'logic-rhet':22s}")
    for k in keys:
        s = R["scorers"][k]
        print(f"{k:28s} {_f(s['acc'], s.get('acc_ci')):22s} {_f(s['acc_matched'], s.get('acc_matched_ci')):22s} "
              f"{s['rho']:+7.3f} {_f(s['partial'], s.get('partial_ci')):22s} {_f(s.get('disc', float('nan')), s.get('disc_ci')):22s}")


def _print_touche(arm, R):
    print(f"\n== {arm}: {R['n']} comments")
    for g, res in R["groups"].items():
        print(f"-- {g}: AUC (0.5 = no separation; > 0.5 = lower on fallacious)")
        for k in ("lcs_asserted", "lcs_verdict", "lcs_strict", "precision", "words", "relations"):
            if k in res:
                print(f"   {k:26s} {_f(res[k]['auc'], res[k].get('auc_ci')):24s} length-stratified "
                      f"{_f(res[k]['auc_len'], res[k].get('auc_len_ci'))}")
        for k in sorted(x for x in res if x.startswith("judge")):
            print(f"   {k:26s} {_f(res[k]['auc'], res[k].get('auc_ci'))}")
        d = res["diff_lcs_precision"]
        print(f"   {'lcs_verdict - precision':26s} {_f(d['value'], d['ci'])}")
    print("-- diagnostics (type|fallacious):")
    for k, d in R["diagnostics"].items():
        print(f"   {k:24s} n={d['n']:3d} words {d['words']:5.0f} claims {d['claims']:4.1f} rels {d['relations']:4.1f} "
              f"any_false {d['any_false']:.2f} opinion {d['opinion_share']:.2f} viol_entail {d['violated_entail_verdict']:.2f} "
              f"excl {d['exclusive']:.2f} lcs A {d['lcs_asserted']:.3f} V {d['lcs_verdict']:.3f}")


# ---------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ds", choices=("webis", "touche"))
    ap.add_argument("tag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--topics", type=int, default=1, help="webis: number of whole topics")
    s.add_argument("--per-cell", type=int, default=5, help="touche: comments per (type, label) from train")
    s.add_argument("--all", action="store_true", help="touche: every comment not excluded")
    s.add_argument("--exclude-tag", action="append", default=[])
    a = sub.add_parser("atomize")
    a.add_argument("--model", default="gpt-6-sol")
    a.add_argument("--batch", type=int, default=20)
    sub.add_parser("struct")
    v = sub.add_parser("verify")
    v.add_argument("--workers", type=int, default=12)
    j = sub.add_parser("judge")
    j.add_argument("--model", default="gpt-6-sol")
    j.add_argument("--seeds", type=int, default=3)
    j.add_argument("--workers", type=int, default=12)
    c = sub.add_parser("score")
    c.add_argument("--arms", nargs="+", default=["graph_gpt6", "graph_deepseek"])
    c.add_argument("--boot", type=int, default=BOOT, help="bootstrap resamples (smaller for pilots)")
    d = sub.add_parser("diagnose", help="touche: where supports end + cross-validated ceiling")
    d.add_argument("--arms", nargs="+", default=["graph_gpt6", "graph_deepseek"])
    args = ap.parse_args()
    return {"sample": cmd_sample, "atomize": cmd_atomize, "struct": cmd_struct, "verify": cmd_verify,
            "judge": cmd_judge, "score": cmd_score, "diagnose": cmd_diagnose}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
