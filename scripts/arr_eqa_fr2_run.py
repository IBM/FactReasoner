"""FactReasoner (FR2) verdicts on the unedited ExpertQA answers.

Plan: docs/arr2027/coherence/FACTREASONER_EQA_PLAN_20261229.md.

``probe``  Step 0. On ExpertQA answers to questions OUTSIDE the 109 of the verdict test, check that
           the CurveBender NLI model runs with thinking off, returns logprobs, and gives
           non-saturated probabilities with FactReasoner's direct (no-reasoning) NLI prompt
           (``nli_method="direct"``). Three strata of 10 claim-premise pairs (fixed seed):
             E  support Complete + Definitely correct, premise = the evidence ExpertQA cites;
             B  support Partial, premise = the cited evidence;
             C  expert-incorrect claim, premise = its first Serper context (FR2's retrieval path).
           Plus, informational only, the first Serper context of each E claim (stratum S).
           Every chat-completion request is intercepted to record what was sent (extra_body,
           logprobs) and what came back (reasoning tokens, content).

Pass criteria (fixed in the plan before the run): >= 28/30 of E+B+C parse to a label; zero
reasoning tokens; fewer than half of the 30 probabilities >= 0.999 and their stdev >= 0.05.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import random
import re
import statistics as st
import sys
import time

from dotenv import load_dotenv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(REPO, ".env"))

DATA = os.path.join(REPO, "data", "ext", "eqa-verdict")
RAW = os.path.join(REPO, "data", "ext", "expertqa", "raw", "r2_compiled_anon.jsonl")
OUT = os.path.join(REPO, "results", "ext", "eqa-verdict", "fr2")
SEED = 20261229
MODELS = {
    "nemotron": "rits/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
    "deepseek": "rits/deepseek-ai/DeepSeek-V4.1-Flash-1017",
}
# Hits from ExpertQA's own distribution would leak the labels.
LEAK = re.compile(
    r"github\.com/chaitanyamalaviya/expertqa|huggingface\.co/datasets/[^ ]*expertqa|"
    r"arxiv\.org/(abs|pdf)/2309\.07852",
    re.I,
)


def leaks(hit):
    """A hit from ExpertQA's own distribution: by link, or ExpertQA named in its title/snippet."""
    return bool(LEAK.search(hit.get("link", ""))) or "expertqa" in (
        (hit.get("title", "") + " " + hit.get("snippet", "")).lower().replace(" ", ""))


INCORRECT = ("Likely incorrect", "Definitely incorrect")


def verdict_items():
    return [json.loads(l) for l in open(os.path.join(DATA, "items.jsonl"))]


def raw_answers():
    out = {}
    for qi, line in enumerate(open(RAW)):
        if line.strip():
            for system, a in json.loads(line)["answers"].items():
                out[(qi, system)] = (json.loads(line)["question"], a)
    return out


def evidence_text(c, limit=4000):
    ev = c.get("evidence") or []
    ev = ev if isinstance(ev, list) else [ev]
    return re.sub(r"\s+", " ", " | ".join(e for e in ev if e)).strip()[:limit]


# ---------------------------------------------------------------- request capture
CAPTURE: list[dict] = []


def install_capture():
    import openai.resources.chat.completions as occ

    def record(kwargs, resp, dt):
        msgs = kwargs.get("messages") or []
        prompt = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
        ch = resp.choices[0]
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        rc = getattr(ch.message, "reasoning_content", None) or (
            (getattr(ch.message, "model_extra", None) or {}).get("reasoning_content")
        )
        CAPTURE.append({
            "prompt": prompt,
            "extra_body": kwargs.get("extra_body"),
            "logprobs": kwargs.get("logprobs"),
            "top_logprobs": kwargs.get("top_logprobs"),
            "max_tokens": kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
            "content": ch.message.content,
            "reasoning_chars": len(rc or ""),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            "has_logprobs": bool(getattr(ch, "logprobs", None)),
            "seconds": round(dt, 2),
        })

    sync_create, async_create = occ.Completions.create, occ.AsyncCompletions.create

    # functools.wraps keeps the signature visible: Mellea filters request options against
    # inspect.signature(Completions.create), so a bare (*a, **kw) wrapper drops logprobs.
    @functools.wraps(sync_create)
    def create(self, *a, **kw):
        t = time.time()
        r = sync_create(self, *a, **kw)
        record(kw, r, time.time() - t)
        return r

    @functools.wraps(async_create)
    async def acreate(self, *a, **kw):
        t = time.time()
        r = await async_create(self, *a, **kw)
        record(kw, r, time.time() - t)
        return r

    occ.Completions.create, occ.AsyncCompletions.create = create, acreate


# ---------------------------------------------------------------- components
def nli_backend(model_key):
    from fact_reasoner.backends import build_backend

    return build_backend(
        "openai",
        model_id=MODELS[model_key],
        base_url=os.environ["CB_BASE_URL"],
        api_key=os.environ["CB_AUTH_TOKEN"],
        model_options={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    )


def serper_retriever(cache_dir, top_k=3, passage_mode="head"):
    """FR2's retriever (as FactualityRunner builds it) with the leakage filter on the hits."""
    from fact_reasoner.core.retriever import SourceRetriever

    r = SourceRetriever(service_type="google", top_k=top_k, cache_dir=cache_dir, fetch_text=True,
                        passage_mode=passage_mode)
    inner = r.google_retriever.get_snippets
    dropped = []

    def filtered(claims):
        res = inner(claims)
        for q, hits in res.items():
            keep = [h for h in hits if not leaks(h)]
            dropped.extend(h["link"] for h in hits if leaks(h))
            res[q] = keep
        return res

    r.google_retriever.get_snippets = filtered
    return r, dropped


def premise_of(ctx):
    from fact_reasoner.core.base import Context

    return Context("c", None, text=ctx["text"], title=ctx["title"], link=ctx["link"],
                   snippet=ctx["snippet"]).get_text()


# ---------------------------------------------------------------- probe
def cmd_probe(args):
    from fact_reasoner.core.nli import NLIExtractor
    from fact_reasoner.utils import extract_nli_label_and_span

    used_q = {it["meta"]["question_index"] for it in verdict_items()}
    pool = {"E": [], "B": [], "C": []}
    for (qi, system), (question, a) in raw_answers().items():
        if qi in used_q:
            continue
        for k, c in enumerate(a.get("claims") or []):
            text, ev = c.get("claim_string", "").strip(), evidence_text(c)
            if len(text) < 20:
                continue
            rec = {"qi": qi, "system": system, "k": k, "claim": text, "evidence": ev,
                   "support": c.get("support"), "correctness": c.get("correctness")}
            if c.get("support") == "Complete" and c.get("correctness") == "Definitely correct" and ev:
                pool["E"].append(rec)
            elif c.get("support") == "Partial" and ev:
                pool["B"].append(rec)
            elif c.get("correctness") in INCORRECT:
                pool["C"].append(rec)
    rng = random.Random(SEED)
    pick = {}
    for s in ("E", "B", "C"):
        seen, out = set(), []
        for rec in rng.sample(pool[s], len(pool[s])):
            if (rec["qi"], rec["system"]) not in seen:  # one claim per answer
                seen.add((rec["qi"], rec["system"]))
                out.append(rec)
            if len(out) == 10:
                break
        pick[s] = out
    print({s: len(v) for s, v in pool.items()}, "-> 10 each")

    # Serper: C claims (scored) and E claims (informational S stratum).
    retr, dropped = serper_retriever(os.path.join(OUT, "probe_search_cache"))
    pairs = []
    for s in ("E", "B"):
        pairs += [dict(r, stratum=s, premise=r["evidence"], link="(cited)") for r in pick[s]]
    nsearch = 0
    for s, src in (("C", pick["C"]), ("S", pick["E"])):
        for r in src:
            ctxs = retr.query(r["claim"])
            nsearch += 1
            good = [c for c in ctxs if c.get("text")]
            if good:
                pairs.append(dict(r, stratum=s, premise=premise_of(good[0]), link=good[0]["link"],
                                  n_ctx=len(ctxs), n_text=len(good)))
            else:
                print(f"  [{s}] no usable context for: {r['claim'][:80]}")
    print(f"Serper: {nsearch} searches, {len(dropped)} leakage hits dropped {dropped}")

    install_capture()
    nli = NLIExtractor(nli_backend(args.model), nli_method="direct")
    t0 = time.time()
    res = asyncio.run(nli.run_batch([p["premise"] for p in pairs], [p["claim"] for p in pairs]))
    wall = time.time() - t0

    rows = []
    for p, r in zip(pairs, res):
        cap = [c for c in CAPTURE if p["claim"] in c["prompt"] and p["premise"][:300] in c["prompt"]]
        cap = cap[0] if cap else {}
        raw_label, span = extract_nli_label_and_span(cap.get("content") or "")
        rows.append({k: p.get(k) for k in ("stratum", "qi", "system", "k", "claim", "support",
                                            "correctness", "link")}
                    | {"premise_chars": len(p["premise"]), "label": r["label"],
                       "probability": r["probability"], "parsed": span is not None,
                       "raw_label": raw_label} | {k: v for k, v in cap.items() if k != "prompt"})

    scored = [r for r in rows if r["stratum"] in ("E", "B", "C")]
    probs = [r["probability"] for r in scored]
    summ = {
        "model": MODELS[args.model], "nli_method": "direct", "pairs": len(rows),
        "scored_pairs": len(scored), "serper_searches": nsearch, "leak_dropped": dropped,
        "requests_captured": len(CAPTURE), "wall_seconds": round(wall, 1),
        "parsed": sum(r["parsed"] for r in scored),
        "reasoning_tokens_max": max((c["reasoning_tokens"] or 0) for c in CAPTURE) if CAPTURE else None,
        "reasoning_chars_max": max(c["reasoning_chars"] for c in CAPTURE) if CAPTURE else None,
        "extra_body_sent": [c["extra_body"] for c in CAPTURE[:1]],
        "logprobs_sent": sorted({(c["logprobs"], c["top_logprobs"]) for c in CAPTURE}, key=str),
        "logprobs_returned": sum(c["has_logprobs"] for c in CAPTURE),
        "completion_tokens_median": st.median([c["completion_tokens"] or 0 for c in CAPTURE]) if CAPTURE else None,
        "seconds_median": st.median([c["seconds"] for c in CAPTURE]) if CAPTURE else None,
        "n_ge_0999": sum(p >= 0.999 for p in probs),
        "stdev": round(st.pstdev(probs), 4) if probs else None,
        "by_stratum": {
            s: {"n": len(v), "labels": {l: sum(r["label"] == l for r in v)
                                         for l in ("entailment", "contradiction", "neutral")},
                "prob_min": round(min(r["probability"] for r in v), 3),
                "prob_median": round(st.median(r["probability"] for r in v), 3),
                "n_ge_0999": sum(r["probability"] >= 0.999 for r in v)}
            for s in ("E", "B", "C", "S") if (v := [r for r in rows if r["stratum"] == s])
        },
    }
    n = len(scored)
    summ["pass"] = {
        "parse>=28/30": summ["parsed"] >= n - 2,
        "zero_reasoning": not summ["reasoning_tokens_max"] and not summ["reasoning_chars_max"],
        "ge0999<half": summ["n_ge_0999"] < n / 2,
        "stdev>=0.05": (summ["stdev"] or 0) >= 0.05,
    }
    summ["pass_all"] = all(summ["pass"].values())
    od = os.path.join(OUT, "probe", args.model)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "pairs.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(summ, open(os.path.join(od, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


def cmd_compare_passages(args):
    """Head (first 4000 chars) vs ranked passages on the probe's Serper claims (strata C, S)."""
    from fact_reasoner.core.nli import NLIExtractor

    rows = [json.loads(l) for l in open(os.path.join(OUT, "probe", args.model, "pairs.jsonl"))]
    claims = [(r["stratum"], r["claim"]) for r in rows if r["stratum"] in ("C", "S")]
    nli = NLIExtractor(nli_backend(args.model), nli_method="direct")
    cache = os.path.join(OUT, "probe_search_cache")
    recs = []
    for mode in ("head", "ranked"):
        retr, _ = serper_retriever(cache, passage_mode=mode)
        pairs = []
        for s_, c in claims:
            for j, ctx in enumerate(retr.query(c)):
                if ctx.get("text"):
                    pairs.append((s_, c, j, ctx["link"], premise_of(ctx)))
        res = asyncio.run(nli.run_batch([p[4] for p in pairs], [p[1] for p in pairs]))
        for (s_, c, j, link, prem), r in zip(pairs, res):
            recs.append({"mode": mode, "stratum": s_, "claim": c, "rank": j, "link": link,
                         "premise_chars": len(prem), "label": r["label"], "probability": r["probability"],
                         "premise": prem})
    od = os.path.join(OUT, "probe", args.model)
    with open(os.path.join(od, "compare_passages.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    for mode in ("head", "ranked"):
        v = [r for r in recs if r["mode"] == mode]
        per_claim = {}
        for r in v:
            per_claim.setdefault(r["claim"], []).append(r)
        lab = {l: sum(r["label"] == l for r in v) for l in ("entailment", "contradiction", "neutral")}
        any_nn = sum(any(r["label"] != "neutral" for r in rs) for rs in per_claim.values())
        print(f"{mode:6s} pairs {len(v)}  labels {lab}  claims with a non-neutral context "
              f"{any_nn}/{len(per_claim)}  premise chars median {st.median(r['premise_chars'] for r in v):.0f}")
        for s_ in ("C", "S"):
            w = [r for r in v if r["stratum"] == s_]
            print(f"         {s_}: " + str({l: sum(r["label"] == l for r in w)
                                            for l in ("entailment", "contradiction", "neutral")}))


MERLIN = "/Users/radu/git/merlin/build_boost192/merlin"


def install_leak_filter(log):
    """Drop leaking hits from every Serper result (class-level, so every retriever gets it)."""
    from fact_reasoner.search_api import SearchAPI

    inner = SearchAPI.get_snippets
    if getattr(inner, "_leak_filtered", False):
        return

    def get_snippets(self, claims):
        res = inner(self, claims)
        for q, hits in res.items():
            bad = [h for h in hits if leaks(h)]
            if bad:
                log.extend({"query": q, "link": h.get("link")} for h in bad)
                res[q] = [h for h in hits if not leaks(h)]
        return res

    get_snippets._leak_filtered = True
    SearchAPI.get_snippets = get_snippets


def fr_item(it):
    """The FactReasoner input for one unedited answer: its claims as atoms, no contexts."""
    atoms = sorted(it["atoms"], key=lambda a: a["pos"])
    return {
        "input": it["expected"]["question"],
        "output": it["response"],
        "topic": None,
        "atoms": [{"id": a["id"], "text": a["text"], "original": a["text"],
                   "label": "S" if a.get("factual") else "NS", "contexts": []} for a in atoms],
        "contexts": [],
    }


def cmd_run(args):
    """Steps 1-2: Serper retrieval (ranked passages) + FR2 with all-pairs direct NLI, per answer."""
    from fact_reasoner.runner import FactualityRunner

    od = os.path.join(OUT, args.model)
    os.makedirs(od, exist_ok=True)
    out_path = os.path.join(od, "fr2_orig.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path) if l.strip()}
    items = [it for it in verdict_items() if it["expected"]["check"] == "orig"]
    todo = [it for it in items if it["id"] not in done][: args.limit or None]
    print(f"{len(items)} answers, {len(done)} done, running {len(todo)}", flush=True)

    leak_log: list[dict] = []
    install_leak_filter(leak_log)
    runner = FactualityRunner(
        nli_backend(args.model),
        pipeline="factreasoner",
        pipeline_version="v2",
        service_type="google",
        cache_dir=os.path.join(OUT, "search_cache"),
        top_k=3,
        passage_mode="ranked",
        passages_per_page=2,
        use_priors=False,
        use_summarizer=False,
        use_query_builder=False,
        merlin_path=MERLIN,
        nli_method="direct",
        nli_prompt="few_shot",
        nli_mode="all_pairs",
        nli_cache_dir=os.path.join(od, "nli_cache"),
    )
    for n, it in enumerate(todo, 1):
        t0 = time.time()
        k0 = len(leak_log)
        try:
            res, pipe = runner.assess_item_with_pipeline(fr_item(it), retrieve_contexts=True)
        except Exception as e:  # noqa: BLE001  record and move on; rerun resumes
            print(f"[{n}/{len(todo)}] {it['id']} FAILED: {e!r}", flush=True)
            continue
        p_true = {}
        for d in res.get("factuality_score_per_atom", []):
            for var, v in d.items():
                p_true[var] = v["score"]
        ctxs = [{"id": c.id, "link": c.link, "title": c.title, "snippet": c.snippet, "text": c.text}
                for c in pipe.contexts.values()]
        rels = [{"source": r.source.id, "target": r.target.id, "type": r.type,
                 "probability": r.probability, "link": r.link} for r in pipe.relations]
        atom_ctx = {aid: list(a.get_contexts().keys()) for aid, a in pipe.atoms.items()}
        rec = {
            "id": it["id"], "family_id": it["expected"]["family_id"],
            "atoms": [a["id"] for a in sorted(it["atoms"], key=lambda a: a["pos"])],
            "p_true": p_true, "num_contexts": len(ctxs), "num_relations": len(rels),
            "num_uniform_atoms": res.get("num_uniform_atoms"),
            "atom_contexts": atom_ctx, "contexts": ctxs, "relations": rels,
            "leak_dropped": leak_log[k0:], "timing": res.get("timing"),
            "seconds": round(time.time() - t0, 1),
            "config": {"model": MODELS[args.model], "pipeline_version": "v2", "service": "google",
                       "top_k": 3, "passage_mode": "ranked", "passages_per_page": 2,
                       "nli_method": "direct", "nli_mode": "all_pairs", "use_priors": False},
        }
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        miss = sum(1 for a in rec["atoms"] if a not in p_true)
        print(f"[{n}/{len(todo)}] {it['id']} atoms {len(rec['atoms'])} ctx {len(ctxs)} "
              f"rel {len(rels)} uniform {rec['num_uniform_atoms']} missing_p {miss} "
              f"leak {len(rec['leak_dropped'])} {rec['seconds']}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--model", choices=sorted(MODELS), default="nemotron")
    p.set_defaults(func=cmd_probe)
    p = sub.add_parser("run")
    p.add_argument("--model", choices=sorted(MODELS), default="nemotron")
    p.add_argument("--limit", type=int, default=0, help="run at most this many answers (0 = all)")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("compare-passages")
    p.add_argument("--model", choices=sorted(MODELS), default="nemotron")
    p.set_defaults(func=cmd_compare_passages)
    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
