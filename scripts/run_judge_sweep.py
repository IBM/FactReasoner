"""LoCoBench judge sweep: the same five judge protocols run over many models.

Protocols (prompts verbatim from the coherence paper's judges, so every row is comparable):

``geval``     G-Eval's 1-5 coherence rating with the SummEval rubric, from the response alone
              (``GEVAL_COHERENCE_PROMPT``); the sampled digit, ``--runs`` runs per response;
``direct``    a 1-5 rating of logical coherence from the response alone
              (``DIRECT_COHERENCE_PROMPT``); the emitted digit, ``--runs`` runs per response;
``absverd``   a 1-5 rating given the claims marked TRUE/FALSE and the construct
              (``run_fair_judges.ABSOLUTE``); ``--runs`` runs per response;
``pairverd``  for every rung pair, which of two responses is more logically coherent given the
              claims and their truth values (``run_fair_judges.PAIRWISE_V``), asked in both
              orders, once each;
``pair``      the same comparison from the two responses alone (``run_fair_judges.PAIRWISE``).

Judges are the entries of ``configs/locobench_sweep.json``. Each call goes straight to an
OpenAI-compatible endpoint, so per-model request parameters (reasoning switches) are sent as
given and no logprobs are requested. Every row records the parsed answer, the end of the
reply, token usage, latency and finish reason. Runs resume: a key with an ok row is skipped,
and a key is retried until it has ``--max-attempts`` failed rows.

    .venv/bin/python scripts/run_judge_sweep.py run --judges muse-spark-open --protocols all \\
        --split dev --runs 1
    .venv/bin/python scripts/run_judge_sweep.py stats --split dev
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import statistics as st
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from fact_reasoner.coherence_baselines.judges import (  # noqa: E402
    DIRECT_COHERENCE_PROMPT, GEVAL_COHERENCE_PROMPT)
from run_fair_judges import ABSOLUTE, CONSTRUCT, PAIRWISE, PAIRWISE_V, claims_block  # noqa: E402

CONFIG = os.path.join(REPO, "configs", "locobench_sweep.json")
RITS_CONFIG = os.path.join(REPO, "configs", "rits_models.json")
SPLITS = {
    "test": (os.path.join(REPO, "data", "locobench-slot3-test"),
             os.path.join(REPO, "results", "arr2027_slot3_test", "sweep")),
    "dev": (os.path.join(REPO, "data", "locobench-slot3-pilot"),
            os.path.join(REPO, "results", "arr2027_slot3", "sweep_pilot")),
}
PROTOCOLS = ("direct", "absverd", "pairverd", "geval", "pair")
PAIR_PROTOCOLS = ("pairverd", "pair")
_RATING = re.compile(r"\[\s*([1-5])\s*\]")
_CHOICE = re.compile(r"\[\s*(A|B|=)\s*\]")
# Fallback, used only when the bracketed answer the prompt asks for is absent: an explicit final
# "Answer: X" (gpt-oss-120b often drops the brackets). Rows parsed this way are marked.
_LABEL = r"(?:final\s+)?(?:answer|verdict|rating|score)\s*[:\uff1a]?[\s*\u00a0\u202f]*"
_RATING_FB = re.compile(_LABEL + r"\[?\s*([1-5])(?![\d.])", re.I)
_CHOICE_FB = re.compile(_LABEL + r"\[?\s*(A|B|=)(?![A-Za-z])", re.I)
# Second fallback: a last line that holds nothing but the answer, bold allowed ("**B**", "=";
# Claude Haiku often ends that way).
_RATING_LAST = re.compile(r"(?:\A|\n)[ \t]*\**[ \t]*([1-5])[ \t]*\**[ \t.]*\Z")
_CHOICE_LAST = re.compile(r"(?:\A|\n)[ \t]*\**[ \t]*(A|B|=)[ \t]*\**[ \t.]*\Z")
_LOCK = threading.Lock()


def load_env():
    path = os.path.join(REPO, ".env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def judges():
    return {j["tag"]: j for j in json.load(open(CONFIG))["judges"]}


def endpoint(judge):
    """(url, headers, body defaults) for a judge's endpoint."""
    kind = judge["endpoint"]
    if kind == "cb":
        return (os.environ["CB_BASE_URL"].rstrip("/") + "/chat/completions",
                {"Authorization": "Bearer " + os.environ["CB_AUTH_TOKEN"]},
                {"model": judge["model"]})
    if kind == "gateway":
        return (os.environ["ANTHROPIC_BASE_URL"].rstrip("/") + "/chat/completions",
                {"Authorization": "Bearer " + os.environ["ANTHROPIC_AUTH_TOKEN"]},
                {"model": judge["model"], "cache": {"no-cache": True}})
    if kind == "rits":
        spec = {c["name"]: c for c in json.load(open(RITS_CONFIG))}[judge["model"]]
        return (spec["base_url"].rstrip("/") + "/v1/chat/completions",
                {"RITS_API_KEY": os.environ["RITS_API_KEY"]}, {"model": spec["model_id"]})
    raise ValueError(f"unknown endpoint {kind!r}")


def make_call(judge, max_tokens, timeout):
    url, headers, defaults = endpoint(judge)
    headers = {**headers, "Content-Type": "application/json"}

    def call(prompt):
        body = {**defaults, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, **judge.get("params", {})}
        t0 = time.time()
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    r = json.load(resp)
                    cost = resp.headers.get("x-litellm-response-cost")
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(5 * 2 ** attempt)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        u = r.get("usage") or {}
        return {"content": msg.get("content") or "",
                "reasoning_chars": len(msg.get("reasoning_content") or ""),
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "usage": u, "served_model": r.get("model"),
                "cost_usd": float(cost) if cost not in (None, "", "None") else None,
                "finish": ch.get("finish_reason"), "seconds": round(time.time() - t0, 2)}
    return call


def load_split(split):
    import arr_slot3_eval as E
    E.DATA = SPLITS[split][0]
    items, _fams, ladders = E.load()
    return items, ladders


def jobs_for(proto, items, ladders, runs):
    if proto not in PAIR_PROTOCOLS:
        return [{"key": [iid, s], "iid": iid} for iid in sorted(items) for s in range(runs)]
    out = []
    for lad in ladders:
        ids = lad["item_ids"]
        for i, j in itertools.combinations(range(3), 2):
            for order in ("ij", "ji"):
                a, b = (ids[i], ids[j]) if order == "ij" else (ids[j], ids[i])
                out.append({"key": [lad["ladder_id"], i, j, order], "a": a, "b": b})
    return out


def prompt_for(proto, job, items):
    if proto == "direct":
        return DIRECT_COHERENCE_PROMPT.format(response=items[job["iid"]]["response"].strip())
    if proto == "geval":
        return GEVAL_COHERENCE_PROMPT.format(response=items[job["iid"]]["response"].strip())
    if proto == "absverd":
        it = items[job["iid"]]
        return ABSOLUTE.format(construct=CONSTRUCT, claims=claims_block(it),
                               response=it["response"].strip())
    a, b = items[job["a"]], items[job["b"]]
    if proto == "pair":
        return PAIRWISE.format(a=a["response"].strip(), b=b["response"].strip())
    return PAIRWISE_V.format(construct=CONSTRUCT, claims=claims_block(a),
                             a=a["response"].strip(), b=b["response"].strip())


def parse(proto, text):
    """(answer, how): the last bracketed answer, else the last explicit "Answer: X", else a last
    line holding only the answer."""
    pw = proto in PAIR_PROTOCOLS
    strict, fb, last = ((_CHOICE, _CHOICE_FB, _CHOICE_LAST) if pw
                        else (_RATING, _RATING_FB, _RATING_LAST))
    text = text.rstrip()
    for how, rx in (("strict", strict), ("fallback", fb), ("fallback", last)):
        m = rx.findall(text)
        if m:
            return (m[-1] if pw else int(m[-1])), how
    return None, None


def rows(path):
    """Rows of a results file; a partly written last line (a run still appending) is skipped."""
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def cmd_run(args):
    load_env()
    J = judges()
    tags = list(J) if args.judges == ["all"] else args.judges
    reused = [t for t in tags if J[t]["endpoint"] == "reuse"]
    if reused:
        print(f"skipping {reused}: reused from earlier runs, not run by the sweep")
        tags = [t for t in tags if t not in reused]
    protos = PROTOCOLS if args.protocols == ["all"] else args.protocols
    if not args.allow_paid:
        paid = [t for t in tags if J[t]["endpoint"] == "gateway"]
        if paid:
            sys.exit(f"refusing paid judges without --allow-paid: {paid}")
    paid = [t for t in tags if J[t]["endpoint"] == "gateway"]
    if paid and args.runs != 1:
        sys.exit(f"paid judges run once: pass --runs 1 (got {args.runs}) for {paid}")
    locked = [t for t in paid if J[t].get("tier", 1) > args.max_tier]
    if locked:
        sys.exit(f"refusing tier > {args.max_tier} judges without --max-tier: {locked}")
    items, ladders = load_split(args.split)
    out_dir = SPLITS[args.split][1]
    os.makedirs(out_dir, exist_ok=True)
    work = []
    for tag in tags:
        call = make_call(J[tag], args.max_tokens, args.timeout)
        for proto in protos:
            path = os.path.join(out_dir, f"{proto}__{tag}.jsonl")
            prev = rows(path)
            done = {json.dumps(r["key"]) for r in prev if r.get("ok")}
            fails = Counter(json.dumps(r["key"]) for r in prev if not r.get("ok"))
            todo = [j for j in jobs_for(proto, items, ladders, args.runs)
                    if json.dumps(j["key"]) not in done
                    and fails[json.dumps(j["key"])] < args.max_attempts]
            if args.limit:
                todo = todo[:args.limit]
            print(f"{tag} {proto}: {len(todo)} to run -> {path}", flush=True)
            work += [(tag, proto, path, call, j) for j in todo]

    def one(w):
        tag, proto, path, call, job = w
        try:
            res = call(prompt_for(proto, job, items))
            ans, how = parse(proto, res["content"])
            row = {"key": job["key"], "ok": ans is not None,
                   ("choice" if proto in PAIR_PROTOCOLS else "rating"): ans, "parse": how,
                   "tail": res["content"][-300:],
                   **{k: v for k, v in res.items() if k != "content"}}
        except Exception as e:  # noqa: BLE001 - logged, retried on resume
            row = {"key": job["key"], "ok": False, "error": str(e)[:300]}
        with _LOCK, open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return tag, proto, row

    # Interleave judges so one slow endpoint does not hold the others back.
    work.sort(key=lambda w: (json.dumps(w[4]["key"]), w[0], w[1]))
    n_ok = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, (tag, proto, row) in enumerate(ex.map(one, work), 1):
            n_ok[(tag, proto, row["ok"])] += 1
            if k % 100 == 0 or k == len(work):
                print(f"  {k}/{len(work)} done", flush=True)
    for (tag, proto, ok), n in sorted(n_ok.items()):
        print(f"  {tag:30s} {proto:9s} {'ok' if ok else 'FAILED':6s} {n}")
    return 0


def cmd_stats(args):
    """Parse rate, latency and token use per judge and protocol: the pilot's readout."""
    out_dir = SPLITS[args.split][1]
    J = judges()
    print(f"{'judge':30s} {'proto':9s} {'rows':>5s} {'ok%':>5s} {'sec med':>8s} {'sec p90':>8s} "
          f"{'in tok':>7s} {'out tok':>8s} {'out p90':>8s} {'trunc':>5s}")
    for tag in J:
        for proto in PROTOCOLS:
            rs = rows(os.path.join(out_dir, f"{proto}__{tag}.jsonl"))
            if not rs:
                continue
            ok = [r for r in rs if r.get("ok")]
            sec = sorted(r["seconds"] for r in rs if r.get("seconds") is not None)
            out = sorted(r["completion_tokens"] for r in rs if r.get("completion_tokens"))
            inp = [r["prompt_tokens"] for r in rs if r.get("prompt_tokens")]
            p90 = lambda xs: xs[int(0.9 * (len(xs) - 1))] if xs else None  # noqa: E731
            trunc = sum(r.get("finish") == "length" for r in rs)
            print(f"{tag:30s} {proto:9s} {len(rs):5d} {100 * len(ok) / len(rs):5.0f} "
                  f"{st.median(sec) if sec else 0:8.1f} {p90(sec) or 0:8.1f} "
                  f"{st.mean(inp) if inp else 0:7.0f} {st.median(out) if out else 0:8.0f} "
                  f"{p90(out) or 0:8.0f} {trunc:5d}")
            tin = sum(r.get("prompt_tokens") or 0 for r in rs)
            tout = sum(r.get("completion_tokens") or 0 for r in rs)
            treason = sum(r.get("reasoning_tokens") or 0 for r in rs)
            costs = [r["cost_usd"] for r in rs if r.get("cost_usd") is not None]
            print(f"{'':40s} total tokens in {tin:,} out {tout:,} (reasoning {treason:,})"
                  + (f", gateway cost ${sum(costs):.2f} over {len(costs)} calls" if costs else ""))
            errs = Counter((r.get("error") or "")[:60] for r in rs if not r.get("ok"))
            for e, n in errs.most_common(3):
                print(f"{'':40s} fail x{n}: {e or 'no answer parsed'}")
    return 0


def cmd_reparse(args):
    """Re-parse failed rows from their stored reply tail with the current parser, in place."""
    out_dir = SPLITS[args.split][1]
    for tag in judges():
        for proto in PROTOCOLS:
            path = os.path.join(out_dir, f"{proto}__{tag}.jsonl")
            if not os.path.exists(path):
                continue
            before = os.stat(path)
            rs = rows(path)
            n = 0
            for r in rs:
                if r.get("ok"):
                    r.setdefault("parse", "strict")
                elif "tail" in r:
                    ans, how = parse(proto, r["tail"])
                    if ans is not None:
                        r.update({"ok": True, "parse": how,
                                  ("choice" if proto in PAIR_PROTOCOLS else "rating"): ans})
                        n += 1
            if not n:
                continue
            after = os.stat(path)
            if (after.st_size, after.st_mtime) != (before.st_size, before.st_mtime):
                print(f"{tag:30s} {proto:9s} skipped: file changed while reading (run active)")
                continue
            tmp = path + ".reparse.tmp"
            with open(tmp, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rs)
            os.replace(tmp, path)
            print(f"{tag:30s} {proto:9s} recovered {n}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--judges", nargs="+", required=True, help="tags, or 'all'")
    r.add_argument("--protocols", nargs="+", default=["all"])
    r.add_argument("--split", choices=SPLITS, default="dev")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--max-tokens", type=int, default=16000)
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--max-attempts", type=int, default=3)
    r.add_argument("--allow-paid", action="store_true")
    r.add_argument("--max-tier", type=int, default=1, help="highest frontier tier allowed")
    r.add_argument("--limit", type=int, default=0, help="smoke test: at most N jobs per file")
    s = sub.add_parser("stats")
    s.add_argument("--split", choices=SPLITS, default="dev")
    p = sub.add_parser("reparse")
    p.add_argument("--split", choices=SPLITS, default="dev")
    args = ap.parse_args()
    return {"run": cmd_run, "stats": cmd_stats, "reparse": cmd_reparse}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
