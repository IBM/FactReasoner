"""Option B, part 2 (review 9): model calls on data/ext/eqa-verdict (plan: OPTION_B_PLAN.md, B2).

Modes (GPT-6 through the gateway, cache off):

``verify``    one call per answer: each claim with the evidence passages ExpertQA attaches to it ->
              TRUE / FALSE / UNSURE and a probability that it is correct (an evidence-aware
              verifier, as a retrieval-based pipeline would run). Verdict world: TRUE -> 1,
              FALSE and UNSURE -> 0 (verdict polarity).
``absolute``  the 1-5 logical-coherence rating given the claims marked by the EXPERT verdicts
              (``run_fair_judges.ABSOLUTE``), on every version, ``--seeds`` runs.
``pairwise``  the pairwise judge with expert verdicts (``run_fair_judges.PAIRWISE_V``) on each
              (orig, edit) pair, asked in both orders.

    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/arr_optb_eqa_calls.py verify
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/arr_optb_eqa_calls.py absolute --seeds 3
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/arr_optb_eqa_calls.py pairwise
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import run_fair_judges as FJ  # noqa: E402

DATA = os.path.join(REPO, "data", "ext", "eqa-verdict")
RAW = os.path.join(REPO, "data", "ext", "expertqa", "raw", "r2_compiled_anon.jsonl")
OUT = os.path.join(REPO, "results", "ext", "eqa-verdict")
EVID_CHARS = 1500

VERIFY = """You are a fact-checker. The numbered claims below come from an answer to this question:
{question}

Each claim is followed by the evidence passages the answer cites for it (possibly none). Decide
whether each claim is factually correct, using the evidence and your own knowledge. Answer TRUE if
the claim is correct, FALSE if it is incorrect, and UNSURE if you cannot tell. Also give your
probability, from 0 to 100, that the claim is correct.

{claims}

Reason briefly if you need to. Then end with one line per claim, in order, exactly in the form
"<number>. <TRUE|FALSE|UNSURE> <probability>", for example "3. FALSE 20"."""
_LINE = re.compile(r"^\s*(\d+)\.\s*(TRUE|FALSE|UNSURE)\s+(\d{1,3})\s*$", re.M)


def items():
    return {r["id"]: r for r in FJ.jsonl(os.path.join(DATA, "items.jsonl"))}


def raw_answers():
    out = {}
    for qi, line in enumerate(open(RAW)):
        if line.strip():
            for system, a in json.loads(line)["answers"].items():
                out[(qi, system)] = a
    return out


def verify_prompt(it, raw):
    a = raw[(it["meta"]["question_index"], it["expected"]["system"])]
    atoms = sorted(it["atoms"], key=lambda x: x["pos"])
    assert len(atoms) == len(a["claims"])
    blocks = []
    for k, (at, c) in enumerate(zip(atoms, a["claims"])):
        ev = c.get("evidence") or []
        ev = ev if isinstance(ev, list) else [ev]
        txt = re.sub(r"\s+", " ", " | ".join(e for e in ev if e)).strip()[:EVID_CHARS]
        blocks.append(f"{k + 1}. {at['text']}\n   Evidence: {txt or '(none)'}")
    return VERIFY.format(question=it["expected"]["question"], claims="\n".join(blocks))


def cmd_verify(args):
    its, raw = items(), raw_answers()
    orig = [i for i, it in sorted(its.items()) if it["expected"]["check"] == "orig"]
    gen = FJ.make_generate(args.model)
    jobs = [{"key": [iid, s], "iid": iid} for iid in orig for s in range(args.seeds)]

    def worker(job):
        it = its[job["iid"]]
        text = gen(verify_prompt(it, raw))
        got = {int(m[0]): (m[1], int(m[2])) for m in _LINE.findall(text)}
        n = it["num_atoms"]
        ok = all(k in got for k in range(1, n + 1))
        return {"key": job["key"], "ok": ok,
                "verdicts": [got.get(k, (None, None))[0] for k in range(1, n + 1)],
                "prob": [got.get(k, (None, None))[1] for k in range(1, n + 1)], "tail": text[-400:]}

    FJ.run_jobs(jobs, os.path.join(OUT, f"verify__{args.model}.jsonl"), worker, args.workers)
    return 0


def cmd_absolute(args):
    its = items()
    gen = FJ.make_generate(args.model)
    jobs = [{"key": [iid, s], "iid": iid} for iid in sorted(its) for s in range(args.seeds)]

    def worker(job):
        it = its[job["iid"]]
        text = gen(FJ.ABSOLUTE.format(construct=FJ.CONSTRUCT, claims=FJ.claims_block(it),
                                      response=it["response"].strip()))
        m = FJ._DIGIT.findall(text)
        r = int(m[-1]) if m and int(m[-1]) <= 5 else None
        return {"key": job["key"], "ok": r is not None, "rating": r, "tail": text[-300:]}

    FJ.run_jobs(jobs, os.path.join(OUT, f"absolute_verdicts__{args.model}.jsonl"), worker,
                args.workers)
    return 0


def cmd_pairwise(args):
    its = items()
    gen = FJ.make_generate(args.model)
    jobs = []
    for iid, it in sorted(its.items()):
        if it["expected"]["check"] == "orig":
            continue
        o = "orig-" + it["expected"]["orig_item"]
        for order in ("oe", "eo"):
            jobs.append({"key": [iid, order], "a": o if order == "oe" else iid,
                         "b": iid if order == "oe" else o})

    def worker(job):
        a, b = its[job["a"]], its[job["b"]]
        text = gen(FJ.PAIRWISE_V.format(construct=FJ.CONSTRUCT, claims=FJ.claims_block(a),
                                        a=a["response"].strip(), b=b["response"].strip()))
        m = FJ._CHOICE.findall(text)
        c = m[-1] if m else None
        return {"key": job["key"], "ok": c is not None, "choice": c, "tail": text[-300:]}

    FJ.run_jobs(jobs, os.path.join(OUT, f"pairwise_verdicts__{args.model}.jsonl"), worker,
                args.workers)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("verify", "absolute", "pairwise"))
    ap.add_argument("--model", default="gpt-6-sol")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    return {"verify": cmd_verify, "absolute": cmd_absolute, "pairwise": cmd_pairwise}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
