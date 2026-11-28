"""Relabel LoCoBench's exhaustive-alternative pairs (coherence paper, seventh review, N69 / D4).

The slot3 claim pool tags two claims as an exhaustive alternative pair (``alt-pair-1``,
``alt-pair-2``): a claim and its negation, joined in the response by an *Alternative* relation
(exclusion, exactly one holds). The pool rule "only the 4 incorrect claims are false" labelled
both members TRUE, so the committed world assigned 1 to a claim and to its negation, and every
exclusion between them was scored as a conflict. Exactly one member is true; this script finds
which.

    vote   each committee model (GPT-6.1, Gemini 3.1 Pro, Claude Opus 5.5) reads the family's
           question, its correct claims (the established facts of the case), the base response,
           and the two alternatives, and names the true one (or UNSURE).
    report agreement and the pairs that need a manual decision.
    apply  writes the decisions (``alt_relabel.json``, with manual overrides from
           ``alt_relabel_manual.json``) into ``items.jsonl``: the false member gets
           ``factual: false``, and every relation's ``sign_verdict`` is recomputed. The previous
           file is kept in ``superseded/items.pre-alt-fix.jsonl``.

    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/locobench_alt_relabel.py vote
    .venv/bin/python scripts/locobench_alt_relabel.py report
    .venv/bin/python scripts/locobench_alt_relabel.py apply
    .venv/bin/python scripts/locobench_alt_relabel.py apply-release   # state.json, families.json
    .venv/bin/python scripts/locobench_alt_relabel.py apply-derived --data data/ext/loco-nonseq
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

DATA = os.path.join(REPO, "data", "locobench-slot3-test")
OUT = os.path.join(REPO, "results", "arr2027_slot3_test", "alt_relabel")
COMMITTEE = ["gpt-6.1-sol", "gemini-3.1-pro", "claude-opus-5-5"]

PROMPT = """An expert answer to the question below states two claims as exhaustive alternatives:
exactly one of them is true. Decide which one is true. Use the established facts of the case
listed below (they are correct) and your own knowledge. Some cases are hypothetical; then decide
from the established facts and the answer.

Question: {question}

Established facts of the case:
{facts}

Answer:
{response}

Alternative 1: {alt1}
Alternative 2: {alt2}

Reason briefly, then give your answer in square brackets: [1], [2] or [UNSURE]."""
_ANS = re.compile(r"\[\s*(1|2|UNSURE)\s*\]", re.I)

V = {"entailment": {(1, 0)}, "equivalence": {(0, 1), (1, 0)}, "co_necessity": {(0, 0)},
     "contradiction": {(1, 1)}, "exclusive": {(0, 0), (1, 1)}}


def jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load():
    items = jsonl(os.path.join(DATA, "items.jsonl"))
    state = json.load(open(os.path.join(DATA, "state.json")))["families"]
    fams = {f["family_id"]: f for f in json.load(open(os.path.join(DATA, "families.json")))["families"]}
    return items, state, fams


def alt_pairs(items, state):
    """family -> (alt1 text, alt2 text) for pairs that the response uses and labels TRUE/TRUE."""
    used = defaultdict(dict)
    for it in items:
        fam = it["expected"]["family_id"]
        for a in it["atoms"]:
            used[fam][a["text"]] = a["factual"]
    out = {}
    for fam, st in state.items():
        tags = {c["tag"]: c["text"] for c in st["artifacts"]["claims"]}
        a1, a2 = tags.get("alt-pair-1"), tags.get("alt-pair-2")
        if a1 in used[fam] and a2 in used[fam]:
            out[fam] = {"alt1": a1, "alt2": a2, "labels": [used[fam][a1], used[fam][a2]]}
    return out


def base_response(items, fam):
    cands = [it for it in items if it["expected"]["family_id"] == fam]
    cands.sort(key=lambda it: it["id"])
    return cands[0]["response"]


def _plain_generate(model):
    """prompt -> text, without logprobs (Gemini on Vertex rejects them)."""
    import mellea.stdlib.functional as mfuncs
    from mellea.stdlib.context import SimpleContext
    from run_slot3_baselines import _backend

    backend = _backend(model)
    options = {}
    if os.getenv("LOCOBENCH_NO_CACHE"):
        options["extra_body"] = {"cache": {"no-cache": True}}

    def gen(prompt):
        res = mfuncs.instruct(prompt, context=SimpleContext(), backend=backend, model_options=dict(options))
        return str(res[0] if isinstance(res, tuple) else res)

    return gen


def cmd_vote(args):
    import run_fair_judges as F
    items, state, fams = load()
    pairs = alt_pairs(items, state)
    jobs = []
    for fam, p in sorted(pairs.items()):
        if p["labels"] != [True, True]:
            continue
        facts = [c["text"] for c in state[fam]["artifacts"]["claims"] if c["tag"] in ("correct", "holding")]
        prompt = PROMPT.format(question=fams[fam]["framing"], facts="\n".join(f"- {t}" for t in facts),
                               response=base_response(items, fam), alt1=p["alt1"], alt2=p["alt2"])
        for m in COMMITTEE:
            jobs.append({"key": [fam, m], "model": m, "prompt": prompt})
    gens = {m: _plain_generate(m) for m in COMMITTEE}

    def worker(job):
        out = gens[job["model"]](job["prompt"])
        found = _ANS.findall(out or "")
        a = found[-1].upper() if found else None
        return {"key": job["key"], "ok": a is not None, "answer": a, "tail": (out or "")[-400:]}

    F.run_jobs(jobs, os.path.join(OUT, "votes.jsonl"), worker, args.workers)
    return 0


def decisions():
    items, state, _ = load()
    pairs = alt_pairs(items, state)
    votes = defaultdict(dict)
    for r in jsonl(os.path.join(OUT, "votes.jsonl")):
        if r.get("ok"):
            votes[r["key"][0]][r["key"][1]] = r["answer"]
    manual_path = os.path.join(DATA, "alt_relabel_manual.json")
    manual = json.load(open(manual_path)) if os.path.exists(manual_path) else {}
    dec = {}
    for fam, p in sorted(pairs.items()):
        if p["labels"] != [True, True]:
            continue
        v = votes.get(fam, {})
        c = Counter(a for a in v.values() if a in ("1", "2"))
        unanimous = len(v) == len(COMMITTEE) and len(c) == 1 and sum(c.values()) == len(COMMITTEE)
        if fam in manual:
            true, how = manual[fam]["true"], "manual"
        elif unanimous:
            true, how = next(iter(c)), "unanimous"
        elif len(c) == 1 and sum(c.values()) >= 2:
            # two models agree, the third is UNSURE or failed: no dissent
            true, how = next(iter(c)), "agreed"
        else:
            true, how = None, "undecided"
        dec[fam] = {**p, "votes": v, "true": true, "how": how,
                    "note": manual.get(fam, {}).get("note", "")}
    return dec


def cmd_report(args):
    dec = decisions()
    print(Counter(d["how"] for d in dec.values()))
    for fam, d in dec.items():
        if d["how"] != "unanimous" or args.all:
            print(f"\n{fam} [{d['how']}] votes={d['votes']} true={d['true']}\n  1: {d['alt1']}\n  2: {d['alt2']}")
    return 0


def cmd_apply(args):
    dec = decisions()
    open_ = [f for f, d in dec.items() if d["true"] is None]
    if open_:
        print("undecided pairs, add them to alt_relabel_manual.json first:", open_)
        return 1
    with open(os.path.join(DATA, "alt_relabel.json"), "w") as f:
        json.dump({"note": "exhaustive-alternative pairs; 'false' is the member relabelled factual=false",
                   "families": {fam: {"true": d["alt1"] if d["true"] == "1" else d["alt2"],
                                      "false": d["alt2"] if d["true"] == "1" else d["alt1"],
                                      "how": d["how"], "votes": d["votes"], "note": d["note"]}
                                for fam, d in dec.items()}}, f, indent=1)
    false_text = {fam: (d["alt2"] if d["true"] == "1" else d["alt1"]) for fam, d in dec.items()}
    src = os.path.join(DATA, "items.jsonl")
    keep = os.path.join(DATA, "superseded", "items.pre-alt-fix.jsonl")
    if not os.path.exists(keep):
        shutil.copy(src, keep)
    items = jsonl(keep)
    n_atoms = n_rel = n_flip = 0
    for it in items:
        fam = it["expected"]["family_id"]
        if fam not in false_text:
            continue
        for a in it["atoms"]:
            if a["text"] == false_text[fam] and a["factual"]:
                a["factual"] = False
                n_atoms += 1
        fa = {a["id"]: a["factual"] for a in it["atoms"]}
        for r in it["relations"]:
            cells = V.get(r["level1_coupling"])
            if cells is None:
                continue
            n_rel += 1
            new = "conflict" if (int(fa[r["source_id"]]), int(fa[r["target_id"]])) in cells else "support"
            if new != r.get("sign_verdict"):
                n_flip += 1
                r["sign_verdict"] = new
    with open(src, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"relabelled {n_atoms} atoms in {len(false_text)} families; {n_flip} of {n_rel} relation signs changed")
    return 0


def cmd_apply_derived(args):
    """Relabel a dataset derived from the test split (data/ext/loco-*): an atom whose text is the
    false member of its family's pair gets factual=false. The previous file is kept beside it."""
    rel = json.load(open(os.path.join(DATA, "alt_relabel.json")))["families"]
    src = os.path.join(args.data, "items.jsonl")
    keep = os.path.join(args.data, "items.pre-alt-fix.jsonl")
    if not os.path.exists(keep):
        shutil.copy(src, keep)
    items = jsonl(keep)
    n = 0
    for it in items:
        assert it["expected"]["orig_item"].startswith("locobench-slot3-test"), it["id"]
        fam = it["expected"]["family_id"]
        if fam in rel:
            for a in it["atoms"]:
                if a["text"] == rel[fam]["false"] and a.get("factual"):
                    a["factual"] = False
                    n += 1
    with open(src, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{args.data}: relabelled {n} atoms in {len(items)} items")
    return 0


def cmd_apply_release(args):
    """Carry the relabel into the rest of the release: the plan atoms in state.json (read by the
    study builder and the paper's examples) and each ladder's gold Lambda / LCS in families.json
    (read by the paper's statistics and figures). Copies of both are kept in superseded/."""
    import numpy as np  # noqa: F401  (arr_slot3_eval needs it)
    import arr_slot3_eval as E
    rel = json.load(open(os.path.join(DATA, "alt_relabel.json")))["families"]
    sp = os.path.join(DATA, "state.json")
    keep = os.path.join(DATA, "superseded", "state.pre-alt-fix.json")
    if not os.path.exists(keep):
        shutil.copy(sp, keep)
    st = json.load(open(keep))
    n = 0
    for fam, d in rel.items():
        for a in st["families"][fam]["artifacts"]["plan"]["atoms"]:
            if a["text"] == d["false"] and a["factual"]:
                a["factual"] = False
                n += 1
    json.dump(st, open(sp, "w"), indent=2)
    fp = os.path.join(DATA, "families.json")
    keepf = os.path.join(DATA, "superseded", "families.pre-alt-fix.json")
    if not os.path.exists(keepf):
        shutil.copy(fp, keepf)
    fj = json.load(open(keepf))
    items = {it["id"]: it for it in jsonl(os.path.join(DATA, "items.jsonl"))}
    m = 0
    for f in fj["families"]:
        if f["family_id"] not in rel:
            continue
        for lad in f["ladders"]:
            sc = [E.score_item(items[i], E.gold_relations(items[i])) for i in lad["item_ids"]]
            lad["gold"] = {"lambda": [round(float(x["lambda"]), 4) for x in sc],
                           "lcs": [round(float(x["lcs"]), 4) for x in sc]}
            m += 1
    json.dump(fj, open(fp, "w"), indent=2)
    print(f"state.json: relabelled {n} plan atoms; families.json: recomputed gold of {m} ladders")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vote")
    v.add_argument("--workers", type=int, default=12)
    r = sub.add_parser("report")
    r.add_argument("--all", action="store_true")
    sub.add_parser("apply")
    d = sub.add_parser("apply-derived")
    d.add_argument("--data", required=True)
    sub.add_parser("apply-release")
    a = ap.parse_args()
    return {"vote": cmd_vote, "report": cmd_report, "apply": cmd_apply,
            "apply-derived": cmd_apply_derived, "apply-release": cmd_apply_release}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
