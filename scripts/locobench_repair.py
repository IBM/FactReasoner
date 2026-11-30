"""Repair labels, relation senses and stances in the released LoCoBench test split (2026-11-28).

Follows the LoCoBench review (docs/arr2027/locobench/REVIEW.md, L2 and L6-L10) and the accepted
decisions D3 / D4 of FIXES.md (Phase C). Every step reads the *pre-repair* release
(``superseded/*.pre-repair.*``, written on the first ``apply``) so that re-running is idempotent.

Votes (LLM; committee GPT-6.1, Gemini 3.1 Pro, Claude Opus 5.5 through the same backends as
``locobench_alt_relabel.py``; resumable job files under results/arr2027_slot3_test/repair/):

    vote-alt    Task 1. The 132 exhaustive-alternative pairs, again, with a response-only prompt
                (the earlier prompt showed the pool's correct and holding claims, which can
                contradict the response: the f193 error).
    vote-ruled  Tasks 2-3. Every TRUE disjunctive-pair member and every TRUE lone alternative
                member that a response uses, plus the equivalence members of f042 / f052: does
                the response itself state or imply that the claim is false?
    vote-attr   Task 4. The fixed Refutations between two TRUE claims in the 19 audited
                families: incompatible as written, or an attribution whose content is refuted?
    vote-verif  Task 6. Every distinct claim (batched per family, GPT-6.1 only): about the world,
                or about an unnamed hypothetical case / invented body (stipulated)?

Offline:

    report      vote agreement, disagreements with the current labels, open decisions.
    apply       writes label_repairs.json, stance_repairs.json, verifiability.json and the
                repaired items.jsonl, state.json, families.json (manual decisions from
                label_repairs_manual.json).
    apply-derived --data data/ext/loco-<name>   carry the repair into a derived set.
    gate        Task 8: the 0.05-nat gate and the slot-role truth values on the repaired gold.
    stance-sample  print a fixed random sample of new stances, with their sentences (Task 5).

    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/locobench_repair.py vote-alt
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/locobench_repair.py vote-ruled
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/locobench_repair.py vote-attr
    LOCOBENCH_NO_CACHE=1 .venv/bin/python scripts/locobench_repair.py vote-verif
    .venv/bin/python scripts/locobench_repair.py report
    .venv/bin/python scripts/locobench_repair.py apply
    .venv/bin/python scripts/locobench_repair.py apply-derived --data data/ext/loco-nonseq
    .venv/bin/python scripts/locobench_repair.py gate
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

from locobench_alt_relabel import COMMITTEE, _plain_generate, jsonl  # noqa: E402

DATA = os.path.join(REPO, "data", "locobench-slot3-test")
SUP = os.path.join(DATA, "superseded")
OUT = os.path.join(REPO, "results", "arr2027_slot3_test", "repair")
MANUAL = os.path.join(DATA, "label_repairs_manual.json")
DATE = "2026-11-28"
TAG = "pre-repair"

# The 19 families of the audit (REVIEW.md L7) with fixed Refutations between two TRUE claims
# that are not label errors.
ATTR_FAMILIES = ("f004 f010 f015 f045 f085 f106 f120 f129 f132 f144 f157 f163 f167 f168 f190 "
                 "f202 f220 f225 f233").split()
# The families the audit named as holding a TRUE claim that the response rules out (L6).
LISTED = "f042 f052 f067 f076 f111 f112 f175 f186 f193 f159".split()
# Equivalence members checked in Task 3 besides the disjunctive / alternative members.
LISTED_EXTRA = {"f042": ("equiv-pair-1", "equiv-pair-2"), "f052": ("equiv-pair-1", "equiv-pair-2")}

COUPLING = {"Refutation": "contradiction", "Alternative": "exclusive", "Disjunction": "co_necessity",
            "Restatement": "equivalence", "Evidence": "entailment", "Cause-Effect": "entailment"}
VIOLATED = {"entailment": {(1, 0)}, "equivalence": {(0, 1), (1, 0)}, "co_necessity": {(0, 0)},
            "contradiction": {(1, 1)}, "exclusive": {(0, 0), (1, 1)}}
ROLE_TRUTH = {"conflict_tt": (1, 1), "chain_link": (1, 1), "sign_tf": (1, 0), "control": (1, 1)}

# ----------------------------------------------------------------------------------------------
# Prompts (response only)
# ----------------------------------------------------------------------------------------------

ALT_PROMPT = """From the answer below only, decide which of two alternatives the answer holds to be true.
The answer states the two claims as exhaustive alternatives: exactly one of them is true.

Use only what the answer itself states or implies: for example, evidence it says rules one
alternative out, or a conclusion it draws for one of them. Do not use your own knowledge or any
other source, and do not guess. If the answer does not commit to either alternative, answer
UNSURE.

Question: {question}

Answer:
{response}

Alternative 1: {alt1}
Alternative 2: {alt2}

Reason briefly, then give your answer in square brackets: [1], [2] or [UNSURE]."""
_ALT = re.compile(r"\[\s*(1|2|UNSURE)\s*\]", re.I)

RULED_PROMPT = """From the answer below only, decide whether the answer itself states or implies that the claim
below is false.

It does if, for example, the answer says that evidence or a finding it accepts rules the claim
out, that the claim cannot be squared with something the answer establishes, or it concludes
the opposite of the claim. Mentioning the claim as one of several possibilities, or as one side
of an "either ... or" or "at least one of", does not by itself make it false. Do not use your
own knowledge or any other source.

Question: {question}

Answer:
{response}

Claim: {claim}

Reason briefly, then answer in square brackets: [FALSE] if the answer states or implies that the
claim is false, or [NOT FALSE] if the answer asserts it, leaves it open, or does not settle it."""
_RULED = re.compile(r"\[\s*(FALSE|NOT FALSE)\s*\]", re.I)

ATTR_PROMPT = """From the answer below only, decide how the answer relates statement A and statement B.

INCOMPATIBLE: as written, A and B cannot both be true, and the answer treats them so.
ATTRIBUTION: one statement reports what a person, group or body argued, claimed, believed,
  estimated, concluded or attributed (for example "X argued that P"), and the other statement
  contradicts the reported content P rather than the report itself; so both statements, as
  written, can be true together (X did argue that P, and P is false).
OTHER: both statements, as written, can be true together for another reason (for example a
  general rule and an exception to it, or a prediction and a finding about a different case).

Question: {question}

Answer:
{response}

Statement A: {a}
Statement B: {b}

Reason briefly, then answer in square brackets: [INCOMPATIBLE], [ATTRIBUTION] or [OTHER]."""
_ATTR = re.compile(r"\[\s*(INCOMPATIBLE|ATTRIBUTION|OTHER)\s*\]", re.I)

VERIF_PROMPT = """Below are a question and the numbered claims of an expert answer to it. For each claim, decide
whether its truth can be checked against the world or is fixed only by the case the question
sets up.

world: the claim is about the real world: named people, organizations, events, places, works,
  measurements or published findings, or a general principle, definition, method, law or
  scientific fact. Its truth does not depend on any invented scenario.
stipulated: the claim is about an unnamed hypothetical case or an invented body, for example
  "the engineer", "the disputed painting", "the school", "the defendant", "the patient", "the
  transformer", "the review board", "the tribunal" or "the committee" of a case that is not a
  real, identified one; its truth is fixed by the case as the question and answer describe it.

A general principle stays "world" even when the question is about a hypothetical case.

Question: {question}

Claims:
{claims}

Answer with one line per claim, in order, exactly in the form "<number>: world" or
"<number>: stipulated", and nothing else."""
_VERIF = re.compile(r"^\s*\[?(\d+)\]?\s*[:.)-]\s*\**\s*(world|stipulated)\b", re.I | re.M)

# Regex first pass for stipulated claims: a definite description of an unnamed case entity.
STIP_RE = re.compile(
    r"\b(the|this|that) (disputed|engineer|defendant|plaintiff|patient|victim|suspect|accused|"
    r"school|company|firm|employee|administrator|panel painting|painting|picture|panel|"
    r"transformer|bridge|building|pipeline|vessel|plant|reactor|well|dam|tank|aircraft|"
    r"review board|board|tribunal|committee|panel|inquiry|investigation|audit|survey team|"
    r"court|trial court|appellate court|jury|insurer|utility|manufacturer|vendor|"
    r"specimen|sample|samples|site|deposit|remains|burial|herd|herds|outbreak|cluster|case|"
    r"manuscript|document|letter|will|contract|account|credentials|storm|damage|fire|crash|"
    r"collapse|failure|rupture|blast|explosion|spill|leak|incident|event|study|trial|cohort)\b",
    re.I)

# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------


def _src(name):
    """The pre-repair copy if apply has run, else the live file."""
    base, ext = os.path.splitext(name)
    keep = os.path.join(SUP, f"{base}.{TAG}{ext}")
    return keep if os.path.exists(keep) else os.path.join(DATA, name)


def load_src():
    items = jsonl(_src("items.jsonl"))
    state = json.load(open(_src("state.json")))
    fams = json.load(open(_src("families.json")))
    return items, state, fams


def by_family(items):
    out = defaultdict(list)
    for it in items:
        out[it["expected"]["family_id"]].append(it)
    for v in out.values():
        v.sort(key=lambda it: it["id"])
    return out


def pool_tags(state, fam):
    return {c["text"]: c["tag"] for c in state["families"][fam]["artifacts"]["claims"]}


def used_labels(fitems):
    out = {}
    for it in fitems:
        for a in it["atoms"]:
            out[a["text"]] = a["factual"]
    return out


def framing(fams, fam):
    return next(f["framing"] for f in fams["families"] if f["family_id"] == fam)


def fix_cjk(s):
    return s.replace("by外部 auditors", "by external auditors")


def save_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def manual():
    return json.load(open(MANUAL)) if os.path.exists(MANUAL) else {}


# ----------------------------------------------------------------------------------------------
# Votes
# ----------------------------------------------------------------------------------------------


def _run(jobs, path, pattern, workers):
    import run_fair_judges as F
    gens = {m: _plain_generate(m) for m in {j["model"] for j in jobs}}

    def worker(job):
        out = gens[job["model"]](job["prompt"]) or ""
        if pattern is _VERIF:
            got = {int(k): v.lower() for k, v in pattern.findall(out)}
            ok = set(got) >= set(range(1, job["n"] + 1))
            return {"key": job["key"], "ok": ok, "answer": got, "tail": out[-300:]}
        found = pattern.findall(out)
        a = found[-1].upper() if found else None
        return {"key": job["key"], "ok": a is not None, "answer": a, "tail": out[-500:]}

    F.run_jobs(jobs, path, worker, workers)


def alt_jobs():
    items, state, fams = load_src()
    bf = by_family(items)
    rel = json.load(open(os.path.join(DATA, "alt_relabel.json")))["families"]
    jobs = []
    for fam in sorted(rel):
        tags = {v: k for k, v in pool_tags(state, fam).items()}
        prompt = ALT_PROMPT.format(question=fix_cjk(framing(fams, fam)), response=bf[fam][0]["response"],
                                   alt1=tags["alt-pair-1"], alt2=tags["alt-pair-2"])
        for m in COMMITTEE:
            jobs.append({"key": [fam, m], "model": m, "prompt": prompt,
                         "alt1": tags["alt-pair-1"], "alt2": tags["alt-pair-2"]})
    return jobs


def ruled_claims():
    """(family, claim text, group) for Tasks 2-3: TRUE claims a response uses."""
    items, state, fams = load_src()
    bf = by_family(items)
    out = []
    for fam in sorted(bf):
        tags = pool_tags(state, fam)
        used = used_labels(bf[fam])
        inv = defaultdict(list)
        for t, g in tags.items():
            if t in used:
                inv[g].append(t)
        for g in ("disj-pair-1", "disj-pair-2"):
            for t in inv[g]:
                if used[t]:
                    out.append((fam, t, "disj" if len(inv["disj-pair-1"] + inv["disj-pair-2"]) == 2
                                else "disj-lone"))
        alts = inv["alt-pair-1"] + inv["alt-pair-2"]
        if len(alts) == 1 and used[alts[0]]:
            out.append((fam, alts[0], "alt-lone"))
        for g in LISTED_EXTRA.get(fam, ()):
            for t in inv[g]:
                if used[t]:
                    out.append((fam, t, "listed-equiv"))
    return out


def ruled_jobs():
    items, state, fams = load_src()
    bf = by_family(items)
    jobs = []
    for fam, text, grp in ruled_claims():
        prompt = RULED_PROMPT.format(question=fix_cjk(framing(fams, fam)), response=bf[fam][0]["response"],
                                     claim=text)
        for m in COMMITTEE:
            jobs.append({"key": [fam, text, m], "model": m, "prompt": prompt, "group": grp})
    return jobs


def attr_relations():
    """Unique (family, source text, target text) of fixed Refutations between TRUE claims."""
    items, _, _ = load_src()
    seen, out = set(), []
    for it in items:
        fam = it["expected"]["family_id"]
        if fam not in ATTR_FAMILIES:
            continue
        A = {a["id"]: a for a in it["atoms"]}
        for r in it["relations"]:
            s, t = A[r["source_id"]], A[r["target_id"]]
            if (r["provenance"]["source"] == "plan" and r["level2_sense"] == "Refutation"
                    and s["factual"] and t["factual"]):
                k = (fam, s["text"], t["text"])
                if k not in seen:
                    seen.add(k)
                    out.append(k)
    return out


def attr_jobs():
    items, _, fams = load_src()
    bf = by_family(items)
    jobs = []
    for fam, s, t in attr_relations():
        prompt = ATTR_PROMPT.format(question=fix_cjk(framing(fams, fam)), response=bf[fam][0]["response"],
                                    a=s, b=t)
        for m in COMMITTEE:
            jobs.append({"key": [fam, s, t, m], "model": m, "prompt": prompt})
    return jobs


def family_claims(fitems):
    seen = {}
    for it in fitems:
        for a in sorted(it["atoms"], key=lambda a: a["pos"]):
            seen.setdefault(a["text"], a["pos"])
    return sorted(seen, key=seen.get)


def verif_jobs():
    items, _, fams = load_src()
    bf = by_family(items)
    jobs = []
    for fam in sorted(bf):
        claims = family_claims(bf[fam])
        prompt = VERIF_PROMPT.format(question=fix_cjk(framing(fams, fam)),
                                     claims="\n".join(f"{k}. {t}" for k, t in enumerate(claims, 1)))
        jobs.append({"key": [fam, "gpt-6.1-sol"], "model": "gpt-6.1-sol", "prompt": prompt,
                     "n": len(claims), "claims": claims})
    return jobs


def cmd_vote(args):
    kind = args.cmd.split("-", 1)[1]
    jobs = {"alt": alt_jobs, "ruled": ruled_jobs, "attr": attr_jobs, "verif": verif_jobs}[kind]()
    pat = {"alt": _ALT, "ruled": _RULED, "attr": _ATTR, "verif": _VERIF}[kind]
    if args.dry:
        print(f"{len(jobs)} jobs")
        print(jobs[0]["prompt"])
        return 0
    _run(jobs, os.path.join(OUT, f"{kind}_votes.jsonl"), pat, args.workers)
    return 0


def votes(kind):
    """key (without model) -> {model: answer}; later rows win."""
    out = defaultdict(dict)
    for r in jsonl(os.path.join(OUT, f"{kind}_votes.jsonl")):
        if r.get("ok"):
            out[tuple(r["key"][:-1])][r["key"][-1]] = r["answer"]
    return out


def n_calls():
    return {k: sum(1 for _ in jsonl(os.path.join(OUT, f"{k}_votes.jsonl")))
            for k in ("alt", "ruled", "attr", "verif")}


# ----------------------------------------------------------------------------------------------
# Decisions
# ----------------------------------------------------------------------------------------------


def alt_decisions():
    """Task 1. Per pair: the current true member, the response-only verdict, the decision."""
    rel = json.load(open(os.path.join(DATA, "alt_relabel.json")))["families"]
    _, state, _ = load_src()
    V = votes("alt")
    man = manual().get("alt", {})
    out = {}
    for fam, d in sorted(rel.items()):
        tags = {v: k for k, v in pool_tags(state, fam).items()}
        a1, a2 = tags["alt-pair-1"], tags["alt-pair-2"]
        cur = "1" if d["true"] == a1 else "2"
        v = V.get((fam,), {})
        c = Counter(a for a in v.values() if a in ("1", "2"))
        if len(c) == 1 and sum(c.values()) >= 2:
            resp, how = next(iter(c)), "no dissent"
        elif len(c) == 2:
            resp, how = None, "split"
        else:
            resp, how = None, "uncommitted"
        status = ("agree" if resp == cur else "disagree" if resp else how)
        new = cur
        note = ""
        if fam in man:
            new, note = man[fam]["true"], man[fam]["note"]
        out[fam] = {"alt1": a1, "alt2": a2, "current_true": cur, "votes": v,
                    "response_only": resp, "status": status, "true": new, "note": note,
                    "changed": new != cur}
    return out


def ruled_decisions():
    """Tasks 2-3. Per claim: votes and the decision (relabel FALSE or keep)."""
    V = votes("ruled")
    man = manual().get("ruled", {})
    out = {}
    for fam, text, grp in ruled_claims():
        v = V.get((fam, text), {})
        c = Counter(v.values())
        auto = c["FALSE"] >= 2 and c["NOT FALSE"] == 0
        m = man.get(fam, {}).get(text)
        lst = manual().get("listed", {}).get(fam, {})
        if m is None and text in lst.get("labels", {}):
            m = {"false": not lst["labels"][text], "note": lst["note"]}
        if m is not None:
            false, how, note = m["false"], "manual", m["note"]
        else:
            false, how = auto, ("no dissent" if auto else "split" if c["FALSE"] else "kept")
            note = manual().get("notes", {}).get(fam, {}).get(text, "")
        out[(fam, text)] = {"family": fam, "claim": text, "group": grp, "votes": v,
                            "auto": auto, "false": false, "how": how, "note": note}
    return out


def attr_decisions():
    V = votes("attr")
    man = manual().get("attr", {})
    out = {}
    for fam, s, t in attr_relations():
        v = V.get((fam, s, t), {})
        c = Counter(v.values())
        auto = c["ATTRIBUTION"] >= 2 and c["INCOMPATIBLE"] == 0
        m = man.get(f"{fam}|{s}|{t}")
        if m is not None:
            resense, how, note = m["resense"], "manual", m["note"]
        else:
            resense, how, note = auto, ("no dissent" if auto else "open"), ""
        out[(fam, s, t)] = {"family": fam, "source": s, "target": t, "votes": v, "auto": auto,
                            "resense": resense, "how": how, "note": note}
    return out


def label_changes():
    """Every factual-label change of Tasks 1-3: list of dicts (family, claim, old, new, ...)."""
    items, state, _ = load_src()
    bf = by_family(items)
    changes = []
    for fam, d in alt_decisions().items():
        if not d["changed"]:
            continue
        used = used_labels(bf[fam])
        for k, text in (("1", d["alt1"]), ("2", d["alt2"])):
            new = d["true"] == k
            if used[text] != new:
                changes.append({"family": fam, "task": 1, "claim": text,
                                "tag": f"alt-pair-{k}", "old": used[text], "new": new,
                                "how": "manual", "votes": d["votes"], "reason": d["note"]})
    for (fam, text), d in ruled_decisions().items():
        if d["false"]:
            changes.append({"family": fam, "task": 3 if fam in LISTED else 2, "claim": text,
                            "tag": pool_tags(state, fam).get(text), "old": True, "new": False,
                            "how": d["how"], "votes": d["votes"], "reason": d["note"]})
    # Task 3 hand decisions outside the vote's claim set.
    for fam, d in manual().get("listed", {}).items():
        for text, new in d["labels"].items():
            used = used_labels(bf[fam])
            if used[text] != new and not any(c["family"] == fam and c["claim"] == text for c in changes):
                changes.append({"family": fam, "task": 3, "claim": text,
                                "tag": pool_tags(state, fam).get(text), "old": used[text],
                                "new": new, "how": "manual", "votes": {}, "reason": d["note"]})
    return changes


# ----------------------------------------------------------------------------------------------
# Stances (Task 5)
# ----------------------------------------------------------------------------------------------

STOP = set("the a an of in to and or was were is are be by for on at with that this as from its it "
           "their his her which".split())
DISJ = re.compile(
    r"\b(either\b.*\bor\b|at least one|exactly one|one of (the|those|these) two|"
    r"one of (those|these|which|them|the two) (descriptions |accounts |alternatives )?must|"
    r"one or the other|perhaps both|possibly both|or else\b|or both\b)", re.I)


def disjunctive(sentence, claim):
    """The sentence carries a disjunction or alternative marker that is not part of the claim's
    own wording (a claim may itself say "at least one ...")."""
    return len(DISJ.findall(sentence)) > len(DISJ.findall(claim))


_SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“])')


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def sentences(text):
    return [s for p in text.split("\n") for s in _SENT.split(p) if s.strip()]


def mention_sentences(atom_text, sents, thr=0.75):
    at = set(toks(atom_text))
    return [s for s in sents if len(at & set(toks(s))) / max(1, len(at)) >= thr]


def asserted_value(a):
    """The asserted world (the response's final commitments), as in arr_slot3_eval: asserted
    1; denied or retracted 0; entertained (only inside a disjunction or alternative) the
    claim's verdict."""
    from arr_slot3_eval import asserted_value as f
    return f(a)


def relation_sign(r, x):
    c = r["level1_coupling"]
    if c not in VIOLATED:
        return "none"
    s, t = int(r["source_id"][1:]), int(r["target_id"][1:])
    return "conflict" if (x[s], x[t]) in VIOLATED[c] else "support"


def new_stances(it):
    """{atom id: (new stance, rule, evidence sentences)} for the item's changed atoms. Reads
    the item's current factual labels (apply them first)."""
    sents = sentences(it["response"])
    A = {a["id"]: a for a in it["atoms"]}
    out = {}
    for a in it["atoms"]:
        if a["stance"] != "asserted":
            continue
        hits = mention_sentences(a["text"], sents)
        if hits and all(disjunctive(s, a["text"]) for s in hits):
            out[a["id"]] = ("entertained", "disjunction-only", hits)
    for r in it["relations"]:
        if r["provenance"]["source"] != "plan" or r["level1_coupling"] not in ("contradiction", "exclusive"):
            continue
        for x, y in ((r["source_id"], r["target_id"]), (r["target_id"], r["source_id"])):
            a, b = A[x], A[y]
            if (not a["factual"] and b["factual"] and a["stance"] == "asserted"
                    and b["stance"] != "denied" and x not in out):
                out[x] = ("retracted", f"{r['level1_coupling']} with TRUE {y}",
                          mention_sentences(a["text"], sents)[:2])
    return out


# ----------------------------------------------------------------------------------------------
# Verifiability (Task 6)
# ----------------------------------------------------------------------------------------------


def verif_decisions():
    items, _, _ = load_src()
    bf = by_family(items)
    V = {}
    for r in jsonl(os.path.join(OUT, "verif_votes.jsonl")):
        if r.get("ok"):
            V[r["key"][0]] = {int(k): v for k, v in r["answer"].items()}
    out = {}
    for fam in sorted(bf):
        claims = family_claims(bf[fam])
        ans = V.get(fam, {})
        for k, text in enumerate(claims, 1):
            rx = "stipulated" if STIP_RE.search(text) else "world"
            model = ans.get(k)
            out[(fam, text)] = {"regex": rx, "model": model, "verifiable": model or rx}
    return out


# ----------------------------------------------------------------------------------------------
# Apply
# ----------------------------------------------------------------------------------------------


def _keep(name):
    base, ext = os.path.splitext(name)
    keep = os.path.join(SUP, f"{base}.{TAG}{ext}")
    if not os.path.exists(keep):
        shutil.copy(os.path.join(DATA, name), keep)
    return keep


def resense(r, note):
    r["provenance"] = {**r["provenance"], "repair": note}
    r["level2_sense"] = "Contrast"
    r["level1_coupling"] = "none"
    r["sign_verdict"] = "none"
    r["sign_assertion"] = "none"


def repair_item(it, flips, resenses, verif):
    """Labels, senses, stances, signs and the verifiability tag of one item, in place.
    Returns (stance changes, relation changes, sign changes)."""
    fam = it["expected"]["family_id"]
    for a in it["atoms"]:
        if (fam, a["text"]) in flips:
            a["factual"] = flips[(fam, a["text"])]
        a["verifiable"] = verif[(fam, a["text"])]["verifiable"]
    A = {a["id"]: a for a in it["atoms"]}
    rel_changes = []
    for r in it["relations"]:
        key = (fam, A[r["source_id"]]["text"], A[r["target_id"]]["text"])
        if r["provenance"]["source"] == "plan" and r["level2_sense"] == "Refutation" and key in resenses:
            resense(r, resenses[key])
            rel_changes.append(r["id"])
    st = new_stances(it)
    for aid, (s, rule, _) in st.items():
        A[aid]["stance"] = s
    xs = [0] * len(it["atoms"])
    xa = [0] * len(it["atoms"])
    for a in it["atoms"]:
        xs[int(a["id"][1:])] = 1 if a["factual"] else 0
        xa[int(a["id"][1:])] = asserted_value(a)
    n_sign = Counter()
    for r in it["relations"]:
        for key, x in (("sign_verdict", xs), ("sign_assertion", xa)):
            new = relation_sign(r, x)
            if new != r.get(key):
                n_sign[key] += 1
                r[key] = new
    return st, rel_changes, n_sign


def repair_plan():
    """flips {(fam, text): bool}, resenses {(fam, s, t): note}, verif decisions."""
    flips = {(c["family"], c["claim"]): c["new"] for c in label_changes()}
    resenses = {}
    for k, d in attr_decisions().items():
        # A relation whose endpoint Tasks 1-3 relabel FALSE becomes a proper refutation.
        if d["resense"] and flips.get((k[0], k[1]), True) and flips.get((k[0], k[2]), True):
            resenses[k] = (f"{DATE} repair (LoCoBench review L7): was Refutation (contradiction) "
                           f"between two compatible TRUE claims, one attributing a view whose "
                           f"content the other refutes; re-sensed Contrast (no factor)")
    return flips, resenses, verif_decisions()


def cmd_apply(args):
    import numpy as np  # noqa: F401
    import arr_slot3_eval as E
    opened = [k for k, d in ruled_decisions().items() if d["how"] == "split"]
    opened += [f for f, d in alt_decisions().items() if d["status"] in ("disagree", "split")
               and f not in manual().get("alt", {})]
    opened += [k for k, d in attr_decisions().items() if d["how"] == "open"]
    if opened and not args.force:
        print("open decisions (add them to label_repairs_manual.json, or --force):")
        for k in opened:
            print("  ", k)
        return 1
    flips, resenses, verif = repair_plan()
    changes = label_changes()
    # items.jsonl
    items = jsonl(_keep("items.jsonl"))
    stance_rows, rel_rows = [], []
    sign_tot = Counter()
    for it in items:
        it["meta"]["framing"] = fix_cjk(it["meta"]["framing"])
        st, rc, ns = repair_item(it, flips, resenses, verif)
        sign_tot.update(ns)
        for aid, (s, rule, hits) in st.items():
            a = next(x for x in it["atoms"] if x["id"] == aid)
            stance_rows.append({"item": it["id"], "family": it["expected"]["family_id"],
                                "atom": aid, "claim": a["text"], "factual": a["factual"],
                                "old": "asserted", "new": s, "rule": rule, "sentences": hits})
        for rid in rc:
            rel_rows.append({"item": it["id"], "relation": rid})
    save_jsonl(os.path.join(DATA, "items.jsonl"), items)
    by_id = {it["id"]: it for it in items}

    # state.json: question text, plan atoms, plan relations, stray filler keys
    st = json.load(open(_keep("state.json")))
    n_plan = n_base = n_prel = 0
    for fam, F in st["families"].items():
        art = F["artifacts"]
        art["question"] = fix_cjk(art["question"])
        ref = {a["text"]: a for a in by_id[F["item_ids"][0]]["atoms"]} if F.get("item_ids") else {}
        for a in art["plan"]["atoms"]:
            if a["text"] in ref and a["factual"] != ref[a["text"]]["factual"]:
                a["factual"] = ref[a["text"]]["factual"]
                n_plan += 1
            if (fam, a["text"]) in verif:
                a["verifiable"] = verif[(fam, a["text"])]["verifiable"]
        P = {a["pos"]: a["text"] for a in art["plan"]["atoms"]}
        for r in art["plan"]["relations"]:
            key = (fam, P[r["source_pos"]], P[r["target_pos"]])
            if r["sense"] == "Refutation" and key in resenses:
                r["sense"] = "Contrast"
                r["repair"] = resenses[key]
                n_prel += 1
        for v in art.get("fillers", {}).values():
            if "base" in v:
                del v["base"]
                n_base += 1
    json.dump(st, open(os.path.join(DATA, "state.json"), "w"), indent=2)

    # families.json: framing, gold and the asserted-world block of every ladder
    fj = json.load(open(_keep("families.json")))
    n_lad = n_gold = 0
    for f in fj["families"]:
        f["framing"] = fix_cjk(f["framing"])
        for lad in f["ladders"]:
            sc = [E.score_item(by_id[i], E.gold_relations(by_id[i])) for i in lad["item_ids"]]
            gold = {"lambda": [round(float(x["lambda"]), 4) for x in sc],
                    "lcs": [round(float(x["lcs"]), 4) for x in sc]}
            n_gold += gold != lad["gold"]
            lad["gold"] = gold
            lad["assertion"] = {
                "world": "asserted (stance: asserted 1, denied or retracted 0, entertained = verdict)",
                "lambda": [round(float(x["lambda_assert"]), 4) for x in sc],
                "lcs": [round(float(x["lcs_assert"]), 4) for x in sc]}
            n_lad += 1
    json.dump(fj, open(os.path.join(DATA, "families.json"), "w"), indent=2)

    # logs
    alt = alt_decisions()
    json.dump({
        "note": (f"{DATE} label repairs (LoCoBench review L6/L7, FIXES D4). 'changes' lists every "
                 "factual-label change of Tasks 1-3; 'relations' the re-sensed attribution "
                 "Refutations (Task 4); 'alt_vote', 'ruled_vote' and 'attr_vote' every vote with "
                 "its decision. Votes are response-only (prompts in scripts/locobench_repair.py)."),
        "changes": changes,
        "relations": [{"family": k[0], "source": k[1], "target": k[2], "note": v,
                       "votes": attr_decisions()[k]["votes"], "how": attr_decisions()[k]["how"],
                       "reason": attr_decisions()[k]["note"]}
                      for k, v in resenses.items()],
        "relation_instances": len(rel_rows),
        "alt_vote": alt,
        "ruled_vote": [d for d in ruled_decisions().values()],
        "attr_vote": [d for d in attr_decisions().values()],
    }, open(os.path.join(DATA, "label_repairs.json"), "w"), indent=1)
    json.dump({
        "note": (f"{DATE} stance repairs (LoCoBench review L2/L8, FIXES D3). 'entertained': "
                 "the claim occurs in the response only inside a disjunction or alternative "
                 "sentence (content overlap >= 0.75 of the claim's content words; marker regex "
                 "DISJ in scripts/locobench_repair.py). 'retracted': a FALSE claim the response "
                 "asserts that a fixed contradiction or exclusion with a TRUE claim refutes. "
                 "Asserted world: asserted 1, denied/retracted 0, entertained = the verdict."),
        "counts": dict(Counter(r["new"] for r in stance_rows)),
        "changes": stance_rows,
    }, open(os.path.join(DATA, "stance_repairs.json"), "w"), indent=1)
    vd = verif
    json.dump({
        "note": (f"{DATE} verifiability tag (LoCoBench review L9): 'stipulated' = about an unnamed "
                 "hypothetical case or an invented body, truth fixed by the case; regex first "
                 "pass (STIP_RE), then GPT-6.1 per claim (batched per family). 'verifiable' is the "
                 "model's answer, the regex's where the model gave none."),
        "claims": [{"family": k[0], "claim": k[1], **v} for k, v in vd.items()],
    }, open(os.path.join(DATA, "verifiability.json"), "w"), indent=1)
    print(f"label changes: {len(changes)}; relations re-sensed: {len(resenses)} unique, "
          f"{len(rel_rows)} instances; stances: {dict(Counter(r['new'] for r in stance_rows))}; "
          f"signs changed: {dict(sign_tot)}")
    print(f"state.json: {n_plan} plan atoms relabelled, {n_prel} plan relations re-sensed, "
          f"{n_base} stray base keys dropped; families.json: {n_lad} ladders, gold changed in {n_gold}")
    return 0


def cmd_apply_derived(args):
    """Carry the repair into a set derived from the test split: labels, verifiability and
    stances by (family, claim text) from the repaired original item, re-sensed relations by
    their endpoints' texts, and both signs recomputed. The previous file is kept beside it."""
    orig = {it["id"]: it for it in jsonl(os.path.join(DATA, "items.jsonl"))}
    flips, resenses, verif = repair_plan()
    src = os.path.join(args.data, "items.jsonl")
    keep = os.path.join(args.data, f"items.{TAG}.jsonl")
    if not os.path.exists(keep):
        shutil.copy(src, keep)
    items = jsonl(keep)
    c = Counter()
    for it in items:
        assert it["expected"]["orig_item"].startswith("locobench-slot3-test"), it["id"]
        fam = it["expected"]["family_id"]
        o = {a["text"]: a for a in orig[it["expected"]["orig_item"]]["atoms"]}
        for a in it["atoms"]:
            ref = o.get(a["text"])
            if ref is None:
                c["unmatched atom"] += 1
                continue
            for k in ("factual", "stance", "verifiable"):
                if a.get(k) != ref[k]:
                    c[k] += 1
                    a[k] = ref[k]
        A = {a["id"]: a for a in it["atoms"]}
        for r in it.get("relations") or []:
            key = (fam, A[r["source_id"]]["text"], A[r["target_id"]]["text"])
            if r["provenance"]["source"] == "plan" and r["level2_sense"] == "Refutation" and key in resenses:
                resense(r, resenses[key])
                c["relation"] += 1
        if it.get("relations"):
            xs = {int(a["id"][1:]): (1 if a["factual"] else 0) for a in it["atoms"]}
            xa = {int(a["id"][1:]): asserted_value(a) for a in it["atoms"]}
            for r in it["relations"]:
                for key, x in (("sign_verdict", xs), ("sign_assertion", xa)):
                    new = relation_sign(r, x)
                    if new != r.get(key):
                        c[key] += 1
                        r[key] = new
    save_jsonl(src, items)
    print(f"{args.data}: {len(items)} items; changed {dict(c)}")
    return 0


# ----------------------------------------------------------------------------------------------
# Gate re-check (Task 8)
# ----------------------------------------------------------------------------------------------


def cmd_gate(args):
    import numpy as np  # noqa: F401
    import arr_slot3_eval as E
    items = {it["id"]: it for it in jsonl(os.path.join(DATA, "items.jsonl"))}
    fams = json.load(open(os.path.join(DATA, "families.json")))["families"]
    st = json.load(open(os.path.join(DATA, "state.json")))["families"]
    fails, steps, n = [], [], 0
    for f in fams:
        for lad in f["ladders"]:
            if lad["declared"] != "increase":
                continue
            n += 1
            lam = [float(E.score_item(items[i], E.gold_relations(items[i]))["lambda"])
                   for i in lad["item_ids"]]
            for k in range(2):
                d = lam[k + 1] - lam[k]
                steps.append((d, lad["ladder_id"], k))
                if d < 0.05:
                    fails.append((lad["ladder_id"], f"rungs {k}->{k + 1}: step {d:.4f} nats"))
    role_fail = []
    for fam, F in st.items():
        P = {a["pos"]: a for a in F["artifacts"]["plan"]["atoms"]}
        for s in F["artifacts"]["plan"]["slots"]:
            want = ROLE_TRUTH[s["role"]]
            got = (int(P[s["source_pos"]]["factual"]), int(P[s["target_pos"]]["factual"]))
            if got != want:
                role_fail.append((fam, s["id"], s["role"], got))
    steps.sort()
    print(f"increasing ladders: {n}; steps: {len(steps)}; smallest: "
          + ", ".join(f"{lid} {k}->{k + 1} {d:.4f}" for d, lid, k in steps[:5]))
    print(f"ladders failing the 0.05-nat gate: {len(fails)}")
    for x in fails:
        print("  ", *x)
    print(f"slot endpoints whose labels break the role: {len(role_fail)}")
    for x in role_fail:
        print("  ", *x)
    if args.json:
        json.dump({"increasing_ladders": n, "smallest_steps": steps[:10], "gate_fails": fails,
                   "role_fails": role_fail}, open(args.json, "w"), indent=1)
    return 0


# ----------------------------------------------------------------------------------------------
# Report and stance sample
# ----------------------------------------------------------------------------------------------


def cmd_report(args):
    print("LLM calls (rows in the job files):", n_calls())
    alt = alt_decisions()
    print("\nTask 1, response-only alternative vote:", Counter(d["status"] for d in alt.values()))
    for fam, d in alt.items():
        if d["status"] in ("disagree", "split") or (args.all and d["status"] != "agree"):
            print(f"  {fam} [{d['status']}] current={d['current_true']} votes={d['votes']} "
                  f"decided={d['true']}\n    1: {d['alt1']}\n    2: {d['alt2']}\n    note: {d['note']}")
    rd = ruled_decisions()
    print("\nTasks 2-3, ruled-out vote:", Counter((d["group"], d["how"], d["false"]) for d in rd.values()))
    for d in rd.values():
        if d["how"] != "kept" or args.all:
            print(f"  {d['family']} [{d['group']} {d['how']} false={d['false']}] {d['votes']}\n"
                  f"    {d['claim']}\n    note: {d['note']}")
    ad = attr_decisions()
    print("\nTask 4, attribution vote:", Counter(d["how"] for d in ad.values()))
    for d in ad.values():
        print(f"  {d['family']} [{d['how']} resense={d['resense']}] {d['votes']}\n    A: {d['source']}\n"
              f"    B: {d['target']}\n    note: {d['note']}")
    vd = verif_decisions()
    print("\nTask 6, verifiability:", Counter(d["verifiable"] for d in vd.values()),
          "regex vs model:", Counter((d["regex"], d["model"]) for d in vd.values()))
    return 0


def cmd_stance_sample(args):
    rows = json.load(open(os.path.join(DATA, "stance_repairs.json")))["changes"]
    items = {it["id"]: it for it in jsonl(os.path.join(DATA, "items.jsonl"))}
    rnd = random.Random(args.seed)
    for kind in ("entertained", "retracted"):
        pool = [r for r in rows if r["new"] == kind]
        # one row per (family, claim): the same claim recurs on every rung
        uniq = {}
        for r in pool:
            uniq.setdefault((r["family"], r["claim"]), r)
        pick = rnd.sample(sorted(uniq.values(), key=lambda r: (r["family"], r["claim"])),
                          min(args.n, len(uniq)))
        for r in pick:
            print(f"### {kind} {r['item']} {r['atom']} F={int(r['factual'])} rule={r['rule']}\n"
                  f"  CLAIM: {r['claim']}")
            for s in r["sentences"]:
                print("  >>", s)
            if kind == "retracted":
                it = items[r["item"]]
                y = next(a for a in it["atoms"] if a["id"] == r["rule"].split()[-1])
                print(f"  PARTNER (TRUE, {y['stance']}): {y['text']}")
                for s in mention_sentences(y["text"], sentences(it["response"])):
                    print("  ->", s)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for k in ("vote-alt", "vote-ruled", "vote-attr", "vote-verif"):
        v = sub.add_parser(k)
        v.add_argument("--workers", type=int, default=12)
        v.add_argument("--dry", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--all", action="store_true")
    a = sub.add_parser("apply")
    a.add_argument("--force", action="store_true")
    d = sub.add_parser("apply-derived")
    d.add_argument("--data", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--json")
    s = sub.add_parser("stance-sample")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()
    fn = {"report": cmd_report, "apply": cmd_apply, "apply-derived": cmd_apply_derived,
          "gate": cmd_gate, "stance-sample": cmd_stance_sample}.get(args.cmd, cmd_vote)
    return fn(args)


if __name__ == "__main__":
    sys.exit(main())
