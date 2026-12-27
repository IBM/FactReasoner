"""Option B, part 2 (review 9): ExpertQA answers with expert verdicts and two template edits.

Plan: docs/arr2027/coherence/OPTION_B_PLAN.md (B2). Pool: ExpertQA (Malaviya et al., NAACL 2024)
answers with 4-20 sentence-level claims, at least one labelled Definitely/Likely incorrect and two
labelled correct among the claims the template can restate (``eligible``), and every cleaned claim locatable in the cleaned answer (the adapter rule of
``fact_reasoner.exteval.adapters.expertqa``). Verdict world: a claim is true iff labelled
Definitely/Probably correct.

Three versions per answer, claims unchanged (the template restates two of them):

* ``orig``    the cleaned answer;
* ``dfalse``  "That <F> follows from the fact that <T>." inserted directly after F's sentence, with
              F expert-incorrect and T expert-correct (a derivation of a falsehood from a truth);
* ``dtrue``   the same template with the same premise T and a correct conclusion T2 != T whose
              word overlap with T is closest to that of F (a derivation of a truth from a truth).

T and F are drawn with a fixed seed, never by looking at mined graphs.

    python3 scripts/arr_optb_eqa_build.py
"""

from __future__ import annotations

import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from fact_reasoner.exteval import adapters as AD  # noqa: E402

RAW = os.path.join(REPO, "data", "ext", "expertqa", "raw", "r2_compiled_anon.jsonl")
OUT = os.path.join(REPO, "data", "ext", "eqa-verdict")
SEED = 20261227
MIN_CLAIMS, MAX_CLAIMS = 4, 20


def words(t):
    return {w for w in re.findall(r"[a-z]{4,}", t.lower())}


_PERSON = re.compile(r"\b(I|I'm|I've|I'd|my|me|we|our|us)\b|\b(you|your|yours)\b", re.I)


_ANAPHOR = re.compile(r"(This|These|That|Those|It|Its|They|Their|Them|Such|He|She|His|Her|"
                      r"Both|Another|Additionally|Also|However|Therefore|Thus)\b")


def eligible(c):
    """A declarative sentence the template can restate: 6-60 words, capitalized, ending in a
    period, no first or second person, not a list fragment or heading, no colon, and not opening
    with a pronoun or connective that would refer outside the restated sentence."""
    w = c.split()
    return (6 <= len(w) <= 60 and c[:1].isupper() and c.rstrip().endswith(".")
            and not _PERSON.search(c) and not c.lstrip().startswith(("-", "*"))
            and ":" not in c and not _ANAPHOR.match(c))


def clause(text):
    t = text.strip().rstrip(".").strip()
    return t[0].lower() + t[1:] if len(t) > 1 and not t[1].isupper() else t


def locate(resp, claims):
    """(start, end) of each claim in ``resp`` (in order, whitespace-insensitive), or None."""
    pos, out = 0, []
    for c in claims:
        m = re.compile(r"\s+".join(re.escape(w) for w in c.split())).search(resp, pos)
        if not m:
            return None
        out.append((m.start(), m.end()))
        pos = m.end()
    return out


def main() -> int:
    rng = random.Random(SEED)
    items, stats = [], {"answers": 0, "skipped_locate": 0}
    for qi, line in enumerate(open(RAW)):
        if not line.strip():
            continue
        r = json.loads(line)
        for system, a in sorted(r["answers"].items()):
            claims = a.get("claims") or []
            labels = [c.get("correctness") for c in claims]
            if not MIN_CLAIMS <= len(claims) <= MAX_CLAIMS:
                continue
            resp = AD._eqa_clean(a.get("answer_string") or "")
            cl = [AD._eqa_clean(c["claim_string"]).replace("\n\n", " ") for c in claims]
            fidx = [i for i, l in enumerate(labels) if l in AD.EQA_FALSE and eligible(cl[i])]
            tidx = [i for i, l in enumerate(labels) if l in AD.EQA_TRUE and eligible(cl[i])]
            if not fidx or len(tidx) < 2:
                continue
            if any(not c for c in cl):
                stats["skipped_locate"] += 1
                continue
            offs = locate(resp, cl)
            if offs is None:
                stats["skipped_locate"] += 1
                continue
            stats["answers"] += 1
            iid = f"eqa-{qi:04d}-{system}"
            f = rng.choice(fidx)
            t = rng.choice(tidx)
            ov_f = len(words(cl[t]) & words(cl[f]))
            rest = [i for i in tidx if i != t]
            t2 = min(rest, key=lambda i: (abs(len(words(cl[t]) & words(cl[i])) - ov_f), rng.random()))
            common = dict(question=r["question"], field=r["metadata"].get("field"), system=system,
                          labels=labels, orig_item=iid, premise_atom=f"a{t}")
            meta = {"question_index": qi, "annotator_id": r.get("annotator_id")}

            def make(kind, text, **extra):
                it = AD.item(f"{kind}-{iid}", text, cl, dataset="eqa-verdict", check=kind, group=iid,
                             meta=meta, **common, **extra)
                for at, lab in zip(it["atoms"], labels):
                    at["factual"] = lab in AD.EQA_TRUE
                return it

            items.append(make("orig", resp))
            for kind, concl in (("dfalse", f), ("dtrue", t2)):
                sent = f" That {clause(cl[concl])} follows from the fact that {clause(cl[t])}."
                pos = offs[concl][1]
                items.append(make(kind, resp[:pos] + sent + resp[pos:], conclusion_atom=f"a{concl}",
                                  word_overlap=len(words(cl[t]) & words(cl[concl]))))
    random.Random(SEED + 1).shuffle(items)
    AD.write(os.path.join(OUT, "items.jsonl"), items)
    n = [it["num_atoms"] for it in items if it["expected"]["check"] == "orig"]
    stats.update(items=len(items), claims_min=min(n), claims_max=max(n),
                 claims_median=sorted(n)[len(n) // 2])
    open(os.path.join(OUT, "README.md"), "w").write(
        "# data/ext/eqa-verdict\n\nCoherence paper, Option B part 2 (review 9, 2026-12-27; plan "
        "docs/arr2027/coherence/OPTION_B_PLAN.md). ExpertQA answers (Malaviya et al., NAACL 2024; "
        "MIT licence; raw file under data/ext/expertqa/raw) with expert claim-level correctness "
        "labels, 4-20 claims, at least one labelled incorrect and two correct. Per answer: `orig`, "
        "`dfalse` (\"That <F> follows from the fact that <T>.\" after F's sentence, F incorrect, T "
        "correct) and `dtrue` (same premise, correct conclusion). Claims unchanged. Built by "
        f"`scripts/arr_optb_eqa_build.py` (seed {SEED}).\n\n{json.dumps(stats)}\n")
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
