"""Audit of LoCoBench's ORDER ladders: paragraphs that refer to another paragraph.

ORDER permutes self-contained paragraphs. A paragraph that points back to another one ("Sky
position supplied the second constraint") reads oddly once the paragraphs are reordered. Such a
reference changes discourse coherence but no gold relation (no coupled relation crosses a
paragraph; see ``order_crossings`` in ``locobench_reference.py``).

Candidates were found with a broad regex (ordinals, "above", "earlier", "finally", "these two
...") over the first rung of every ORDER ladder and then read by hand. Kept: a phrase whose
antecedent is in another paragraph. Not kept: thresholds and dates ("above 45 percent"), antecedents
in the same paragraph ("the second of these" after a disjunction), and claims about the order of a
procedure ("the first branch point in such a workup"), which do not refer to the text.

The script checks that each listed phrase occurs in the listed paragraph and writes
``results/arr2027_slot3_test/order_audit.json``.

    .venv/bin/python scripts/locobench_order_audit.py
"""

from __future__ import annotations

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data", "locobench-slot3-test", "items.jsonl")
OUT = os.path.join(REPO, "results", "arr2027_slot3_test", "order_audit.json")

#: (family, paragraph index in the first rung, phrase, verdict, note)
AUDIT = [
    ("f036", 0, "belongs to the same toolkit", "back-reference",
     "'the same toolkit' is introduced in another paragraph"),
    ("f039", 1, "Sky position supplied the second constraint", "back-reference",
     "the first constraint is in another paragraph"),
    ("f082", 2, "The first of the rival accounts", "back-reference",
     "the rival accounts are listed in another paragraph"),
    ("f102", 1, "Dating is accordingly the first point", "back-reference",
     "'accordingly' draws on another paragraph"),
    ("f121", 1, "rather than who signed in", "borderline",
     "contrasts with the sign-in evidence of another paragraph"),
]


def main():
    items = [json.loads(line) for line in open(DATA) if line.strip()]
    first = {}
    for it in items:
        for lad in it["expected"]["ladders"]:
            if lad["type"] == "ORDER" and lad["rung_index"] == 0:
                first[it["expected"]["family_id"]] = it
    rows = []
    for fam, k, phrase, verdict, note in AUDIT:
        paras = [p for p in first[fam]["response"].split("\n\n") if p.strip()]
        assert phrase in paras[k], (fam, k, phrase)
        rows.append({"family_id": fam, "paragraph": k, "phrase": phrase, "verdict": verdict,
                     "note": note})
    out = {"order_families": len(first),
           "back_reference_families": sorted({r["family_id"] for r in rows
                                              if r["verdict"] == "back-reference"}),
           "borderline_families": sorted({r["family_id"] for r in rows
                                          if r["verdict"] == "borderline"}),
           "rows": rows}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"{len(out['back_reference_families'])} back-reference and "
          f"{len(out['borderline_families'])} borderline families of {len(first)}; wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
