"""Response-level NLI baseline for LoCoBench (paper Phase B).

Unlike the claim-list NLI baseline, which every rung of a family shares, this one reads the
response text: it splits the response into sentences and scores every ordered pair of distinct
sentences with an off-the-shelf NLI cross-encoder (cross-encoder/nli-deberta-v3-base, run
locally). Per response it writes

  ``score``     mean over ordered pairs of P(entailment) - P(contradiction)   (the table row);
  ``max_con``   minus the largest P(contradiction) over pairs                (a variant).

Higher = more coherent. Pair scores are cached by sentence text, so the rungs of a family,
which share most sentences, cost little beyond the first.

    .venv/bin/python scripts/locobench_response_nli.py
"""

from __future__ import annotations

import itertools
import json
import os
import re
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data", "locobench-slot3-test", "items.jsonl")
OUT_DIR = os.path.join(REPO, "results", "arr2027_slot3_test", "nli_response")
MODEL = "cross-encoder/nli-deberta-v3-base"
BATCH = 64


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(dev).eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    ci, ei = lab["contradiction"], lab["entailment"]

    items = [json.loads(l) for l in open(DATA) if l.strip()]
    sents = {it["id"]: sentences(it["response"]) for it in items}
    pairs = sorted({(a, b) for ss in sents.values() for a, b in itertools.permutations(ss, 2)})
    print(f"{len(items)} responses, {len(pairs)} distinct ordered sentence pairs on {dev}",
          flush=True)

    probs = {}
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(pairs), BATCH):
            chunk = pairs[k:k + BATCH]
            enc = tok([a for a, _ in chunk], [b for _, b in chunk], padding=True,
                      truncation=True, max_length=256, return_tensors="pt").to(dev)
            p = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            for (a, b), row in zip(chunk, p):
                probs[(a, b)] = (float(row[ei]), float(row[ci]))
            if (k // BATCH) % 200 == 0:
                print(f"  {k + len(chunk)}/{len(pairs)} pairs, {time.time() - t0:.0f}s", flush=True)

    scores, variant = {}, {}
    for iid, ss in sents.items():
        ps = [probs[(a, b)] for a, b in itertools.permutations(ss, 2)]
        if not ps:
            continue
        e, c = np.array([x[0] for x in ps]), np.array([x[1] for x in ps])
        scores[iid] = float(np.mean(e - c))
        variant[iid] = float(-c.max())
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(scores, open(os.path.join(OUT_DIR, "scores.json"), "w"), indent=0)
    json.dump(variant, open(os.path.join(OUT_DIR, "scores_maxcon.json"), "w"), indent=0)
    json.dump({"model": MODEL, "device": dev, "pairs": len(pairs), "seconds": time.time() - t0,
               "score": "mean over ordered sentence pairs of P(entail) - P(contradict)",
               "variant": "minus the largest P(contradict)"},
              open(os.path.join(OUT_DIR, "meta.json"), "w"), indent=1)
    print(f"wrote {len(scores)} scores to {OUT_DIR} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
