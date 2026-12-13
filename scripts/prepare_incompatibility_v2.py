"""Freeze retrospective ablations and new-item confirmation before v2 calls.

ChatProtect has no topics untouched by previous experiments. Its new items are
unrun pairs on previously seen topics, not a topic-held-out test. ContraDoc uses
unrun source groups and excludes near duplicates of all previous experiment texts.
"""

from collections import Counter
import hashlib
import json
import random

from run_incompatibility import ROOT, digest, load, save, shingles

SOURCE = ROOT / "results/incompatibility_v1_20261212"
OUT = ROOT / "results/incompatibility_v2_20261212"
SEED = 20261214


def prepare():
    data = {r["id"]: r for ds in ("chatprotect", "contradoc") for r in map(
        json.loads, (SOURCE / "data" / ds / "items.jsonl").read_text().splitlines())}
    original = {r["id"]: r for r in load(SOURCE / "manifest.json")["items"]}
    pilot = load(ROOT / "results/ext_contradiction_debug_20261212/pilot_manifest.json")["items"]
    prior_ids = set(original) | {r["id"] for r in pilot}
    blocked_groups = {data[uid]["group"] for uid in prior_ids if uid in data and data[uid]["dataset"] == "contradoc"}
    prior_shingles = [shingles(data[uid]["text"]) for uid in prior_ids
                      if uid in data and data[uid]["dataset"] == "contradoc"]
    pools, near = {}, []
    for ds in ("chatprotect", "contradoc"):
        pool = [r for r in data.values() if r["dataset"] == ds and r["id"] not in prior_ids]
        if ds == "contradoc":
            pool = [r for r in pool if r["group"] not in blocked_groups]
            for r in pool:
                words = shingles(r["text"])
                if any(len(words & s) / max(1, len(words | s)) >= 0.6 for s in prior_shingles):
                    near.append(r["id"])
            pool = [r for r in pool if r["id"] not in set(near)]
        pools[ds] = pool
    rng, confirmation = random.Random(SEED), []
    for ds, counts in (("chatprotect", {True: 40, False: 20}), ("contradoc", {True: 50, False: 50})):
        for label, count in counts.items():
            pool = sorted((r for r in pools[ds] if r["label"] == label), key=lambda r: r["id"])
            confirmation.extend(rng.sample(pool, count))
    revisit = [data[uid] for uid in original if not load(SOURCE / "records" / (uid + ".json")).get("error")]
    for name, rows in (("revisit_fixed_candidates", revisit), ("revisit_v2", revisit),
                       ("confirmation_v1", confirmation), ("confirmation_v2", confirmation)):
        path = OUT / name
        path.mkdir(parents=True, exist_ok=True)
        manifest = {"seed": SEED, "selection": name,
                    "interpretation": "Retrospective development ablation" if name.startswith("revisit") else
                        "New unrun items; ContraDoc source groups held out; ChatProtect topics previously seen",
                    "excluded_prior_ids": sorted(prior_ids), "near_duplicates_excluded": sorted(near),
                    "items": [{"id": r["id"], "dataset": r["dataset"], "group": r["group"], "label": r["label"],
                               "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest(), "input_sha256": digest(r)}
                              for r in sorted(rows, key=lambda r: (r["dataset"], r["id"]))]}
        if (path / "manifest.json").exists() and load(path / "manifest.json") != manifest:
            raise ValueError("Frozen selection differs")
        save(path / "manifest.json", manifest)
        if not (path / "data").exists():
            (path / "data").symlink_to(SOURCE / "data", target_is_directory=True)
        print(name, dict(Counter((r["dataset"], r["label"]) for r in rows)))
    save(OUT / "selection_summary.json", {"seed": SEED, "pools": {
        ds: dict(Counter(str(r["label"]) for r in pool)) for ds, pool in pools.items()},
        "near_duplicate_count": len(near), "no_prompts_tuned_on_confirmation": True})


if __name__ == "__main__":
    prepare()
