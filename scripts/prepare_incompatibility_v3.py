"""Freeze scope-resolution development and new-item confirmation inputs locally."""

from collections import Counter
import hashlib
import json
import random

from run_incompatibility import ROOT, digest, load, save, shingles

SOURCE = ROOT / "results/incompatibility_v1_20261212"
V2 = ROOT / "results/incompatibility_v2_20261212"
OUT = ROOT / "results/incompatibility_v3_20261212"
SEED = 20261215
DEV_EXTRA = ["cdn-wiki_train_29438-orig", "cd-3488771855_1-b",
             "cp-c_c_glm0.25-3534-d1", "cd-3489738256_3-b"]


def prepare():
    data = {r["id"]: r for ds in ("chatprotect", "contradoc") for r in map(
        json.loads, (SOURCE / "data" / ds / "items.jsonl").read_text().splitlines())}
    prior_ids = {r["id"] for r in load(ROOT / "results/ext_contradiction_debug_20261212/pilot_manifest.json")["items"]}
    for path in (SOURCE / "manifest.json", V2 / "confirmation_v2/manifest.json"):
        prior_ids |= {r["id"] for r in load(path)["items"]}
    groups = {data[uid]["group"] for uid in prior_ids if uid in data and data[uid]["dataset"] == "contradoc"}
    earlier = [shingles(data[uid]["text"]) for uid in prior_ids if uid in data and data[uid]["dataset"] == "contradoc"]
    pools, near = {}, []
    for ds in ("chatprotect", "contradoc"):
        rows = [r for r in data.values() if r["dataset"] == ds and r["id"] not in prior_ids]
        if ds == "contradoc":
            rows = [r for r in rows if r["group"] not in groups]
            for r in rows:
                words = shingles(r["text"])
                if any(len(words & x) / max(1, len(words | x)) >= 0.6 for x in earlier):
                    near.append(r["id"])
            rows = [r for r in rows if r["id"] not in set(near)]
        pools[ds] = rows
    rng, confirmation = random.Random(SEED), []
    for ds, counts in (("chatprotect", {True: 30, False: 20}), ("contradoc", {True: 40, False: 40})):
        for label, count in counts.items():
            pool = sorted((r for r in pools[ds] if r["label"] == label), key=lambda r: r["id"])
            confirmation.extend(rng.sample(pool, count))
    development = []
    candidate_root = OUT / "development_candidates"
    (candidate_root / "records").mkdir(parents=True, exist_ok=True)
    source_paths = [p for p in (V2 / "confirmation_v2/records").glob("*.json") if not load(p).get("error")]
    source_paths += [V2 / "revisit_v2/records" / (uid + ".json") for uid in DEV_EXTRA]
    for path in source_paths:
        row = load(path)
        development.append(data[row["id"]])
        link = candidate_root / "records" / path.name
        if not link.exists():
            link.symlink_to(path)
    for name, rows in (("development_candidates", development), ("development_v3", development),
                       ("development_v3_repaired", development), ("confirmation_v2", confirmation),
                       ("confirmation_v3", confirmation), ("confirmation_v3_repaired", confirmation)):
        path = OUT / name
        path.mkdir(parents=True, exist_ok=True)
        manifest = {"seed": SEED, "selection": name, "extra_development_cases": DEV_EXTRA,
                    "interpretation": "Observed development cases; fixed v2 candidates" if name.startswith("development") else
                        "New unrun pairs on seen ChatProtect topics; new ContraDoc source groups; fixed v2 candidates for v3",
                    "excluded_prior_ids": sorted(prior_ids), "near_duplicates_excluded": sorted(near),
                    "items": [{"id": r["id"], "dataset": r["dataset"], "group": r["group"], "label": r["label"],
                               "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest(), "input_sha256": digest(r)}
                              for r in sorted(rows, key=lambda r: (r["dataset"], r["id"]))]}
        if (path / "manifest.json").exists() and load(path / "manifest.json") != manifest:
            raise ValueError("Selection is frozen")
        save(path / "manifest.json", manifest)
        if not (path / "data").exists():
            (path / "data").symlink_to(SOURCE / "data", target_is_directory=True)
        print(name, dict(Counter((r["dataset"], r["label"]) for r in rows)))
    save(OUT / "selection_summary.json", {"seed": SEED, "pools": {
        ds: dict(Counter(str(r["label"]) for r in rows)) for ds, rows in pools.items()}, "near_duplicates": len(near)})


if __name__ == "__main__":
    prepare()
