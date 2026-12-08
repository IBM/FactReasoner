"""Add a fifth annotator to both human studies without touching annotators 1-4.

Annotators 1-4 of both studies started from the committed bundles, so nothing they received or
that the committed keys hold may change. Annotator 5 is therefore an **addendum**: their bundle is
assembled from the screens already in the committed bundles (verbatim), and their assignment goes
into a separate key addendum with its own hash. Neither the builders nor the keys are rebuilt.

Annotator 5 gets the same load as each of annotators 1-4: a stratified 3/4 of the items, dealt so
that annotator 5 overlaps as evenly as possible with each of annotators 1-4 (items are dropped
evenly over the triples of registered raters), plus everything every annotator sees (practice,
attention checks, and, in the coherence study, all of Block A0). How annotator 5's readings enter
the analyses is fixed in LoCoBench's deviation D8 and the coherence study's deviation 16:

* primary: each item is scored on its registered raters, as pre-registered; annotator 5's
  reading of an item is used only where the item has fewer valid readings from its registered,
  non-excluded raters than it was assigned (an exclusion or a missing screen);
* secondary: every rater, annotator 5 included (four raters on about 3/4 of the items).

Studies:

* ``locobench``: key ``docs/arr2027/locobench/study/locobench-study/key/key.json`` (checked
  against ``key.sha256``); writes ``bundles/annotator_5/`` and ``key/key_annotator5.json`` (+
  ``.sha256``). Task 1: 75 of the 100 fillers (stratified by role/kind and committee verdict) and
  the 4 attention fillers under new ids; Task 2: 18 of the 24 families (6 per type), sides
  re-randomized and balanced, and the 2 identical-pair checks under new ids.
* ``coherence``: key ``artifacts/coherence_study/key.json`` (checked against
  ``docs/arr2027/coherence/study/key.sha256``); writes ``bundles/annotator_5/``,
  ``artifacts/coherence_study/key_annotator5.json`` and
  ``docs/arr2027/coherence/study/key_annotator5.sha256``. Block A0: all 24; Block A: 96 of 128
  (stratified by type); Block B1: 36 of 48 (stratified by LCS quartile); Block B2: the 36 checks of
  12 of annotator 5's B1 answers that have checks. Task ids are the shared ones; the screen order
  is annotator 5's own (``Random(seed * 10 + 5)``, the builder's per-annotator rule).

The keys are read by code only; the script prints counts, overlaps and hashes, never key content.
Deterministic: re-running reproduces the same files, and an existing ``annotator_5`` bundle that
differs is never overwritten without ``--force``.

    .venv/bin/python scripts/study_annotator5.py [locobench] [coherence] [--force]
"""

from __future__ import annotations

import argparse
import copy
import filecmp
import hashlib
import itertools
import json
import os
import random
import shutil
import sys
import tempfile
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

NEW = 5
REGISTERED = (1, 2, 3, 4)
STATUS = "non-author"   # the coordinator's statement (2026-12-07): outside both projects
LB_DIR = os.path.join(REPO, "docs", "arr2027", "locobench", "study", "locobench-study")
LB_SEED = 20261120
COH_SEED = 20261129


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Selection: drop a share of the items evenly over strata and over triples of registered raters
# ---------------------------------------------------------------------------------------------
def quotas(sizes, n_drop, rng):
    """Largest-remainder allocation of n_drop over strata in proportion to their sizes."""
    tot = sum(sizes.values())
    q = {s: n * n_drop / tot for s, n in sizes.items()}
    out = {s: int(v) for s, v in q.items()}
    rest = sorted(q, key=lambda s: (-(q[s] - out[s]), rng.random()))
    for s in rest[:n_drop - sum(out.values())]:
        out[s] += 1
    return out


def drop_balanced(items, n_drop, rng, tries=3000):
    """items: [(id, stratum, raters)]. Returns the set of ids to drop: n_drop in all, allocated to
    strata in proportion, and spread so that annotator 5's overlap with each registered rater is
    as even as possible, overall and within strata (best of ``tries`` randomized greedy passes)."""
    by = defaultdict(list)
    for iid, s, who in items:
        by[s].append((iid, tuple(who)))
    best, bc = None, None
    for _ in range(tries):
        q = quotas({s: len(v) for s, v in by.items()}, n_drop, rng)
        dropped_by_triple = Counter()
        drop = set()
        strata = list(by)
        rng.shuffle(strata)
        for s in strata:
            pool = by[s][:]
            rng.shuffle(pool)
            for _k in range(q[s]):
                cand = [x for x in pool if x[0] not in drop]
                t = min({x[1] for x in cand}, key=lambda t: (dropped_by_triple[t], rng.random()))
                pick = next(x for x in cand if x[1] == t)
                drop.add(pick[0])
                dropped_by_triple[t] += 1
        kept = [(iid, s, tuple(who)) for iid, s, who in items if iid not in drop]
        ov = [sum(a in who for _i, _s, who in kept) for a in REGISTERED]
        cost = 4 * (max(ov) - min(ov))
        for s in by:
            o = [sum(a in who for _i, ss, who in kept if ss == s) for a in REGISTERED]
            cost += max(o) - min(o)
        if bc is None or cost < bc:
            best, bc = drop, cost
    return best


def overlaps(raters_of_kept):
    return {a: sum(a in who for who in raters_of_kept) for a in REGISTERED}


def write_bundle(src, files):
    """Write annotator 5's bundle: every file of ``src`` (annotator 1's bundle) that is not a task
    file, plus the task files given. Refuse to change an existing bundle unless forced."""
    tmp = tempfile.mkdtemp(prefix="annotator5_")
    for f in os.listdir(src):
        if f not in files and not f.startswith("."):
            shutil.copy2(os.path.join(src, f), tmp)
    for f, v in files.items():
        json.dump(v, open(os.path.join(tmp, f), "w"), indent=1)
    return tmp


def install(tmp, dst, force):
    if os.path.isdir(dst):
        cmp = filecmp.dircmp(tmp, dst, ignore=[".DS_Store"])
        same = not (cmp.left_only or cmp.right_only or cmp.diff_files or cmp.funny_files)
        if same:
            # filecmp's shallow check can miss same-size edits; compare bytes
            same = all(open(os.path.join(tmp, f), "rb").read() == open(os.path.join(dst, f), "rb").read()
                       for f in cmp.common_files)
        if same:
            shutil.rmtree(tmp)
            return "unchanged"
        if not force:
            raise SystemExit(f"{dst} exists and differs from the rebuilt bundle; "
                             "annotator 5 may have started (use --force only before that)")
        shutil.rmtree(dst)
    shutil.move(tmp, dst)
    return "written"


def snapshot(dirs):
    """{path: sha256} of every file under the given directories (to prove nothing else moved)."""
    out = {}
    for d in dirs:
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f != ".DS_Store":
                    p = os.path.join(root, f)
                    out[p] = sha256_file(p)
    return out


# ---------------------------------------------------------------------------------------------
# LoCoBench
# ---------------------------------------------------------------------------------------------
def locobench(force):
    import locobench_study_build as LB

    kp = os.path.join(LB_DIR, "key", "key.json")
    want = open(os.path.join(LB_DIR, "key", "key.sha256")).read().split()[0]
    if sha256_file(kp) != want:
        raise SystemExit("LoCoBench key does not match key.sha256")
    key = json.load(open(kp))
    bdir = os.path.join(LB_DIR, "bundles")
    B = {a: {n: json.load(open(os.path.join(bdir, f"annotator_{a}", f)))
             for n, f in (("task1", "task1_fillers.json"), ("task2", "task2_pairs.json"))}
         for a in REGISTERED}
    before = snapshot([os.path.join(bdir, f"annotator_{a}") for a in REGISTERED])
    rng = random.Random(f"{LB_SEED}:annotator-{NEW}")

    # ---- Task 1: the study fillers, with the registered raters read off the bundles
    raters = defaultdict(list)
    screen = {}
    for a in REGISTERED:
        for t in B[a]["task1"]:
            tid = t["data"]["task_id"]
            if not key["task1"][tid]["check"]:
                raters[tid].append(a)
                screen.setdefault(tid, t)
                assert screen[tid] == t, tid  # the same screen for every rater
    assert all(len(v) == 3 for v in raters.values()) and len(raters) == 100, Counter(map(len, raters.values()))
    t1_items = [(tid, (key["task1"][tid]["role"], key["task1"][tid]["kind"],
                       key["task1"][tid]["committee_admitted"]), raters[tid]) for tid in sorted(raters)]
    drop1 = drop_balanced(t1_items, 25, rng)
    keep1 = [tid for tid, _s, _w in t1_items if tid not in drop1]

    # ---- Task 2: families, with their registered raters and every rater's screens
    fam_raters = defaultdict(set)
    fam_type = {}
    fam_screens = defaultdict(dict)   # family -> rater -> [(screen, key record)]
    for a in REGISTERED:
        for t in B[a]["task2"]:
            k = key["task2"][t["data"]["task_id"]]
            if k["check"]:
                continue
            assert k["annotator"] == a
            fam_raters[k["family_id"]].add(a)
            fam_screens[k["family_id"]].setdefault(a, []).append((t, k))
    # a family's type is that of its primary ladder (its CONTROL ladder comes with it)
    for fid in fam_raters:
        prim = {k["type"] for _t, k in fam_screens[fid][min(fam_raters[fid])] if k["type"] != "CONTROL"}
        assert len(prim) == 1, (fid, prim)
        fam_type[fid] = prim.pop()
    assert len(fam_raters) == 24 and all(len(v) == 3 for v in fam_raters.values())
    t2_items = [(fid, fam_type[fid], sorted(fam_raters[fid])) for fid in sorted(fam_raters)]
    drop2 = drop_balanced(t2_items, 6, rng)
    keep2 = [fid for fid, _s, _w in t2_items if fid not in drop2]

    # ---- new task ids for annotator 5's own screens (checks, Task 2 pairs), never reused
    used = {int(t.split("-")[1]) for blk in ("task1", "task2", "practice") for t in key[blk]}
    fresh = iter(x for x in rng.sample(range(10000, 99999), 600) if x not in used)
    add = {"seed": f"{LB_SEED}:annotator-{NEW}", "base_key_sha256": want, "annotators": [NEW],
           "annotator_status": {str(NEW): STATUS}, "task1": {}, "task2": {},
           "task1_study_items": keep1, "task2_families": keep2, "assignment": {}}

    t1 = [copy.deepcopy(screen[tid]) for tid in keep1]
    rng.shuffle(t1)
    checks1 = [t for t in B[1]["task1"] if key["task1"][t["data"]["task_id"]]["check"]]
    for t in checks1:
        nid = f"F-{next(fresh)}"
        add["task1"][nid] = dict(copy.deepcopy(key["task1"][t["data"]["task_id"]]))
        t1.insert(rng.randrange(5, len(t1)), {"data": dict(t["data"], task_id=nid)})

    side = 0
    blocks = []
    for fid in keep2:
        a0 = min(fam_raters[fid])
        prs = []
        for t, k in fam_screens[fid][a0]:
            d = t["data"]
            lo_is_a = k["a_is_rung"] == k["rungs"][0]
            html = (d["a_html"], d["b_html"]) if lo_is_a else (d["b_html"], d["a_html"])
            prs.append((k, d, html))
        prs.sort(key=lambda x: (x[0]["ladder"], tuple(x[0]["rungs"])))
        rng.shuffle(prs)
        block = []
        for k, d, html in prs:
            swap = side % 2 == 1   # alternate sides: exactly balanced, as for annotators 1-4
            side += 1
            lo, hi = (1, 0) if swap else (0, 1)
            nid = f"P-{next(fresh)}"
            rec = {kk: v for kk, v in k.items() if kk not in ("annotator", "a_is_rung", "b_is_rung")}
            rec.update(annotator=NEW, a_is_rung=k["rungs"][lo], b_is_rung=k["rungs"][hi], check=False)
            add["task2"][nid] = rec
            block.append({"data": {"task_id": nid, "question": d["question"],
                                   "facts_html": d["facts_html"], "a_html": html[lo],
                                   "b_html": html[hi]}})
        blocks.append(block)
    rng.shuffle(blocks)
    checks2 = [t for t in B[1]["task2"] if key["task2"][t["data"]["task_id"]]["check"]]
    for t in checks2:
        nid = f"P-{next(fresh)}"
        add["task2"][nid] = dict(copy.deepcopy(key["task2"][t["data"]["task_id"]]), annotator=NEW)
        blocks.insert(rng.randrange(1, len(blocks)), [{"data": dict(t["data"], task_id=nid)}])
    t2 = [x for blk in blocks for x in blk]
    add["assignment"][str(NEW)] = {"task1": len(t1), "task2": len(t2)}

    # ---- write and check
    files = {"task1_fillers.json": t1, "task2_pairs.json": t2}
    tmp = write_bundle(os.path.join(bdir, "annotator_1"), files)
    LB.check_no_leak(tmp)
    status = install(tmp, os.path.join(bdir, f"annotator_{NEW}"), force)
    ap = os.path.join(LB_DIR, "key", f"key_annotator{NEW}.json")
    json.dump(add, open(ap, "w"), indent=1, sort_keys=True)
    digest = sha256_file(ap)
    open(os.path.join(LB_DIR, "key", f"key_annotator{NEW}.sha256"), "w").write(
        f"{digest}  key_annotator{NEW}.json\n")
    assert snapshot([os.path.join(bdir, f"annotator_{a}") for a in REGISTERED]) == before
    assert sha256_file(kp) == want

    sides = Counter(r["a_is_rung"] == max(r["rungs"]) for r in add["task2"].values() if not r["check"])
    print(f"LoCoBench annotator {NEW}: bundle {status}")
    print(f"  task 1: {len(keep1)} study fillers ({sum(key['task1'][t]['committee_admitted'] for t in keep1)} "
          f"admitted) + {len(checks1)} checks = {len(t1)} screens; overlap with 1-4 "
          f"{overlaps([raters[t] for t in keep1])}")
    print(f"  task 2: {len(keep2)} families {dict(Counter(fam_type[f] for f in keep2))}, "
          f"{len(t2) - len(checks2)} pairs + {len(checks2)} checks = {len(t2)} screens; family overlap "
          f"{overlaps([fam_raters[f] for f in keep2])}; higher rung on side A in {sides[True]} of "
          f"{sum(sides.values())}")
    print(f"  per-combination fillers kept: "
          f"{dict(sorted(Counter(key['task1'][t]['role'] + '/' + key['task1'][t]['kind'] for t in keep1).items()))}")
    print(f"  key addendum sha256 {digest}; base key unchanged ({want[:12]}...); bundles 1-4 unchanged")


# ---------------------------------------------------------------------------------------------
# Coherence
# ---------------------------------------------------------------------------------------------
def coherence(force):
    import coherence_study_build as CB

    kp = os.path.join(CB.KEY_DIR, "key.json")
    key = json.load(open(kp))
    want = open(os.path.join(CB.OUT, "key.sha256")).read().split()[0]
    if CB.canonical_digest(key) != want:
        raise SystemExit("coherence key does not match key.sha256")
    raw_before = sha256_file(kp)
    bdir = os.path.join(CB.OUT, "bundles")
    before = snapshot([os.path.join(bdir, f"annotator_{a}") for a in REGISTERED])
    assert key["annotators"] == list(REGISTERED), key["annotators"]
    rng = random.Random(f"{COH_SEED}:annotator-{NEW}")
    # every screen, by task id, from the registered raters' bundles (identical across raters)
    screens = {}
    for a in REGISTERED:
        for f in CB.EXPORT:
            for t in json.load(open(os.path.join(bdir, f"annotator_{a}", f))):
                tid = t["data"]["task_id"]
                assert screens.setdefault(tid, t) == t, tid

    # Block A: 96 of 128, stratified by type, even over the triples
    a_items = [(tid, r["type"], r["annotators"]) for tid, r in sorted(key["blockA"].items())]
    dropA = drop_balanced(a_items, 32, rng)
    keepA = [tid for tid, _s, _w in a_items if tid not in dropA]
    # Block B1: 36 of 48, stratified by LCS quartile, even over the triples
    b_items = [(tid, r["lcs_quartile"], r["annotators"]) for tid, r in sorted(key["blockB1"].items())]
    dropB = drop_balanced(b_items, 12, rng)
    keepB = [tid for tid, _s, _w in b_items if tid not in dropB]
    # Block B2: 12 of annotator 5's B1 answers that have relation checks (3 checks each)
    with_checks = [(tid, key["blockB1"][tid]["lcs_quartile"], key["blockB1"][tid]["b2_annotators"])
                   for tid in keepB if key["blockB1"][tid]["relation_checks"]]
    n_b2 = 12
    dropK = drop_balanced(with_checks, len(with_checks) - n_b2, rng)
    keepB2_answers = {tid for tid, _s, _w in with_checks if tid not in dropK}
    keepK = sorted(k for k, r in key["blockB2"].items() if r["rating_task"] in keepB2_answers)
    keepA0 = sorted(key["blockA0"])

    # per-annotator order, the builder's rule for annotator a: Random(seed * 10 + a), shuffling
    # A0, then A, then B1 (each in task-id order before the shuffle); B2 follows the B1 order
    ar = random.Random(COH_SEED * 10 + NEW)
    files = {f: [] for f in CB.EXPORT}
    files["blockA0_pairs.json"] = [screens[t] for t in keepA0]
    files["blockA_pairs.json"] = [screens[t] for t in keepA]
    files["blockB1_ratings.json"] = [screens[t] for t in keepB]
    ar.shuffle(files["blockA0_pairs.json"])
    ar.shuffle(files["blockA_pairs.json"])
    ar.shuffle(files["blockB1_ratings.json"])
    rank_ = {t["data"]["task_id"]: i for i, t in enumerate(files["blockB1_ratings.json"])}
    files["blockB2_relations.json"] = sorted(
        (screens[k] for k in keepK),
        key=lambda t: (rank_[key["blockB2"][t["data"]["task_id"]]["rating_task"]], t["data"]["task_id"]))
    add = {"seed": f"{COH_SEED}:annotator-{NEW}", "base_key_digest": want, "annotators": [NEW],
           "annotator_status": {str(NEW): STATUS},
           "items": {"blockA0": keepA0, "blockA": keepA, "blockB1": keepB, "blockB2": keepK},
           "assignment": {str(NEW): {f: [t["data"]["task_id"] for t in v] for f, v in files.items()}}}

    tmp = write_bundle(os.path.join(bdir, "annotator_1"), files)
    CB.check_no_leak(tmp)
    CB.check_labels(tmp, CB.exclusive_pairs(CB.TEST, CB.DEV))
    status = install(tmp, os.path.join(bdir, f"annotator_{NEW}"), force)
    ap = os.path.join(CB.KEY_DIR, f"key_annotator{NEW}.json")
    json.dump(add, open(ap, "w"), indent=1, sort_keys=True)
    digest = CB.canonical_digest(add)
    open(os.path.join(CB.OUT, f"key_annotator{NEW}.sha256"), "w").write(
        f"{digest}  artifacts/coherence_study/key_annotator{NEW}.json (canonical: json.dumps(addendum "
        "without annotator_status, sort_keys=True, indent=1))\n")
    assert snapshot([os.path.join(bdir, f"annotator_{a}") for a in REGISTERED]) == before
    assert sha256_file(kp) == raw_before

    print(f"Coherence annotator {NEW}: bundle {status}")
    print(f"  block A0: {len(keepA0)} (all); block A: {len(keepA)} "
          f"{dict(sorted(Counter(key['blockA'][t]['type'] for t in keepA).items()))}; overlap with 1-4 "
          f"{overlaps([key['blockA'][t]['annotators'] for t in keepA])}")
    print(f"  block B1: {len(keepB)} answers, by quartile "
          f"{dict(sorted(Counter(key['blockB1'][t]['lcs_quartile'] for t in keepB).items()))}; overlap "
          f"{overlaps([key['blockB1'][t]['annotators'] for t in keepB])}")
    print(f"  block B2: {len(keepK)} checks on {len(keepB2_answers)} answers "
          f"(of {len(with_checks)} of annotator {NEW}'s answers with checks); overlap with the "
          f"registered checkers {overlaps([key['blockB2'][k]['annotators'] for k in keepK])}")
    print(f"  key addendum digest {digest}; base key unchanged; bundles 1-4 unchanged")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("studies", nargs="*", default=["locobench", "coherence"],
                    choices=["locobench", "coherence"])
    ap.add_argument("--force", action="store_true",
                    help="replace an existing, different annotator_5 bundle (only before they start)")
    args = ap.parse_args()
    for s in args.studies:
        {"locobench": locobench, "coherence": coherence}[s](args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
