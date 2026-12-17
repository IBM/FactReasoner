"""Release statistics for the LoCoBench dataset paper (docs/arr2027/locobench).

Reads the slot3 test split (families.json, items.jsonl, attempts.jsonl, spend.jsonl) and the
development split, and writes LaTeX macros (prefix ``\\lb``) and a JSON file the figure script
reads. Every number in the paper's data sections comes from here.

    .venv/bin/python scripts/locobench_paper_stats.py \\
        --macros docs/arr2027/locobench/numbers_lb.tex --json docs/arr2027/locobench/stats.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics as st

TEST = "data/locobench-slot3-test"
DEV = "data/locobench-slot3-pilot"
EVAL = "results/arr2027_slot3_test/eval.json"
TYPES = ("CONFLICT", "CHAIN", "SIGN", "ORDER", "CONTROL")
PRIMARY = ("CONFLICT", "CHAIN", "SIGN", "ORDER")


def load(d):
    fams = json.load(open(os.path.join(d, "families.json")))["families"]
    items = [json.loads(l) for l in open(os.path.join(d, "items.jsonl")) if l.strip()]
    return fams, items


def gates(d):
    """Per-gate pass rates over every evaluation of every attempt (retries included)."""
    recs = [json.loads(l) for l in open(os.path.join(d, "attempts.jsonl")) if l.strip()]
    gate = collections.defaultdict(lambda: [0, 0])
    sv5 = collections.defaultdict(lambda: [0, 0])
    calls = collections.Counter()
    for r in recs:
        calls.update(r.get("calls", {}))
        for e in r.get("events", []):
            g = gate[e["gate"]]
            g[0] += bool(e["passed"])
            g[1] += 1
            if e["gate"] == "SV5" and e.get("attempt") == 0:
                rr = sv5[f"{e.get('role')}/{e.get('kind')}"]
                rr[0] += bool(e["passed"])
                rr[1] += 1
    fams = collections.OrderedDict()
    for r in recs:
        fams.setdefault(r["family_id"], []).append(r)
    first = sum(rs[0]["outcome"] == "admitted" for rs in fams.values())
    stages = collections.Counter(r.get("stage") for r in recs if r["outcome"] != "admitted")
    why = collections.Counter()
    for r in recs:
        if r["outcome"] == "admitted":
            continue
        reason = r.get("reason") or ""
        key = ("VThreeSpans" if reason.startswith("V3.spans") else
               "VThreeScores" if reason.startswith("V3.scores") else
               "VFour" if reason.startswith("V4") else
               "ContentFilter" if reason.startswith("P2") else
               "SFour" if reason.startswith("S4") else
               "SVFive" if reason.startswith("SV5") else "Other")
        why[key] += 1
    return {"n_attempts": len(recs), "n_families_attempted": len(fams), "first_try": first,
            "gate": {k: tuple(v) for k, v in gate.items()},
            "sv5_first": {k: tuple(v) for k, v in sv5.items()},
            "calls": dict(calls), "rejected_by_stage": dict(stages), "rejected_why": dict(why),
            "admitted_attempts": sum(r["outcome"] == "admitted" for r in recs)}


STOP = set("the a an of in to and or was were is are be by for on at with that this as from its it "
           "their his her which has had have than not no".split())
#: Filler talk about the two claims' joint truth (meta-talk the filler checks do not catch).
META = r"\b(cannot both|can not both|both cannot|cannot (?:all |both )?(?:be true|hold|stand)|" \
       r"cannot be squared|cannot be reconciled|irreconcilable|not both|incompatible with)\b"


def _fleiss(rows):
    n = len(rows[0])
    pj = collections.Counter()
    P = []
    for r in rows:
        c = collections.Counter(r)
        pj.update(c)
        P.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
    tot = len(rows) * n
    pe = sum((v / tot) ** 2 for v in pj.values())
    return (st.mean(P) - pe) / (1 - pe)


def audit(d, fams, items, G):
    """Committee agreement, filler content, duplicates, verifiability (LoCoBench review fixes)."""
    import re
    S = json.load(open(os.path.join(d, "state.json")))["families"]
    keep = {f["family_id"] for f in fams}
    sv1, sv5 = [], []
    acc, accn = collections.Counter(), collections.Counter()
    for fid, f in S.items():
        if fid not in keep:
            continue
        for r in f["artifacts"]["sv1"]["readings"]:
            if len(r["labels"]) == 3 and None not in r["labels"]:
                sv1.append(r["labels"])
        for x in f["artifacts"]["filler_log"]:
            if len(x["readings"]) != 3:
                continue
            sv5.append([str(r.get("link")) for r in x["readings"]])
            for r in x["readings"]:
                acc[r["rater"]] += bool(r.get("link_ok")) and bool(r.get("status_ok"))
                accn[r["rater"]] += 1
    first = [sum(v[0] for v in G["sv5_first"].values()), sum(v[1] for v in G["sv5_first"].values())]
    # Unique gold relations with a coupling: one per (family, source claim, target claim, sense).
    uniq = set()
    for it in items:
        A = {a["id"]: a["text"] for a in it["atoms"]}
        for r in it["relations"]:
            if r["level1_coupling"] != "none":
                uniq.add((it["expected"]["family_id"], A[r["source_id"]], A[r["target_id"]],
                          r["level2_sense"]))
    # Novel content words of each used filler (not in its two claims), and conflict meta-talk.
    used = {(it["expected"]["family_id"], s, k) for it in items
            for s, k in it["expected"]["assignment"].items()}
    toks = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP}  # noqa
    novel = collections.defaultdict(list)
    meta = [0, 0]
    for fid, f in S.items():
        if fid not in keep:
            continue
        art = f["artifacts"]
        P = {a["pos"]: a["text"] for a in art["plan"]["atoms"]}
        for sl in art["plan"]["slots"]:
            ends = toks(P[sl["source_pos"]]) | toks(P[sl["target_pos"]])
            for kind, txt in art["fillers"][sl["id"]].items():
                if (fid, sl["id"], kind) not in used:
                    continue
                novel[f"{sl['role']}/{kind}"].append(len(toks(txt) - ends))
                if sl["role"] == "conflict_tt" and kind == "conflict":
                    meta[0] += bool(re.search(META, txt, re.I))
                    meta[1] += 1
    q = collections.defaultdict(set)
    for it in items:
        q[it["meta"]["framing"].strip()].add(it["expected"]["family_id"])
    dups = [v for v in q.values() if len(v) > 1]
    verif = {}
    for it in items:
        for a in it["atoms"]:
            verif[(it["expected"]["family_id"], a["text"])] = a.get("verifiable")
    stip_fam = collections.Counter(f for (f, _t), v in verif.items() if v == "stipulated")
    n_claims_fam = collections.Counter(f for (f, _t) in verif)
    squared = sum("cannot be squared" in it["response"] for it in items)
    stance = collections.Counter((a["factual"], a["stance"]) for it in items for a in it["atoms"])
    return {
        "kappa_rel": _fleiss(sv1), "kappa_fill": _fleiss(sv5), "n_sv1": len(sv1),
        "n_sv5": len(sv5),
        "acc": {r: acc[r] / accn[r] for r in acc},
        "first_read": first,
        "unique_relations": len(uniq),
        # Families that kept only their CONTROL ladder were replaced from fresh questions; their
        # records are kept under rejected/ (and rejected/superseded/).
        "replaced": sum(p.endswith(".lost-primary.json")
                        for _r, _d, fs in os.walk(os.path.join(d, "rejected")) for p in fs),
        "novel_median": {k: st.median(v) for k, v in novel.items()},
        "meta_conflict": meta,
        "dup_groups": len(dups), "dup_families": sum(len(v) for v in dups),
        "squared": [squared, len(items)],
        "claims": len(verif), "stipulated": sum(v == "stipulated" for v in verif.values()),
        "stip_families": len(stip_fam),
        "stip_half_families": sum(stip_fam[f] >= n_claims_fam[f] / 2 for f in stip_fam),
        "asserted_false": stance[(False, "asserted")],
        "retracted": stance[(False, "retracted")],
        "true_not_asserted": sum(v for (f, st_), v in stance.items()
                                 if f and st_ in ("denied", "retracted")),
    }


def spend(d):
    p = os.path.join(d, "spend.jsonl")
    rows = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
    vals = [r["key_spend"] for r in rows if r.get("key_spend") is not None]
    return vals[-1] - vals[0] if len(vals) >= 2 else None


def release(fams, items):
    by_id = {i["id"]: i for i in items}
    lad = [l for f in fams for l in f["ladders"]]
    out = {"n_families": len(fams), "n_ladders": len(lad), "n_items": len(items),
           "ladders_by_type": {t: sum(l["type"] == t for l in lad) for t in TYPES}}
    out["topics"] = len({f["canonical_topic"] for f in fams})
    dom = collections.Counter(f["domain"] for f in fams)
    out["domains"] = dict(dom)
    out["domain_x_type"] = {d: {t: sum(f["domain"] == d and f["primary"] == t for f in fams)
                                for t in PRIMARY} for d in sorted(dom)}
    out["topic_families"] = dict(collections.Counter(f["canonical_topic"] for f in fams))
    out["rare_senses"] = dict(collections.Counter(s for f in fams for s in f["rare_senses"]))
    words = [i["meta"]["word_count"] for i in items]
    claims = [i["num_atoms"] for i in items]
    false = [sum(not a["factual"] for a in i["atoms"]) for i in items]
    rels = [len(i["relations"]) for i in items]
    factor = [sum(r["level1_coupling"] != "none" for r in i["relations"]) for i in items]
    nonrel = [len(i["non_relations"]) for i in items]
    out["dist"] = {"words": words, "claims": claims, "false": false, "relations": rels,
                   "factor_relations": factor, "non_relations": nonrel}
    out["summary"] = {k: {"min": min(v), "max": max(v), "mean": st.mean(v),
                          "median": st.median(v)} for k, v in out["dist"].items()}
    C = collections.Counter
    allr = [r for i in items for r in i["relations"]]
    out["relations"] = {
        "total": len(allr),
        "sense": dict(C(r["level2_sense"] for r in allr)),
        "coupling": dict(C(r["level1_coupling"] for r in allr)),
        "band": dict(C(r["intended_strength_band"] for r in allr)),
        "sign_verdict": dict(C(r["sign_verdict"] for r in allr)),
        "sign_assertion": dict(C(r["sign_assertion"] for r in allr)),
        "slot": sum(r["provenance"]["source"] == "slot" for r in allr),
        "plan": sum(r["provenance"]["source"] == "plan" for r in allr),
    }
    # Relations per FAMILY template (the base splice's plan relations), not per response.
    out["stance_denied"] = sum(a["stance"] == "denied" for i in items for a in i["atoms"])
    out["n_atoms_total"] = sum(claims)
    corr = [c for f in fams for c in f.get("gold_corrections", [])]
    out["gold_corrections"] = {"total": len(corr),
                               "by_action": dict(C(c["action"] for c in corr)),
                               "families": sum(bool(f.get("gold_corrections")) for f in fams)}
    out["missing_control"] = sum(not any(l["type"] == "CONTROL" for l in f["ladders"])
                                 for f in fams)
    # Response count: 3 rungs per ladder, minus the rung a family's two ladders share
    # (the primary's rung 1 is the CONTROL ladder's rung 0).
    slots = sum(len(l["item_ids"]) for l in lad)
    member = collections.Counter(i for l in lad for i in l["item_ids"])
    shared = sum(n == 2 for n in member.values())
    assert set(member.values()) <= {1, 2} and len(member) == len(items) == slots - shared
    assert shared == out["n_families"] - out["missing_control"]
    out["rung_slots"], out["shared_rungs"] = slots, shared
    # Gold LCS per rung, per ladder (stored by the generator's exact ladder check).
    out["gold_lcs"] = {t: [l["gold"]["lcs"] for l in lad if l["type"] == t] for t in TYPES}
    out["gold_lambda"] = {t: [l["gold"]["lambda"] for l in lad if l["type"] == t] for t in TYPES}
    # Gold LCS gain of each adjacent step of an increasing ladder (the gate's margin is in Lambda).
    out["gold_lcs_steps"] = [g[k + 1] - g[k] for t in ("CONFLICT", "CHAIN", "SIGN")
                             for g in out["gold_lcs"][t] for k in range(2)]
    assert all(i in by_id for l in lad for i in l["item_ids"])
    return out


def fillers(d, fams):
    """Admitted filler lengths (words) and the stored committee readings, incl. rejected ones."""
    st_ = json.load(open(os.path.join(d, "state.json")))["families"]
    keep = {f["family_id"] for f in fams}
    words, logged, rejected = [], 0, 0
    for fid, f in st_.items():
        if fid not in keep:
            continue
        art = f.get("artifacts", {})
        for slot in (art.get("fillers") or {}).values():
            words += [len(t.split()) for t in slot.values()]
        for x in art.get("filler_log", []):
            logged += 1
            rejected += not x["passed"]
    return {"words": words, "logged": logged, "rejected": rejected}


def write_macros(path, R, G, Dv, spent, F=None, AU=None):
    L = ["% Generated by scripts/locobench_paper_stats.py -- do not edit by hand."]

    words = "Zero One Two Three Four Five Six Seven Eight Nine".split()

    def m(name, val):
        # LaTeX command names cannot contain digits: P1 -> POne, SV5 -> SVFive.
        name = "".join(words[int(c)] if c.isdigit() else c for c in name)
        L.append(f"\\newcommand{{\\lb{name}}}{{{val}}}")

    def num(x):
        return f"{x:,}".replace(",", "{,}")

    m("Families", R["n_families"])
    m("Ladders", R["n_ladders"])
    m("Items", num(R["n_items"]))
    for t, k in R["ladders_by_type"].items():
        m(f"N{t.title()}", k)
    m("Topics", R["topics"])
    steps = R["gold_lcs_steps"]
    assert min(steps) > 0
    m("GoldStepMin", f"{min(steps):.3f}")
    m("GoldStepMedian", f"{st.median(steps):.3f}")
    m("Domains", len(R["domains"]))
    # Exhaustive alternatives whose false member was relabelled (coherence paper, seventh review).
    ap = os.path.join(TEST, "alt_relabel.json")
    if os.path.exists(ap):
        alt = json.load(open(ap))["families"]
        how = collections.Counter(v["how"] for v in alt.values())
        m("AltPairs", len(alt))
        m("AltUnanimous", how.get("unanimous", 0))
        m("AltAgreed", how.get("agreed", 0))
        m("AltManual", how.get("manual", 0))
    s = R["summary"]
    for k, tag in (("words", "Words"), ("claims", "Claims"), ("false", "False"),
                   ("relations", "Rels"), ("factor_relations", "FactorRels"),
                   ("non_relations", "NonRels")):
        m(f"{tag}Min", s[k]["min"])
        m(f"{tag}Max", s[k]["max"])
        m(f"{tag}Mean", f"{s[k]['mean']:.1f}")
        m(f"{tag}Median", f"{s[k]['median']:g}")
    r = R["relations"]
    m("RelTotal", num(r["total"]))
    m("RelFactor", num(r["total"] - r["coupling"].get("none", 0)))
    m("RelNone", num(r["coupling"].get("none", 0)))
    m("RelSlot", num(r["slot"]))
    m("RelPlan", num(r["plan"]))
    for k, tag in (("support", "Sup"), ("conflict", "Con")):
        m(f"RelVerdict{tag}", num(r["sign_verdict"].get(k, 0)))
        m(f"RelAssert{tag}", num(r["sign_assertion"].get(k, 0)))
    for sense, n in r["sense"].items():
        m("Sense" + sense.replace("-", ""), num(n))
    for c, n in r["coupling"].items():
        m("Coup" + c.replace("_", "").title(), num(n))
    for b, n in r["band"].items():
        m("Band" + b.title(), num(n))
    m("AtomsTotal", num(R["n_atoms_total"]))
    m("Denied", R["stance_denied"])
    m("GoldCorr", R["gold_corrections"]["total"])
    m("GoldCorrFamilies", R["gold_corrections"]["families"])
    for a, n in R["gold_corrections"]["by_action"].items():
        m("GoldCorr" + a.title(), n)
    m("MissingControl", R["missing_control"])
    m("FullFamilies", R["n_families"] - R["missing_control"])
    m("FullFamilyItems", num(5 * (R["n_families"] - R["missing_control"])))
    m("PrimaryOnlyItems", 3 * R["missing_control"])
    m("RungSlots", num(R["rung_slots"]))
    m("SharedRungs", R["shared_rungs"])
    for sense, n in R["rare_senses"].items():
        m("Rare" + sense.replace("-", ""), n)
    # Generation record.
    m("Attempts", G["n_attempts"])
    m("FirstTry", G["first_try"])
    calls = G["calls"]
    m("AttemptsAdmitted", G["admitted_attempts"])
    m("AttemptsRejected", G["n_attempts"] - G["admitted_attempts"])
    for k, v in G["rejected_by_stage"].items():
        m("RejStage" + k.title(), v)
    for k, v in G["rejected_why"].items():
        m("Rej" + k, v)
    m("Calls", num(sum(calls.values())))
    for k, v in calls.items():
        m("Calls" + k.split("@")[0], num(v))
    n_adm_lad = sum(R["ladders_by_type"].values())
    m("CallsPerLadder", f"{sum(calls.values()) / n_adm_lad:.1f}")
    for g, (ok, n) in G["gate"].items():
        tag = g.replace(".", "").replace("@", "").replace("_", "").replace("ladder", "Lad")
        tag = "".join(p[:1].upper() + p[1:] for p in tag.split())
        m(f"Gate{tag}", f"{ok}/{n}")
        m(f"Gate{tag}Pct", f"{100 * ok / n:.0f}")
    for k, (ok, n) in G["sv5_first"].items():
        role, kind = k.split("/")
        tag = role.replace("_", "").title() + kind.title()
        m(f"Read{tag}", f"{ok}/{n}")
        m(f"Read{tag}Pct", f"{100 * ok / n:.0f}")
    if spent is not None:
        m("Spend", f"{spent:,.0f}")
    if F:
        m("FillerWordsMedian", f"{st.median(F['words']):g}")
        m("FillerWordsMax", max(F["words"]))
        m("FillersAdmitted", num(len(F["words"])))
        m("FillerReadingsLogged", num(F["logged"]))
        m("FillerReadingsRejected", F["rejected"])
    # Development split.
    m("DevFamilies", Dv["n_families"])
    m("DevLadders", Dv["n_ladders"])
    m("DevItems", Dv["n_items"])
    if AU:
        pct = lambda a, b: f"{100 * a / b:.0f}"  # noqa: E731
        m("KappaRel", f"{AU['kappa_rel']:.2f}")
        m("KappaFill", f"{AU['kappa_fill']:.2f}")
        for rater, tag in (("gpt-6.1-sol", "Gpt"), ("gemini-3.1-pro", "Gemini"),
                           ("claude-opus-5-5", "Opus")):
            m(f"Acc{tag}", f"{AU['acc'][rater]:.2f}")
        m("FirstReadPct", pct(*AU["first_read"]))
        m("FirstReadN", num(AU["first_read"][1]))
        m("UniqueRels", num(AU["unique_relations"]))
        m("ReplacedFamilies", AU["replaced"])
        nm = AU["novel_median"]
        fmt_med = lambda x: f"{x:g}"  # noqa: E731
        m("NovelConflict", fmt_med(nm["conflict_tt/conflict"]))
        # Filler kinds are named by their sign at the verdict world: on a SIGN slot (true -> false)
        # the "support" filler refutes the falsehood and the "conflict" filler derives it.
        m("NovelSignRefute", fmt_med(nm["sign_tf/support"]))
        m("NovelSignDerive", fmt_med(nm["sign_tf/conflict"]))
        m("NovelChain", fmt_med(nm["chain_link/support"]))
        m("NovelUnlinked", fmt_med(max(nm["conflict_tt/none"], nm["chain_link/none"],
                                       nm["sign_tf/none"])))
        m("MetaConflict", AU["meta_conflict"][0])
        m("MetaConflictN", AU["meta_conflict"][1])
        m("DupGroups", AU["dup_groups"])
        m("DupFamilies", AU["dup_families"])
        m("SquaredPct", pct(*AU["squared"]))
        m("StipClaimPct", pct(AU["stipulated"], AU["claims"]))
        m("StipFam", AU["stip_families"])
        m("StipHalfFam", AU["stip_half_families"])
        m("AssertedFalse", num(AU["asserted_false"]))
        m("RetractedInst", num(AU["retracted"]))
        assert AU["true_not_asserted"] == 0  # the worlds differ only on asserted false claims

    open(path, "w").write("\n".join(L) + "\n")


def write_topic_table(path, fams):
    """Topics by domain, with families per primary ladder type (appendix)."""
    by = collections.defaultdict(lambda: collections.Counter())
    dom = {}
    for f in fams:
        by[f["canonical_topic"]][f["primary"]] += 1
        dom[f["canonical_topic"]] = f["domain"]
    L = ["% Generated by scripts/locobench_paper_stats.py -- do not edit by hand.",
         "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
         "Domain & Topic & \\cp{conf.} & \\cp{chain} & \\cp{sign} & \\cp{order} & all \\\\",
         "\\midrule"]
    last = None
    for t in sorted(by, key=lambda t: (dom[t], t)):
        d = {"Engineering & Technology": "Eng.\\,\\&\\,Tech.", "Humanities": "Humanities",
             "Natural Sciences": "Nat.\\ Sci.", "Social Sciences": "Soc.\\ Sci."}[dom[t]]
        c = by[t]
        L.append(f"{d if d != last else ''} & {t} & " + " & ".join(
            str(c[x]) for x in PRIMARY) + f" & {sum(c.values())} \\\\")
        last = d
    L += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros", default="docs/arr2027/locobench/numbers_lb.tex")
    ap.add_argument("--json", default="docs/arr2027/locobench/stats.json")
    args = ap.parse_args()
    fams, items = load(TEST)
    R = release(fams, items)
    G = gates(TEST)
    Dv = release(*load(DEV))
    spent = spend(TEST)
    # Cross-check the stored gold LCS against the companion paper's evaluation.
    if os.path.exists(EVAL):
        ev = json.load(open(EVAL))["gold_shape"]
        for t in TYPES:
            for k in range(3):
                mine = st.mean(v[k] for v in R["gold_lcs"][t])
                assert abs(mine - ev[t]["lcs"][k]) < 2e-3, (t, k, mine, ev[t]["lcs"][k])
    json.dump({"release": R, "gates": G, "dev": {k: v for k, v in Dv.items() if k != "dist"},
               "spend": spent}, open(args.json, "w"), indent=1)
    F = fillers(TEST, fams)
    AU = audit(TEST, fams, items, G)
    print(json.dumps(AU))
    write_macros(args.macros, R, G, Dv, spent, F, AU)
    write_topic_table(os.path.join(os.path.dirname(args.macros), "examples", "topics.tex"),
                      fams)
    print(f"wrote {args.macros} and {args.json}")
    print(json.dumps({k: R[k] for k in ("ladders_by_type", "domains", "rare_senses",
                                        "gold_corrections", "missing_control", "stance_denied")}))
    print(json.dumps(R["summary"]))
    print(json.dumps(G["rejected_by_stage"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
