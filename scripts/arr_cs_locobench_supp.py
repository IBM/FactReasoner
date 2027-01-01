"""CS and clause evidence for the LoCoBench supplement tables (tab:ladders, tab:bytype).

No model calls. ``scripts/arr_slot3_eval.py`` writes LCS (verdict and asserted world) to
numbers_slot3.tex; this script adds the other two members of the family on the same pairs and with
the same decision rule (``E.assess``: relative tie ``E.REL_TIE``, tau = ``E.TOL``):

* CS = exp(Lambda_inf), Lambda_inf = U(R) - C_R(x*), from ``arr_review8_family.family`` exactly as
  ``arr_review9_consistency.arm_scores`` computes it, on [0, 1] (tau on that scale);
* the clause evidence Lambda_0 (``A.linear_evidence``, flat priors, nats; the slot3 readout "lin"),
  signs and ties on Lambda_0, tau = 0.01 on CES = sigma(Lambda_0).

Both are read at the verdict world (x* = the labels) and at the asserted world
(``E.asserted_value``), the two worlds of tab:ladders. Checks (the script stops on a mismatch):
verdict-world CS agrees pair by pair with ``arr_review9_consistency``'s saved rows
(results/arr2027_review9/consistency/pair_rows.json) and its macros; verdict-world clause evidence
agrees with the slot3 "Lin" macros; the recomputed LCS agrees with the slot3 "Lam"/"LamA" macros.

It also writes the SIGN rung-step counts of tab:signsteps for CS (``<Step><Arm>Cs`` and
``...CsFall``, steps Derive 0->1, Refute 1->2, Span 0->2, arms Gold and Gpt, verdict world), next
to the LCS and clause-evidence counts of ``arr_review7.sign_steps`` (numbers_review7.tex, prefix
rv), which the same rows must reproduce.

    .venv/bin/python scripts/arr_cs_locobench_supp.py
"""

from __future__ import annotations

import json
import math
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_review8_family as F  # noqa: E402
from fact_reasoner.lcs.variants import ces_from_l0  # noqa: E402
import arr_slot3_eval as E  # noqa: E402

A = E.A
DOC = os.path.join(REPO, "docs", "arr2027", "coherence")
MACROS = os.path.join(DOC, "numbers_cs_loco.tex")
R9_ROWS = os.path.join(REPO, "results", "arr2027_review9", "consistency", "pair_rows.json")
PREFIX = "cslo"
ARMS = F.HEADLINE  # gold + the four mined arms of Figure 2
TAGS = {"gold": "Gold", **{a: v[0] for a, v in E.MINED.items()}}
KEYS = ("inc", "inc_tol", "inv", "inv_tol") + tuple(f"pair_{t}" for t in E.TYPES)


def kname(key):
    return {"inc": "Inc", "inc_tol": "IncTol", "inv": "Inv", "inv_tol": "InvTol"}.get(
        key, key.replace("pair_", "").title())


def item_scores(item, rels):
    atoms = sorted(item["atoms"], key=lambda a: a["pos"])
    n = len(atoms)
    xv = np.array([1 if a["factual"] else 0 for a in atoms])
    xa = np.array([E.asserted_value(a) for a in atoms])
    tup = [(E._idx(r["source"]), E._idx(r["target"]), r["type"], float(r["probability"]))
           for r in rels]
    pu = np.full(n, 0.5)
    out = {}
    for w, x in (("v", xv), ("a", xa)):
        fam, _U, _C, _ = F.family(n, tup, x, alphas=(1.0, math.inf))
        out[f"cs_{w}"] = math.exp(fam[math.inf])
        out[f"lin_{w}"] = A.linear_evidence(pu, tup, x)
        out[f"lcs_{w}"] = A.lcs_flat(A.confirmation(pu, tup, x), n)
    return out


def slot3_macros():
    vals = {}
    for line in open(os.path.join(DOC, "numbers_slot3.tex")):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line.strip())
        if m:
            vals[m.group(1)] = m.group(2)
    return vals


def r9_macros():
    vals = {}
    for line in open(os.path.join(DOC, "numbers_r9_consistency.tex")):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line.strip())
        if m:
            vals[m.group(1)] = m.group(2)
    return vals


def review7_macros():
    vals = {}
    for line in open(os.path.join(DOC, "numbers_review7.tex")):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line.strip())
        if m:
            vals[m.group(1)] = m.group(2)
    return vals


SIGN_STEPS = {(0, 1): "Derive", (1, 2): "Refute", (0, 2): "Span"}
SIGN_ARMS = {"gold": "Gold", "graph_gpt6": "Gpt"}


def sign_steps(ladders, val):
    """Rises and falls per SIGN rung step (verdict world), as ``arr_review7.sign_steps``."""
    rows = [r for r in E.pair_rows(ladders, val, E.REL_TIE, val, rel=True) if r["type"] == "SIGN"]
    out = {}
    for st, nm in SIGN_STEPS.items():
        S = [r for r in rows if tuple(r["pair"]) == st]
        out[nm] = (sum(r["ok"] for r in S), sum((not r["ok"]) and (not r["tie"]) for r in S), len(S))
    return out


def frac(t):
    return f"{t[0]}/{t[1]}" if t and t[1] else "---"


def main() -> int:
    E.DATA = os.path.join(REPO, "data", "locobench-slot3-test")
    E.ROOT = os.path.join(REPO, "results", "arr2027_slot3_test")
    items, _fams, ladders = E.load()
    s3, r9, r7 = slot3_macros(), r9_macros(), review7_macros()
    r9rows = json.load(open(R9_ROWS))
    res, bad, sign = {}, [], {}
    for arm in ARMS:
        rels = ({iid: E.gold_relations(it) for iid, it in items.items()} if arm == "gold"
                else E.mined_relations(arm))
        sc = {iid: item_scores(items[iid], r) for iid, r in rels.items()}
        tg = TAGS[arm]
        for key in ("cs_v", "cs_a", "lin_v", "lin_a", "lcs_v", "lcs_a"):
            def val(i, key=key):
                return sc[i][key] if i in sc else None
            def tolv(i, key=key):  # clause evidence: tau on CES = sigma(Lambda_0) (Def. def:ces)
                v = val(i, key)
                return ces_from_l0(v) if key.startswith("lin") and v is not None else v
            res[(arm, key)] = E.assess(ladders, val, E.REL_TIE, tol_value=tolv, rel=True)
            if key == "cs_v":  # pair by pair against arr_review9_consistency
                mine = E.pair_rows(ladders, val, E.REL_TIE, val, rel=True)
                theirs = r9rows[f"arm:{arm}:Linf"]
                for a, b in zip(mine, theirs, strict=True):
                    if (a["ladder"], a["pair"]) != (b["ladder"], b["pair"]) or any(
                            a[f] != b[f] for f in ("ok", "ok_tol", "tie")):
                        bad.append((arm, "cs pair", a["ladder"], a["pair"]))
        if arm in SIGN_ARMS:  # tab:signsteps: CS beside LCS and clause evidence
            at = SIGN_ARMS[arm]
            for key, st in (("cs_v", "Cs"), ("lcs_v", "Lcs"), ("lin_v", "Lin")):
                sign[(at, st)] = sign_steps(ladders, lambda i, key=key: sc[i][key] if i in sc else None)
            for st in ("Lcs", "Lin"):  # must reproduce arr_review7's rv macros
                for nm, (rise, fall, n) in sign[(at, st)].items():
                    if (str(rise), str(fall), str(n)) != (r7[f"rvSign{nm}{at}{st}"],
                                                          r7[f"rvSign{nm}{at}{st}Fall"],
                                                          r7[f"rvSign{nm}N"]):
                        bad.append((arm, "sign steps", st, nm))
        # Overlapping quantities against existing macros.
        c = res[(arm, "cs_v")]
        inc_rise = int(r9[f"rq{tg}CsViolCounts"].split("/")[0]) + int(
            r9[f"rq{tg}CsSuppCounts"].split("/")[0])
        if c["inc"][0] != inc_rise:
            bad.append((arm, "cs inc", c["inc"], inc_rise))
        if f"{100 * c['inv'][0] / c['inv'][1]:.1f}" != r9[f"rq{tg}CsKept"]:
            bad.append((arm, "cs kept", c["inv"], r9[f"rq{tg}CsKept"]))
        if f"{100 * c['inv_tol'][0] / c['inv_tol'][1]:.1f}" != r9[f"rq{tg}CsKeptTol"]:
            bad.append((arm, "cs kept tol", c["inv_tol"], r9[f"rq{tg}CsKeptTol"]))
        for key in ("inc", "inv") + tuple(f"pair_{t}" for t in E.TYPES):
            if frac(res[(arm, "lin_v")].get(key)) != s3[f"sThree{tg}Lin{kname(key)}"]:
                bad.append((arm, "lin", key))
        for key in KEYS:
            for w, rt in (("v", "Lam"), ("a", "LamA")):
                if frac(res[(arm, f"lcs_{w}")].get(key)) != s3[f"sThree{tg}{rt}{kname(key)}"]:
                    bad.append((arm, f"lcs_{w}", key))
        print(f"[{arm:13s}] CS inc {frac(c['inc'])} inv {frac(c['inv'])} inv_tol "
              f"{frac(c['inv_tol'])} | asserted inc {frac(res[(arm, 'cs_a')]['inc'])} | "
              f"lin_a inc {frac(res[(arm, 'lin_a')]['inc'])}", flush=True)
    if bad:
        print("MISMATCHES:", bad[:20], len(bad))
        return 1
    print("checks passed: CS rows = arr_review9_consistency; lin = slot3 Lin; LCS = slot3 Lam/LamA;"
          " SIGN steps LCS/Lin = review7 rv")
    for (at, st), steps in sign.items():
        print("sign steps", at, st, steps)
    L = ["% Generated by scripts/arr_cs_locobench_supp.py -- do not edit by hand.",
         "% CS (Cs, [0,1], tau on [0,1]) and clause evidence (Lin; ties on Lambda_0, tau on CES) on the",
         "% LoCoBench test ladders, at the verdict world and the asserted world (suffix A); every",
         "% count a/b has a percentage twin <name>Pct, as in numbers_slot3.tex."]

    def m(name, v):
        L.append(f"\\newcommand{{\\{PREFIX}{name}}}{{{v}}}")
        mt = re.fullmatch(r"(\d+)/(\d+)", str(v))
        if mt and int(mt.group(2)):
            L.append(f"\\newcommand{{\\{PREFIX}{name}Pct}}"
                     f"{{{100 * int(mt.group(1)) / int(mt.group(2)):.0f}}}")

    for arm in ARMS:
        for key, st in (("cs_v", "Cs"), ("cs_a", "CsA"), ("lin_v", "Lin"), ("lin_a", "LinA")):
            c = res[(arm, key)]
            for k in KEYS:
                m(f"{TAGS[arm]}{st}{kname(k)}", frac(c.get(k)))
    L.append("% tab:signsteps: CS rises (and falls, suffix Fall) per SIGN rung step at the verdict "
             "world, out of rvSign<Step>N ladders.")
    for (at, st), steps in sign.items():
        if st != "Cs":
            continue
        for nm, (rise, fall, _n) in steps.items():
            m(f"Sign{nm}{at}{st}", rise)
            m(f"Sign{nm}{at}{st}Fall", fall)
    open(MACROS, "w").write("\n".join(L) + "\n")
    print(f"wrote {sum(x.startswith(chr(92)) for x in L)} macros to {os.path.relpath(MACROS, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
