"""Worked examples for the LoCoBench dataset paper, extracted from the released test split.

Nothing in the paper's examples is typed by hand: every text, label, relation, committee reading
and score below is read from ``data/locobench-slot3-test`` (families.json, items.jsonl and the
generator's stored state, state.json) and written as LaTeX snippets to
``docs/arr2027/locobench/examples/``:

* ``family_<fid>.tex``   -- question, claims, fillers, rung assignments and gold LCS at both
  worlds. The canonical f009 example also includes its template, a complete reconstructed
  response with slot sentences marked, and the base response's gold relations.
* ``teaser_<fid>.tex``   -- the primary ladder's slot sentences per rung, with mini relation
  graphs and gold LCS (main-text Figure 1).
* ``worlds_<fid>.tex``   -- a SIGN ladder's slot under the verdict and the asserted world.
* ``readings_<fid>.tex`` -- a filler's blind committee readings across its attempts.

    .venv/bin/python scripts/locobench_paper_examples.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from fact_reasoner.locobench import slots as S  # noqa: E402
import arr_slot3_eval as E  # noqa: E402  (the companion paper's scorer)

_SCORES: dict[str, dict] = {}


def score(item):
    """Gold LCS at the verdict and at the asserted world, from the companion paper's scorer."""
    if item["id"] not in _SCORES:
        sc = E.score_item(item, E.gold_relations(item))
        _SCORES[item["id"]] = {"v": sc["lcs"], "a": sc["lcs_assert"]}
    return _SCORES[item["id"]]

DATA = "data/locobench-slot3-test"
OUT = "docs/arr2027/locobench/examples"
FAMILIES = {"CONFLICT": "f009", "CHAIN": "f224", "SIGN": "f003", "ORDER": "f055"}
TEASER = "f009"
WORLDS = "f003"
READINGS = ("f075", "S1", "conflict")
RUNG_NAMES = {
    "CONFLICT": ["both slots set their claims against each other", "one slot does",
                 "neither does"],
    "CHAIN": ["neither link drawn", "the first link drawn", "both links drawn"],
    "SIGN": ["the falsehood derived from the truth", "no link", "the falsehood refuted"],
    "ORDER": ["paragraph order 1", "paragraph order 2", "paragraph order 3"],
    "CONTROL": ["wording 1", "wording 2", "wording 3"],
}
ROLE_NAMES = {"conflict_tt": "conflict", "chain_link": "chain link",
              "sign_tf": "sign", "control": "control"}
KIND_NAMES = {"none": "no link", "conflict": "conflict", "support": "support",
              "para1": "wording 1", "para2": "wording 2", "para3": "wording 3"}


def tex(t: str) -> str:
    t = re.sub(r'"([^"]*)"', r"``\1''", t)
    t = t.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"),
                 ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"),
                 ("^", "\\textasciicircum{}")):
        t = t.replace(a, b)
    return t.replace("\\textbackslash\\{\\}", "\\textbackslash{}")


def load():
    fams = {f["family_id"]: f for f in
            json.load(open(os.path.join(DATA, "families.json")))["families"]}
    items = {}
    for line in open(os.path.join(DATA, "items.jsonl")):
        if line.strip():
            it = json.loads(line)
            items[it["id"]] = it
    state = json.load(open(os.path.join(DATA, "state.json")))["families"]
    return fams, items, state


def slot_rel(item, sid):
    for r in item["relations"]:
        if r.get("slot_id") == sid:
            return r
    return None


def lad(fam, t):
    return next(l for l in fam["ladders"] if l["type"] == t)


def primary_slots(art, primary, items, ladder):
    """Slots whose filler differs across the primary ladder's rungs, in plan order."""
    asg = [items[i]["expected"]["assignment"] for i in ladder["item_ids"]]
    return [s for s in art["plan"]["slots"] if len({a.get(s["id"]) for a in asg}) > 1]


def render_text(template, fillers, assignment, mark=None, order=None):
    """A response as LaTeX paragraphs; slots in ``mark`` are wrapped in \\slotfill."""
    def rep(m):
        sid = m.group(1)
        text = tex(fillers[sid][assignment[sid]].strip())
        return f"\\slotfill{{{sid}}}{{{text}}}" if (mark is None or sid in mark) else text
    pars = [p.strip() for p in re.split(r"\n\s*\n", template) if p.strip()]
    if order is not None:
        pars = [pars[i] for i in order]
    out = []
    for p in pars:
        p = re.sub(r"\s+", " ", p)
        p = S.MARKER_RE.sub(lambda m: "\x00" + m.group(1) + "\x00", p)
        parts = p.split("\x00")
        buf = []
        for k, part in enumerate(parts):
            if k % 2:
                buf.append(rep(re.match(r"(S\d+)", part)))
            else:
                buf.append(tex(part))
        out.append("".join(buf))
    return "\n\n".join(out)


def render_template(template):
    pars = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n\s*\n", template) if p.strip()]
    out = []
    for p in pars:
        bits = S.MARKER_RE.split(p)
        out.append("".join(f"\\slotmarker{{{b}}}" if k % 2 else tex(b)
                           for k, b in enumerate(bits)))
    return "\n\n".join(out)


def claims_table(atoms, slot_pos):
    L = ["\\setlength{\\tabcolsep}{2.5pt}",
         "\\begin{tabular}{@{}rp{0.76\\linewidth}l@{}}", "\\toprule",
         "& Claim & Label \\\\", "\\midrule"]
    for a in atoms:
        mark = "\\slotclaim{" + f"$a_{{{a['pos']}}}$" + "}" if a["pos"] in slot_pos \
            else f"$a_{{{a['pos']}}}$"
        lab = "true" if a["factual"] else "\\textbf{false}"
        L.append(f"{mark} & {tex(a['text'])} & {lab} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L)


def fillers_table(art, slot_list, width="0.66\\linewidth", used=None):
    """Every slot's fillers; slots not in ``used`` are marked as unused spares.

    One spanning header row per slot, then one row per filler kind, so the table fits a
    column (``width`` is the text column's width).
    """
    L = ["\\setlength{\\tabcolsep}{2.5pt}",
         f"\\begin{{tabular}}{{@{{}}lp{{{width}}}@{{}}}}", "\\toprule",
         "Filler & Text \\\\", "\\midrule"]
    for s in slot_list:
        spare = used is not None and s["id"] not in used
        role = ROLE_NAMES[s["role"]] + (" (spare)" if spare else "")
        L.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\slotmarker{{{s['id']}}} {role} slot, "
                 f"$a_{{{s['source_pos']}}}$--$a_{{{s['target_pos']}}}$}} \\\\")
        for kind in art["fillers"][s["id"]]:
            L.append(f"\\quad {KIND_NAMES.get(kind, kind)} & "
                     f"{tex(art['fillers'][s['id']][kind])} \\\\")
        L.append("\\addlinespace")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    return "\n".join(L)


def family_block(fid, fams, items, state, compact=False):
    fam, art = fams[fid], state[fid]["artifacts"]
    primary = fam["primary"]
    pl = lad(fam, primary)
    ctl = next((l for l in fam["ladders"] if l["type"] == "CONTROL"), None)
    pslots = primary_slots(art, primary, items, pl)
    cslot = [s for s in art["plan"]["slots"] if s["role"] == "control"]
    used_slots = {s["id"] for s in pslots + cslot}
    shown_slots = [s for s in art["plan"]["slots"] if not compact or s["id"] in used_slots]
    slot_pos = {p for s in pslots + cslot for p in (s["source_pos"], s["target_pos"])}
    atoms = sorted(art["plan"]["atoms"], key=lambda a: a["pos"])
    base = items[pl["item_ids"][1]]
    L = [f"% Generated by scripts/locobench_paper_examples.py from {fid}.",
         f"\\paragraph{{Question.}} {tex(art['question'])} "
         f"({tex(fam['canonical_topic'])}, {tex(fam['domain'])}.)", "",
         "\\paragraph{Claims.} The plan's claims in assertion order, with their factuality "
         "labels; claims joined by a ladder's slots are boxed.", "",
         "\\begin{center}\\scriptsize", claims_table(atoms, slot_pos), "\\end{center}", "",
         "\\paragraph{Template.} The answer as written once, with its slot markers.", "",
         "\\begin{quote}\\small", render_template(art["template"]), "\\end{quote}", "",
         ("\\paragraph{Fillers.} Fillers used in the released ladders." if compact else
          "\\paragraph{Fillers.} Generated fillers; unused spare slots are marked."), "",
         "\\begin{center}\\scriptsize",
         fillers_table(art, shown_slots, width="0.80\\linewidth", used=used_slots),
         "\\end{center}", ""]
    # Rungs.
    L += ["\\paragraph{Rungs.} The five responses of the family, which filler each carries in "
          "the edited slots, and gold $\\LCS$ at the verdict and the asserted world.", "",
          "\\begin{center}\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
          "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.27\\linewidth}"
          ">{\\raggedright\\arraybackslash}p{0.30\\linewidth}cc@{}}", "\\toprule",
          "& Ladder, rung & Fillers & \\multicolumn{2}{c}{$\\LCS$ at world} \\\\",
          "& & & verdict & asserted \\\\",
          "\\midrule"]
    rows = []
    for name, ladder in ((primary, pl), ("CONTROL", ctl)):
        if ladder is None:
            continue
        for k, iid in enumerate(ladder["item_ids"]):
            if name == "CONTROL" and k == 0:
                continue  # the primary's middle rung
            asg = items[iid]["expected"]["assignment"]
            sl = pslots if name == primary else cslot
            what = ", ".join(f"{s['id']}: {KIND_NAMES[asg[s['id']]]}" for s in sl)
            if name == "ORDER":
                po = items[iid]["expected"].get("paragraph_order") or []
                what = ("paragraphs " + "-".join(str(i + 1) for i in po)) if po \
                    else "paragraphs as written"
            lab = f"{name.lower()} $r_{k}$"
            if name == primary and k == 1 and ctl is not None:
                lab += ", control $r_0$"
            sc = score(items[iid])
            rows.append((iid.rsplit("-", 1)[1], lab, what, f"{sc['v']:.3f}", f"{sc['a']:.3f}"))
    for r in rows:
        L.append(" & ".join(r) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{center}", ""]
    # The full response texts are in the gold-graph figures (App. B, ``gold_graphs``).
    # Gold relations of the base response.
    L += [f"\\paragraph{{Gold relations of response {base['id'].rsplit('-', 1)[1]}.}} Sense, "
          "compiled coupling, strength band, and the relation's sign at the verdict (v.) and "
          "asserted (a.) world ($+$ support, $-$ conflict, $\\cdot$ no factor); a slot id marks "
          "a relation drawn by a filler.", "",
          "\\begin{center}\\scriptsize", "\\setlength{\\tabcolsep}{2.2pt}",
          "\\begin{tabular}{@{}lllllcc@{}}", "\\toprule",
          "Pair & & Sense & Coupling & Band & v. & a. \\\\", "\\midrule"]
    sg = {"support": "$+$", "conflict": "$-$", "none": "$\\cdot$"}
    for r in sorted(base["relations"], key=lambda r: (int(r["source_id"][1:]),
                                                      int(r["target_id"][1:]))):
        s, t = int(r["source_id"][1:]) + 1, int(r["target_id"][1:]) + 1
        src = r.get("slot_id") or ""
        L.append(f"$a_{{{s}}}\\to a_{{{t}}}$ & {src} & {r['level2_sense']} & "
                 f"{r['level1_coupling'].replace('_', '-')} & {r['intended_strength_band']} & "
                 f"{sg[r['sign_verdict']]} & {sg[r['sign_assertion']]} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{center}"]
    text = "\n".join(L) + "\n"
    if compact:
        # Keep the claims, fillers and rung scores; f009 supplies the full reconstruction.
        start = text.index("\\paragraph{Template.}")
        end = text.index("\\paragraph{Fillers.}", start)
        text = text[:start] + text[end:]
        text = text[:text.index("\\paragraph{Gold relations of response ")]
        text += "The full template, response texts and gold graphs are in the released family record.\n"
    return text


def teaser(fid, fams, items, state):
    """Per rung: the edited slot sentences (macros the figure arranges) and gold LCS."""
    fam, art = fams[fid], state[fid]["artifacts"]
    pl = lad(fam, fam["primary"])
    pslots = primary_slots(art, fam["primary"], items, pl)
    L = [f"% Generated by scripts/locobench_paper_examples.py from {fid}."]
    for k, iid in enumerate(pl["item_ids"]):
        asg = items[iid]["expected"]["assignment"]
        for j, s in enumerate(pslots):
            L.append(f"\\expandafter\\def\\csname teaser{'ABC'[k]}{'ab'[j]}\\endcsname"
                     f"{{{tex(art['fillers'][s['id']][asg[s['id']]].strip())}}}")
            L.append(f"\\expandafter\\def\\csname teaserKind{'ABC'[k]}{'ab'[j]}\\endcsname"
                     f"{{{asg[s['id']]}}}")
            edge = {"conflict": "cnfedge", "support": "supedge"}.get(asg[s["id"]], "noedge")
            L.append(f"\\expandafter\\def\\csname teaserEdge{'ABC'[k]}{'ab'[j]}\\endcsname"
                     f"{{{edge}}}")
        L.append(f"\\expandafter\\def\\csname teaserLcs{'ABC'[k]}\\endcsname"
                 f"{{{score(items[iid])['v']:.2f}}}")
    for j, s in enumerate(pslots):
        L.append(f"\\expandafter\\def\\csname teaserPair{'ab'[j]}\\endcsname"
                 f"{{$a_{{{s['source_pos']}}}$--$a_{{{s['target_pos']}}}$}}")
    L.append(f"\\def\\teaserQuestion{{{tex(art['question'])}}}")
    L.append(f"\\def\\teaserFamily{{{fid}}}")
    L.append(f"\\def\\teaserWords{{{items[pl['item_ids'][1]]['meta']['word_count']}}}")
    return "\n".join(L) + "\n"


def worlds(fid, fams, items, state):
    """A SIGN ladder's slot: claims, labels, stances, and the coupling's sign per world."""
    fam, art = fams[fid], state[fid]["artifacts"]
    pl = lad(fam, "SIGN")
    s = primary_slots(art, "SIGN", items, pl)[0]
    atoms = {a["pos"]: a for a in art["plan"]["atoms"]}
    L = [f"% Generated by scripts/locobench_paper_examples.py from {fid}."]
    L.append(f"\\def\\wTrue{{{tex(atoms[s['source_pos']]['text'])}}}")
    L.append(f"\\def\\wFalse{{{tex(atoms[s['target_pos']]['text'])}}}")
    L.append(f"\\def\\wTruePos{{{s['source_pos']}}}")
    L.append(f"\\def\\wFalsePos{{{s['target_pos']}}}")
    L.append(f"\\def\\wFamily{{{fid}}}")
    for k, iid in enumerate(pl["item_ids"]):
        it = items[iid]
        r = slot_rel(it, s["id"])
        stance = next(a["stance"] for a in it["atoms"] if a["pos"] == s["target_pos"])
        C = "ABC"[k]
        L.append(f"\\expandafter\\def\\csname wText{C}\\endcsname"
                 f"{{{tex(art['fillers'][s['id']][it['expected']['assignment'][s['id']]])}}}")
        L.append(f"\\expandafter\\def\\csname wCoup{C}\\endcsname"
                 f"{{{(r['level1_coupling'] if r else 'none').replace('_', '-')}}}")
        L.append(f"\\expandafter\\def\\csname wSignV{C}\\endcsname"
                 f"{{{r['sign_verdict'] if r else 'none'}}}")
        L.append(f"\\expandafter\\def\\csname wSignA{C}\\endcsname"
                 f"{{{r['sign_assertion'] if r else 'none'}}}")
        L.append(f"\\expandafter\\def\\csname wStance{C}\\endcsname{{{stance}}}")
        L.append(f"\\expandafter\\def\\csname wXa{C}\\endcsname"
                 f"{{{E.asserted_value(next(a for a in it['atoms'] if a['pos'] == s['target_pos']))}}}")
        col = {"support": "\\textcolor{lbsupport}{\\textbf{support}}",
               "conflict": "\\textcolor{lbconflict}{\\textbf{conflict}}",
               "none": "no factor"}
        for tag, key in (("V", "sign_verdict"), ("A", "sign_assertion")):
            L.append(f"\\expandafter\\def\\csname wSign{tag}Tex{C}\\endcsname"
                     f"{{{col[r[key]] if r else col['none']}}}")
        sc = score(it)
        L.append(f"\\expandafter\\def\\csname wLcsV{C}\\endcsname{{{sc['v']:.3f}}}")
        L.append(f"\\expandafter\\def\\csname wLcsA{C}\\endcsname{{{sc['a']:.3f}}}")
    return "\n".join(L) + "\n"


def readings(fid, sid, kind, fams, state):
    art = state[fid]["artifacts"]
    slot = next(s for s in art["plan"]["slots"] if s["id"] == sid)
    atoms = {a["pos"]: a for a in art["plan"]["atoms"]}
    log = [x for x in art["filler_log"] if x["slot"] == sid and x["kind"] == kind]
    L = [f"% Generated by scripts/locobench_paper_examples.py from {fid} {sid}/{kind}.",
         f"\\def\\rdFamily{{{fid}}}",
         f"\\def\\rdX{{{tex(atoms[slot['source_pos']]['text'])}}}",
         f"\\def\\rdY{{{tex(atoms[slot['target_pos']]['text'])}}}",
         f"\\def\\rdXPos{{{slot['source_pos']}}}", f"\\def\\rdYPos{{{slot['target_pos']}}}",
         "\\def\\rdTable{%",
         "\\begin{tabular}{@{}p{0.30\\linewidth}lp{0.10\\linewidth}p{0.14\\linewidth}"
         "p{0.20\\linewidth}@{}}", "\\toprule",
         "Filler (attempt) & Rater & Link read & Stances & Link to a third statement \\\\",
         "\\midrule"]
    names = {"gpt-6.1-sol": "GPT-6.1", "gemini-3.1-pro": "Gemini 3.1 Pro",
             "claude-opus-5-5": "Claude Opus 5.5"}
    for x in log:
        rd = x["readings"]
        for j, r in enumerate(rd):
            st = ", ".join(f"$a_{{{p}}}$ {v}" for p, v in sorted(r["status"].items(),
                                                                  key=lambda kv: int(kv[0])))
            other = "; ".join(tex(o) for o in r.get("other_links") or []) or "none"
            ok = "" if (r["link_ok"] and r["status_ok"] and not r.get("other_links")) \
                else " \\textbf{(fails)}"
            # A plain p-column cell (not \multirow): the row grows to fit the filler text.
            first = (f"``{tex(x['filler'])}'' "
                     f"(attempt {x['attempt'] + 1}: {'admitted' if x['passed'] else 'rejected'})"
                     if j == 0 else "")
            L.append(f"{first} & {names.get(r['rater'], r['rater'])}{ok} & "
                     f"{r['link'].replace('_', ' ')} & {st} & {other} \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}}"]
    return "\n".join(L) + "\n"


def schema_example(iid, items, fams, fid):
    """A released item and its family record, trimmed for the page (marked with "...")."""
    it = json.loads(json.dumps(items[iid]))
    it["response"] = it["response"][:160].rsplit(" ", 1)[0] + " ..."
    it["atoms"] = it["atoms"][:2] + ["..."]
    it["relations"] = it["relations"][:2] + ["..."]
    it["non_relations"] = it["non_relations"][:1] + ["..."]
    fam = json.loads(json.dumps(fams[fid]))
    fam["ladders"] = fam["ladders"][:1]
    for lad in fam["ladders"]:  # the paper reports LCS only
        for k in ("gold", "assertion"):
            if isinstance(lad.get(k), dict):
                lad[k].pop("lambda", None)
    fam["gold_corrections"] = fam["gold_corrections"][:1]
    return (json.dumps(it, indent=1, ensure_ascii=False) + "\n",
            json.dumps(fam, indent=1, ensure_ascii=False) + "\n")


# ---- App. B gold relation graphs of one increasing ladder --------------------------------------

GOLD = "f009"  # family whose primary ladder gets one text-and-graph figure per rung
GOLD_STOP = set("a an the of on in to and or that which who whose with by for from as at is are "
                "was were be been had has have its it this their there than rather any every no "
                "not only".split())
COUPLING_STYLE = {"entailment": "ent", "contradiction": "con", "equivalence": "eqv",
                  "co_necessity": "cnc", "exclusive": "exc"}
COUPLING_MARK = {"co_necessity": "\\cnc", "exclusive": "\\exc"}


def _stems(t):
    return [w.lower()[:6] for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", t)
            if w.lower() not in GOLD_STOP]


def _segments(template, fillers, assignment):
    """Paragraphs as lists of (plain text, slot id or None), whitespace normalized."""
    out = []
    for p in (p.strip() for p in re.split(r"\n\s*\n", template)):
        if not p:
            continue
        bits = S.MARKER_RE.split(re.sub(r"\s+", " ", p))
        segs = []
        for k, b in enumerate(bits):
            if k % 2:
                sid = re.match(r"(S\d+)", b).group(1)
                segs.append((re.sub(r"\s+", " ", fillers[sid][assignment[sid]].strip()), sid))
            elif b:
                segs.append((b, None))
        out.append(segs)
    return out


def _claim_offsets(plain, atoms, anchors):
    """Character offset after which each claim's tag goes.

    The claim's sentence is the one covering most of its content words (first on ties); the
    tag follows the clause that ends the shortest token window covering the matched words.
    ``anchors`` (claim position -> phrase) override this; a weak match is an error.
    """
    sents = [m.span() for m in re.finditer(r"[^.;!?\n]+[.;!?]?", plain)]
    out = {}
    for a in atoms:
        pos = a["pos"]
        if str(pos) in anchors:
            ph = anchors[str(pos)]
            assert plain.count(ph) == 1, (pos, ph)
            out[pos] = plain.index(ph) + len(ph)
            continue
        cs = set(_stems(a["text"]))
        cover = [len(cs & set(_stems(plain[i:j]))) / len(cs) for i, j in sents]
        best = max(range(len(sents)), key=lambda k: cover[k])
        if cover[best] < 0.6:
            raise SystemExit(f"claim a{pos} has no matching sentence; add an anchor")
        i, j = sents[best]
        toks = [(m.group(0).lower()[:6], m.start() + i, m.end() + i)
                for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'-]*", plain[i:j])]
        need = {t for t, _, _ in toks} & cs
        win, lo, have = None, 0, {}
        for hi, (t, _, _) in enumerate(toks):
            if t in need:
                have[t] = have.get(t, 0) + 1
            while len(have) == len(need):
                if win is None or toks[hi][2] - toks[lo][1] < win[1] - win[0]:
                    win = (toks[lo][1], toks[hi][2])
                t0 = toks[lo][0]
                if t0 in have:
                    have[t0] -= 1
                    if not have[t0]:
                        del have[t0]
                lo += 1
        m = re.search(r"[,;:.!?]", plain[win[1]:j])
        out[pos] = win[1] + m.end() if m else j
    return out


def _annotated_text(art, assignment, atoms, spec, rung, mark):
    """The response as LaTeX: claim tags, italic connectives, edited slots highlighted."""
    paras = _segments(art["template"], art["fillers"], assignment)
    plain, spans = "", []
    for k, segs in enumerate(paras):
        if k:
            plain += "\n\n"
        for text, sid in segs:
            spans.append((len(plain), len(plain) + len(text), sid, k))
            plain += text
    ins = []  # (offset, order, token): emph close < tag < emph open at equal offsets
    for pos, off in _claim_offsets(plain, atoms, spec["anchors"].get(rung, {})).items():
        ins.append((off, 1, f"\x01{pos}\x02"))
    for ph in spec["emph"]:
        for m in re.finditer(re.escape(ph), plain):
            ins += [(m.start(), 2, "\x03"), (m.end(), 0, "\x04")]
    tags = {}
    for off, order, tok in ins:
        # an offset on a boundary stays in the earlier segment (a tag ending a filler)
        k = next(n for n, (a, b, _, _) in enumerate(spans) if a <= off <= b and
                 (order != 2 or off < b))
        tags.setdefault(k, []).append((off - spans[k][0], order, tok))
    out = [[] for _ in paras]
    for n, (a, b, sid, par) in enumerate(spans):
        text = plain[a:b]
        for off, order, tok in sorted(tags.get(n, []), key=lambda x: (x[0], x[1]),
                                      reverse=True):
            text = text[:off] + tok + text[off:]
        t = tex(text)
        t = re.sub("\x01(\\d+)\x02", lambda m: "\\,\\claimref{" + m.group(1) + "}", t)
        t = t.replace("\x03", "\\emph{").replace("\x04", "}")
        out[par].append(f"\\slotfill{{{sid}}}{{{t}}}" if sid in mark else t)
    return "\n\n".join("".join(p) for p in out)


def _weight(r):
    lo, hi = r["strength_range"]
    from decimal import Decimal, ROUND_HALF_UP
    w = (Decimal(str(lo)) + Decimal(str(hi))) / 2
    return float(w), "$." + str(w.quantize(Decimal("0.01"), ROUND_HALF_UP)).split(".")[1] + "$"


def _graph(item, spec, gone, markers):
    """TikZ relation graph in the Voyager format: nodes at fixed positions, gold edges."""
    pos = {int(k): v for k, v in spec["pos"].items()}
    ids = {a["id"]: a["pos"] for a in item["atoms"]}
    xs = [v[0] for v in pos.values()]
    ys = [v[1] for v in pos.values()]
    L = ["\\begin{tikzpicture}[x=12mm, y=9.2mm]"]
    for a in sorted(item["atoms"], key=lambda a: a["pos"]):
        x, y = pos[a["pos"]]
        st = "atomtrue" if a["factual"] else "atomfalse"
        L.append(f"  \\node[{st}] (a{a['pos']}) at ({x},{y}) {{$a_{{{a['pos']}}}$}};")
        side = "above" if y > (max(ys) + min(ys)) / 2 else "below"
        L.append(f"  \\node[prlab,{side}=0.3mm of a{a['pos']}] "
                 f"{{$\\xs{{=}}{int(a['factual'])}$}};")

    def geom(s, t):
        (x1, y1), (x2, y2) = pos[s], pos[t]
        vertical = abs(y2 - y1) > abs(x2 - x1)
        return ((x1 + x2) / 2, (y1 + y2) / 2), vertical

    for r in item["relations"]:
        if r["level1_coupling"] == "none":
            continue
        s, t = ids[r["source_id"]], ids[r["target_id"]]
        w, lab = _weight(r)
        lab = (COUPLING_MARK[r["level1_coupling"]] + "\\," + lab
               if r["level1_coupling"] in COUPLING_MARK else lab)
        (mx, my), vertical = geom(s, t)
        col = "sup" if r["sign_verdict"] == "support" else "cnf"
        L.append(f"  \\draw[{COUPLING_STYLE[r['level1_coupling']]},{col},relw={w:.3f}] "
                 f"(a{s}) -- (a{t}) node[wlab,{'left' if vertical else 'above'}]{{{lab}}};")
    for s, t in gone:
        L.append(f"  \\draw[gone] (a{s}) -- (a{t});")
    for (s, t), num in sorted(markers.items(), key=lambda x: x[1]):
        (mx, my), vertical = geom(s, t)
        nx, ny = (mx + 0.42, my) if vertical else (mx, my - 0.5)
        L.append(f"  \\node[chgnum] (m{num}) at ({nx:.2f},{ny:.2f}) {{{num}}};")
        L.append(f"  \\draw[chglead] (m{num}) -- ({mx:.2f},{my:.2f});")
    L.append(f"  \\path ({min(xs) - 0.6},{min(ys) - 0.8}) -- ({max(xs) + 0.6},{max(ys) + 0.8});")
    L.append("\\end{tikzpicture}")
    return "\n".join(L)


def gold_graphs(fid, fams, items, state, spec):
    """One figure* per rung of the family's primary ladder: annotated text and gold graph."""
    fam, art = fams[fid], state[fid]["artifacts"]
    primary = fam["primary"]
    ladder = lad(fam, primary)
    mark = {s["id"] for s in primary_slots(art, primary, items, ladder)}
    rungs = [items[i] for i in ladder["item_ids"]]

    def key(it, r):
        ids = {a["id"]: a["pos"] for a in it["atoms"]}
        return ids[r["source_id"]], ids[r["target_id"]]

    def edges(it):
        return {key(it, r) for r in it["relations"] if r["level1_coupling"] != "none"}

    first = edges(rungs[0])
    removed_at = {}  # edge -> first rung that no longer draws it
    for k, it in enumerate(rungs[1:], 1):
        for e in first - edges(it):
            removed_at.setdefault(e, k)
    atoms = sorted(rungs[0]["atoms"], key=lambda a: a["pos"])
    for it in rungs[1:]:
        assert [(a["pos"], a["text"], a["factual"]) for a in it["atoms"]] == \
            [(a["pos"], a["text"], a["factual"]) for a in atoms], "claims differ across rungs"
    out = [f"% Generated by scripts/locobench_paper_examples.py from {fid} (layout, connectives "
           f"and tag anchors: examples/gold_graphs_{fid}.json)."]
    names = RUNG_NAMES[primary]
    for k, it in enumerate(rungs):
        cur = edges(it)
        gone = sorted(e for e in first if e not in cur)
        markers = {e: n for e, n in removed_at.items()}
        sc = score(it)
        conflicts = sum(r["sign_verdict"] == "conflict" for r in it["relations"]
                        if r["level1_coupling"] != "none")
        text = _annotated_text(art, it["expected"]["assignment"], atoms, spec,
                               it["id"].rsplit("-", 1)[1], mark)
        cap = (f"\\textbf{{Rung $r_{k}$ of the {fid} \\cp{{{primary.lower()}}} ladder "
               f"({names[k]}).}} The response ({it['meta']['word_count']} words) with each claim "
               f"tagged where it is expressed, and its gold relation graph: {len(cur)} relations, "
               f"{conflicts} violated, gold $\\LCS={sc['v']:.3f}$.")
        if k == 0:
            cap += (" Nodes are the claims, white if true and grey if false at the verdict world "
                    "$\\xs$. Arrows are entailments, dashed lines contradictions, double arrows "
                    "equivalences, and lines marked \\cnc{} co-necessities. Blue relations are "
                    "satisfied at $\\xs$ and red ones violated; line width and label give the "
                    "gold weight $p_r$, the midpoint of the relation's strength band. Relations "
                    "with coupling \\emph{none} constrain no world and are omitted. Orange marker "
                    "$k$ marks the relation that rung $r_k$ removes; removed relations are drawn "
                    "faint. Highlighted text is the edited slots; italics mark connectives that "
                    "express a gold relation.")
        else:
            cap += (" Same claims, layout and conventions as Figure~\\ref{fig:gold-r0}; only the "
                    "highlighted slots differ.")
        out += ["\\begin{figure*}[tbp]", "\\centering\\footnotesize",
                "\\colorbox{blue!4}{\\parbox{\\dimexpr\\textwidth-2\\fboxsep\\relax}{%",
                f"\\textbf{{\\textcolor{{blue!55!black}}{{Rung $r_{k}$}}}}\\\\[2pt]",
                "\\scriptsize", text.replace("\n\n", "\\par\\smallskip\n") + "\\strut}}", "",
                "\\medskip", _graph(it, spec, gone, markers), "",
                f"\\caption{{{cap}}}", f"\\label{{fig:gold-r{k}}}", "\\end{figure*}", ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fams, items, state = load()
    for _t, fid in FAMILIES.items():
        open(os.path.join(args.out, f"family_{fid}.tex"), "w").write(
            family_block(fid, fams, items, state, compact=fid != TEASER))
    # The teaser family split for the paper: the appendix keeps the question, claims and rung
    # scores (core); the supplement gives the template, fillers and gold relations (detail).
    full = family_block(TEASER, fams, items, state)
    t0, f0 = full.index("\\paragraph{Template.}"), full.index("\\paragraph{Rungs.}")
    g0 = full.index("\\paragraph{Gold relations of response ")
    open(os.path.join(args.out, f"family_{TEASER}_core.tex"), "w").write(
        full[:t0] + full[f0:g0])
    head = full[:full.index("\n") + 1]
    open(os.path.join(args.out, f"family_{TEASER}_detail.tex"), "w").write(
        head + full[t0:f0] + full[g0:])
    spec = json.load(open(os.path.join(OUT, f"gold_graphs_{GOLD}.json")))
    open(os.path.join(args.out, f"graphs_{GOLD}.tex"), "w").write(
        gold_graphs(GOLD, fams, items, state, spec))
    open(os.path.join(args.out, f"teaser_{TEASER}.tex"), "w").write(
        teaser(TEASER, fams, items, state))
    open(os.path.join(args.out, f"worlds_{WORLDS}.tex"), "w").write(
        worlds(WORLDS, fams, items, state))
    a, b = schema_example(f"locobench-slot3-test-{TEASER}-t1", items, fams, TEASER)
    open(os.path.join(args.out, "schema_item.json"), "w").write(a)
    open(os.path.join(args.out, "schema_family.json"), "w").write(b)
    fid, sid, kind = READINGS
    open(os.path.join(args.out, f"readings_{fid}.tex"), "w").write(
        readings(fid, sid, kind, fams, state))
    print(f"wrote examples for {sorted(FAMILIES.values())}, teaser {TEASER}, worlds {WORLDS}, "
          f"readings {fid} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
