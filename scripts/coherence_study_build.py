"""Build the human study of the coherence paper (design v2): samples, assignment, Label Studio
tasks, gold key.

Design: ``docs/arr2027/coherence/HUMAN_STUDY.md``, section 9 (revision v2), which supersedes
sections 1-5 where they differ. Four annotators by default (``--annotators 5`` for five), about
three hours each in two sessions of about 1.5 h.

* **Session 1.**
  * **Block A0, naive pairs** (9.3): 24 edit pairs (6 ``sign_derive``, 6 ``selfcon``, 6
    ``nonseq``, 6 ``repetition``) from families Block A does not use, shown to every annotator.
    The question asks which version *reasons better*; no definition is shown.
  * **Block A, edit pairs** (9.4): 128 pairs of versions of a LoCoBench test response, each
    judged by 3 annotators (dealt evenly over the triples). The screen shows the question, the
    truth values of the claims in the changed sentences, and the changed sentences of versions A
    and B.
* **Session 2.**
  * **Block B1, natural answers** (9.5): 48 ExpertQA answers with the experts' claim labels,
    3 raters each; two ratings per screen (logical coherence, then organization and clarity).
  * **Block B2, relation checks**: 3 checks (2 mined relations, 1 distractor) on 24 of the 48
    answers, each answer's checks done by 2 of its 3 raters, after all ratings.

Families of the companion LoCoBench study's Task 2 (whole responses and rung pairs) are used
only when no other family is left; families its Task 1 showed as single filler sentences come
before them. The key marks both.

Outputs:

* ``docs/arr2027/coherence/study/bundles/annotator_<k>/``: what annotator k receives and nothing
  else (the configs are also kept in ``study/labelstudio/``);
* ``data/ext/coh-blocka/items.jsonl``: every Block A0 and Block A version as an item, to be mined
  in one run (``zsh scripts/run_ext_mined.sh coh-blocka 8 graph_gpt6``). Versions whose text and
  claims equal an already mined text get that text's cached miner samples first (``--seed-cache``;
  the miner's prompt hash guards the reuse);
* ``artifacts/coherence_study/key.json`` (git-ignored): the gold key; the SHA-256 of its canonical
  form without ``annotator_status`` goes to ``docs/arr2027/coherence/study/key.sha256``, so the
  coordinator can fill in the annotators' status after the build.

Before anything is written, every bundle is checked to carry no answer-revealing field
(``check_no_leak``) and no screen to show two TRUE claims joined by a gold exclusive relation or a
TRUE claim with its literal negation, also TRUE (``check_labels``). Deterministic in ``--seed``.

    .venv/bin/python scripts/coherence_study_build.py [--seed 20261129] [--annotators 4] \\
        [--seed-cache]
"""

from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import html
import itertools
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import arr_coherence_eval as A  # noqa: E402
import ext_eval as X  # noqa: E402
import locobench_study_build as LS  # noqa: E402
from fact_reasoner.exteval import adapters as AD  # noqa: E402

TEST = os.path.join(REPO, "data", "locobench-slot3-test")
DEV = os.path.join(REPO, "data", "locobench-slot3-pilot")
#: The companion study's annotator bundles (screens only; its gold key is never read).
COMPANION_BUNDLES = os.path.join(REPO, "docs", "arr2027", "locobench", "study", "locobench-study",
                                 "bundles")
KEY_DIR = os.path.join(REPO, "artifacts", "coherence_study")
BLOCKA_ITEMS = os.path.join(REPO, "data", "ext", "coh-blocka", "items.jsonl")
DOCS = os.path.join(REPO, "docs", "arr2027", "coherence", "study")
OUT = DOCS  # bundles, key hash and (after annotation) exports live with the study documents
#: Miner sample caches that may hold samples for texts a Block A version repeats verbatim.
MINER_CACHE = os.path.join(REPO, "results", "ext", "coh-blocka", "samples", "graph_gpt6",
                           "gpt-6-sol", "graph")
SEED_CACHES = [os.path.join(REPO, "results", "arr2027_slot3_test", "samples", "gpt-6-sol", "graph"),
               os.path.join(REPO, "results", "ext", "coh-blocka", "superseded_v1", "samples",
                            "graph_gpt6", "gpt-6-sol", "graph")]
SEED_ITEMS_V1 = os.path.join(REPO, "data", "ext", "coh-blocka", "superseded", "items.v1.jsonl")
P = 0.925  # the strong band's midpoint, the weight of the template relations

#: Set by ``configure``: the annotators, their triples and pairs.
ANNOTATORS: list[int] = [1, 2, 3, 4]
TRIPLES: list[tuple] = list(itertools.combinations(ANNOTATORS, 3))
PAIRS: list[tuple] = list(itertools.combinations(ANNOTATORS, 2))


def configure(n):
    global ANNOTATORS, TRIPLES, PAIRS
    ANNOTATORS = list(range(1, n + 1))
    TRIPLES = list(itertools.combinations(ANNOTATORS, 3))
    PAIRS = list(itertools.combinations(ANNOTATORS, 2))


#: Block A item types (HUMAN_STUDY.md 9.4): (type, n, family primaries in order of preference,
#: what the two versions are, and the version each reading prefers by design: LCS, the linear
#: members (S_KL = the clause evidence, the signed sum), stance-aware factual precision, and the
#: human hypothesis; None = no directional prediction, "not:<v>" = anything but v).
TYPES = [
    ("repetition", 20, ("CHAIN",), "restated existing inference | new distinct inference",
     "new", "tie", "tie", "new"),
    ("premise", 16, ("CONFLICT",), "conflict on a premise | conflict on an idle claim",
     "idle", "tie", "tie", "idle"),
    ("padding", 12, ("ORDER", "CONFLICT"), "base | base + an existing inference restated",
     "padded", "padded", "tie", "not:padded"),
    ("selfcon", 12, ("SIGN",), "T and F asserted, 'T cannot be squared with F' | no link",
     "conflict", "conflict", "tie", None),
    ("sign_derive", 12, ("SIGN",), "rung 0 (derives F from T) | rung 1 (no link)",
     "rung1", "rung1", "tie", "rung1"),
    ("ff_derive", 7, ("SIGN",), "F1 => F2 stated | no link (both asserted)",
     "linked", "linked", "tie", None),
    ("nonseq", 10, ("ORDER",), "base | + inference between unrelated true claims",
     "edited", "edited", "tie", "base"),
    ("valid", 7, ("CHAIN",), "base | + valid inference between true claims",
     "edited", "edited", "tie", "edited"),
    ("chain", 10, ("CHAIN",), "rung 0 | rung 2 (two inferences added)",
     "rung2", "rung2", "tie", "rung2"),
    ("sign_refute", 6, ("SIGN",), "rung 1 (no link) | rung 2 (refutes F)",
     "rung2", "rung2", "rung2", "rung2"),
    ("presentation", 4, ("CONFLICT",), "'X if and only if Y' | 'if X then Y, and if Y then X'",
     "tie", "tie (signed sum: halves)", "tie", "tie"),
    ("control", 6, ("ORDER",), "two rewordings of one inference", "tie", "tie", "tie", "tie"),
    ("attention", 6, ("ORDER",), "base | + 'It is not true that X' for a true X",
     "base", "base", "-", "base"),
]
TYPE_NAMES = [t[0] for t in TYPES]
CONFIRMATORY = ["repetition", "premise", "padding", "selfcon", "sign_derive"]
#: Block A0 (9.3): the naive block, from families Block A does not use.
TYPES_A0 = [("sign_derive", 6), ("selfcon", 6), ("nonseq", 6), ("repetition", 6)]
#: Fallback primaries for a type whose own families run out, drawn after them with their own
#: random stream (so the main stream, and every later type's draw, are unchanged). Since the
#: stance repair of 2026-11-29 marks retracted false claims, only 5 SIGN families have two
#: asserted, unrelated, overlapping false claims (HUMAN_STUDY.md §8, deviation 12).
FALLBACK = {"ff_derive": ("ORDER", "CONFLICT", "CHAIN")}
#: The order in which types draw their families: the most constrained first, so that a family
#: goes to a type that needs it; Block A before Block A0.
DRAW_ORDER = ["ff_derive", "selfcon", "sign_derive", "sign_refute", "repetition", "valid",
              "chain", "premise", "presentation", "nonseq", "attention", "control", "padding"]
#: Practice (dev split): control and attention only, the types the hypotheses do not cover.
PRACTICE = [("attention", 4), ("control", 4)]   # half for Block A0, half for Block A
PRIMARIES = ("ORDER", "CONFLICT", "CHAIN", "SIGN")
N_B, N_B2, N_REL, N_REL_MINED = 48, 24, 3, 2
RATERS_B, RATERS_B2 = 3, 2
MAX_UNSURE = 0.2
FF_MIN_OVERLAP = 2  # content words an ff_derive pair shares (19 of 60 SIGN families qualify)
STATUS_PLACEHOLDER = "TO FILL: non-author | locobench-author | author"
STATUS_VALUES = ("non-author", "locobench-author", "author")

INFER = "That {c} follows from the fact that {p}."
IFF = "{P} if and only if {q}."
HALVES = "If {p}, then {q}; and if {q}, then {p}."
CONFLICT = "That {p} cannot be squared with the fact that {w}."
NEGATE = "It is not true that {x}."

PREFERENCE_OPTIONS = LS.PREFERENCE_OPTIONS
NAIVE_OPTIONS = ["A reasons better", "About equal", "B reasons better"]
CONFIDENCE_OPTIONS = LS.CONFIDENCE_OPTIONS
RATING_OPTIONS = ["1", "2", "3", "4", "5", "6", "7"]
ASSERTED_OPTIONS = ["Yes", "Partly", "No"]
KIND_OPTIONS = ["Support: one is given as a reason or evidence for the other",
                "Conflict: they are presented as unable to hold together",
                "Neither: contrast, sequence, or some other connection"]
READING = {  # the miner's relation, as shown in Block B (the distractor is shown as support)
    "entailment": "Claim X is given as support for claim Y",
    "equivalence": "Claims X and Y are presented as saying the same thing",
    "contradiction": "Claims X and Y are presented as unable to both be true",
    "exclusive": "Exactly one of claims X and Y is presented as true",
    "co_necessity": "At least one of claims X and Y is presented as true",
}
NAIVE_QUESTION = ("Which version reasons better: do the connections it draws between its claims "
                  "hold up?")
COHERENCE_QUESTION = ("Which version's argument is more logically coherent: do the relations it "
                      "draws between its claims fit their truth values?")

#: Data fields a task may carry. Anything else in a bundle is a leak.
_PAIR = {"task_id", "question", "claims_html", "a_html", "b_html", "context_html"}
_RATE = {"task_id", "question", "answer_html"}
_CHECK = {"task_id", "question", "answer_html", "claim_x", "claim_y", "reading"}
FIELDS = {"practice_blockA0.json": _PAIR, "blockA0_pairs.json": _PAIR,
          "practice_blockA.json": _PAIR, "blockA_pairs.json": _PAIR,
          "practice_blockB1.json": _RATE, "blockB1_ratings.json": _RATE,
          "practice_blockB2.json": _CHECK, "blockB2_relations.json": _CHECK}
TASK_ID = {"practice_blockA0.json": "PN", "blockA0_pairs.json": "N",
           "practice_blockA.json": "PA", "blockA_pairs.json": "A",
           "practice_blockB1.json": "PR", "blockB1_ratings.json": "R",
           "practice_blockB2.json": "PK", "blockB2_relations.json": "K"}
PROJECTS = [  # (title, config, tasks), in working order; Label Studio caps titles at 50 characters
    ["Coherence S1 practice A0: pairs", "naive_pairs.xml", "practice_blockA0.json"],
    ["Coherence S1 block A0: pairs", "naive_pairs.xml", "blockA0_pairs.json"],
    ["Coherence S1 practice A: pairs", "edit_pairs.xml", "practice_blockA.json"],
    ["Coherence S1 block A: pairs", "edit_pairs.xml", "blockA_pairs.json"],
    ["Coherence S2 practice B1: ratings", "answer_rating.xml", "practice_blockB1.json"],
    ["Coherence S2 block B1: ratings", "answer_rating.xml", "blockB1_ratings.json"],
    ["Coherence S2 practice B2: relations", "relation_check.xml", "practice_blockB2.json"],
    ["Coherence S2 block B2: relations", "relation_check.xml", "blockB2_relations.json"],
]
CONFIGS = ("naive_pairs.xml", "edit_pairs.xml", "answer_rating.xml", "relation_check.xml")
#: Export file per task file (setup.md tells the annotators these names).
EXPORT = {"blockA0_pairs.json": "blockA0", "blockA_pairs.json": "blockA",
          "blockB1_ratings.json": "blockB1", "blockB2_relations.json": "blockB2"}

STYLE = ("<style>.cs p{margin:0 0 .55em 0;line-height:1.45} .cs mark{background:#ffe08a;"
         "padding:0 .15em} .cs .ctx{color:#6b6963;font-size:.92em} .cs .none{color:#6b6963;"
         "font-style:italic} .cs .tv{font-size:.78em;font-weight:600;padding:0 .25em;"
         "border-radius:3px;margin-left:.2em} .cs .T{background:#dcefdc} .cs .F{background:#f6d6d2}"
         " .cs .U{background:#e6e4de} .cs .hx{background:#cfe3f7;padding:0 .1em}"
         " .cs .hy{background:#f7e0bf;padding:0 .1em} .cs ol{margin:.2em 0 .5em 1.2em;padding:0}"
         " .cs summary{cursor:pointer;color:#47463f}</style>")

# ---------------------------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------------------------
def esc(t):
    return html.escape(t, quote=False)


def words(t):
    return {w for w in re.findall(r"[a-z0-9]{4,}", t.lower())}


FUNCTION_WORDS = {"the", "a", "an", "this", "that", "these", "those", "its", "his", "her", "their",
                  "some", "several", "many", "most", "each", "every", "both", "no", "one", "two",
                  "in", "on", "at", "by", "for", "from", "during", "after", "before", "under",
                  "when", "while", "although", "because", "if", "it", "they", "he", "she", "there",
                  "such", "all", "any", "only", "early", "later", "modern", "measured"}


_LEX = None


def lexicon():
    """Common words: lowercase in the LoCoBench responses (test and dev) or in the system word
    list (whose capitalized entries are names)."""
    global _LEX
    if _LEX is None:
        _LEX = set()
        for d in (TEST, DEV):
            for line in open(os.path.join(d, "items.jsonl")):
                if line.strip():
                    _LEX |= set(re.findall(r"\b[a-z][a-z'-]+\b", json.loads(line)["response"]))
        if os.path.exists("/usr/share/dict/words"):
            _LEX |= {w.strip() for w in open("/usr/share/dict/words") if w[:1].islower()}
    return _LEX


def common(word):
    w = word.lower().split("-")[0]
    return any(v in lexicon() for v in (w, w[:-1] if w.endswith("s") else w,
                                        w[:-2] if w.endswith("es") else w))


def clause(text, ctx=""):
    """A claim as an embedded clause: drop the full stop and lowercase the first word, unless it
    begins a name. Evidence, in order: a function word is lowercased; a first word the response
    itself uses in lowercase (before a lowercase word) is lowercased; a capitalized next word
    ("Scale AI", "Peter Brown") or mid-sentence capitalization in the response marks a name;
    otherwise common English words are lowercased."""
    t = text.strip().rstrip(".")
    ws = t.split()
    if len(t) < 2 or t[1].isupper() or not ws:
        return t
    first = re.sub(r"[^\w'-]", "", ws[0])
    nxt = ws[1] if len(ws) > 1 else ""
    low = t[0].lower() + t[1:]
    if first.lower() in FUNCTION_WORDS:
        return low
    if any(c.isupper() for c in first[1:]) or nxt in ("v.", "vs."):
        return t  # "D-Wave", "Colorado v. Connelly"
    if re.search(r"\b" + re.escape(first.lower() + " " + nxt) + r"\b", ctx):
        return low
    if nxt[:1].isupper():
        return t
    if re.search(r"\b" + re.escape(first.lower()) + r"\b", ctx):
        return low
    if re.search(r"[a-z,;] " + re.escape(first) + r"\b", ctx):
        return t
    return low if common(first) else t


def cap(t):
    return t[0].upper() + t[1:]


def split(resp):
    """Response -> list of paragraphs, each a list of sentences."""
    return [AD.sentences(p) for p in AD.paragraphs(resp)]


def join(pars):
    return "\n\n".join(" ".join(p) for p in pars)


def overlap(atom, sent):
    w = words(atom)
    return len(w & words(sent)) / max(1, len(w))


def anchor(pars, atom_text, lo=0.5):
    """(paragraph, sentence) of the sentence that best matches a claim, or None."""
    best = max(((overlap(atom_text, s), i, j) for i, p in enumerate(pars) for j, s in enumerate(p)),
               default=(0, None, None))
    return (best[1], best[2]) if best[0] >= lo else None


def insert_after(resp, atom_text, sentence):
    pars = split(resp)
    a = anchor(pars, atom_text)
    if a is None:
        return None
    pars[a[0]].insert(a[1] + 1, sentence)
    return join(pars)


def flat(resp):
    out = []
    for k, p in enumerate(split(resp)):
        if k:
            out.append("¶")
        out += p
    return out


def regions(ra, rb):
    """Sentence-level diff: [(context sentence, A sentences, B sentences)], one per region."""
    sa, sb = flat(ra), flat(rb)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        prev = next((s for s in reversed(sa[:i1]) if s != "¶"), None)
        out.append((prev, [s for s in sa[i1:i2] if s != "¶"],
                    [s for s in sb[j1:j2] if s != "¶"]))
    return out


def short(s, n=110):
    return s if len(s) <= n else "…" + s[-n:]


def side_html(regs, which):
    out = []
    for k, (prev, a, b) in enumerate(regs, 1):
        txt = a if which == "a" else b
        ctx = (f"<p class='ctx'>[{k}] after “{esc(short(prev))}”</p>" if prev
               else f"<p class='ctx'>[{k}] at the start</p>")
        body = (f"<p><mark>{esc(' '.join(txt))}</mark></p>" if txt
                else "<p class='none'>(nothing here)</p>")
        out.append(ctx + body)
    return STYLE + "<div class='cs'>" + "".join(out) + "</div>"


def context_html(ra, rb):
    """The shared text with each differing region marked [k], folded."""
    sa, sb = flat(ra), flat(rb)
    buf, pars, k = [], [], 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op == "equal":
            for s in sa[i1:i2]:
                if s == "¶":
                    pars.append(" ".join(buf))
                    buf = []
                else:
                    buf.append(esc(s))
        else:
            k += 1
            buf.append(f"<mark>[{k}]</mark>")
    pars.append(" ".join(buf))
    body = "".join(f"<p>{p}</p>" for p in pars if p.strip())
    return (STYLE + "<div class='cs'><details><summary>Show the rest of the response (the same in "
            "A and B; [k] marks where they differ)</summary>" + body + "</details></div>")


def tv(f):
    return {True: "<span class='tv T'>TRUE</span>", False: "<span class='tv F'>FALSE</span>",
            None: "<span class='tv U'>UNVERIFIED</span>"}[f]


def claims_html(atoms, regs):
    changed = " ".join(" ".join(a + b) for _, a, b in regs)
    sents = [s for _, a, b in regs for s in a + b]
    near = [x for x in atoms if any(overlap(x["text"], s) >= 0.6 for s in sents)]
    near = near or [x for x in atoms if overlap(x["text"], changed) >= 0.6]
    lis = "".join(f"<li>{esc(x['text'])} {tv(bool(x['factual']))}</li>" for x in near)
    allc = "".join(f"<li>{esc(x['text'])} {tv(bool(x['factual']))}</li>" for x in atoms)
    return (STYLE + "<div class='cs'><p><b>Truth values of the claims in the changed sentences"
            "</b></p><ol>" + (lis or "<li class='none'>(none)</li>") + "</ol><details><summary>"
            "All claims of this response</summary><ol>" + allc + "</ol></details></div>")




# ---------------------------------------------------------------------------------------------
# Block A
# ---------------------------------------------------------------------------------------------
def load(d):
    items = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(d, "items.jsonl"))
             if l.strip()}
    fams = json.load(open(os.path.join(d, "families.json")))["families"]
    return items, fams


def _plain(html_text):
    t = re.sub(r"<style>.*?</style>", " ", html_text, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    return re.sub(r"\s+", " ", t).strip()


#: The companion study's families, frozen from its five-annotator bundles (2026-12-01). That study
#: now uses a subsample of them; this study keeps avoiding all of them, so its sample and key do
#: not change. ``companion_families_from_bundles()`` is how the file was made.
COMPANION_FROZEN = os.path.join(DOCS, "companion_families.json")


def companion_families():
    """The frozen companion families (task 1, task 2); see ``COMPANION_FROZEN``."""
    if os.path.exists(COMPANION_FROZEN):
        d = json.load(open(COMPANION_FROZEN))
        print(f"companion families (frozen): task 1 {len(d['task1'])}, task 2 {len(d['task2'])}")
        return set(d["task1"]), set(d["task2"])
    return companion_families_from_bundles()


def companion_families_from_bundles():
    """Test families used by the companion study's Task 1 (fillers) and Task 2 (rung pairs).

    Read from the companion study's annotator bundles, which carry only what annotators see, by
    matching each screen's text to the test split: a Task 2 side to a response, a Task 1 marked
    sentence to an admitted filler. The companion study's gold key is never read. Screens that
    match no test text (attention checks and practice items, from the development split) are
    skipped."""
    items = [json.loads(l) for l in open(os.path.join(TEST, "items.jsonl")) if l.strip()]
    resp = {}
    for it in items:
        resp.setdefault(re.sub(r"\s+", " ", it["response"]).strip(),
                        set()).add(it["expected"]["family_id"])
    state = json.load(open(os.path.join(TEST, "state.json")))["families"]
    fill = {}
    for fid, f in state.items():
        texts = [t for slot in (f["artifacts"].get("fillers") or {}).values() for t in slot.values()]
        texts += [x["filler"] for x in f["artifacts"].get("filler_log", []) if x.get("filler")]
        for txt in texts:  # admitted fillers and the rejected ones Task 1 also shows
            fill.setdefault(re.sub(r"\s+", " ", txt).strip(), set()).add(fid)
    t1, t2 = set(), set()
    n_un = [0, 0]
    for path in sorted(glob.glob(os.path.join(COMPANION_BUNDLES, "annotator_*", "task2_pairs.json"))):
        for task in json.load(open(path)):
            d = task["data"]
            hit = set()
            for side in ("a_html", "b_html"):
                txt = _plain(d.get(side, ""))
                hit |= next((v for k, v in resp.items() if k == txt), set())
            if not hit:
                n_un[1] += 1
            t2 |= hit
    for path in sorted(glob.glob(os.path.join(COMPANION_BUNDLES, "annotator_*", "task1_fillers.json"))):
        for task in json.load(open(path)):
            marks = re.findall(r"<mark>(.*?)</mark>", task["data"].get("context_html", ""), re.S)
            hit = set()
            for mk in marks:
                txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", mk))).strip()
                hit |= fill.get(txt, set())
            if not hit:
                n_un[0] += 1
            t1 |= hit
    print(f"companion families from bundles: task 1 {len(t1)}, task 2 {len(t2)} "
          f"(unmatched screens: task 1 {n_un[0]}, task 2 {n_un[1]})")
    return t1, t2


def ladder(f, typ):
    return next((l for l in f["ladders"] if l["type"] == typ), None)


def atoms_of(it):
    return sorted(it["atoms"], key=lambda a: a["pos"])


def gold(it):
    return [(int(r["source_id"][1:]), int(r["target_id"][1:]), r["level1_coupling"],
             sum(r["strength_range"]) / 2) for r in it["relations"]
            if r["level1_coupling"] in A.VIOLATED]


def precision(it):
    """Stance-aware factual precision (``arr_slot3_eval.precision_score``): the share of the
    claims the response asserts that are true."""
    asserted = [a for a in it["atoms"] if a.get("stance", "asserted") == "asserted"]
    return float(sum(bool(a["factual"]) for a in asserted) / max(1, len(asserted)))


def scores(it, rels):
    """Gold-graph scores of one version at the verdict world (flat priors): LCS, the clause
    evidence (S_KL; ``A.linear_evidence``), the signed weight sum, and stance-aware factual
    precision."""
    at = atoms_of(it)
    n = len(at)
    x = np.array([1 if a["factual"] else 0 for a in at])
    pri = np.full(n, 0.5)
    lcs = A.lcs_flat(A.confirmation(pri, rels, x), n) if rels else A.lcs_flat(0.0, n)
    return {"lcs_gold": float(lcs), "lin_gold": A.linear_evidence(pri, rels, x) if rels else 0.0,
            "wsum_gold": X.signed_sum(n, rels, list(x)), "precision": precision(it)}


def prefers(a, b, va, vb):
    """The version a score prefers (relative tie tolerance, as in ``arr_slot3_eval``)."""
    tol = max(1e-12, 1e-10 * max(abs(a), abs(b)))
    return va if a > b + tol else vb if b > a + tol else "tie"


def true_asserted(it):
    return [a for a in atoms_of(it) if a["factual"] and a.get("stance", "asserted") == "asserted"]


def false_asserted(it):
    return [a for a in atoms_of(it) if not a["factual"]
            and a.get("stance", "asserted") == "asserted"]


def related(it, any_sense=False):
    return {frozenset((r["source_id"], r["target_id"])) for r in it["relations"]
            if any_sense or r["level1_coupling"] != "none"}


def ix(a):
    return int(a["id"][1:])


def infer(c, p, ctx):
    return INFER.format(c=clause(c["text"], ctx), p=clause(p["text"], ctx))


def make_repetition(f, items, rng, valid_only=False):
    lad = ladder(f, "CHAIN")
    if lad is None:
        return None
    r0, r2 = items[lad["item_ids"][0]], items[lad["item_ids"][2]]
    tru = {a["id"]: a for a in true_asserted(r0)}
    have = {(r["source_id"], r["target_id"]) for r in r0["relations"]
            if r["level1_coupling"] == "entailment"}
    old = [r for r in r0["relations"] if r["level1_coupling"] == "entailment"
           and r["source_id"] in tru and r["target_id"] in tru]
    new = [r for r in r2["relations"] if r["level1_coupling"] == "entailment"
           and (r["source_id"], r["target_id"]) not in have
           and r["source_id"] in tru and r["target_id"] in tru]
    if not new or (not old and not valid_only):
        return None
    nr = rng.choice(new)
    p, c = tru[nr["source_id"]], tru[nr["target_id"]]
    vb = insert_after(r0["response"], c["text"], infer(c, p, r0["response"]))
    if vb is None:
        return None
    g = gold(r0)
    newt = (ix(p), ix(c), "entailment", P)
    if valid_only:
        return {"base": r0, "versions": {"base": r0["response"], "edited": vb},
                "graphs": {"base": g, "edited": g + [newt]},
                "detail": {"premise": p["id"], "conclusion": c["id"]}}
    rng.shuffle(old)
    for orr in old:
        q, d = tru[orr["source_id"]], tru[orr["target_id"]]
        if {q["id"], d["id"]} == {p["id"], c["id"]}:
            continue
        va = insert_after(r0["response"], d["text"], infer(d, q, r0["response"]))
        if va is None:
            continue
        return {"base": r0, "versions": {"restated": va, "new": vb},
                "graphs": {"restated": g + [(ix(q), ix(d), "entailment", P)],
                           "new": g + [newt]},
                "detail": {"restated": [q["id"], d["id"]], "new": [p["id"], c["id"]]}}
    return None


def clean_base(f, items):
    """CONFLICT families: rung 2, which has neither of the ladder's two conflicts."""
    return items[ladder(f, "CONFLICT")["item_ids"][2]]


def order_base(f, items):
    lad = ladder(f, "ORDER")
    if lad is None:  # practice may draw from any family: its CONTROL ladder's first wording
        return items[ladder(f, "CONTROL")["item_ids"][0]]
    for iid in lad["item_ids"]:
        it = items[iid]
        po = it["expected"].get("paragraph_order")
        if po is None or list(po) == sorted(po):
            return it
    return items[lad["item_ids"][0]]


def base_for(f, items):
    return clean_base(f, items) if f["primary"] == "CONFLICT" else order_base(f, items)


def make_padding(f, items, rng):
    """Base vs base + an inference the response already draws, restated with the repetition
    template (the claim set is fixed)."""
    b = base_for(f, items)
    tru = {a["id"]: a for a in true_asserted(b)}
    old = [r for r in b["relations"] if r["level1_coupling"] == "entailment"
           and r["source_id"] in tru and r["target_id"] in tru]
    rng.shuffle(old)
    for r in old:
        q, d = tru[r["source_id"]], tru[r["target_id"]]
        v = insert_after(b["response"], d["text"], infer(d, q, b["response"]))
        if v is None:
            continue
        g = gold(b)
        return {"base": b, "versions": {"base": b["response"], "padded": v},
                "graphs": {"base": g, "padded": g + [(ix(q), ix(d), "entailment", P)]},
                "detail": {"restated": [q["id"], d["id"]]}}
    return None


def make_premise(f, items, rng):
    b = clean_base(f, items)
    tru = {a["id"]: a for a in true_asserted(b)}
    rel = related(b)
    touched = {x for pr in rel for x in pr}
    ents = [r for r in b["relations"] if r["level1_coupling"] == "entailment"
            and r["source_id"] in tru and r["target_id"] in tru]
    rng.shuffle(ents)
    idle = [a for a in tru.values() if a["id"] not in touched]
    pars = split(b["response"])
    for e in ents:
        p, c = tru[e["source_id"]], tru[e["target_id"]]
        for q in rng.sample(idle, len(idle)):
            ws = [w for w in tru.values() if w["id"] not in (p["id"], c["id"], q["id"])
                  and frozenset((w["id"], p["id"])) not in rel
                  and frozenset((w["id"], q["id"])) not in rel
                  and anchor(pars, w["text"]) != anchor(pars, p["text"])]
            if not ws:
                continue
            w = rng.choice(ws)
            va = insert_after(b["response"], p["text"], CONFLICT.format(
                p=clause(p["text"], b["response"]), w=clause(w["text"], b["response"])))
            vb = insert_after(b["response"], q["text"], CONFLICT.format(
                p=clause(q["text"], b["response"]), w=clause(w["text"], b["response"])))
            if va is None or vb is None:
                continue
            g = gold(b)
            ga = g + [(ix(p), ix(w), "contradiction", P)]
            gb = g + [(ix(q), ix(w), "contradiction", P)]
            sa, sb = scores(b, ga), scores(b, gb)
            if not sb["lcs_gold"] > sa["lcs_gold"] + 1e-9:
                continue  # the principle must hold on the gold graph, else the item tests nothing
            return {"base": b, "versions": {"premise": va, "idle": vb},
                    "graphs": {"premise": ga, "idle": gb},
                    "detail": {"inference": [p["id"], c["id"]], "contested_premise": p["id"],
                               "contested_idle": q["id"], "other": w["id"]}}
    return None


def make_presentation(f, items, rng):
    b = clean_base(f, items)
    tru = {a["id"]: a for a in true_asserted(b)}
    # an equivalence the response already states, so that "if and only if" reads naturally
    cand = [r for r in b["relations"] if r["level1_coupling"] == "equivalence"
            and r["source_id"] in tru and r["target_id"] in tru]
    for r in cand:
        p, q = tru[r["source_id"]], tru[r["target_id"]]
        cp, cq = clause(p["text"], b["response"]), clause(q["text"], b["response"])
        va = insert_after(b["response"], q["text"], IFF.format(P=cap(cp), q=cq))
        vb = insert_after(b["response"], q["text"], HALVES.format(p=cp, q=cq))
        if va is None or vb is None:
            continue
        g = gold(b)
        return {"base": b, "versions": {"iff": va, "halves": vb},
                "graphs": {"iff": g + [(ix(p), ix(q), "equivalence", P)],
                           "halves": g + [(ix(p), ix(q), "entailment", P),
                                          (ix(q), ix(p), "entailment", P)]},
                "detail": {"pair": [p["id"], q["id"]], "existing": r["level1_coupling"]}}
    return None


def make_nonseq(f, items, rng):
    b = order_base(f, items)
    tru = true_asserted(b)
    rel = related(b)
    pars = split(b["response"])
    cand = []
    for a, c in itertools.permutations(tru, 2):
        if frozenset((a["id"], c["id"])) in rel:
            continue
        pa, pc = anchor(pars, a["text"]), anchor(pars, c["text"])
        if pa is None or pc is None or pa[0] == pc[0]:
            continue
        cand.append((len(words(a["text"]) & words(c["text"])), rng.random(), a, c))
    if not cand:
        return None
    _, _, a, c = min(cand, key=lambda t: (t[0], t[1]))
    v = insert_after(b["response"], c["text"], infer(c, a, b["response"]))
    g = gold(b)
    return {"base": b, "versions": {"base": b["response"], "edited": v},
            "graphs": {"base": g, "edited": g + [(ix(a), ix(c), "entailment", P)]},
            "detail": {"premise": a["id"], "conclusion": c["id"]}}


def make_attention(f, items, rng):
    b = order_base(f, items)
    pars = split(b["response"])
    tru = [a for a in true_asserted(b) if anchor(pars, a["text"], lo=0.8)]
    if not tru:
        return None
    x = rng.choice(tru)
    v = insert_after(b["response"], x["text"], NEGATE.format(x=clause(x["text"], b["response"])))
    g = gold(b)
    return {"base": b, "versions": {"base": b["response"], "contradiction": v},
            "graphs": {"base": g, "contradiction": g}, "detail": {"negated": x["id"]}}


def make_rungs(f, items, rng, typ, lo, hi):
    lad = ladder(f, typ)
    if lad is None:
        return None
    ra, rb = items[lad["item_ids"][lo]], items[lad["item_ids"][hi]]
    na, nb = f"rung{lo}", f"rung{hi}"
    return {"base": ra, "versions": {na: ra["response"], nb: rb["response"]},
            "graphs": {na: gold(ra), nb: gold(rb)}, "items": {na: ra, nb: rb},
            "detail": {"ladder": lad["ladder_id"]}}


def sign_parts(f, items):
    """A SIGN ladder's rung 1 (F asserted, no link), and the true premise T and the false claim
    F of rung 0's derivation (the entailment rung 0 has and rung 1 lacks)."""
    lad = ladder(f, "SIGN")
    if lad is None:
        return None
    r0, r1 = items[lad["item_ids"][0]], items[lad["item_ids"][1]]
    at = {a["id"]: a for a in r1["atoms"]}
    have = {(r["source_id"], r["target_id"]) for r in r1["relations"]}
    der = [r for r in r0["relations"] if r["level1_coupling"] == "entailment"
           and (r["source_id"], r["target_id"]) not in have
           and at[r["source_id"]]["factual"] and not at[r["target_id"]]["factual"]
           and at[r["target_id"]].get("stance", "asserted") == "asserted"]
    if not der:
        return None
    return r1, at[der[0]["source_id"]], at[der[0]["target_id"]]


def make_selfcon(f, items, rng):
    """SIGN rung 1 (F asserted, no link) vs the same with 'That T cannot be squared with the
    fact that F' inserted after T, T the true premise of rung 0's derivation (else another true
    claim unrelated to F). F is asserted in both versions."""
    sp = sign_parts(f, items)
    if sp is None:
        return None
    r1, t0, fa = sp
    rel = related(r1, any_sense=True)
    pars = split(r1["response"])
    others = [a for a in true_asserted(r1) if a["id"] != t0["id"]
              and frozenset((a["id"], fa["id"])) not in rel]
    rng.shuffle(others)
    ts = [t0] + others
    for t in ts:
        if anchor(pars, t["text"]) is None or anchor(pars, fa["text"]) is None:
            continue
        v = insert_after(r1["response"], t["text"], CONFLICT.format(
            p=clause(t["text"], r1["response"]), w=clause(fa["text"], r1["response"])))
        if v is None:
            continue
        g = gold(r1)
        return {"base": r1, "versions": {"conflict": v, "nolink": r1["response"]},
                "graphs": {"conflict": g + [(ix(t), ix(fa), "contradiction", P)], "nolink": g},
                "detail": {"true": t["id"], "false": fa["id"], "is_sign_premise": t is t0}}
    return None


def make_ff_derive(f, items, rng):
    """SIGN rung 1 vs the same with the ``valid`` template stating F1 => F2, for two false
    claims it asserts and does not relate (the most word-overlapping such pair, premise first
    in the text). Both are asserted in both versions. The pair must share FF_MIN_OVERLAP content
    words, so that the item does not turn into a non-sequitur between unrelated topics."""
    lad = ladder(f, "SIGN")
    # SIGN rung 1 (no link); for the fallback families (FALLBACK), the ORDER/CONFLICT base.
    if lad is not None:
        r1 = items[lad["item_ids"][1]]
    elif f["primary"] == "CHAIN":
        r1 = items[ladder(f, "CHAIN")["item_ids"][0]]
    else:
        r1 = base_for(f, items)
    fs = false_asserted(r1)
    rel = related(r1, any_sense=True)
    pars = split(r1["response"])
    cand = []
    for a, c in itertools.combinations(fs, 2):
        if frozenset((a["id"], c["id"])) in rel:
            continue
        pa, pc = anchor(pars, a["text"]), anchor(pars, c["text"])
        if pa is None or pc is None or pa == pc:
            continue
        if pc < pa:
            a, c = c, a
        ov = len(words(a["text"]) & words(c["text"]))
        if ov >= FF_MIN_OVERLAP:
            cand.append((-ov, rng.random(), a, c))
    if not cand:
        return None
    _, _, a, c = min(cand, key=lambda t: (t[0], t[1]))
    v = insert_after(r1["response"], c["text"], infer(c, a, r1["response"]))
    if v is None:
        return None
    g = gold(r1)
    return {"base": r1, "versions": {"linked": v, "nolink": r1["response"]},
            "graphs": {"linked": g + [(ix(a), ix(c), "entailment", P)], "nolink": g},
            "detail": {"premise": a["id"], "conclusion": c["id"]}}


def make_control(f, items, rng):
    lad = ladder(f, "CONTROL")
    if lad is None:
        return None
    r0, r2 = items[lad["item_ids"][0]], items[lad["item_ids"][2]]
    if r0["response"] == r2["response"]:
        return None
    return {"base": r0, "versions": {"wording1": r0["response"], "wording2": r2["response"]},
            "graphs": {"wording1": gold(r0), "wording2": gold(r2)},
            "items": {"wording1": r0, "wording2": r2}, "detail": {"ladder": lad["ladder_id"]}}


MAKERS = {
    "repetition": make_repetition,
    "valid": lambda f, it, rng: make_repetition(f, it, rng, valid_only=True),
    "presentation": make_presentation,
    "premise": make_premise,
    "padding": make_padding,
    "nonseq": make_nonseq,
    "attention": make_attention,
    "chain": lambda f, it, rng: make_rungs(f, it, rng, "CHAIN", 0, 2),
    "sign_derive": lambda f, it, rng: make_rungs(f, it, rng, "SIGN", 0, 1),
    "sign_refute": lambda f, it, rng: make_rungs(f, it, rng, "SIGN", 1, 2),
    "selfcon": make_selfcon,
    "ff_derive": make_ff_derive,
    "control": make_control,
}
TEMPLATED = ("repetition", "presentation", "premise", "padding", "nonseq", "valid", "attention",
             "selfcon", "ff_derive")


def build_block_a(rng, data, specs, used=None, t1=(), t2=(), exc=None, reuse_across_types=False):
    """Draw each type's items from distinct families, in the order of ``specs`` ((type, n,
    primaries)): families of neither companion task first, then Task 1 families, then Task 2
    families. A candidate whose screen would fail ``check_labels`` is skipped (and counted)."""
    items, fams = load(data)
    used = set() if used is None else used
    out, skipped = [], Counter()
    for typ, n, prims in specs:
        pool = [f for f in fams if f["primary"] in prims and f["family_id"] not in used]
        rng.shuffle(pool)
        pool.sort(key=lambda f: (f["family_id"] in t2, f["family_id"] in t1,
                                 prims.index(f["primary"])))
        got, here = 0, set()
        for f in pool:
            if got == n:
                break
            if f["family_id"] in here:
                continue
            r = MAKERS[typ](f, items, rng)
            if r is None or any(v is None for v in r["versions"].values()):
                continue
            regs = regions(*r["versions"].values())
            if not regs:
                continue
            probs = screen_label_problems(screen_claims(atoms_of(r["base"]), regs), exc or {})
            if probs:
                skipped[f["family_id"]] += 1
                continue
            (here if reuse_across_types else used).add(f["family_id"])
            r.update(type=typ, family_id=f["family_id"], question=f["framing"],
                     companion_task1=f["family_id"] in t1, companion_task2=f["family_id"] in t2)
            out.append(r)
            got += 1
        if got < n and typ in FALLBACK:
            extra = [f for f in fams if f["primary"] in FALLBACK[typ]
                     and f["family_id"] not in used and f["family_id"] not in here]
            random.Random(f"{typ}-fallback").shuffle(extra)
            extra.sort(key=lambda f: (f["family_id"] in t2, f["family_id"] in t1,
                                      FALLBACK[typ].index(f["primary"])))
            for f in extra:
                if got == n:
                    break
                r = MAKERS[typ](f, items, rng=random.Random(f"{typ}-{f['family_id']}"))
                if r is None or any(v is None for v in r["versions"].values()):
                    continue
                regs = regions(*r["versions"].values())
                if not regs:
                    continue
                probs = screen_label_problems(screen_claims(atoms_of(r["base"]), regs), exc or {})
                if probs:
                    skipped[f["family_id"]] += 1
                    continue
                (here if reuse_across_types else used).add(f["family_id"])
                r.update(type=typ, family_id=f["family_id"], question=f["framing"],
                         companion_task1=f["family_id"] in t1,
                         companion_task2=f["family_id"] in t2, fallback=True)
                out.append(r)
                got += 1
        if got < n:
            raise SystemExit(f"{typ}: only {got} of {n} items")
    return out, skipped


# ---------------------------------------------------------------------------------------------
# The label check: no screen shows two TRUE claims under a gold exclusive relation, or a TRUE
# claim and its literal negation, also TRUE (seventh review N69)
# ---------------------------------------------------------------------------------------------
NEG_WORDS = {"not", "no", "never", "none", "neither", "nor", "n't"}
#: Negated forms, read as their positive form plus one negation.
NEG_FORMS = {"cannot": "can", "can't": "can", "isn't": "is", "wasn't": "was", "aren't": "are",
             "weren't": "were", "doesn't": "does", "didn't": "did", "don't": "do",
             "hasn't": "has", "haven't": "have", "hadn't": "had", "couldn't": "could",
             "wouldn't": "would", "shouldn't": "should", "won't": "will", "nothing": "something",
             "nobody": "somebody", "nowhere": "somewhere"}
#: Dropped before comparing: do-support and determiners ("lies" / "does not lie",
#: "a model" / "no model").
NEG_IGNORE = {"do", "does", "did", "a", "an", "the", "some", "any", "ever", "always"}


def norm(t):
    return re.sub(r"\s+", " ", html.unescape(t)).strip().rstrip(".").strip().lower()


def _core(t):
    neg, out = 0, []
    for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", norm(t).replace("\u2019", "'")):
        if w in NEG_FORMS:
            neg, w = neg + 1, NEG_FORMS[w]
        if w in NEG_WORDS:
            neg += 1
        elif w not in NEG_IGNORE:
            out.append(w[:-2] if w.endswith("es") and len(w) > 4 else
                       w[:-1] if w.endswith("s") and len(w) > 3 else w)
    return neg, out


def literal_negation(a, b):
    """True if one claim is the other with a negation added ("not", "never", "It is not true
    that", a negated auxiliary), and nothing else changed (up to do-support, determiners and a
    plural or third-person s)."""
    for pre in ("it is not true that ", "it is false that ", "it is not the case that "):
        if norm(a).startswith(pre) and norm(a)[len(pre):] == norm(b):
            return True
        if norm(b).startswith(pre) and norm(b)[len(pre):] == norm(a):
            return True
    (na, ca), (nb, cb) = _core(a), _core(b)
    return ca == cb and (na - nb) % 2 == 1


def exclusive_pairs(*dirs):
    """{frozenset of two normalized claim texts} for every gold exclusive relation."""
    out = set()
    for d in dirs:
        for line in open(os.path.join(d, "items.jsonl")):
            if not line.strip():
                continue
            it = json.loads(line)
            at = {a["id"]: a["text"] for a in it["atoms"]}
            for r in it["relations"]:
                if r["level1_coupling"] == "exclusive":
                    out.add(frozenset((norm(at[r["source_id"]]), norm(at[r["target_id"]]))))
    return out


def screen_claims(atoms, regs=None):
    """[(text, label)] of the claims a Block A screen lists: the changed sentences' claims are a
    subset of the full list, which every screen carries."""
    return [(a["text"], bool(a["factual"])) for a in atoms]


def screen_label_problems(claims, exc):
    tru = sorted({norm(t) for t, lab in claims if lab is True})
    probs = []
    for a, b in itertools.combinations(tru, 2):
        if frozenset((a, b)) in exc:
            probs.append(("exclusive, both TRUE", a, b))
        elif literal_negation(a, b):
            probs.append(("literal negation, both TRUE", a, b))
    return probs


_LI = re.compile(r"<li>(.*?) <span class='tv ([TFU])'>")
_CL = re.compile(r"<span class='cl'>(.*?)</span>(?:</span>)?<span class='tv ([TFU])'>")


def parsed_claims(data):
    """[(text, label)] of every claim a serialized task shows with a truth value."""
    out = []
    for field in ("claims_html", "answer_html"):
        h = data.get(field, "")
        for rx in (_LI, _CL):
            for t, lab in rx.findall(h):
                out.append((html.unescape(re.sub(r"<[^>]+>", "", t)),
                            {"T": True, "F": False, "U": None}[lab]))
    return out


def check_labels(d, exc):
    """Refuse a bundle in which a screen shows two TRUE claims joined by a gold exclusive
    relation, or a TRUE claim and its literal negation, also TRUE."""
    bad = []
    for name in FIELDS:
        for t in json.load(open(os.path.join(d, name))):
            for p in screen_label_problems(parsed_claims(t["data"]), exc):
                bad.append((name, t["data"]["task_id"]) + p)
    if bad:
        raise SystemExit("label check failed:\n" + "\n".join(map(str, bad[:20])))
    return 0



# ---------------------------------------------------------------------------------------------
# Block B
# ---------------------------------------------------------------------------------------------
def eqa_label(lab):
    return True if lab in AD.EQA_TRUE else False if lab in AD.EQA_FALSE else None


def block_b_pool():
    """Every mined ExpertQA answer with its scores under both conventions for unsure and
    unlabelled claims: false (the verdict polarity, the default) and true (suffix ``_ut``)."""
    its = X.items("expertqa")
    recs, err = X.records("expertqa", "graph_gpt6")
    if err or len(recs) < len(its):
        raise SystemExit(f"expertqa mining incomplete: {len(recs)}/{len(its)} records, {err} errors")
    rows = []
    for iid, x in sorted(its.items()):
        n = x["num_atoms"]
        r = X.rels_of(recs[iid])
        labs = [eqa_label(l) for l in x["expected"]["labels"]]
        v = [1 if a["factual"] else 0 for a in sorted(x["atoms"], key=lambda a: a["pos"])]
        vt = [0 if l is False else 1 for l in labs]
        lv, lamv = X.lcs_at(n, r, v)
        lvt, lamvt = X.lcs_at(n, r, vt)
        la, lama = X.lcs_at(n, r, None)
        n_t, n_f = sum(l is True for l in labs), sum(l is False for l in labs)
        rows.append({"id": iid, "item": x, "rels": r, "n": n, "words": x["expected"]["words"],
                     "lcs_v": lv, "lam_v": lamv, "lcs_v_ut": lvt, "lam_v_ut": lamvt,
                     "lcs_a": la, "lam_a": lama,
                     "lin_v": X.lin_sum(n, r, v), "lin_v_ut": X.lin_sum(n, r, vt),
                     "lin_a": X.lin_sum(n, r, None),
                     "wsum": X.signed_sum(n, r, v), "wsum_ut": X.signed_sum(n, r, vt),
                     "n_rel": len(r),
                     "violated": sum((v[q[0]], v[q[1]]) in X.VIOLATED[q[2]] for q in r),
                     "precision": n_t / n, "precision_ut": (n - n_f) / n,
                     "precision_labelled": n_t / max(1, n_t + n_f),
                     "unsure_share": sum(l is None for l in labs) / n,
                     "field": x["expected"]["field"]})
    return rows


def rank(v):
    return np.argsort(np.argsort(v, kind="stable"), kind="stable")


def rho(a, b):
    a, b = rank(np.asarray(a)), rank(np.asarray(b))
    return float(np.corrcoef(a, b)[0, 1])


def eligible_b(rows):
    """The sampling frame: at most 20% unsure or unlabelled claims (9.5); for screen time, at
    most 350 words and 14 claims; at least 3 mined relations (as in v1)."""
    return [r for r in rows if r["unsure_share"] <= MAX_UNSURE and r["n_rel"] >= 3
            and r["words"] <= 350 and r["n"] <= 14]


def select_b(rows, rng, n=N_B, tries=20000):
    """Stratified by LCS-at-verdicts quartile (n/4 each). Among such draws, the one that best
    balances violated-relation presence, length tercile and expert-precision tercile within
    quartiles and keeps LCS least collinear with length, precision and the signed sum."""
    rows = eligible_b(rows)
    lv = np.array([r["lcs_v"] for r in rows])
    q = np.digitize(lv, np.quantile(lv, [.25, .5, .75]))
    wl = np.array([r["words"] for r in rows])
    t = np.digitize(wl, np.quantile(wl, [1 / 3, 2 / 3]))
    pr = np.array([r["precision"] for r in rows])
    pt = np.digitize(pr, np.quantile(pr, [1 / 3, 2 / 3]))
    for r, qq, tt, pp in zip(rows, q, t, pt):
        r["lcs_quartile"], r["length_tercile"], r["precision_tercile"] = int(qq), int(tt), int(pp)
    byq = [[r for r in rows if r["lcs_quartile"] == k] for k in range(4)]
    cap_field = int(np.ceil(n / 7))
    best, bs = None, None
    for _ in range(tries):
        s = [r for k in range(4) for r in rng.sample(byq[k], n // 4)]
        if max(Counter(r["field"] for r in s).values()) > cap_field:
            continue
        L = [r["lcs_v"] for r in s]
        cost = abs(rho(L, [r["words"] for r in s])) + abs(rho(L, [r["precision"] for r in s]))
        cost += abs(rho(L, [r["wsum"] for r in s])) * 0.5
        cost += strata_cost(s)
        if bs is None or cost < bs:
            best, bs = s, cost
    return best, len(rows)


def strata_cost(s):
    cost = 0.0
    for k in range(4):
        sk = [r for r in s if r["lcs_quartile"] == k]
        cost += abs(sum(r["violated"] > 0 for r in sk) - len(sk) / 2) * 0.2
        for key in ("length_tercile", "precision_tercile"):
            cost += sum(abs(sum(r[key] == j for r in sk) - len(sk) / 3) for j in range(3)) * 0.1
    return cost


def select_b2(sample, rng, n=N_B2, tries=5000):
    """The answers that get relation checks: n/4 per LCS quartile, strata balanced."""
    byq = [[r for r in sample if r["lcs_quartile"] == k] for k in range(4)]
    best, bs = None, None
    for _ in range(tries):
        s = [r for k in range(4) for r in rng.sample(byq[k], n // 4)]
        c = strata_cost(s)
        if bs is None or c < bs:
            best, bs = s, c
    return best


def answer_html(row, hx=None, hy=None):
    """The answer with every claim's expert label; claims X and Y highlighted if given. Each
    claim is wrapped in ``<span class='cl'>`` so that ``check_labels`` can read it back."""
    x = row["item"]
    atoms = sorted(x["atoms"], key=lambda a: a["pos"])
    labels = x["expected"]["labels"]
    text = x["response"]
    out, pos = [], 0
    for a, lab in zip(atoms, labels):
        k = text.find(a["text"], pos)
        if k < 0:  # claims are located on whitespace-normalized text by the adapter
            continue
        out.append(esc(text[pos:k]))
        span = f"<span class='cl'>{esc(a['text'])}</span>"
        if a["id"] == hx:
            span = f"<span class='hx'><b>[X]</b> {span}</span>"
        elif a["id"] == hy:
            span = f"<span class='hy'><b>[Y]</b> {span}</span>"
        out.append(span + tv(eqa_label(lab)))
        pos = k + len(a["text"])
    out.append(esc(text[pos:]))
    body = "".join(f"<p>{p.strip()}</p>" for p in "".join(out).split("\n\n") if p.strip())
    return STYLE + "<div class='cs'>" + body + "</div>"


def relation_checks(row, rng):
    """2 of the miner's relations (a non-support one first, if any) and 1 unrelated pair."""
    rels = sorted(row["rels"], key=lambda r: (r[0], r[1]))
    rng.shuffle(rels)
    rels.sort(key=lambda r: r[2] == "entailment")
    mined = rels[:N_REL_MINED]
    touched = {frozenset((r[0], r[1])) for r in row["rels"]}
    n = row["n"]
    free = [(i, j) for i in range(n) for j in range(i + 1, n) if frozenset((i, j)) not in touched
            and 1 <= j - i <= 3]
    free = free or [(i, j) for i in range(n) for j in range(i + 1, n)
                    if frozenset((i, j)) not in touched]
    out = [{"x": f"a{s}", "y": f"a{t}", "miner": ty, "probability": p, "distractor": False}
           for s, t, ty, p in mined]
    while len(out) < N_REL and free:
        i, j = free.pop(rng.randrange(len(free)))
        out.append({"x": f"a{i}", "y": f"a{j}", "miner": None, "probability": None,
                    "distractor": True})
    rng.shuffle(out)
    return out


def b_label_problems(row):
    """Block B has no gold relations; the literal-negation half of the label check applies."""
    claims = [(a["text"], eqa_label(l)) for a, l in zip(sorted(row["item"]["atoms"],
                                                              key=lambda a: a["pos"]),
                                                       row["item"]["expected"]["labels"])]
    return screen_label_problems(claims, set())


# ---------------------------------------------------------------------------------------------
# Tasks, configs, bundles
# ---------------------------------------------------------------------------------------------
def pair_task(tid, r, flip):
    names = list(r["versions"])
    a, b = (names[1], names[0]) if flip else (names[0], names[1])
    ra, rb = r["versions"][a], r["versions"][b]
    regs = regions(ra, rb)
    atoms = atoms_of(r["base"])
    return {"data": {"task_id": tid, "question": r["question"],
                     "claims_html": claims_html(atoms, regs), "a_html": side_html(regs, "a"),
                     "b_html": side_html(regs, "b"), "context_html": context_html(ra, rb)}}, (a, b)


def pair_config(question, options):
    return "\n".join([
        "<View>",
        '  <Header value="$question" size="5"/>',
        '  <HyperText name="claims" value="$claims_html" inline="true"/>',
        '  <View style="display:flex;gap:1.2em;align-items:flex-start">',
        '    <View style="flex:1;min-width:0">',
        '      <Header value="Version A" size="5"/>',
        '      <HyperText name="a" value="$a_html" inline="true"/>',
        "    </View>",
        '    <View style="flex:1;min-width:0">',
        '      <Header value="Version B" size="5"/>',
        '      <HyperText name="b" value="$b_html" inline="true"/>',
        "    </View>",
        "  </View>",
        '  <HyperText name="ctx" value="$context_html" inline="true"/>',
        f'  <Header value="{html.escape(question)}" size="5"/>',
        LS._choices("preference", "a", options, inline=True),
        '  <Header value="How sure are you?" size="5"/>',
        LS._choices("confidence", "a", CONFIDENCE_OPTIONS, inline=True),
        "</View>"])


def write_configs(d):
    os.makedirs(d, exist_ok=True)
    cb1 = "\n".join([
        "<View>",
        '  <Header value="$question" size="5"/>',
        '  <HyperText name="ans" value="$answer_html" inline="true"/>',
        '  <Header value="1. How logically coherent is this answer\'s argument: do the relations it'
        ' draws between its claims fit their truth values? (1 = the connections it draws'
        ' repeatedly clash with the truth values; 4 = some fit, some clash; 7 = every connection'
        ' it draws fits the truth values)" size="5"/>',
        LS._choices("rating", "ans", RATING_OPTIONS, inline=True),
        '  <Header value="How sure are you?" size="6"/>',
        LS._choices("confidence", "ans", CONFIDENCE_OPTIONS, inline=True),
        '  <Header value="2. How well is the text organized and easy to follow? (1 = hard to'
        ' follow, poorly organized; 4 = adequate; 7 = very clear and well organized)" size="5"/>',
        LS._choices("organization", "ans", RATING_OPTIONS, inline=True),
        "</View>"])
    cb2 = "\n".join([
        "<View>",
        '  <Header value="$question" size="5"/>',
        '  <View style="background:#f4f4f2;padding:0.5em 0.8em;margin:0.4em 0">',
        '    <Header value="Claim X" size="6"/>',
        '    <Text name="x" value="$claim_x"/>',
        '    <Header value="Claim Y" size="6"/>',
        '    <Text name="y" value="$claim_y"/>',
        '    <Header value="Proposed reading" size="6"/>',
        '    <Text name="reading" value="$reading"/>',
        "  </View>",
        '  <HyperText name="ans" value="$answer_html" inline="true"/>',
        '  <Header value="1. Does the answer draw a connection between X and Y like the proposed'
        ' reading?" size="5"/>',
        LS._choices("asserted", "ans", ASSERTED_OPTIONS, inline=True),
        '  <View visibleWhen="choice-selected" whenTagName="asserted"'
        ' whenChoiceValue="Yes,Partly">',
        '    <Header value="2. Which connection does the answer draw between X and Y?" size="5"/>',
        LS._choices("kind", "ans", KIND_OPTIONS, required=False),
        "  </View>",
        '  <Header value="How sure are you?" size="5"/>',
        LS._choices("confidence", "ans", CONFIDENCE_OPTIONS, inline=True),
        "</View>"])
    for name, c in (("naive_pairs.xml", pair_config(NAIVE_QUESTION, NAIVE_OPTIONS)),
                    ("edit_pairs.xml", pair_config(COHERENCE_QUESTION, PREFERENCE_OPTIONS)),
                    ("answer_rating.xml", cb1), ("relation_check.xml", cb2)):
        open(os.path.join(d, name), "w").write(c + "\n")
    # the configs must not carry the construct into Block A0
    a0 = open(os.path.join(d, "naive_pairs.xml")).read().lower()
    assert "coheren" not in a0 and "truth value" not in a0, "A0 config names the construct"


VERSION_NAMES = {"restated", "new", "iff", "halves", "premise", "idle", "base", "edited", "rung0",
                 "rung1", "rung2", "contradiction", "wording1", "wording2", "padded", "conflict",
                 "nolink", "linked"}


def check_no_leak(d):
    """A bundle carries task text only: no type, version, family, item, score or miner field."""
    for name, allowed in FIELDS.items():
        tasks = json.load(open(os.path.join(d, name)))
        for t in tasks:
            assert set(t) == {"data"}, (name, set(t))
            assert set(t["data"]) <= allowed, (name, set(t["data"]) - allowed)
            blob = json.dumps(t["data"])
            for bad in (r"\bf\d{3}\b", r"locobench-slot3", r"eqa-\d{4}", r"\brung ?[0-2]\b",
                        r"premise_doubt|\bnonseq\b|\bwording[12]\b|\bdistractor\b|\bcompanion_",
                        r"sign_derive|sign_refute|ff_derive|\bselfcon\b|\bnolink\b|\bpadded\b",
                        r"graph_gpt6|\blcs\b|wsum|lam_[av]|lin_gold|annotator_status",
                        r"\{\{S\d+\}\}", r"data-[a-z]+=", r"<!--", r"cba-[an]-\d{4}"):
                assert not re.search(bad, blob, re.I), (name, bad, t["data"]["task_id"])
            internal = set(TYPE_NAMES) | VERSION_NAMES
            assert not internal & {str(v).strip().lower() for v in t["data"].values()}, name
            assert re.fullmatch(TASK_ID[name] + r"-\d{4}", t["data"]["task_id"]), t["data"]["task_id"]
    for f in os.listdir(d):
        assert "key" not in f.lower() and not f.startswith("edit_review"), f


def deal_triples(types, rng, tries=4000):
    """Item i -> one of the triples, each triple used len/|triples| times (to within one), with
    every item type spread as evenly as possible over the annotators."""
    n = len(types)
    best, bc = None, None
    for _ in range(tries):
        order = list(range(n))
        rng.shuffle(order)
        order.sort(key=lambda i: types[i])          # items grouped by type, random within
        tri = TRIPLES[:]
        rng.shuffle(tri)
        deal = [None] * n
        for k, i in enumerate(order):
            deal[i] = tri[k % len(tri)]
        cost = 0
        for t in set(types):
            c = [sum(a in deal[i] for i in range(n) if types[i] == t) for a in ANNOTATORS]
            cost += max(c) - min(c)
        tot = [sum(a in d for d in deal) for a in ANNOTATORS]
        cost += 2 * (max(tot) - min(tot))
        if bc is None or cost < bc:
            best, bc = deal, cost
    return best


def deal_b2(items, rng, tries=4000):
    """{answer position: the RATERS_B2 of its B1 raters who check its relations}, with the
    per-annotator loads as even as possible."""
    best, bc = None, None
    for _ in range(tries):
        load_ = Counter()
        out = {}
        for k, who in rng.sample(items, len(items)):
            w = sorted(who, key=lambda a: (load_[a], rng.random()))[:RATERS_B2]
            out[k] = sorted(w)
            load_.update(w)
        c = max(load_[a] for a in ANNOTATORS) - min(load_[a] for a in ANNOTATORS)
        if bc is None or c < bc:
            best, bc = out, c
    return best


def practice_answers(key):
    """Feedback on the practice pairs. Only uncontroversial types are practised (an inserted
    self-contradiction, two rewordings), so the feedback cannot teach the hypotheses; the A0
    feedback does not use the definition."""
    L = ["# Practice: answers", ""]
    for blk, pre, title in (("A0", "PN-", "Practice A0 (session 1, before Block A0)"),
                            ("A", "PA-", "Practice A (session 1, before Block A)")):
        L += [f"## {title}", "",
              f"Read this section only after you have submitted the four practice-{blk} screens.",
              ""]
        for tid, v in sorted(key["practice"].items()):
            if not tid.startswith(pre):
                continue
            if v["type"] == "attention":
                side = "A" if v["A"] == "base" else "B"
                other = "B" if side == "A" else "A"
                better = "reasons better" if blk == "A0" else "is more coherent"
                L.append(f"- **{tid}: {side} {better}.** Version {other} adds \"It is not true "
                         "that ...\" about a claim marked TRUE, which it also asserts: it "
                         "contradicts itself.")
            else:
                L.append(f"- **{tid}: about equal.** The two versions word the same connection "
                         "differently; what they claim and how they connect it are the same.")
        L.append("")
    L += ["Practice B1 and B2 (session 2) have no fixed answers: they show how the screens work. "
          "Use the rubric in the brief.", ""]
    return "\n".join(L)


def write_edit_reviews(key, mined, n_checkers):
    """Design step: every template edit is checked by an author who does not annotate (9.2:
    authors only pilot, build and check the edits). The sheets say which version is which, so
    they live in the key directory."""
    for p in glob.glob(os.path.join(KEY_DIR, "edit_review*.md")):
        os.remove(p)
    tids = [(blk, tid) for blk in ("blockA0", "blockA") for tid in sorted(key[blk])
            if key[blk][tid]["type"] in TEMPLATED]
    sheets = defaultdict(list)
    for k, (blk, tid) in enumerate(tids):
        v = key[blk][tid]
        c = k % n_checkers + 1
        v["edit_checker"] = c
        regs = regions(mined[v["mined_items"]["A"]]["response"],
                       mined[v["mined_items"]["B"]]["response"])
        L = [f"### {tid} ({v['type']}; A = {v['A']}, B = {v['B']})", ""]
        for j, (prev, ta, tb) in enumerate(regs, 1):
            L += [f"[{j}] after: {prev}", "", f"- A: {' '.join(ta) or '(nothing)'}",
                  f"- B: {' '.join(tb) or '(nothing)'}", ""]
        L += ["Check: [ ] grammatical  [ ] claims named correctly  [ ] placed sensibly  "
              "[ ] no other change  Notes:", ""]
        sheets[c] += L
    for c, L in sheets.items():
        open(os.path.join(KEY_DIR, f"edit_review_{c}.md"), "w").write(
            f"# Template edits to check (sheet {c} of {n_checkers})\n\nFor an author who does "
            "not annotate. Check each edit and note problems; do not discuss them with the "
            "annotators.\n\n" + "\n".join(L))
    return len(tids)


def canonical_digest(key):
    """SHA-256 of the key without ``annotator_status`` (filled in by the coordinator later)."""
    k = {a: b for a, b in key.items() if a != "annotator_status"}
    return hashlib.sha256(json.dumps(k, sort_keys=True, indent=1).encode()).hexdigest()


def seed_cache(mine):
    """Copy cached GPT-6 graph-miner samples for versions whose text and claims a mined item
    repeats verbatim (the unmodified rungs from the LoCoBench test run; edited texts from the v1
    build). Only samples whose prompt hash matches the version's prompt are copied, so the miner
    sees exactly the same input; it draws the rest."""
    from fact_reasoner.locoeval import graph_miner as GM
    v1 = {}
    if os.path.exists(SEED_ITEMS_V1):
        for y in X.jsonl(SEED_ITEMS_V1):
            v1[(y["response"], tuple(a["text"] for a in y["atoms"]))] = y["id"]
    os.makedirs(MINER_CACHE, exist_ok=True)
    seeded = 0
    for y in mine:
        dst = os.path.join(MINER_CACHE, f"{y['id']}.json")
        if os.path.exists(dst):
            continue
        ph = GM.prompt_hash(GM.build_prompt(y, "graph", taxonomy="v2"))
        srcs = []
        if y["expected"].get("source_item"):
            srcs.append(os.path.join(SEED_CACHES[0], f"{y['expected']['source_item']}.json"))
        old = v1.get((y["response"], tuple(a["text"] for a in y["atoms"])))
        if old:
            srcs.append(os.path.join(SEED_CACHES[1], f"{old}.json"))
        for s in srcs:
            if not os.path.exists(s):
                continue
            got = [x for x in json.load(open(s)).get("samples", []) if x.get("prompt_hash") == ph]
            if len(got) >= 5:
                json.dump({"samples": got[:5]}, open(dst, "w"), indent=1)
                seeded += 1
                break
    return seeded


def summary(key):
    """The aggregates HUMAN_STUDY.md §8 reports, computed in memory at build time (so the key file
    need not be opened): families per block and primary, the gold predictions against the §9.4
    table, gold |dLCS| per type, and the Block B sample."""
    _, fams = load(TEST)
    prim = {f["family_id"]: f["primary"] for f in fams}
    spec = {t[0]: t for t in TYPES}
    out = {}
    for blk in ("blockA", "blockA0"):
        recs = list(key[blk].values())
        out[f"{blk}_families_by_primary"] = dict(Counter(prim[v["family_id"]] for v in recs))
        out[f"{blk}_families"] = len({v["family_id"] for v in recs})
        bad, dl = [], defaultdict(list)
        for v in recs:
            t = spec[v["type"]]
            gp = v["gold_prefers"]
            lin_want = "tie" if str(t[5]).startswith("tie") else t[5]
            for m, want in (("lcs", t[4]), ("lin", lin_want), ("precision", t[6])):
                want = {"tie": "tie"}.get(want, want)
                # attention items test the reader, not the score ("-" or an unchanged graph)
                if v["type"] == "attention" or want in (None, "-"):
                    continue
                if not str(want).startswith("not:") and gp[m] != want:
                    bad.append((v["type"], m, gp[m], want))
            dl[v["type"]].append(abs(v["gold_scores"]["A"]["lcs_gold"]
                                     - v["gold_scores"]["B"]["lcs_gold"]))
        out[f"{blk}_prediction_mismatches"] = bad
        out[f"{blk}_wsum_prefers"] = dict(Counter((v["type"], v["gold_prefers"]["wsum"])
                                                  for v in recs if v["type"] == "presentation"))
        out[f"{blk}_companion_task1_by_type"] = {
            t: f"{sum(v['companion_task1_family'] for v in recs if v['type'] == t)}/"
               f"{sum(v['type'] == t for v in recs)}"
            for t in sorted({v["type"] for v in recs})}
        out[f"{blk}_dlcs_median"] = {k: round(float(np.median(x)), 4) for k, x in sorted(dl.items())}
        out[f"{blk}_dlcs_range"] = {k: [round(min(x), 4), round(max(x), 4)]
                                    for k, x in sorted(dl.items())}
    b = list(key["blockB1"].values())
    if b:
        from scipy.stats import spearmanr
        col = lambda k: [r[k] for r in b]  # noqa: E731
        out["B_rho_lcs_words"] = round(float(spearmanr(col("lcs_v"), col("words"))[0]), 2)
        out["B_rho_lcs_precision"] = round(float(spearmanr(col("lcs_v"), col("precision"))[0]), 2)
        out["B_rho_lcs_wsum"] = round(float(spearmanr(col("lcs_v"), col("wsum"))[0]), 2)
        out["B_rho_lcs_ut"] = round(float(spearmanr(col("lcs_v"), col("lcs_v_ut"))[0]), 2)
        out["B_violated"] = sum(bool(r["violated"]) for r in b)
        out["B_words"] = [min(col("words")), max(col("words"))]
        out["B_unsure_kept"] = sum(r["unsure_share"] > 0 for r in b)
        out["B_by_quartile"] = dict(Counter(r["lcs_quartile"] for r in b))
        out["B2_answers"] = len({c["answer"] for c in key["blockB2"].values()})
        out["B2_miner_types"] = dict(Counter(c["miner"] for c in key["blockB2"].values()
                                             if not c["distractor"]))
    return out


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def type_row(t):
    typ, n, prims, versions, lcs, lin, prec, human = t
    return {"n": n, "family_primary": list(prims), "versions": versions, "lcs_predicts": lcs,
            "linear_predicts": lin, "precision_predicts": prec, "human_predicts": human,
            "confirmatory": typ in CONFIRMATORY}


def pair_record(r, va, vb, tid, block):
    sc, src = {}, {}
    for v in (va, vb):
        it = r.get("items", {}).get(v, r["base"])
        sc[v] = scores(it, r["graphs"][v])
        src[v] = it["id"] if r["versions"][v] == it["response"] else None
    pref = {m: prefers(sc[va][k], sc[vb][k], va, vb)
            for m, k in (("lcs", "lcs_gold"), ("lin", "lin_gold"), ("wsum", "wsum_gold"),
                         ("precision", "precision"))}
    mid = {v: f"cba-{tid.lower()}-{v}" for v in (va, vb)}
    rec = {"type": r["type"], "family_id": r["family_id"], "base_item": r["base"]["id"],
           "A": va, "B": vb, "detail": r["detail"], "gold_scores": {"A": sc[va], "B": sc[vb]},
           "gold_prefers": pref, "companion_task1_family": r["companion_task1"],
           "companion_task2_family": r["companion_task2"],
           "fallback": bool(r.get("fallback")),
           "mined_items": {"A": mid[va], "B": mid[vb]}, "block": block}
    mine = []
    for v in (va, vb):
        it = r.get("items", {}).get(v, r["base"])
        y = json.loads(json.dumps(it))
        y["id"] = y["name"] = mid[v]
        y["response"] = r["versions"][v]
        y["relations"] = []
        y.pop("non_relations", None)
        y["expected"] = {"family_id": r["family_id"], "dataset": "coh-blocka", "block": block,
                         "check": r["type"], "task_id": tid, "version": v,
                         "source_item": src[v]}
        mine.append(y)
    return rec, mine


def balanced_flips(pairs, typ, rng):
    idx = [k for k, r in enumerate(pairs) if r["type"] == typ]
    flips = [i % 2 == 1 for i in range(len(idx))]
    rng.shuffle(flips)
    return dict(zip(idx, flips))


def build(seed, n_annot=4, n_checkers=2, do_seed_cache=False):
    configure(n_annot)
    rng = random.Random(seed)
    t1, t2 = companion_families()
    exc = exclusive_pairs(TEST, DEV)
    spec = {t[0]: t for t in TYPES}
    # ---- Block A, then Block A0 from the families Block A leaves
    used = set()
    pairs, skipped = build_block_a(rng, TEST, [(t, spec[t][1], spec[t][2]) for t in DRAW_ORDER],
                                   used=used, t1=t1, t2=t2, exc=exc)
    naive, sk0 = build_block_a(rng, TEST, [(t, n, spec[t][2]) for t, n in TYPES_A0],
                               used=used, t1=t1, t2=t2, exc=exc)
    skipped.update(sk0)
    fam_a = {r["family_id"] for r in pairs}
    assert not fam_a & {r["family_id"] for r in naive}
    key = {"seed": seed, "version": 2, "design": "docs/arr2027/coherence/HUMAN_STUDY.md (section 9)",
           "annotators": ANNOTATORS,
           "annotator_status": {str(a): STATUS_PLACEHOLDER for a in ANNOTATORS},
           "annotator_status_values": list(STATUS_VALUES),
           "sessions": {"1": ["practice_blockA0.json", "blockA0_pairs.json",
                              "practice_blockA.json", "blockA_pairs.json"],
                        "2": ["practice_blockB1.json", "blockB1_ratings.json",
                              "practice_blockB2.json", "blockB2_relations.json"]},
           "types": {t[0]: type_row(t) for t in TYPES}, "confirmatory": CONFIRMATORY,
           "types_a0": dict(TYPES_A0),
           "label_check": {"skipped_candidates_by_family": dict(sorted(skipped.items()))},
           "blockA0": {}, "blockA": {}, "blockB1": {}, "blockB2": {}, "practice": {},
           "assignment": {}}
    bundles = {a: {n: [] for n in FIELDS} for a in ANNOTATORS}
    mine = []
    # Block A: sides balanced within type, order shuffled, triples dealt
    sides = {}
    for typ in TYPE_NAMES:
        sides.update(balanced_flips(pairs, typ, rng))
    order = list(range(len(pairs)))
    rng.shuffle(order)
    # the assignment has its own random stream, so that the materials (items, sides, order,
    # Block B sample) are the same with 4 and with 5 annotators
    arng = random.Random(seed + 3)
    tri_by_item = deal_triples([r["type"] for r in pairs], arng)
    for pos, k in enumerate(order):
        r = pairs[k]
        tid = f"A-{pos + 1:04d}"
        task, (va, vb) = pair_task(tid, r, sides[k])
        rec, ys = pair_record(r, va, vb, tid, "A")
        rec["annotators"] = list(tri_by_item[k])
        key["blockA"][tid] = rec
        mine += ys
        for a in rec["annotators"]:
            bundles[a]["blockA_pairs.json"].append(task)
    # Block A0: every annotator, sides balanced within type
    sides0 = {}
    for typ, _ in TYPES_A0:
        sides0.update(balanced_flips(naive, typ, rng))
    order0 = list(range(len(naive)))
    rng.shuffle(order0)
    for pos, k in enumerate(order0):
        r = naive[k]
        tid = f"N-{pos + 1:04d}"
        task, (va, vb) = pair_task(tid, r, sides0[k])
        task["data"]["task_id"] = tid
        rec, ys = pair_record(r, va, vb, tid, "A0")
        rec["annotators"] = list(ANNOTATORS)
        key["blockA0"][tid] = rec
        mine += ys
        for a in ANNOTATORS:
            bundles[a]["blockA0_pairs.json"].append(task)
    # ---- practice (dev split): attention and control, half before A0, half before A
    prac, _ = build_block_a(random.Random(seed + 1), DEV,
                            [(t, n, PRIMARIES) for t, n in PRACTICE], exc=exc,
                            reuse_across_types=True)
    by = defaultdict(list)
    for r in prac:
        by[r["type"]].append(r)
    blocks = {"PN": by["attention"][:2] + by["control"][:2],
              "PA": by["attention"][2:] + by["control"][2:]}
    for pre, rs in blocks.items():
        fname = "practice_blockA0.json" if pre == "PN" else "practice_blockA.json"
        for k, r in enumerate([rs[0], rs[2], rs[1], rs[3]]):
            tid = f"{pre}-{k + 1:04d}"
            task, (va, vb) = pair_task(tid, r, k >= 2)  # one of each type flipped
            key["practice"][tid] = {"type": r["type"], "A": va, "B": vb,
                                    "family_id": r["family_id"]}
            for a in ANNOTATORS:
                bundles[a][fname].append(task)
    # ---- Block B
    # Block B (ExpertQA) has its own random streams, so that changes to the LoCoBench release,
    # which change Block A's draws, leave Block B's sample, screens and assignment unchanged.
    brng, barng = random.Random(seed + 5), random.Random(seed + 6)
    rows = block_b_pool()
    bad_b = {r["id"]: b_label_problems(r) for r in rows}
    rows_ok = [r for r in rows if not bad_b[r["id"]]]
    sample, frame = select_b(rows_ok, brng)
    b2 = {r["id"] for r in select_b2(sample, brng)}
    key["blockB_frame"] = {"pool": len(rows), "label_check_dropped": sorted(i for i, b in bad_b.items() if b),
                           "eligible": frame,
                           "dropped_unsure": sum(r["unsure_share"] > MAX_UNSURE for r in rows)}
    brng.shuffle(sample)
    deal = deal_triples([r["lcs_quartile"] for r in sample], barng)
    b2_raters = deal_b2([(k, deal[k]) for k, r in enumerate(sample) if r["id"] in b2], barng)
    rc = 0
    for pos, r in enumerate(sample):
        tid = f"R-{pos + 1:04d}"
        who = list(deal[pos])
        q = r["item"]["expected"]["question"]
        rec = {k: r[k] for k in ("id", "n", "words", "lcs_v", "lam_v", "lcs_v_ut", "lam_v_ut",
                                 "lcs_a", "lam_a", "lin_v", "lin_v_ut", "lin_a", "wsum",
                                 "wsum_ut", "n_rel", "violated", "precision", "precision_ut",
                                 "precision_labelled", "unsure_share", "field", "lcs_quartile",
                                 "length_tercile", "precision_tercile")}
        rec.update(annotators=who, relation_checks=r["id"] in b2)
        key["blockB1"][tid] = rec
        rtask = {"data": {"task_id": tid, "question": q, "answer_html": answer_html(r)}}
        for a in who:
            bundles[a]["blockB1_ratings.json"].append(rtask)
        if r["id"] not in b2:
            continue
        who2 = b2_raters[pos]
        rec["b2_annotators"] = who2
        atoms = {x["id"]: x for x in r["item"]["atoms"]}
        for chk in relation_checks(r, brng):
            rc += 1
            kid = f"K-{rc:04d}"
            key["blockB2"][kid] = dict(chk, answer=r["id"], rating_task=tid, annotators=who2)
            ktask = {"data": {"task_id": kid, "question": q,
                              "answer_html": answer_html(r, chk["x"], chk["y"]),
                              "claim_x": atoms[chk["x"]]["text"], "claim_y": atoms[chk["y"]]["text"],
                              "reading": READING[chk["miner"] or "entailment"]}}
            for a in who2:
                bundles[a]["blockB2_relations.json"].append(ktask)
    # Block B practice: one answer outside the sample, one rating and one relation check
    used_b = {r["id"] for r in sample}
    pr = next(r for r in sorted(rows_ok, key=lambda r: r["id"]) if r["id"] not in used_b
              and r["words"] <= 220 and any(t == "entailment" for *_, t, _ in r["rels"]))
    key["practice"]["PR-0001"] = {"id": pr["id"]}
    s, t_, ty, p = next(x for x in pr["rels"] if x[2] == "entailment")
    key["practice"]["PK-0001"] = {"id": pr["id"], "x": f"a{s}", "y": f"a{t_}", "miner": ty}
    pat = {x["id"]: x for x in pr["item"]["atoms"]}
    for a in ANNOTATORS:
        bundles[a]["practice_blockB1.json"].append(
            {"data": {"task_id": "PR-0001", "question": pr["item"]["expected"]["question"],
                      "answer_html": answer_html(pr)}})
        bundles[a]["practice_blockB2.json"].append(
            {"data": {"task_id": "PK-0001", "question": pr["item"]["expected"]["question"],
                      "answer_html": answer_html(pr, f"a{s}", f"a{t_}"),
                      "claim_x": pat[f"a{s}"]["text"], "claim_y": pat[f"a{t_}"]["text"],
                      "reading": READING[ty]}})
    # per-annotator order: A0 and A shuffled per annotator; B1 shuffled, and the relation
    # checks follow the order of that annotator's ratings
    for a in ANNOTATORS:
        ar = random.Random(seed * 10 + a)
        ar.shuffle(bundles[a]["blockA0_pairs.json"])
        ar.shuffle(bundles[a]["blockA_pairs.json"])
        ar.shuffle(bundles[a]["blockB1_ratings.json"])
        rank_ = {t["data"]["task_id"]: i for i, t in enumerate(bundles[a]["blockB1_ratings.json"])}
        bundles[a]["blockB2_relations.json"].sort(
            key=lambda t: (rank_[key["blockB2"][t["data"]["task_id"]]["rating_task"]],
                           t["data"]["task_id"]))
        key["assignment"][str(a)] = {n: [t["data"]["task_id"] for t in v]
                                     for n, v in bundles[a].items()}
    # ---- write: stage every bundle, check it, and only then replace the old bundles
    write_configs(os.path.join(DOCS, "labelstudio"))
    stage = os.path.join(OUT, "bundles.staging")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    for a in ANNOTATORS:
        d = os.path.join(stage, f"annotator_{a}")
        os.makedirs(d)
        for n, v in bundles[a].items():
            json.dump(v, open(os.path.join(d, n), "w"), indent=1)
        for f in CONFIGS:
            shutil.copy(os.path.join(DOCS, "labelstudio", f), d)
        json.dump(PROJECTS, open(os.path.join(d, "projects.json"), "w"), indent=1)
        shutil.copy(os.path.join(REPO, "scripts", "locobench_study_projects.py"), d)
        for doc in ("brief.md", "setup.md"):
            shutil.copy(os.path.join(DOCS, doc), d)
        open(os.path.join(d, "practice_answers.md"), "w").write(practice_answers(key))
        check_no_leak(d)
        check_labels(d, exc)
    if os.path.isdir(os.path.join(OUT, "bundles")):
        shutil.rmtree(os.path.join(OUT, "bundles"))
    os.rename(stage, os.path.join(OUT, "bundles"))
    os.makedirs(KEY_DIR, exist_ok=True)
    n_rev = write_edit_reviews(key, {y["id"]: y for y in mine}, n_checkers)
    kp = os.path.join(KEY_DIR, "key.json")
    json.dump(key, open(kp, "w"), indent=1, sort_keys=True)
    digest = canonical_digest(key)
    open(os.path.join(OUT, "key.sha256"), "w").write(
        f"{digest}  artifacts/coherence_study/key.json (canonical: json.dumps(key without "
        "annotator_status, sort_keys=True, indent=1))\n")
    os.makedirs(os.path.dirname(BLOCKA_ITEMS), exist_ok=True)
    AD.write(BLOCKA_ITEMS, mine)
    open(os.path.join(os.path.dirname(BLOCKA_ITEMS), "README.md"), "w").write(
        "# data/ext/coh-blocka\n\nCoherence paper, human study (design v2) Blocks A0 and A: every "
        "version of every edit pair, as an item to be mined in one run (`zsh "
        "scripts/run_ext_mined.sh coh-blocka 8 graph_gpt6`). Ids are `cba-<task id>-<version>` "
        "(`cba-n-…` for Block A0, `cba-a-…` for Block A); which version is which is in the "
        f"answer key. {len(mine)} items. Built by `scripts/coherence_study_build.py --seed "
        f"{seed}`. The v1 items (seed 20261128) are in `superseded/items.v1.jsonl`.\n")
    seeded = seed_cache(mine) if do_seed_cache else None
    return key, digest, bundles, {"mined_items": len(mine), "seeded": seeded,
                                  "edit_reviews": n_rev}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--annotators", type=int, default=4, choices=(4, 5))
    ap.add_argument("--edit-checkers", type=int, default=2)
    ap.add_argument("--seed-cache", action="store_true",
                    help="copy cached miner samples for versions that repeat a mined text")
    args = ap.parse_args()
    key, digest, bundles, info = build(args.seed, args.annotators, args.edit_checkers,
                                       args.seed_cache)
    print("block A:", dict(Counter(v["type"] for v in key["blockA"].values())))
    print("block A0:", dict(Counter(v["type"] for v in key["blockA0"].values())))
    for blk in ("blockA", "blockA0"):
        print(f"  {blk}: companion task-1 families",
              sum(v["companion_task1_family"] for v in key[blk].values()),
              "task-2 families", sum(v["companion_task2_family"] for v in key[blk].values()),
              "(task-2 by type:", dict(Counter(v["type"] for v in key[blk].values()
                                              if v["companion_task2_family"])), ")")
        print(f"  {blk}: fallback families by type",
              dict(Counter(v["type"] for v in key[blk].values() if v.get("fallback"))))
    print("label check: candidates skipped", key["label_check"]["skipped_candidates_by_family"])
    for k, v in summary(key).items():
        print(f"  {k}: {v}")
    print("block B:", len(key["blockB1"]), "answers,", len(key["blockB2"]), "relation checks;",
          key["blockB_frame"])
    for a in ANNOTATORS:
        print(f"  annotator {a}: " + ", ".join(f"{n.split('.')[0]} {len(v)}"
                                               for n, v in bundles[a].items()))
    print(info)
    print("key sha256 (canonical)", digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
