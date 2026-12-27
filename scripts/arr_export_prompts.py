#!/usr/bin/env python
"""Export every LLM prompt of the ARR coherence paper, verbatim, from the code that sends it.

The supplementary material of docs/arr2027/coherence reproduces each prompt with
``\\promptfile{prompts/<NAME>.txt}``. This script writes those files from the code constants,
assembled exactly as they are sent to the model, so the supplement cannot drift from the code.
Fixed parts (the coherence definition, a spliced atomizer rule, the candidate limit) are filled
in; per-item inputs stay as named placeholders: ``{{name}}`` where Mellea substitutes the
variable, ``{name}`` where the script calls ``str.format``, and ``<NAME>`` for the
incompatibility detector's JSON payload (shown by its keys).

Prompts are read from the scripts with ``ast`` rather than imported, so exporting never loads
data, a backend or a run configuration.

Usage:
    python scripts/arr_export_prompts.py           # (re)write docs/arr2027/coherence/prompts/
    python scripts/arr_export_prompts.py --check   # exit 1 if any file differs from the code
"""

from __future__ import annotations

import argparse
import ast
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "arr2027", "coherence", "prompts")
sys.path.insert(0, os.path.join(REPO, "src"))

# The atomizer rules are spliced in before this line (scripts/asap_lcs.py, scripts/arg_lcs.py).
_ATOM_ANCHOR = "- Each atomic unit is standalone"
# Candidate limit of the incompatibility detector (IncompatibilityDetector default, unchanged
# in the reported runs, results/incompatibility_v2_figure3a_20261212).
_MAX_CANDIDATES = 12


def _script_constants(name: str) -> dict[str, object]:
    """Module-level string constants of scripts/<name>.py, without executing the script."""
    path = os.path.join(REPO, "scripts", f"{name}.py")
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    out: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    out[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out


def _fmt(template: str, **fixed: str) -> str:
    """Apply ``str.format`` as the script does, keeping every other field as a placeholder."""

    class Keep(dict):
        def __missing__(self, key):
            return "{" + key + "}"

    return template.format_map(Keep(fixed))


def _tidy(text: str) -> str:
    return text.strip("\n") + "\n"


# ---------------------------------------------------------------------------- relation miners

def pair_sense() -> str:
    from fact_reasoner.lcs.prompts import build_sense_coupling_prompt

    return build_sense_coupling_prompt(variant="v2", menu="slot3", taxonomy="v2")


def pair_strength() -> str:
    from fact_reasoner.lcs.prompts import build_surrogate_strength_prompt

    return build_surrogate_strength_prompt()


def graph() -> str:
    from fact_reasoner.locoeval.graph_miner import PROMPT_GRAPH_V2

    return PROMPT_GRAPH_V2


# ---------------------------------------------------------------------------- judges

def geval() -> str:
    from fact_reasoner.coherence_baselines.judges import GEVAL_COHERENCE_PROMPT

    return _fmt(GEVAL_COHERENCE_PROMPT)


def direct() -> str:
    from fact_reasoner.coherence_baselines.judges import DIRECT_COHERENCE_PROMPT

    return _fmt(DIRECT_COHERENCE_PROMPT)


def contra_prob() -> str:
    """Review 8 (T2.19): the direct contradiction detector on the insertion pairs."""
    return _fmt(_script_constants("arr_review8_contra")["CONTRA_PROB_PROMPT"])


def verdict_abs() -> str:
    c = _script_constants("run_fair_judges")
    return _fmt(c["ABSOLUTE"], construct=c["CONSTRUCT"])


def verdict_100() -> str:
    """The truth-aware 0-100 rating of the LoCoBench E6 package (review 8, T2.18), assembled by
    ``scripts/locobench_experiments.rating_prompt(item, "truth", 101)`` on a stub item whose
    question and response are placeholders; the claims line becomes ``{claims}`` (numbered,
    each marked [TRUE] or [FALSE], as in JUDGE_VERDICT_ABS)."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import locobench_experiments as LX

    stub = {"meta": {"framing": "{question}"}, "response": "{response}",
            "atoms": [{"text": "<CLAIM>", "factual": True}]}
    text = LX.rating_prompt(stub, "truth", 101)
    assert text.count("1. <CLAIM> [TRUE]") == 1
    return text.replace("1. <CLAIM> [TRUE]", "{claims}")


def verdict_100_construct() -> str:
    """Review 8: JUDGE_VERDICT_ABS on a 0-100 scale (scripts/arr_review8_judges.ABSOLUTE100)."""
    c = _script_constants("run_fair_judges")
    return _fmt(_script_constants("arr_review8_judges")["ABSOLUTE100"], construct=c["CONSTRUCT"])


def pairwise_verdicts() -> str:
    c = _script_constants("run_fair_judges")
    return _fmt(c["PAIRWISE_V"], construct=c["CONSTRUCT"])


def webis_logic() -> str:
    return _fmt(_script_constants("arg_lcs")["WEBIS_LOGIC"])


def touche_fallacy() -> str:
    return _fmt(_script_constants("arg_lcs")["TOUCHE_FALLACY"])


def nli() -> str:
    from fact_reasoner.core.nli import INSTRUCTION_NLI

    return INSTRUCTION_NLI


# ---------------------------------------------------------------------------- claims and verdicts

def _atomizer(rule: str) -> str:
    from fact_reasoner.core.atomizer import INSTRUCTION_ATOMIZER

    assert INSTRUCTION_ATOMIZER.count(_ATOM_ANCHOR) == 1
    return INSTRUCTION_ATOMIZER.replace(_ATOM_ANCHOR, rule + _ATOM_ANCHOR, 1)


def atomizer_essay() -> str:
    return _atomizer(_script_constants("asap_lcs")["ESSAY_RULE"])


def atomizer_argument() -> str:
    return _atomizer(_script_constants("arg_lcs")["ARG_RULE"])


def committee_asap() -> str:
    return _fmt(_script_constants("asap_lcs")["VERIFY_PROMPT"])


def committee_argument() -> str:
    return _fmt(_script_constants("arg_lcs")["VERIFY_PROMPT"])


def verifier() -> str:
    return _fmt(_script_constants("run_claim_verifier")["PROMPT"])


def verifier_evidence() -> str:
    return _fmt(_script_constants("arr_optb_eqa_calls")["VERIFY"])


# ---------------------------------------------------------------------------- incompatibility detector

_DOC_TASK = "Search TEXT; CONTEXT is only for reference resolution."
_PAIR_TASK = ("Find incompatibility BETWEEN the two target claims, not errors internal to one. "
              "Every candidate must take one quote from each target claim.")


def incompat_propose() -> str:
    from fact_reasoner.lcs.incompatibility_prompts import PROPOSE_V2, SEARCH_FOCI

    assert len(SEARCH_FOCI) == 2
    body = PROPOSE_V2.replace("MAX_CANDIDATES", str(_MAX_CANDIDATES))
    return (
        "[Sample 1 begins with the first search focus, sample 2 with the second:]\n"
        + SEARCH_FOCI[0] + "\n"
        + SEARCH_FOCI[1] + "\n\n"
        + "[Then, for both samples:]\n"
        + body + "\n"
        + _DOC_TASK + "\n"
        + '{"text": <TEXT>, "context": <CONTEXT>}\n'
    )


def incompat_verify() -> str:
    from fact_reasoner.lcs.incompatibility_prompts import VERIFY_V2

    return (
        VERIFY_V2 + "\n"
        + "[Document mode:]\n" + _DOC_TASK + "\n"
        + '{"text": <TEXT>, "context": <CONTEXT>, "left_span": <SPAN>, "right_span": <SPAN>}\n'
        + "[Pair mode:]\n" + _PAIR_TASK + "\n"
        + '{"text": <TEXT>, "context": <CONTEXT>, "target_claims": [<CLAIM>, <CLAIM>], '
          '"left_span": <SPAN>, "right_span": <SPAN>}\n'
        + "[<SPAN> is {\"quote\": ..., \"start\": ..., \"end\": ...} in TEXT.]\n"
    )


def fidelity() -> str:
    from fact_reasoner.lcs import fidelity_resolution as FR

    return (
        "[Literal frames: RESOLVE, then the JSON payload of the verification call.]\n"
        + FR.RESOLVE + "\n"
        + "[Fidelity check: VERIFY, then the payload with \"literal_frames\" added.]\n"
        + FR.VERIFY + "\n"
        + "[One repair if the check fails: RESOLVE, then REPAIR, then the payload with "
          "\"previous_frames\" and \"reader_feedback\" added.]\n"
        + FR.REPAIR + "\n"
        + "[Additional blind proposal pass: PROPOSE, then {\"text\": <TEXT>, \"existing_pairs\": [...]}.]\n"
        + FR.PROPOSE.replace("MAX_CANDIDATES", str(_MAX_CANDIDATES))
    )


#: File name (without .txt) -> builder. The order is the order of the supplement.
PROMPTS = {
    "PROMPT_PAIR_SENSE_V2": pair_sense,
    "PROMPT_PAIR_STRENGTH": pair_strength,
    "PROMPT_GRAPH_V2": graph,
    "ATOMIZER_ESSAY": atomizer_essay,
    "ATOMIZER_ARGUMENT": atomizer_argument,
    "COMMITTEE_ASAP_SOURCE": committee_asap,
    "COMMITTEE_ARGUMENT": committee_argument,
    "VERIFIER_CLOSED_BOOK": verifier,
    "VERIFIER_EVIDENCE": verifier_evidence,
    "JUDGE_GEVAL": geval,
    "JUDGE_DIRECT": direct,
    "JUDGE_CONTRA_PROB": contra_prob,
    "JUDGE_VERDICT_ABS": verdict_abs,
    "JUDGE_VERDICT_100": verdict_100,
    "JUDGE_VERDICT_100_CONSTRUCT": verdict_100_construct,
    "JUDGE_PAIRWISE_VERDICTS": pairwise_verdicts,
    "JUDGE_WEBIS_LOGIC": webis_logic,
    "JUDGE_TOUCHE_FALLACY": touche_fallacy,
    "NLI_BASELINE": nli,
    "INCOMPAT_PROPOSE_V2": incompat_propose,
    "INCOMPAT_VERIFY_V2": incompat_verify,
    "INCOMPAT_FIDELITY": fidelity,
}


def render() -> dict[str, str]:
    return {name: _tidy(build()) for name, build in PROMPTS.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args(argv)
    texts = render()
    if args.check:
        stale = []
        for name, text in texts.items():
            path = os.path.join(OUT, f"{name}.txt")
            if not os.path.exists(path) or open(path, encoding="utf-8").read() != text:
                stale.append(name)
        for name in stale:
            print(f"differs from code: prompts/{name}.txt")
        return 1 if stale else 0
    os.makedirs(OUT, exist_ok=True)
    for name, text in texts.items():
        with open(os.path.join(OUT, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"wrote {len(texts)} prompts to {os.path.relpath(OUT, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
