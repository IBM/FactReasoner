"""Export every prompt the slot3 LoCoBench pipeline and its reference evaluation use, verbatim.

Writes ``docs/arr2027/locobench/prompts/*.txt`` from the code, so the paper's appendix cannot
drift from what was run. Placeholders (``[..._PLACEHOLDER]``) are left in place; the inserts
the pipeline substitutes for them (per-ladder slot and layout requirements) and the retry notes
are exported as files of their own.

    .venv/bin/python scripts/locobench_export_prompts.py [--out docs/arr2027/locobench/prompts]
    .venv/bin/python scripts/locobench_export_prompts.py --check   # fail if the files drifted

The frozen rating templates of the prompt comparison (``E12_*_RATING_PROPOSED.txt``) are not
exported: they are inputs of that experiment, hashed in its frozen design, and are checked
against those hashes by ``tests/test_locobench_prompts.py``.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fact_reasoner.coherence_baselines import judges  # noqa: E402
from fact_reasoner.lcs import prompts as lcs_prompts  # noqa: E402
from fact_reasoner.locobench import pipeline as lb_pipeline  # noqa: E402
from fact_reasoner.locobench import prompts as P  # noqa: E402
from fact_reasoner.locoeval import graph_miner  # noqa: E402

#: (file stem, text) for the generation and validation prompts, in pipeline order.
PIPELINE = ["P1", "P2", "S3", "S4", "SF", "V3", "V4", "SV1", "SV5"]


def exported(argv: list[str] | None = None) -> list[str]:
    """Stems of every exported prompt file (for the coverage test)."""
    import io
    import contextlib
    import tempfile
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        main(["--out", d])
        return sorted(f[:-4] for f in os.listdir(d))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/arr2027/locobench/prompts")
    ap.add_argument("--check", action="store_true",
                    help="compare with the files in --out instead of writing them")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    files: dict[str, str] = {}
    for pid in PIPELINE:
        files[f"PROMPT_{pid}"] = P.PROMPTS[pid]
    for t, text in P.SLOT_REQUIREMENTS.items():
        files[f"INSERT_S3_SLOTS_{t}"] = text
    for t, text in P.LAYOUT_REQUIREMENTS.items():
        files[f"INSERT_S4_LAYOUT_{t}"] = text
    files["RETRY_PARSE"] = lb_pipeline._RETRY_NOTE
    files["RETRY_SEMANTIC"] = lb_pipeline._SEMANTIC_RETRY_NOTE
    # The committee vote on exhaustive alternatives (scripts/locobench_alt_relabel.py).
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import locobench_alt_relabel as ALT
    files["PROMPT_ALT"] = ALT.PROMPT
    # The label and stance repair (scripts/locobench_repair.py): response-only committee votes.
    import locobench_repair as REP
    files["REPAIR_ALT"] = REP.ALT_PROMPT
    files["REPAIR_RULED"] = REP.RULED_PROMPT
    files["REPAIR_ATTR"] = REP.ATTR_PROMPT
    files["REPAIR_VERIF"] = REP.VERIF_PROMPT
    # Reference evaluation (the companion paper's arms and judges).
    files["EVAL_GRAPH_MINER"] = graph_miner.PROMPT_GRAPH_V2
    files["EVAL_PAIR_A"] = lcs_prompts.build_sense_coupling_prompt(
        variant="v2", menu="slot3", taxonomy="v2")
    files["EVAL_PAIR_B"] = lcs_prompts.build_surrogate_strength_prompt()
    files["EVAL_JUDGE_GEVAL"] = judges.GEVAL_COHERENCE_PROMPT
    files["EVAL_JUDGE_DIRECT"] = judges.DIRECT_COHERENCE_PROMPT
    # Judges that see the truth values, and the pairwise judge (scripts/run_fair_judges.py).
    import run_fair_judges as FJ
    files["EVAL_JUDGE_ABS_TRUTH"] = FJ.ABSOLUTE.replace("{construct}", FJ.CONSTRUCT)
    files["EVAL_JUDGE_PAIR"] = FJ.PAIRWISE.replace("{construct}", FJ.CONSTRUCT)
    files["EVAL_JUDGE_PAIR_TRUTH"] = FJ.PAIRWISE_V.replace("{construct}", FJ.CONSTRUCT)
    # Controlled experiments: shared rating/pairwise rubric, surface-control generator and blind
    # edited-span validator (scripts/locobench_experiments.py).
    import locobench_experiments as EX
    files["EXPERIMENT_RUBRIC"] = EX.RUBRIC.strip()
    files["EXPERIMENT_GENERATION"] = EX.GENERATION.strip()
    files["EXPERIMENT_VALIDATION"] = EX.VALIDATION.strip()
    # Surface-control subset (App. B.3.2): generator header, the matched-ladder and decoy task
    # instructions appended to it, and the blind validator (scripts/locobench_next_construction.py).
    import locobench_next_construction as NC
    files["SURFACE_GENERATOR"] = NC.GEN_HEADER.strip()
    files["SURFACE_TASK_MATCHED"] = NC.TASK_MATCHED
    files["SURFACE_TASK_DECOY"] = NC.TASK_DECOY
    files["SURFACE_VALIDATOR"] = NC.VALIDATOR.strip()
    # Cue-free graph miner (App. C.3): the reference miner prompt without its example connectives
    # (scripts/locobench_cuefree.py).
    import locobench_cuefree as CF
    files["EVAL_GRAPH_MINER_CUEFREE"] = CF.PROMPT_CUEFREE
    if args.check:
        stale = [stem for stem, text in files.items()
                 if not os.path.exists(os.path.join(args.out, stem + ".txt"))
                 or open(os.path.join(args.out, stem + ".txt")).read() != text.strip("\n") + "\n"]
        for stem in stale:
            print(f"stale or missing: {stem}.txt")
        return 1 if stale else 0
    for stem, text in files.items():
        with open(os.path.join(args.out, stem + ".txt"), "w") as fh:
            fh.write(text.strip("\n") + "\n")
    print(f"wrote {len(files)} prompt files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
