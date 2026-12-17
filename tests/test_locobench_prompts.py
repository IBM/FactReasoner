"""The prompts reproduced in the LoCoBench supplement must match the code and frozen inputs that sent them."""

import hashlib
import json
import os
import re
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import locobench_export_prompts as X  # noqa: E402

PAPER = os.path.join(REPO, "docs", "arr2027", "locobench")
SUPP = os.path.join(PAPER, "supp_prompts.tex")
FROZEN = os.path.join(REPO, "results", "locobench_arr_experiments_7_12_20261211",
                      "frozen_design.json")
# Exported prompts the supplement does not reproduce, with the reason.
EXCLUDED = {"EVAL_JUDGE_PAIR": "response-only pairwise judge; the paper reports no result from it"}
# Inputs of the prompt comparison, frozen and hashed before collection (not exported from code).
FROZEN_PROMPTS = ["E12_STRUCTURED_RATING_PROPOSED", "E12_PARAPHRASED_RATING_PROPOSED"]


def _promptfiles(path):
    return re.findall(r"\\promptfile\{prompts/([A-Za-z0-9_]+)\.txt\}", open(path).read())


def test_prompt_files_match_code():
    assert X.main(["--check", "--out", os.path.join(PAPER, "prompts")]) == 0, \
        "run: python scripts/locobench_export_prompts.py"


def test_supplement_reproduces_every_prompt():
    shown = set(_promptfiles(SUPP))
    expected = (set(X.exported()) - set(EXCLUDED)) | set(FROZEN_PROMPTS)
    assert not expected - shown, sorted(expected - shown)
    assert not shown - expected, sorted(shown - expected)
    assert all(os.path.exists(os.path.join(PAPER, "prompts", n + ".txt")) for n in shown)


def test_paper_reproduces_no_prompt():
    """Prompts live in the supplementary material only (main.tex and its appendix have none)."""
    for name in os.listdir(PAPER):
        if name.endswith(".tex") and not name.startswith("supp"):
            assert not _promptfiles(os.path.join(PAPER, name)), name


@pytest.mark.skipif(not os.path.exists(FROZEN), reason="experiment archive not present")
def test_frozen_prompts_match_their_design_hashes():
    spec = json.load(open(FROZEN))["specification_sha256"]
    for stem in FROZEN_PROMPTS + ["EXPERIMENT_RUBRIC"]:
        rel = f"docs/arr2027/locobench/prompts/{stem}.txt"
        digest = hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest()
        assert spec[rel] == digest, stem
