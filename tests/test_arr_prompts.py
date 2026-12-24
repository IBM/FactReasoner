"""The prompts reproduced in the ARR coherence supplement must match the code that sends them."""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import arr_export_prompts as X  # noqa: E402

SUPP = os.path.join(REPO, "docs", "arr2027", "coherence", "supp_prompts.tex")


def test_prompt_files_match_code():
    assert X.main(["--check"]) == 0, "run: python scripts/arr_export_prompts.py"


def test_supplement_includes_every_exported_prompt():
    tex = open(SUPP, encoding="utf-8").read()
    missing = [n for n in X.PROMPTS if f"\\promptfile{{prompts/{n}.txt}}" not in tex]
    assert not missing, missing


def test_frozen_versions():
    import hashlib

    committee = X._script_constants("arg_lcs")["VERIFY_PROMPT"]
    assert hashlib.sha1(committee.encode()).hexdigest()[:8] == "2ddf4db4"
