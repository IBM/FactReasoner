"""Static checks for the LoCoBench ARR paper (docs/arr2027/locobench); no model calls.

Checks the hand-written LaTeX sources reachable from main.tex (paper and appendix) and from
supplement.tex (supplementary material):
  1. literal digits in prose: every number must come from a generated macro;
  2. cost terms (dollars, USD, spend, price) and internal gateway identifiers;
  3. pending/red placeholders, which must stay inside the human-study sections;
  4. no reference from the paper into the supplement: the paper says "the supplementary
     material" and never \ref's a label that only the supplement defines;
and, given a built PDF, reports the main-paper page budget (where the human-study
section, Conclusion and Limitations sit). Generated files (numbers_*.tex, files whose
first line says "Generated", examples/) are skipped.

    .venv/bin/python scripts/locobench_check_paper.py --pdf /private/tmp/locobench-paper/main.pdf

Exit status is 1 when a check fails. --math also lists digits inside math for review
(design constants there must be macros; formula constants such as 1/2 may stay).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "docs/arr2027/locobench"

# Names that contain digits and may stay literal (models, packages, licences, years).
NAMES = [r"GPT-6(?:\.1)?(?:-Sol)?", r"Opus~?5(?:\.5)?", r"Gemini~?3\.1", r"Haiku~?5\.5",
         r"Llama~?3\.3", r"gpt-oss-120b", r"Apache-2\.0", r"nli-deberta-v3-base", r"SHA-256",
         r"Inkling-2(?:-Small)?", r"DeepSeek-V4\.1(?:-Flash-1017)?", r"GLM-5\.3",
         r"Nemotron-3", r"Llama-3\.3-70B-Instruct", r"\b20[0-9]{2}\b", r"\bH[1-4]\b",
         r"\b[PSV]F?[0-9]\b", r"\bSV[15]\b", r"\bf[0-9]{3}\b", r"\bS[1-4]\b", r"\b[a-z]_[0-9]\b",
         r"\bBM25\b", r"\bTask [12]\b", r"\bVersion [1-3]\b", r"\bwording [1-3]\b"]
# Mathematical facts that are not data or protocol choices: the 50% value of a constant
# score or chance, the 0/100% ends of a rate, and the 5 x 5 cross-comparisons of D_ij.
ALLOWED = [r"\b50\\%", r"gets 50\.", r"at 0 or 100\\%", r"The 25 cross-comparisons",
           r"Apache-2\.0", r"CC-BY-4\.0"]  # licence names, not results
# Layout code (TikZ coordinates, colour codes, argument counts) is not prose.
CODE_FILES = ("preamble.tex", "teaser.tex", "ladders.tex", "worlds.tex", "pipeline.tex")
ARG_COMMANDS = ("ref", "eqref", "label", "cite", "citep", "citet", "citealp", "input", "include",
                "includegraphics", "promptfile", "path", "VerbatimInput", "begin", "end",
                "setlength", "hspace", "vspace", "url", "definecolor", "usepackage",
                "documentclass", "newcommand", "renewcommand", "fcolorbox", "textcolor",
                "color", "addlinespace", "resizebox", "arraybackslash", "parbox")
COST = re.compile(r"\\\$|US\\?\$|\bUSD\b|\bdollars?\b|\bcosts?\b|\bspend(?:ing)?\b|\bprices?\b",
                  re.I)
INTERNAL = re.compile(r"rits/|azure/|aws/|\bRITS\b|\bCB\b|CurveBender|IBM", re.I)
MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)"
                  r"|\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}", re.S)
STUDY_LABELS = ("sec:study", "app:study", "Ethics Statement")


def sources(root: Path, start: str = "main.tex") -> tuple[list[Path], list[Path]]:
    """(hand-written, all) .tex files reachable from ``start`` through \\input/\\include."""
    seen, order, every, todo = set(), [], [], [root / start]
    while todo:
        path = todo.pop(0)
        if path in seen or not path.exists():
            continue
        seen.add(path)
        text = path.read_text()
        first = text.splitlines()[0] if text else ""
        generated = (path.name.startswith("numbers_") or path.parent.name == "examples"
                     or "Generated" in first)
        every.append(path)
        if not generated:
            order.append(path)
        for name in re.findall(r"\\(?:input|include)\{([^}]+)\}", strip_comments(text)):
            todo.append(root / (name if name.endswith(".tex") else name + ".tex"))
    return order, every


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def prose(text: str) -> str:
    """Remove everything but running text: comments, math, command arguments, options."""
    text = strip_comments(text)
    text = MATH.sub(" ", text)
    text = re.sub(r"\\(?:%s)\*?(?:\[[^\]]*\])*\{[^{}]*\}" % "|".join(ARG_COMMANDS), " ", text)
    text = re.sub(r"\\begin\{(?:tabular\w*|tabularx)\}(?:\{[^{}]*\})?\{(?:[^{}]|\{[^{}]*\})*\}",
                  " ", text)
    text = re.sub(r"\\\\\[[^\]]*\]", " ", text)                       # \\[2pt]
    text = re.sub(r"\\(?:multicolumn|multirow|cmidrule)(?:\([^)]*\))?\{[^{}]*\}", " ", text)  # spans
    text = re.sub(r"\[[^\]]*(?:width|trim|leftmargin|itemsep|topsep|fontsize|font=|label=)"
                  r"[^\]]*\]", " ", text)
    text = re.sub(r"-?[0-9.]+(?:pt|em|ex|cm|mm|in)\b", " ", text)    # lengths
    for name in NAMES:
        text = re.sub(name, " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)                      # macro names
    return text


def blank_math(text: str) -> str:
    """Replace math (including multi-line display math) by spaces, keeping line breaks."""
    text = strip_comments(text)
    return MATH.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def check_literals(paths: list[Path], show_math: bool) -> int:
    bad = 0
    for path in paths:
        if path.name in CODE_FILES:
            continue
        original = path.read_text().splitlines()
        for number, line in enumerate(blank_math(path.read_text()).splitlines(), 1):
            if original[number - 1].lstrip().startswith(("%", "\\newcommand", "\\renewcommand")):
                continue
            for pattern in ALLOWED:
                line = re.sub(pattern, " ", line)
            found = re.findall(r"(?<![A-Za-z])[0-9][0-9,.]*", prose(line))
            line = original[number - 1]
            if found:
                bad += 1
                print(f"literal  {path.name}:{number}: {found} | {line.strip()[:110]}")
            if show_math:
                for formula in MATH.finditer(strip_comments(line)):
                    digits = re.findall(r"[0-9][0-9.]*", formula.group(0))
                    if digits:
                        print(f"math     {path.name}:{number}: {digits} | {formula.group(0)[:80]}")
    return bad


def check_terms(paths: list[Path]) -> int:
    bad = 0
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            text = strip_comments(line)
            for pattern, kind in ((COST, "cost"), (INTERNAL, "internal")):
                match = pattern.search(text)
                if match:
                    bad += 1
                    print(f"{kind:8} {path.name}:{number}: '{match.group(0)}' | {line.strip()[:100]}")
    return bad


def check_placeholders(paths: list[Path]) -> int:
    """Red text and pending markers must sit in the study section, its appendix or Ethics."""
    bad = 0
    for path in paths:
        section = ""
        for number, line in enumerate(path.read_text().splitlines(), 1):
            heading = re.search(r"\\(?:sub)*section\*?\{([^}]*)\}", line)
            label = re.search(r"\\label\{([^}]*)\}", line)
            if heading:
                section = heading.group(1)
            if label and label.group(1) in STUDY_LABELS:
                section = label.group(1)
            if re.search(r"\\textcolor\{red\}|\\tbd\b|\[TBD", strip_comments(line)):
                inside = any(key in section for key in STUDY_LABELS) or "Human" in section
                if not inside:
                    bad += 1
                    print(f"pending  {path.name}:{number}: outside the study sections | {line.strip()[:90]}")
    return bad


def check_supplement_refs(paper: list[Path], supplement: list[Path]) -> int:
    """The paper (main text and appendix) must not \\ref a label defined only in the supplement."""
    def labels(paths):
        return {lab for path in paths
                for lab in re.findall(r"\\label\{([^}]*)\}", strip_comments(path.read_text()))}
    only = labels(supplement) - labels(paper)
    bad = 0
    for path in paper:
        for number, line in enumerate(strip_comments(path.read_text()).splitlines(), 1):
            for group in re.findall(r"\\(?:ref|cref|Cref|autoref|pageref)\{([^}]*)\}", line):
                for lab in group.split(","):
                    if lab.strip() in only:
                        bad += 1
                        print(f"supp-ref {path.name}:{number}: {lab.strip()} is in the supplement")
    return bad


def page_budget(pdf: Path) -> None:
    import pymupdf

    doc = pymupdf.open(pdf)
    marks = {}
    for index, page in enumerate(doc):
        width = page.rect.width
        for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
            head = " ".join(text.split())
            for key, pattern in (("study", r"^[0-9]+ Human Validation"), ("conclusion", r"^[0-9]+ Conclusion\b"),
                                 ("limitations", r"^Limitations\b"), ("references", r"^References\b")):
                if key not in marks and re.match(pattern, head):
                    marks[key] = (index + 1, "left" if x0 < width / 2 else "right", round(y0))
        if "references" in marks:
            break
    for key in ("study", "conclusion", "limitations", "references"):
        print(f"budget   {key:12} page/column/y = {marks.get(key)}")
    if "limitations" in marks:
        page, column, y = marks["limitations"]
        status = "OK" if page <= 8 or (page == 9 and column == "left" and y < 120) else "OVER"
        print(f"budget   main content ends before Limitations at page {page} ({column}): {status}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, help="built PDF for the page-budget report")
    parser.add_argument("--math", action="store_true", help="also list digits inside math")
    args = parser.parse_args()
    paths, every = sources(PAPER)
    supp_paths, supp_every = sources(PAPER, "supplement.tex")
    supp_paths = [p for p in supp_paths if p not in paths]
    supp_every = [p for p in supp_every if p not in every]
    # Released response texts (examples/) may mention prices; they are data, not accounting.
    tables = [path for path in every + supp_every if path.parent.name != "examples"]
    failures = (check_literals(paths + supp_paths, args.math) + check_terms(tables)
                + check_placeholders(paths + supp_paths)
                + check_supplement_refs(every, supp_every))
    if args.pdf:
        page_budget(args.pdf)
    print(f"checked {len(paths)} paper and {len(supp_paths)} supplement hand-written files: "
          f"{failures} problem line(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
