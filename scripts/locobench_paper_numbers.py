"""Emit the LoCoBench paper's text, design and study macros from saved sources; no model calls.

Every number in the hand-written prose of docs/arr2027/locobench is a macro. Results come
from saved analyses, design constants from frozen designs, configs, code constants or the
exported prompts, and study protocol numbers from the study builder, analysis script and
pre-registration (never from the sealed key). The spec lives in
docs/arr2027/locobench/numbers_spec.json; each entry names its source file, a Python
expression that extracts the value, and a display format.

    .venv/bin/python scripts/locobench_paper_numbers.py          # write numbers_{text,design,study}.tex
    .venv/bin/python scripts/locobench_paper_numbers.py --check  # evaluate only; exit 1 on errors

Entries of kind "assert" check a value that the text states in words (e.g. "none passes")
and emit no macro. Expression environment: `d` is the parsed source (JSON object, list of JSONL rows, or the
module-level literal constants of a .py file, also bound as bare names), `text` is the raw file text, `files` maps
each path matched by a glob to its parsed JSON, and `re`, `math`, `glob` are available.
"""
from __future__ import annotations

import argparse
import ast
import glob as globmod
import hashlib
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/arr2027/locobench"
SPEC = PAPER / "numbers_spec.json"
OUTPUT = {"result": "numbers_text.tex", "design": "numbers_design.tex", "study": "numbers_study.tex"}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen", "twenty"]
ORDINALS = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
            "eighth", "ninth", "tenth"]


def forbidden(path: str) -> bool:
    return "/key/" in path or path.endswith("/key") or "key.json" in path


def py_constants(text: str) -> dict:
    """Module-level assignments whose values are Python literals."""
    found = {}
    for node in ast.parse(text).body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) and node.value else [])
        for target in targets:
            if isinstance(target, ast.Name):
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError, TypeError):
                    pass
    return found


@lru_cache(maxsize=None)
def load(source: str):
    if forbidden(source):
        raise PermissionError(f"refusing to read the sealed study key: {source}")
    if any(ch in source for ch in "*?["):
        paths = sorted(globmod.glob(str(ROOT / source)))
        if not paths:
            raise FileNotFoundError(source)
        return {"files": {str(Path(p).relative_to(ROOT)): load_one(Path(p))[0] for p in paths}}
    parsed, text = load_one(ROOT / source)
    return {"d": parsed, "text": text}


def load_one(path: Path):
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text), text
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()], text
    if path.suffix == ".py":
        return py_constants(text), text
    return None, text


def evaluate(entry: dict):
    env = {"re": re, "math": math, "glob": globmod, "bool": bool, "isinstance": isinstance,
           "tuple": tuple, "len": len, "sum": sum, "min": min,
           "max": max, "sorted": sorted, "set": set, "round": round, "abs": abs, "any": any,
           "all": all, "int": int, "float": float, "str": str, "list": list, "dict": dict,
           "zip": zip, "range": range, "enumerate": enumerate}
    if entry.get("source"):
        loaded = load(entry["source"])
        env.update(loaded)
        if entry["source"].endswith(".py"):
            env.update(loaded["d"])     # module constants are also bare names
    env["ROOT"] = ROOT
    # Globals, not locals, so comprehensions inside an expression see the environment.
    return eval(entry["expr"], {"__builtins__": {}, **env})  # noqa: S307 - repository-owned spec


def tex_group(number: str) -> str:
    return number.replace(",", "{,}")


def display(value, fmt: str) -> str:
    """Render a value; formats are Python format specs or the named forms below."""
    if isinstance(value, str) and re.fullmatch(r"[-+]?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?", value):
        value = float(value) if re.search(r"[.eE]", value) else int(value)   # regex captures
    if fmt == "word":
        return WORDS[int(value)]
    if fmt == "Word":
        return WORDS[int(value)].capitalize()
    if fmt == "ordinal":
        return ORDINALS[int(value)]
    if fmt == "sci":            # 8.3\times10^{-16} (use inside math)
        mantissa, exponent = f"{value:.1e}".split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"
    if fmt == "pow10":          # 10^{-10} (use inside math)
        return rf"10^{{{round(math.log10(value))}}}"
    if fmt == "join":           # sequence joined by "/"
        return "/".join(str(v) for v in value)
    if fmt == "str":
        return str(value)
    if fmt == "signed1":        # +6.9 / $-1.4$-safe minus
        text = f"{value:+.1f}"
        return text.replace("-", "$-$", 1) if text.startswith("-") else text
    return tex_group(format(value, fmt))


def macro_line(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="evaluate without writing")
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    names, errors, rendered = set(), [], {kind: [] for kind in OUTPUT}
    provenance = {}
    for entry in spec:
        name = entry["macro"]
        if not re.fullmatch(r"[A-Za-z]+", name) or name in names:
            errors.append(f"{name}: invalid or duplicate macro name")
            continue
        names.add(name)
        try:
            value = evaluate(entry)
            shown = display(value, entry["format"])
        except Exception as exc:  # report every failure, not just the first
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if "expect" in entry and shown != entry["expect"]:
            errors.append(f"{name}: renders {shown!r}, expected {entry['expect']!r}")
        if entry["kind"] == "assert":   # a claim in the text (e.g. "No ... passes"); checked, not emitted
            continue
        rendered[entry["kind"]].append((name, shown))
        provenance[name] = {"kind": entry["kind"], "source": entry.get("source"),
                            "expr": entry["expr"], "format": entry["format"],
                            "value": value if isinstance(value, (int, float, str, list)) else str(value),
                            "display": shown}
    for line in errors:
        print("error", line)
    if errors:
        return 1
    if not args.check:
        for kind, file in OUTPUT.items():
            header = f"% Generated by scripts/locobench_paper_numbers.py from numbers_spec.json -- do not edit.\n"
            (PAPER / file).write_text(header + "".join(macro_line(n, v) for n, v in sorted(rendered[kind])))
        sources = sorted({e["source"] for e in spec if e.get("source") and not any(c in e["source"] for c in "*?[")})
        (PAPER / "numbers_provenance.json").write_text(json.dumps(
            {"spec_sha256": sha(SPEC), "renderer_sha256": sha(Path(__file__)),
             "source_sha256": {s: sha(ROOT / s) for s in sources}, "macros": provenance},
            indent=1, sort_keys=True) + "\n")
    print(f"{len(names)} macros: " + ", ".join(f"{len(v)} {k}" for k, v in rendered.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
