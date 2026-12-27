#!/usr/bin/env bash
# Build the paper (main.tex: main text + appendix) and the supplementary material
# (supplement.tex) outside this directory. The supplement resolves the paper's labels
# through xr-hyper, so main is built first and its .aux is put on TEXINPUTS.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-/tmp/cohbuild2}"
mkdir -p "$OUT"
latexmk -pdf -interaction=nonstopmode -outdir="$OUT" main.tex >"$OUT/main.build.log" 2>&1 \
  || { echo "main.tex failed; see $OUT/main.log"; exit 1; }
TEXINPUTS="$OUT:${TEXINPUTS:-}" latexmk -pdf -interaction=nonstopmode -outdir="$OUT" \
  supplement.tex >"$OUT/supplement.build.log" 2>&1 \
  || { echo "supplement.tex failed; see $OUT/supplement.log"; exit 1; }
for d in main supplement; do
  # TeX wraps long output paths, sometimes inside the word "pages".
  pages=$(LC_ALL=C tr -d '[:space:]' <"$OUT/$d.log" | LC_ALL=C sed -nE 's/.*Outputwrittenon.*\(([0-9]+)pages.*/\1 pages/p')
  undef=$(grep -c 'LaTeX Warning: Reference .* undefined' "$OUT/$d.log" || true)
  multi=$(grep -c 'Label .* multiply defined' "$OUT/$d.log" || true)
  undef=${undef:-0}
  multi=${multi:-0}
  if [[ -z "$pages" ]]; then
    echo "$d: could not read page count; see $OUT/$d.log"
    exit 1
  fi
  echo "$d: $pages, undefined refs: $undef, multiply defined: $multi"
  if [[ "$undef" != 0 || "$multi" != 0 ]]; then
    exit 1
  fi
done
