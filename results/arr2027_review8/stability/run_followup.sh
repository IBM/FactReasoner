#!/bin/zsh
cd /Users/radu/git/IBM/FactReasoner
set -a; . ./.env; set +a
export OPENAI_API_KEY="$ANTHROPIC_AUTH_TOKEN" LOCOBENCH_NO_CACHE=1
L=results/arr2027_review8/stability/logs/followup.log
P=(.venv/bin/python -u scripts/arr_review8_stability.py sample)
run() { echo "== $* $(date)" >> $L; $P[@] "$@" >> $L 2>&1; echo "EXIT $? $(date)" >> $L; }
run --cfg gpt6 --k 20 --which inc --budget 100000 --concurrency 6
run --cfg gpt6 --k 10 --which fullinv --budget 100000 --concurrency 6
run --cfg cd --k 20 --budget 100000 --concurrency 6
run --cfg cd --k 40 --budget 100000 --concurrency 6
.venv/bin/python -u scripts/arr_review8_stability.py eval --macros docs/arr2027/coherence/numbers_r8_stab.tex >> $L 2>&1
echo "EVAL EXIT $? $(date)" >> $L
