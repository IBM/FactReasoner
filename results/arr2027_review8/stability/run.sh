#!/bin/zsh
cd /Users/radu/git/IBM/FactReasoner
set -a; . ./.env; set +a
export OPENAI_API_KEY="$ANTHROPIC_AUTH_TOKEN" LOCOBENCH_NO_CACHE=1
P=(.venv/bin/python -u scripts/arr_review8_stability.py sample)
L=results/arr2027_review8/stability/logs
case $1 in
gpt6) $P[@] --cfg gpt6 --k 10 --which all --budget 2940 --concurrency 4 >> $L/gpt6.log 2>&1
      $P[@] --cfg gpt6 --k 20 --which inv --budget 2940 --concurrency 4 >> $L/gpt6.log 2>&1 ;;
oss07) $P[@] --cfg oss07 --k 10 --which all --concurrency 6 >> $L/oss07.log 2>&1 ;;
oss0) $P[@] --cfg oss0 --k 10 --which all --concurrency 6 >> $L/oss0.log 2>&1 ;;
esac
echo "EXIT $1 $?" >> $L/$1.log
