#!/bin/zsh
cd /Users/radu/git/IBM/FactReasoner
set -a; . ./.env; set +a
export LOCOBENCH_NO_CACHE=1
L=results/arr2027_review8/judges/logs/followup.log
for r in absolute100 absolute5extra; do
  echo "== $r $(date)" >> $L
  .venv/bin/python -u scripts/arr_review8_judges.py run $r --workers 24 >> $L 2>&1
  echo "EXIT $r $? $(date)" >> $L
done
.venv/bin/python -u scripts/arr_review8_judges.py >> $L 2>&1
echo "EVAL EXIT $? $(date)" >> $L
