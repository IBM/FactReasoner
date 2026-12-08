#!/bin/zsh
# Graph-miner arms (K=5, taxonomy v2) over an atomized external dataset (scripts/arg_lcs.py):
#   zsh scripts/run_ext_mined.sh <data-dir> <results-dir> [arm ...]
#   arms: graph_gpt6 (IBM gateway), graph_deepseek (CurveBender; configs/rits_models.json)
# Data: <data-dir>/items.jsonl (no gold relations). Results: <results-dir>/arms/<arm>.
# Arms run concurrently, SHARDS[arm] processes each (items split round-robin); the script waits
# for all of them. Re-running resumes (failed cells are re-run). Gateway cache off.
cd /Users/radu/git/IBM/FactReasoner
set -a; . ./.env; set +a
export OPENAI_API_KEY="$ANTHROPIC_AUTH_TOKEN"
export LOCOBENCH_NO_CACHE=1
DATA=${1:?usage: run_ext_mined.sh <data-dir> <results-dir> [arm ...]}; ROOT=${2:?}; shift 2
typeset -A ARMS SHARDS
ARMS[graph_gpt6]="mined:gpt-6-sol:graph:k5-tv2";                     SHARDS[graph_gpt6]=${GPT6_SHARDS:-4}
ARMS[graph_deepseek]="mined:deepseek-v4.1-flash-think:graph:k5-tv2"; SHARDS[graph_deepseek]=${DS_SHARDS:-3}
setopt null_glob
want=($@); (( $#want )) || want=(graph_gpt6 graph_deepseek)
pids=()
for g in $want; do
  d=$ROOT/arms/$g; mkdir -p $d
  n=${SHARDS[$g]}
  for ((k=0; k<n; k++)); do
    ids=$(python3 -I -c "
import json,sys
ids=[json.loads(l)['id'] for l in open(sys.argv[1]) if l.strip()]
print(','.join(ids[int(sys.argv[2])::int(sys.argv[3])]))" $DATA/items.jsonl $k $n)
    [[ -z $ids ]] && continue
    .venv/bin/python -u -m fact_reasoner.locoeval.cli --data-dir $DATA --sample-cache-dir $ROOT/samples \
      --merlin-path /Users/radu/git/merlin/build_boost192/merlin --window 4 --resume --no-report --no-pdf \
      --out-dir $d --arms ${ARMS[$g]} --items $ids >> $d/run_shard$k.log 2>&1 &
    pids+=($!)
    echo "$g shard $k pid $!"
  done
done
wait $pids
for g in $want; do
  d=$ROOT/arms/$g
  echo "$g: $(ls $d/records 2>/dev/null | wc -l | tr -d ' ') records, $(grep -l '"error"' $d/records/*.json 2>/dev/null | wc -l | tr -d ' ') errors"
done
echo "done"
