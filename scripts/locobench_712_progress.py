"""Read-only experiment progress; never prints model answers or credentials."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/locobench_arr_experiments_7_12_20261211'


def main():
    status=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
    counts=defaultdict(lambda:dict(attempts=0,successful_keys=set(),failed_attempts=0))
    tokens=0;usd=0.;last=None
    path=OUT/'calls.jsonl'
    if path.exists():
        with path.open() as f:
            for line in f:
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                k=r.get('experiment',r['task'])+'/'+r['model'];c=counts[k];c['attempts']+=1
                if r.get('ok'):c['successful_keys'].add(tuple(r['key']))
                else:c['failed_attempts']+=1
                tokens+=r.get('accounted_tokens',0);usd+=r.get('accounted_usd',0);last=r.get('finished_utc')
    result=dict(status=status,last_completed_call=last,accounted_tokens=tokens,accounted_gateway_usd=round(usd,2),groups={k:dict(v,successful_keys=len(v['successful_keys'])) for k,v in sorted(counts.items())})
    for name in ('request_totals','development_gates','test_admission','local_view_admission'):
        p=OUT/(name+'.json')
        if p.exists():result[name]=json.loads(p.read_text())
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
