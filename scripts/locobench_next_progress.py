"""Read-only progress snapshot for the prospective LoCoBench package."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/locobench_arr_next_package_20261210'
DATA=ROOT/'data/locobench-arr-controls-v2'


def read(path):return json.loads(path.read_text()) if path.exists() else None


def main():
    counts=Counter();good=set();errors=Counter();latest=None
    path=OUT/'calls.jsonl'
    if path.exists():
        with path.open() as f:
            for line in f:
                if not line.endswith('\n'):break
                r=json.loads(line);counts[(r['task'],r['model'],'valid' if r.get('ok') else 'failed')]+=1;latest=r.get('finished_utc')
                if r.get('ok'):good.add(tuple(r['key']))
                if r.get('error'):errors[r['error']]+=1
    ledger=read(OUT/'resource_ledger.json') or {};request=read(OUT/'request_manifest.json')
    result=dict(last_completed_call_utc=latest,stage='development',calls={'/'.join(k):n for k,n in sorted(counts.items())},errors=dict(errors),
                accounted_gateway_usd=ledger.get('accounted_usd'),accounted_tokens=ledger.get('accounted_tokens'),in_flight=len(ledger.get('in_flight',{})),
                reserved_gateway_usd=sum(x['usd'] for x in ledger.get('in_flight',{}).values()),reserved_tokens=sum(x['tokens'] for x in ledger.get('in_flight',{}).values()),stopped=ledger.get('stopped'))
    for phase in ('development','test'):
        report=read(DATA/phase/'report.json');admission=read(DATA/phase/'admission.json') or {};attempts=read(DATA/phase/'attempts.json') or {}
        result[phase]=dict(report=report,admitted_units=len(admission),admitted_by_kind=dict(Counter(x['unit']['kind'] for x in admission.values())),units_with_saved_attempts=len(attempts))
    if (OUT/'construction_freeze.json').exists():result['stage']='test construction'
    if request:
        result['stage']='evaluator collection';keys={tuple(j['key']) for j in request['jobs']};result['evaluator_keys']=dict(planned=len(keys),complete=len(keys&good),remaining=len(keys-good))
    analysis=read(OUT/'analysis.json')
    if analysis:
        result['latest_analysis_status']=analysis['status']
        result['latest_analysis_utc']=analysis.get('created_utc')
        if result['in_flight']:
            result['stage']='evaluator collection (prior analysis is incomplete)'
        elif not request or not result['evaluator_keys']['remaining']:
            result['stage']='analysis: '+analysis['status']
        else:
            result['stage']='collection incomplete; no requests currently in flight'
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
