"""Resumable execution of the authorized full E7--E12 package."""
import argparse
from pathlib import Path
import json
import locobench_712_common as C
import locobench_712_inputs as I
import locobench_712_construction as B
import locobench_712_analysis as A


def status(stage,**details):
    C.dump(C.OUT/'status.json',dict(updated_utc=C.utc(),stage=stage,**details))
    print(C.utc(),stage,json.dumps(details),flush=True)


def health(runner):
    specs={m['name']:m for m in [C.model_spec(m) for m in C.design()['models']]+C.design()['semantic_generators']+C.design()['transfer_writers']+C.design()['validators']}
    jobs=[C.job(m,'probe',['initial-health',m['name']], 'Reply with the single word READY.',max_tokens=512,max_attempts=1) for m in specs.values()]
    runner.run(jobs)
    result={j['model']['name']:bool(runner.good.get(tuple(j['key']))) for j in jobs};C.dump(C.OUT/'endpoint_health.json',result)
    return result


def stopped(runner):
    if runner.stop.is_set():
        status('stopped_at_transport_or_resource_limit',accounted_usd=runner.spent,accounted_tokens=runner.tokens)
        return True
    return False


def development(runner):
    status('development_format_checks')
    m=I.save_manifest('development',I.make_original_manifest(True));runner.run(I.jobs_for(m))
    if stopped(runner):return None
    format_counts={}
    for j in I.jobs_for(m):
        key=j['experiment']+'/'+j['model']['name']+'/'+j['condition'];v=format_counts.setdefault(key,dict(planned=0,successful=0));v['planned']+=1;v['successful']+=tuple(j['key']) in runner.good
    C.dump(C.OUT/'development_format_report.json',format_counts)
    reports={}
    for arm in ('E7','E11b'):
        status('development_construction',arm=arm)
        _,reports[arm]=B.construct_units(runner,arm,True,B.source_units(arm,True))
        if stopped(runner):return None
    status('development_transfer_plans')
    plans=B.construct_plans(runner,True)
    if stopped(runner):return None
    _,reports['E9']=B.construct_units(runner,'E9',True,B.transfer_units(plans))
    if stopped(runner):return None
    C.dump(C.OUT/'development_gates.json',reports)
    return reports


def data_code():return [C.ROOT/'scripts'/n for n in ('locobench_712_common.py','locobench_712_inputs.py','locobench_712_construction.py')]


def all_stages(workers):
    C.prepare();status('offline_E10a');A.offline()
    C.freeze('implementation',data_code())
    runner=C.Runner(workers=min(workers,64));status('endpoint_health');health(runner)
    if stopped(runner):return
    gates=development(runner)
    if gates is None:return
    C.freeze('development',data_code()+[C.OUT/'development_gates.json'])
    # Freeze/test original-input arms independently of construction admission.
    status('freeze_original_inputs')
    original=I.save_manifest('original',I.make_original_manifest())
    C.dump(C.OUT/'local_view_admission.json',dict(candidate_families=24,eligible_families=24-len(original['excluded_local']),excluded=original['excluded_local']))
    admitted={};reports={}
    for arm in ('E7','E11b','E9'):
        if not gates[arm]['gate_pass']:
            reports[arm]=dict(status='not_run_development_gate_failed',development=gates[arm],admitted=0);admitted[arm]={};continue
        status('test_construction',arm=arm)
        if arm=='E9':
            plans=B.construct_plans(runner,False)
            if stopped(runner):return
            units=B.transfer_units(plans)
        else:units=B.source_units(arm,False)
        admitted[arm],reports[arm]=B.construct_units(runner,arm,False,units)
        if stopped(runner):return
    C.dump(C.OUT/'test_admission.json',reports)
    constructed=I.save_manifest('constructed',B.construction_manifest(admitted))
    C.freeze('test_inputs',data_code()+[C.OUT/'original_manifest.json',C.OUT/'constructed_manifest.json',C.OUT/'test_admission.json'])
    jobs=list(I.jobs_for(original))+list(I.jobs_for(constructed));assert len(jobs)<=62400
    assert len({tuple(j['key']) for j in jobs})==len(jobs)
    C.dump(C.OUT/'request_totals.json',dict(test_evaluator_keys=len(jobs),development_evaluator_keys=336,nominal_maximum=62400))
    status('test_evaluation',planned=len(jobs),original=original['request_count'],constructed=constructed['request_count'])
    runner.run(jobs)
    if stopped(runner):return
    status('analysis',successful=sum(tuple(j['key']) in runner.good for j in jobs),planned=len(jobs))
    A.analyze(original,constructed,runner.rows)
    C.protected_check();status('complete',planned=len(jobs),successful=sum(tuple(j['key']) in runner.good for j in jobs),accounted_usd=runner.spent,accounted_tokens=runner.tokens)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','offline','health','development','all','analyze']);p.add_argument('--workers',type=int,default=64);args=p.parse_args()
    C.prepare()
    if args.stage=='prepare':print('Prepared isolated full package');return
    if args.stage=='offline':A.offline();return
    if args.stage=='all':all_stages(args.workers);return
    if args.stage=='analyze':A.analyze(C.read(C.OUT/'original_manifest.json'),C.read(C.OUT/'constructed_manifest.json'),C.lines(C.OUT/'calls.jsonl'));return
    C.freeze('implementation',data_code());runner=C.Runner(workers=min(args.workers,64))
    if args.stage=='health':health(runner)
    elif args.stage=='development':development(runner)


if __name__=='__main__':main()
