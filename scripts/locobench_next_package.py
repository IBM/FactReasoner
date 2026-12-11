"""Resumable controller for the authorized prospective LoCoBench package."""
import argparse
from collections import Counter
from pathlib import Path
import json
import os
import sys
import locobench_next_common as C
import locobench_next_construction as B


def protected_sources():
    """Protect scientific content; track Finder's per-directory UI metadata separately."""
    manifest=C.read(C.OUT/'source_manifest.json');checked=0;metadata=[];bad=[]
    for path,expected in manifest['protected'].items():
        p=C.ROOT/path;actual=C.sha(p) if p.exists() else None
        if p.name=='.DS_Store':
            if actual!=expected:metadata.append(dict(path=path,original_sha256=expected,current_sha256=actual))
            continue
        checked+=1
        if actual!=expected:bad.append(path)
    C.dump(C.OUT/'protected_source_check.json',dict(checked_utc=C.utc(),scientific_files_checked=checked,changed_scientific_files=bad,changed_finder_metadata=metadata))
    assert not bad,('Protected scientific files changed',bad)
    return checked


def endpoint_health(runner):
    # Neutral checks have a short transport timeout; benchmark timeouts and
    # payloads remain frozen. Every probe is still logged and budgeted by Runner.
    import urllib.request
    original=urllib.request.urlopen
    def short_open(request,timeout=360):return original(request,timeout=30)
    stamp=C.utc();jobs=[C.job(C.model_spec(spec),'probe',['health',stamp],
        'Reply with the single word READY.',max_tokens=512,max_attempts=1,health_transport_timeout=30) for spec in C.design()['models']]
    try:
        urllib.request.urlopen=short_open
        runner.run(jobs)
    finally:urllib.request.urlopen=original
    result=dict(checked_utc=C.utc(),models={})
    for j in jobs:
        row=next((r for r in reversed(runner.rows) if r['key']==j['key']),None)
        result['models'][j['model']['name']]=dict(ok=bool(row and row.get('ok')),error=row.get('error') if row else 'not_attempted',seconds=row.get('seconds') if row else None)
    C.dump(C.OUT/'endpoint_health.json',result);print(json.dumps(result,indent=2),flush=True)
    return result


def code_files():
    # Freeze data-generating code and prompts. Analysis/controller bug fixes are
    # separately versioned and cannot change the frozen data or admission.
    return [C.ROOT/'scripts'/x for x in ('locobench_next_common.py','locobench_next_construction.py','locobench_experiments.py')]+[C.ROOT/'src/fact_reasoner/locoeval/graph_miner.py']+[p for p in (C.OUT/'runtime_config.json',C.OUT/'development_amendment.json') if p.exists()]


def freeze():
    p=C.OUT/'construction_freeze.json'
    if p.exists():
        frozen=C.read(p)
        expected=dict(frozen['source_hashes'])
        repair=C.OUT/'evaluation_launch_repair_20261210.json'
        if repair.exists():
            amendment=C.read(repair)
            assert amendment['parent_freeze_sha256']==C.sha(p),'Repair belongs to a different freeze'
            for path,h in amendment['source_hashes'].items():
                assert expected[path]==amendment['previous_source_hashes'][path],'Repair source history mismatch'
                expected[path]=h
        for path,h in expected.items():assert C.sha(C.ROOT/path)==h,('Frozen implementation drift',path)
        return frozen
    assert (C.DATA/'development/report.json').exists(),'Complete development before freezing'
    assert C.read(C.DATA/'development/report.json').get('complete',True),'Development stopped before completion'
    result=dict(frozen_utc=C.utc(),source_hashes={str(p.relative_to(C.ROOT)):C.sha(p) for p in code_files()},
                generation_header=B.GEN_HEADER,validation_prompt=B.VALIDATOR,marker_lexicon=C.OLD.marker_phrases(),
                word_count='str.split whitespace tokens',marker_count='case-insensitive word-boundary phrase matches, each lexicon entry counted independently',
                local_sentence_boundary=r'(?<=[.!?])\s+(?=[A-Z"\u201c])',development_report=C.read(C.DATA/'development/report.json'),
                admission='Earliest complete unit passing mechanical checks and >=2/3 whole-response validator readings for every cell. No evaluator outcomes used.',
                transport='Generator key has one attempt; up to three complete-unit attempts. Validator/evaluator keys have up to three attempts. Local DNS failures do not count.')
    C.dump(p,result);return result


def manifest():
    p=C.OUT/'evaluation_manifest.json'
    if p.exists():
        m=C.read(p)
        expected=dict(m['source_hashes'])
        repair=C.OUT/'evaluation_launch_repair_20261210.json'
        if repair.exists():
            amendment=C.read(repair)
            if amendment.get('data_source_hashes'):
                assert amendment['parent_evaluation_manifest_sha256']==C.sha(p),'Data repair belongs to another manifest'
                for path,h in amendment['data_source_hashes'].items():
                    assert expected[path]==amendment['previous_data_source_hashes'][path],'Data repair history mismatch'
                    expected[path]=h
                assert C.read(C.DATA/'local_views.json')['items']==m['populations']['local'],'Local evaluator inputs changed'
        for path,h in expected.items():assert C.sha(C.ROOT/path)==h,('Admission/source drift',path)
        return m
    original,families,_=C.source();admitted=C.read(C.DATA/'test/admission.json');local=C.read(C.DATA/'local_views.json')
    populations={'full':original,'controls':{},'local':local['items']};repeat_items=[];ladders=[];stability=[]
    def add(ex,condition,pop,fid,typ,ids,declared='increase',generator=None):
        it=populations[pop][ids[0]];ladders.append(dict(experiment=ex,condition=condition,population=pop,family_id=fid,type=typ,item_ids=ids,declared=declared,question=it['meta']['framing'],generator=generator))
    for f in families:
        for l in f['ladders']:add('E6','full','full',f['family_id'],l['type'],l['item_ids'],l['declared'])
    for uid,entry in sorted(admitted.items()):
        unit=entry['unit'];sf=unit['selection'];kind=unit['kind'];its=entry['items'];fid=sf['family_id'];typ=sf['primary'];gen=sf['generator']
        populations['controls'].update({it['id']:it for it in its.values()})
        ex={'matched':'E4a','decoy':'E4b','distance':'E5b'}[kind]
        regimes=['pair'] if kind=='decoy' else ['short','long'] if kind=='matched' else ['near','far']
        for regime in regimes:
            ids=[its[f'd{j}']['id'] for j in range(2)] if kind=='decoy' else [its[f'r{j}-{regime}']['id'] for j in range(3)]
            add(ex,regime,'controls',fid,typ,ids,generator=gen)
        if kind!='decoy':
            for rung in range(3):stability.append(dict(experiment=ex,kind='same_rung_'+regimes[0]+'_'+regimes[1],population='controls',a=its[f'r{rung}-{regimes[0]}']['id'],b=its[f'r{rung}-{regimes[1]}']['id'],family_id=fid,question=sf['question']))
        if kind in ('matched','decoy') and sf['repeat_subpanel']:
            for it in its.values():
                repeat_items.append(it['id']);stability.append(dict(experiment=ex,kind='identical_text_repeat',population='controls',a=it['id'],b=it['id'],repeat_b=1,family_id=fid,question=sf['question']))
    for f in local['families']:
        sf=f['selection'];fid=sf['family_id'];typ=sf['primary'];add('E5a','full','full',fid,typ,sf['primary_item_ids'])
        for view in ('passages','windows'):
            ids=[a['item_id'] for a in sorted(f['audit'],key=lambda a:a['rung']) if a['view']==view];add('E5a',view,'local',fid,typ,ids)
    admission={}
    selection=C.read(C.OUT/'selection.json')['selected_families'];cells=sorted({(x['primary'],x['domain']) for x in selection})
    for kind in ('matched','decoy','distance'):
        admitted_sf=[x['unit']['selection'] for x in admitted.values() if x['unit']['kind']==kind];n=len(admitted_sf);types=Counter(x['primary'] for x in admitted_sf);counts=Counter((x['primary'],x['domain']) for x in admitted_sf)
        limited=(n<12 or any(types[t]<3 for t in ('CHAIN','CONFLICT','SIGN'))) if kind=='distance' else (n<24 or any(types[t]<6 for t in ('CHAIN','CONFLICT','SIGN')) or any(counts[c]==0 for c in cells))
        admission[kind]=dict(candidate_units=24 if kind=='distance' else 48,admitted_units=n,types=dict(types),cells={str(c):counts[c] for c in cells},feasibility_limited=limited,generators=dict(Counter(x['generator'] for x in admitted_sf)))
    admission['local']=dict(candidate_units=48,admitted_units=len(local['families']),excluded=local['excluded'])
    sources=[C.DATA/'test/admission.json',C.DATA/'test/attempts.json',C.DATA/'local_views.json',C.OUT/'construction_freeze.json']
    result=dict(frozen_utc=C.utc(),source_hashes={str(p.relative_to(C.ROOT)):C.sha(p) for p in sources},populations=populations,repeat_items=repeat_items,ladders=ladders,stability_pairs=stability,admission_summary=admission)
    C.dump(p,result);return result


def jobs_for(m):
    for p,items in m['populations'].items():yield from C.evaluator_jobs(items,p)
    repeats={i:m['populations']['controls'][i] for i in m['repeat_items']}
    yield from C.evaluator_jobs(repeats,'controls',rep=1)


def prepare_jobs(m):
    jobs=list(jobs_for(m));simple=[{k:v for k,v in j.items() if k not in ('prompt','model')} for j in jobs]
    p=C.OUT/'request_manifest.json';result=dict(jobs=simple,models=C.design()['models'],sha256=C.hashed(simple),nominal_requests=len(jobs),created_utc=C.utc())
    if p.exists():assert C.read(p)['sha256']==result['sha256'],'Request key/prompt drift'
    else:C.dump(p,result)
    print('Frozen evaluator requests:',len(jobs),'coverage ceiling',C.design()['total_nominal_evaluator_requests'],flush=True)
    assert len(jobs)<=C.design()['total_nominal_evaluator_requests']
    # Render exact prompts before any evaluation. Deduplicate identical text hashes.
    for j in jobs:
        p=C.OUT/'prompts'/(j['prompt_sha256']+'.txt')
        if p.exists():assert p.read_text()==j['prompt']
        else:p.write_text(j['prompt'])
    return jobs


def status():
    rows=C.lines(C.OUT/'calls.jsonl');counts=Counter((r['task'],r['model'],bool(r.get('ok'))) for r in rows)
    ledger=C.read(C.OUT/'resource_ledger.json') if (C.OUT/'resource_ledger.json').exists() else {}
    print(json.dumps(dict(calls={str(k):v for k,v in counts.items()},accounted_gateway_usd=ledger.get('accounted_usd'),accounted_tokens=ledger.get('accounted_tokens'),in_flight=len(ledger.get('in_flight',{}))),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['development','freeze','construct','collect','analyze','all','status','health']);parser.add_argument('--workers',type=int,default=24);args=parser.parse_args();C.prepare()
    if args.stage=='status':status();return
    if args.stage=='analyze':
        from locobench_next_analysis import analyze
        analyze();protected_sources();return
    if args.stage=='freeze':freeze();return
    r=C.Runner(args.workers)
    try:
        if args.stage=='health':endpoint_health(r);return
        # Neutral format check for the development-only validator setting change.
        if (C.OUT/'development_amendment.json').exists():
            spec=next(s for s in C.design()['construction']['validators'] if s['name']=='gemini31')
            j=C.job(spec,'probe',['validator-setting',C.hashed(spec)],'Reply with the single word READY.',max_tokens=512)
            r.run([j]);assert tuple(j['key']) in r.good,'Amended validator setting failed its neutral probe'
        if args.stage in ('all','development') and (not (C.DATA/'development/report.json').exists() or not C.read(C.DATA/'development/report.json').get('complete',True)):B.construct(r,'locobench-slot3-pilot')
        if args.stage=='development':return
        freeze()
        if args.stage in ('all','construct'):
            if not (C.DATA/'test/report.json').exists() or not C.read(C.DATA/'test/report.json').get('complete',True):B.construct(r,'locobench-slot3-test')
            if r.stop.is_set():print('Construction stopped at resource/infrastructure limit',flush=True);return
            if not (C.DATA/'local_views.json').exists():B.local_views()
            manifest()
        if args.stage in ('all','collect'):
            m=manifest();jobs=prepare_jobs(m);protected_sources();r.run(jobs)
            from locobench_next_analysis import analyze
            analyze();protected_sources()
    finally:r.close()

if __name__=='__main__':main()
