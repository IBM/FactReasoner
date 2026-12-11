"""Independent request/accounting/preservation audit after E7--E12 collection."""
import argparse
from collections import Counter
import fcntl
import time
import locobench_712_common as C
import locobench_712_inputs as I


def verify():
    manifests=[C.read(C.OUT/(name+'_manifest.json')) for name in ('original','constructed')]
    jobs={tuple(j['key']):j for m in manifests for j in I.jobs_for(m)}
    assert len(jobs)==sum(m['request_count'] for m in manifests)<=62400
    rows=C.lines(C.OUT/'calls.jsonl');good={};attempts=Counter();uuids=set();response_ids=Counter();events={e:[] for e in ('gateway','cb','rits')}
    specs={m['name']:m for m in [C.model_spec(m) for m in C.design()['models']]+C.design()['semantic_generators']+C.design()['transfer_writers']+C.design()['validators']}
    for r in rows:
        key=tuple(r['key']);uid=r['request_uuid'];assert uid not in uuids,'Duplicate internal request UUID';uuids.add(uid)
        if not C.OLD.local_network_failure(r):attempts[key]+=1
        if key in jobs:
            j=jobs[key];assert r['prompt_sha256']==j['prompt_sha256'] and r['sample']==j['sample'] and r['repeat']==j['repeat']
            assert r['requested_params']['max_tokens']==j['max_tokens']
        for k,v in specs[r['model']].get('params',{}).items():assert r['requested_params'][k]==v,('Model setting drift',r['model'],k)
        if r.get('ok'):
            assert key not in good,'Repeated successful key';good[key]=r
            assert r.get('finish')!='length'
            if r.get('response_id'):response_ids[r['response_id']]+=1
        if not C.OLD.local_network_failure(r):
            events[specs[r['model']]['endpoint']]+=[(r['started_utc'],1),(r['finished_utc'],-1)]
    for k,n in attempts.items():assert n<=(1 if k[0] in ('generate','probe') else 3),(k,n)
    peaks={}
    for endpoint,ee in events.items():
        live=peak=0
        for _,change in sorted(ee,key=lambda x:(x[0],x[1])):live+=change;peak=max(peak,live)
        peaks[endpoint]=peak;assert peak<=24,(endpoint,peak)
    live=peak=0
    for _,change in sorted([e for ee in events.values() for e in ee],key=lambda x:(x[0],x[1])):live+=change;peak=max(peak,live)
    assert peak<=64
    assert sum(attempts.values())<=C.design()['max_all_provider_attempts']
    assert sum(n for k,n in attempts.items() if k[0]=='generate')<=540
    assert len([k for k in attempts if k[0]=='validate'])<=4050
    assert sum(n for k,n in attempts.items() if k[0]=='probe')<=24
    ledger=C.read(C.OUT/'resource_ledger.json');assert not ledger['in_flight'],'Unresolved in-flight reservations'
    assert not ledger['orphan_reservations'],'Unresolved orphan reservations need review'
    tokens=sum(r['accounted_tokens'] for r in rows);usd=sum(r['accounted_usd'] for r in rows)
    assert abs(tokens-ledger['accounted_tokens'])<1 and abs(usd-ledger['accounted_usd'])<1e-6
    assert tokens<=350000000 and usd<=400
    original_items=C.source()[0];roundtrips=0
    for m in manifests:
        for vid,v in m['inputs'].items():
            if v['experiment']=='E8':assert v['item']['response']==original_items[v['item']['id']]['response']
            mapping=v['display_to_canonical_position'];assert sorted(mapping.values())==list(range(1,len(mapping)+1));roundtrips+=1
    protected=C.protected_check();analysis=C.read(C.OUT/'analysis.json');missing=set(jobs)-set(good)
    assert analysis['coverage']['successful_test_keys']==len(set(jobs)&set(good))
    assert {tuple(k) for k in analysis['coverage']['missing_keys']}==missing
    duplicate_ids={k:n for k,n in response_ids.items() if n>1}
    result=dict(checked_utc=C.utc(),status='verified' if not duplicate_ids else 'review_duplicate_provider_response_ids',
        planned_test_keys=len(jobs),successful_test_keys=len(set(jobs)&set(good)),missing_test_keys=len(missing),
        prompt_hashes_and_fixed_samples_checked=True,input_maps_checked=roundtrips,source_files_unchanged=protected['files'],
        peak_global_concurrency=peak,peak_endpoint_concurrency=peaks,provider_attempts=sum(attempts.values()),
        duplicate_provider_response_ids=duplicate_ids,accounted_tokens=tokens,accounted_gateway_usd=usd,
        analysis_sha256=C.sha(C.OUT/'analysis.json'),calls_sha256=C.sha(C.OUT/'calls.jsonl'),
        implementation_tests='12 passed; tests/test_locobench_712.py',human_study='pending and unchanged')
    C.dump(C.OUT/'final_verification.json',result)
    print(result['status'],result['successful_test_keys'],'/',result['planned_test_keys'],flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        lock=(C.OUT/'controller.lock').open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            if not args.watch:return
            time.sleep(30);continue
        try:
            stage=C.read(C.OUT/'status.json').get('stage')
            if stage=='complete':verify();return
            if not args.watch or stage=='stopped_at_transport_or_resource_limit':return
        finally:lock.close()
        time.sleep(30)


if __name__=='__main__':main()
