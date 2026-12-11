"""Isolated E7--E12 execution; prior modules are imported only for pure helpers."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from copy import deepcopy
import fcntl, hashlib, json, os, sys, threading, time, urllib.error, urllib.request, uuid
import numpy as np
import locobench_next_common as PREV
from locobench_next_common import (OLD, ROOT, PAPER, PAIRS, sha, hashed, read, lines,
    source, pair, edgekey, gold, score, aggregate, outcome, model_spec, job, build_prompt,
    VIOLATED, SYMMETRIC, expected_label, coupling_for_sense, is_directed)
OUT=ROOT/'results/locobench_arr_experiments_7_12_20261211'
DATA=ROOT/'data/locobench-arr-controls-v3'
SEED=20261211
utc=OLD.utc

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
    os.replace(temp,path)

def design():
    path=OUT/'runtime_config.json'
    return read(path if path.exists() else PAPER/'experiments_7_12_design.json')

def selection():return read(OUT/'selection.json')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    path=OUT/'source_manifest.json'
    if path.exists():
        manifest=read(path)
        for p,h in manifest['anchors'].items():assert sha(ROOT/p)==h,('Source drift',p)
        return manifest
    d=read(PAPER/'experiments_7_12_design.json');s=read(PAPER/d['selection_file'])
    assert sha(PAPER/d['selection_file'])==d['selection_sha256']
    anchors={**s['source_sha256'],**d['specification_sha256']}
    for p,h in anchors.items():assert sha(ROOT/p)==h,('Source drift',p)
    for p in (PAPER/'experiments_7_12_design.json',PAPER/d['selection_file']):anchors[str(p.relative_to(ROOT))]=sha(p)
    protected={}
    for folder in ('docs/arr2027/coherence','docs/arr2027/locobench','data/locobench-slot3-test','data/locobench-slot3-pilot','data/locobench-arr-controls-v1','data/locobench-arr-controls-v2','results/locobench_arr_experiments_20261209','results/locobench_arr_next_package_20261210'):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and p.name!='.DS_Store':protected[str(p.relative_to(ROOT))]=sha(p)
    runtime=deepcopy(d);runtime.update(status='authorized_full_package',models=d['evaluator_models'])
    lim=d['technical_ceilings'];runtime['proposed_limits']=dict(priced_gateway_total_usd=lim['accounted_and_reserved_gateway_usd'],all_endpoint_total_tokens=lim['accounted_and_reserved_all_endpoint_tokens'],construction_generation_requests_max=d['max_generation_keys'],construction_validation_requests_max=d['max_validation_keys'],neutral_probes_max=d['max_neutral_probe_requests'])
    dump(OUT/'runtime_config.json',runtime);dump(OUT/'selection.json',s);dump(OUT/'frozen_design.json',d)
    manifest=dict(created_utc=utc(),anchors=anchors,protected=protected)
    dump(path,manifest);return manifest

def protected_check():
    m=read(OUT/'source_manifest.json');bad=[p for p,h in m['protected'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    result=dict(checked_utc=utc(),files=len(m['protected']),changed=bad);dump(OUT/'protected_source_check.json',result)
    assert not bad,('Protected files changed',bad)
    return result

def freeze(name,paths):
    dest=OUT/(name+'_freeze.json');hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    if dest.exists():assert read(dest)['sha256']==hashes,('Freeze drift',name)
    else:dump(dest,dict(frozen_utc=utc(),sha256=hashes))

class Runner:
    """One controller with durable in-flight reservations and a bounded work queue.

    Credentials are used only in request headers. Logs omit URLs and all headers.
    """
    def __init__(self,workers=24):
        OUT.mkdir(parents=True,exist_ok=True)
        self.controller_lock=(OUT/'controller.lock').open('a')
        fcntl.flock(self.controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OLD.load_env();self.workers=workers;self.lock=threading.RLock();self.stop=threading.Event()
        self.condition=threading.Condition(self.lock);self.path=OUT/'calls.jsonl';self.probe_count=0
        (OUT/'prompts').mkdir(exist_ok=True)
        self.rits={m['name']:m for m in read(ROOT/'configs/rits_models.json')}
        self.rows=lines(self.path);self.good={tuple(r['key']):r for r in self.rows if r.get('ok')}
        self.attempts=Counter(tuple(r['key']) for r in self.rows if not OLD.local_network_failure(r))
        self.ledger_path=OUT/'resource_ledger.json'
        ledger=read(self.ledger_path) if self.ledger_path.exists() else {}
        # Unknown in-flight calls from an interrupted controller remain conservatively charged.
        self.orphans=ledger.get('orphan_reservations',[])+list(ledger.get('in_flight',{}).values())
        self.orphans=[x for x in self.orphans if not any(r.get('request_uuid')==x['request_uuid'] for r in self.rows)]
        self.attempts.update(tuple(x['key']) for x in self.orphans)
        self.probe_count=sum(r.get('task')=='probe' and not OLD.local_network_failure(r) for r in self.rows)+sum(x['key'][0]=='probe' for x in self.orphans)
        self.spent=sum(r.get('accounted_usd',0) for r in self.rows)+sum(x['usd'] for x in self.orphans)
        self.tokens=sum(r.get('accounted_tokens',0) for r in self.rows)+sum(x['tokens'] for x in self.orphans)
        self.pending={};self.limit=design()['proposed_limits'];self.endpoint_slots={e:threading.BoundedSemaphore(24) for e in ('gateway','cb','rits')};self.save_ledger()

    def preflight(self,specs):
        missing=set()
        for spec in specs:
            names=('ANTHROPIC_BASE_URL','ANTHROPIC_AUTH_TOKEN') if spec['endpoint']=='gateway' else ('CB_BASE_URL','CB_AUTH_TOKEN') if spec['endpoint']=='cb' else ('RITS_API_KEY',)
            missing.update(k for k in names if not os.environ.get(k))
            if spec['endpoint']=='rits':assert spec['model'] in self.rits,'Unknown RITS configuration'
        assert not missing,'Missing environment variable names: '+', '.join(sorted(missing))

    def close(self):
        fcntl.flock(self.controller_lock,fcntl.LOCK_UN);self.controller_lock.close()

    def save_ledger(self):
        dump(self.ledger_path,dict(updated_utc=utc(),accounted_usd=self.spent,accounted_tokens=self.tokens,
             in_flight=self.pending,orphan_reservations=self.orphans,limits=self.limit,stopped=self.stop.is_set()))

    def one(self,j):
        with self.endpoint_slots[j['model']['endpoint']]:
            return self._one(j)

    def _one(self,j):
        k=tuple(j['key']);spec=j['model'];task=j['task'];paid=spec['endpoint']=='gateway'
        self.preflight([spec])
        cap=j.get('max_tokens',{'rating':4096,'graph':16000,'generate':16384,'validate':8192,'probe':32}[task])
        reserve_tokens=len(j['prompt'].encode())+cap+1024;reserve_usd=1.5 if paid else 0.
        reqid=str(uuid.uuid4())
        with self.condition:
            if self.stop.is_set():return None
            if sum(self.attempts.values())+len(self.pending)>=design()['max_all_provider_attempts']:
                self.stop.set();self.save_ledger();return None
            if k in self.good:
                assert self.good[k]['prompt_sha256']==j['prompt_sha256'],'Resume prompt drift'
                return self.good[k]
            if self.attempts[k]>=j.get('max_attempts',3):return None
            if task=='probe' and self.probe_count+sum(x['key'][0]=='probe' for x in self.pending.values())>=self.limit['neutral_probes_max']:return None
            if task=='generate':
                issued=sum(n for key,n in self.attempts.items() if key[0]=='generate')+sum(x['key'][0]=='generate' for x in self.pending.values())
                if issued>=self.limit['construction_generation_requests_max']:self.stop.set();self.save_ledger();return None
            if task=='validate':
                keys={key for key,n in self.attempts.items() if key[0]=='validate' and n}|{tuple(x['key']) for x in self.pending.values() if x['key'][0]=='validate'}
                if k not in keys and len(keys)>=self.limit['construction_validation_requests_max']:self.stop.set();self.save_ledger();return None
            while self.spent+sum(x['usd'] for x in self.pending.values())+reserve_usd>self.limit['priced_gateway_total_usd'] or self.tokens+sum(x['tokens'] for x in self.pending.values())+reserve_tokens>self.limit['all_endpoint_total_tokens']:
                if not self.pending:self.stop.set();self.save_ledger();return None
                self.condition.wait(1)
                if self.stop.is_set():return None
            self.pending[reqid]=dict(request_uuid=reqid,key=j['key'],usd=reserve_usd,tokens=reserve_tokens,started_utc=utc())
            self.save_ledger()
        promptpath=OUT/'prompts'/(j['prompt_sha256']+'.txt')
        if promptpath.exists():assert promptpath.read_text()==j['prompt']
        else:promptpath.write_text(j['prompt'])
        if spec['endpoint'] in ('gateway','cb'):
            prefix='ANTHROPIC' if paid else 'CB'
            url=os.environ[prefix+'_BASE_URL'].rstrip('/')+'/chat/completions'
            headers={'Authorization':'Bearer '+os.environ[prefix+'_AUTH_TOKEN']};model=spec['model']
        else:
            m=self.rits[spec['model']];model=m['model_id'];url=m['base_url'].rstrip('/')+'/v1/chat/completions'
            headers={'RITS_API_KEY':os.environ['RITS_API_KEY']}
        body=dict(model=model,messages=[dict(role='user',content=j['prompt'])],max_tokens=cap,cache={'no-cache':True},**spec.get('params',{}))
        headers.update({'Content-Type':'application/json','Cache-Control':'no-cache','X-Request-ID':reqid})
        row={x:y for x,y in j.items() if x not in ('prompt','model')}
        row.update(model=spec['name'],request_uuid=reqid,requested_model=model,
                   requested_params={x:y for x,y in body.items() if x!='messages'},started_utc=utc(),ok=False)
        start=time.monotonic();cost=None;usage=None
        try:
            request=urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers)
            with urllib.request.urlopen(request,timeout=360) as response:
                result=json.load(response);cost=response.headers.get('x-litellm-response-cost')
            ch=result['choices'][0];msg=ch.get('message') or {};content=msg.get('content') or ''
            value=True if task=='probe' and 'READY' in content else OLD.parse_answer(task,content,101) if task!='probe' else None
            usage=result.get('usage') or {};cost=float(cost) if cost not in (None,'','None') else None
            row.update(content=content,value=value,ok=value is not None and ch.get('finish_reason')!='length',
                       usage=usage,finish=ch.get('finish_reason'),served_model=result.get('model'),
                       response_id=result.get('id'),system_fingerprint=result.get('system_fingerprint'),
                       reasoning_characters=len(msg.get('reasoning_content') or ''))
            if task=='graph' and row['ok']:
                allowed=set(j.get('claim_positions',[]))
                if allowed and any(x['source'] not in allowed or x['target'] not in allowed or x['source']==x['target'] for x in value):
                    row.update(ok=False,error='Graph endpoint outside supplied claim universe')
        except urllib.error.HTTPError as exc:
            row['error']=f'HTTP {exc.code}'
            if exc.code in (401,402,403):self.stop.set()
        except Exception as exc:
            row['error']=type(exc).__name__+': '+str(exc)[:150]
            if OLD.local_network_failure(row):self.stop.set()
        no_request=OLD.local_network_failure(row) or row.get('error') in ('HTTP 401','HTTP 402','HTTP 403')
        total=(usage or {}).get('total_tokens')
        if total is None and usage:total=(usage.get('prompt_tokens',0) or 0)+(usage.get('completion_tokens',0) or 0)
        row.update(finished_utc=utc(),seconds=round(time.monotonic()-start,3),cost_usd=cost,
                   accounted_usd=0 if no_request else (cost if cost is not None else reserve_usd) if paid else 0,
                   accounted_tokens=0 if no_request else total if total is not None else reserve_tokens)
        with self.condition:
            with self.path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            self.rows.append(row);self.spent+=row['accounted_usd'];self.tokens+=row['accounted_tokens'];self.pending.pop(reqid)
            if not OLD.local_network_failure(row):self.attempts[k]+=1
            if task=='probe' and not OLD.local_network_failure(row):self.probe_count+=1
            if row['ok']:self.good[k]=row
            self.save_ledger();self.condition.notify_all()
        return row

    def run(self,jobs):
        jobs=list(jobs);keys=[tuple(j['key']) for j in jobs];assert len(keys)==len(set(keys))
        for j in jobs:
            if tuple(j['key']) in self.good:assert self.good[tuple(j['key'])]['prompt_sha256']==j['prompt_sha256']
        for _ in range(3):
            todo=[j for j in jobs if tuple(j['key']) not in self.good and self.attempts[tuple(j['key'])]<j.get('max_attempts',3)]
            todo.sort(key=lambda j:(hashed([SEED,j.get('family_id',j.get('unit','')),j.get('repeat',0)]),hashed([SEED,j['key']])))
            if not todo or self.stop.is_set():break
            print(utc(),'batch',len(jobs),'remaining',len(todo),'USD',round(self.spent,2),'tokens',self.tokens,flush=True)
            # Sliding bounded queue: a slow request never idles all the other
            # workers at an artificial batch barrier. Request order stays fixed.
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                iterator=iter(todo);pending=set();completed=0;last=time.monotonic()
                def fill():
                    while len(pending)<self.workers*2 and not self.stop.is_set():
                        try:j=next(iterator)
                        except StopIteration:break
                        pending.add(pool.submit(self.one,j))
                fill()
                while pending:
                    done,pending=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
                    for f in done:f.result();completed+=1
                    fill()
                    if time.monotonic()-last>=30 or not pending:
                        print(utc(),'completed',sum(k in self.good for k in keys),'/',len(keys),'USD',round(self.spent,2),'tokens',self.tokens,flush=True);last=time.monotonic()
        return {k:self.good[k] for k in keys if k in self.good}


