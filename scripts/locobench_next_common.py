"""Shared, isolated infrastructure for the prospective E4--E6/X1 package."""
from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import locobench_experiments as OLD
from fact_reasoner.locobench.slots import VIOLATED, SYMMETRIC, slot_links, expected_label
from fact_reasoner.locobench.taxonomy_bridge import coupling_for_sense, is_directed
from fact_reasoner.locoeval.graph_miner import build_prompt, vote, _band_mid, _clamp
from fact_reasoner.lcs.taxonomy import LEVEL1_CONFLICT_COUPLINGS

OUT = ROOT/'results/locobench_arr_next_package_20261210'
DATA = ROOT/'data/locobench-arr-controls-v2'
PAPER = ROOT/'docs/arr2027/locobench'
SEED = 20261210
PAIRS = ((0,1),(0,2),(1,2))
dump = OLD.dump
utc = OLD.utc


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):h.update(b)
    return h.hexdigest()


def hashed(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def lines(path):
    if not Path(path).exists():return []
    with Path(path).open() as f:
        return [json.loads(s) for s in f if s.strip()]


def design():
    runtime=OUT/'runtime_config.json'
    return read(runtime if runtime.exists() else PAPER/'next_experiments_design.json')


def source(dataset='locobench-slot3-test'):
    p=ROOT/'data'/dataset
    return ({x['id']:x for x in lines(p/'items.jsonl')}, read(p/'families.json')['families'],
            read(p/'state.json')['families'])


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'source_manifest.json'
    if manifest.exists():
        for p,h in read(manifest)['anchors'].items():assert sha(ROOT/p)==h,('Source drift',p)
        return read(manifest)
    selection=read(PAPER/'next_experiments_selection.json')
    for p,h in selection['source_sha256'].items():assert sha(ROOT/p)==h,('Design source drift',p)
    paths=list(selection['source_sha256'])+['docs/arr2027/locobench/'+x for x in (
        'next_experiments_design.json','next_experiments_selection.json',
        'NEXT_EXPERIMENTS_PROTOCOL_20261210.md','EXTRACTION_ANALYSIS_SPEC_20261210.md')]
    protected={}
    for folder in ('docs/arr2027/coherence','docs/arr2027/locobench/study','data/locobench-slot3-test',
                   'data/locobench-slot3-pilot','data/locobench-arr-controls-v1'):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file():protected[str(p.relative_to(ROOT))]=sha(p)
    for p in (PAPER/'appendix_human.tex',):protected[str(p.relative_to(ROOT))]=sha(p)
    old=ROOT/'results/locobench_arr_experiments_20261209'
    for p in sorted(old.rglob('*')):
        if p.is_file():protected[str(p.relative_to(ROOT))]=sha(p)
    result=dict(created_utc=utc(),anchors={p:sha(ROOT/p) for p in paths},protected=protected)
    dump(manifest,result);dump(OUT/'frozen_design.json',design());dump(OUT/'selection.json',selection)
    print('Prepared isolated package;',len(protected),'protected files',flush=True)
    return result


def protected_check():
    m=read(OUT/'source_manifest.json')
    bad=[p for p,h in m['protected'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    assert not bad,('Protected files changed',bad)
    return len(m['protected'])


def pair(s,t):return tuple(sorted((s,t)))


def edgekey(r):
    s,t,k=r['source'],r['target'],r['type']
    if k in SYMMETRIC:s,t=pair(s,t)
    return s,t,k


def gold(item):
    return [dict(source=r['source_id'],target=r['target_id'],type=r['level1_coupling'],
                 probability=sum(r['strength_range'])/2) for r in item['relations'] if r['level1_coupling'] in VIOLATED]


@lru_cache(maxsize=10000)
def mask(n,s,t,k):
    a=np.arange(2**n,dtype=np.uint32)
    x=(a>>s)&1;y=(a>>t)&1
    return np.logical_or.reduce([(x==u)&(y==v) for u,v in VIOLATED[k]])


def score(item,rels):
    atoms=sorted(item['atoms'],key=lambda a:a['pos']);pos={a['id']:j for j,a in enumerate(atoms)}
    n=len(atoms);lp=np.zeros(2**n);at=0.;weighted=0.;count=0
    for r in rels:
        s,t,k=pos[r['source']],pos[r['target']],r['type'];p=float(r['probability'])
        assert 0<=p<1
        v=(int(atoms[s]['factual']),int(atoms[t]['factual'])) in VIOLATED[k]
        w=math.log1p(-p);lp[mask(n,s,t,k)]+=w;at+=w*v
        weighted+=p*(-1 if v else 1);count+=-1 if v else 1
    mx=float(lp.max());z=mx+math.log(float(np.exp(lp-mx).mean()));lam=at-z
    # Posterior/prior odds, not the logistic of the probability-ratio log alone.
    prior=2.**(-n);posterior=prior*math.exp(lam)
    evidence=lam+math.log1p(-prior)-math.log1p(-min(posterior,1-1e-15))
    lcs=1/(1+math.exp(-evidence)) if evidence>=0 else math.exp(evidence)/(1+math.exp(evidence))
    return dict(lcs=lcs,weighted=weighted,count=count,lambda_=lam)


def aggregate(item,samples):
    edges=vote([{'relations':s} for s in samples],{a['pos']:a['id'] for a in item['atoms']},taxonomy='v2')
    rels=[]
    for e in edges:
        p=e['vote_share']*_band_mid(e['band'])
        if e['resolved'] and e['coupling'] in LEVEL1_CONFLICT_COUPLINGS:p*=.55
        rels.append(dict(source=e['source_id'],target=e['target_id'],type=e['coupling'],probability=_clamp(p)))
    return dict(edges=rels,votes=edges,**score(item,rels))


def outcome(a,b):
    eps=1e-10*max(abs(a),abs(b))
    return 'rise' if b-a>eps else 'fall' if a-b>eps else 'tie'


class Bootstrap:
    def __init__(self,questions,draws=5000):
        self.keys=sorted(set(questions));self.index={q:i for i,q in enumerate(self.keys)}
        rng=np.random.default_rng(SEED)
        self.W=np.asarray([np.bincount(x,minlength=len(self.keys)) for x in rng.integers(len(self.keys),size=(draws,len(self.keys)))],dtype=np.int16)

    def estimate(self,rows,scale=100):
        n=np.zeros(len(self.keys));d=n.copy()
        for q,a,b in rows:n[self.index[q]]+=a;d[self.index[q]]+=b
        den=d.sum()
        if not den:return dict(value=None,lo=None,hi=None,n=0,clusters=0)
        bn=self.W@n;bd=self.W@d;v=scale*bn[bd>0]/bd[bd>0]
        return dict(value=float(scale*n.sum()/den),lo=float(np.quantile(v,.025)),hi=float(np.quantile(v,.975)),n=float(den),clusters=int((d>0).sum()))


def model_spec(m):
    if 'key' in m:return dict(name=m['key'],model=m['request_model'],endpoint=m['endpoint'],params=m['params'])
    return m


def job(spec,task,key,prompt,**metadata):
    return dict(key=[task,spec['name'],*key],model=spec,task=task,prompt=prompt,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),**metadata)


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
        self.pending={};self.limit=design()['proposed_limits'];self.save_ledger()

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
        k=tuple(j['key']);spec=j['model'];task=j['task'];paid=spec['endpoint']=='gateway'
        self.preflight([spec])
        cap=j.get('max_tokens',{'rating':4096,'graph':16000,'generate':16384,'validate':8192,'probe':32}[task])
        reserve_tokens=len(j['prompt'].encode())+cap+1024;reserve_usd=1.5 if paid else 0.
        reqid=str(uuid.uuid4())
        with self.condition:
            if self.stop.is_set():return None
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
            todo.sort(key=lambda j:hashed([SEED,j['key']]))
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


def evaluator_jobs(items,population,rep=0):
    for spec0 in design()['models']:
        spec=model_spec(spec0)
        for iid,it in sorted(items.items()):
            for task,prompt in [('graph',build_prompt(it,mode='graph',taxonomy='v2')),('rating',OLD.rating_prompt(it,'truth',101))]:
                for sample in range(5):
                    yield job(spec,task,[population,iid,rep,sample],prompt,population=population,item_id=iid,
                              family_id=it['expected']['family_id'],repeat=rep,sample=sample,claim_positions=[a['pos'] for a in it['atoms']])
