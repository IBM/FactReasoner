"""Prospective LoCoBench experiments 1--3; isolated data and resumable fresh calls.

See docs/arr2027/locobench/EXPERIMENTS_1_3_PROTOCOL.md. No mutation of the source release.
Commands: prepare, generate, validate, freeze-extension, run-core, run-extension,
run-evaluators, status. Use --models and --call-file for separately logged processes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/'src'))
DEFAULT_CONFIG = REPO/'configs/locobench_arr_experiments_20261209.json'
TYPES = ('CONFLICT','CHAIN','SIGN','ORDER')
REGIMES = ('short','long','original_length')
RUBRIC = """Logical coherence here means agreement between the material logical relations a
response draws among its claims and the truth values of those claims. A derivation from a
true claim to a false claim is a conflict; a derivation to a true claim and a refutation of a
false claim are satisfied relations. Asserting incompatibility between two true claims is a
conflict. Judge the relations drawn by the response, not factual accuracy by itself, writing
style, paragraph order, or whether a premise is relevant. Use supplied factuality labels when
available; otherwise infer the truth values from the question, response and your knowledge.
The best response draws satisfied relations and avoids conflicts; an intermediate response
has a mixture or few explicit connections; the worst draws predominantly conflicting relations."""
GENERATION = """Rewrite a short passage within an existing expert-style answer. Preserve exactly
the two supplied claim meanings, their local stances, and the intended relationship. Do not
add facts, claims, relationships to other statements, hedging, quotations, references to this
task, or commentary about 'claims', 'statements', or the text itself. Keep academic prose and
comparable relation strength. You may freely restructure sentences to meet the constraints.
Produce natural alternative ways to express the same link, including incompatibility or
derivation when specified, without ANY of the forbidden marker phrases. For an unlinked
passage, state the two claims without deriving, opposing or equating them.
If the original passage refers back to a previously stated claim, retain that referring
structure instead of repeating the full claim. Preserve which claims this passage states.
For each requested version, the word count must be EXACTLY the target (whitespace-separated
words). Count carefully before answering. Return ONLY a JSON object mapping each requested
version name to its passage text. Do not return explanations or counts.
"""
VALIDATION = """Read this response and its numbered claims. Evaluate only the indicated edited
spans, in their full response context. You are not given intended relations or ladder order.
For each edited span, recover the relation actually drawn between its source and target claim:
'unlinked', 'i_supports_j', 'j_supports_i', 'incompatible', 'equivalent', 'at_least_one',
'exactly_one', or 'other'. Mere contrast or chronology without a material dependency is
'unlinked'. 'incompatible' means the response says the two claims cannot both hold.
Record local source_stance and target_stance as 'asserted', 'denied', or 'entertained'.
A claim stated here counts as locally asserted even if refuted elsewhere. If one is rejected
by this span, it is denied. Do not correct false claims using your knowledge.
Also check that BOTH claim meanings are preserved, that the edit draws no new connection to
any third claim, and that the prose reads naturally. Give fluency 1--5 (4 is good, 5 excellent).
Return ONLY JSON {"readings":[{"slot_id":"S1","label":"...","source_stance":"...",
"target_stance":"...","claims_preserved":true,"extra_links":false,"fluency":4,
"evidence":"short quotation"}]}. Include exactly one reading per indicated span.
"""


def digest(x):
    if not isinstance(x, bytes):x=json.dumps(x,sort_keys=True,ensure_ascii=False).encode()
    return hashlib.sha256(x).hexdigest()


def utc():return datetime.now(timezone.utc).isoformat()


def local_network_failure(row):
    """A blocked local DNS lookup did not reach the model provider."""
    error=row.get('error','')
    return error.startswith('URLError:') and any(s in error for s in (
        'nodename nor servname provided', 'Name or service not known', 'Temporary failure in name resolution'))


def read_jsonl(path):
    if not path.exists():return []
    result=[]
    for line in path.read_text().splitlines():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:raise ValueError(f'Corrupt record in {path}; do not silently discard it')
    return result


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n');tmp.replace(path)


def normalize(s):return re.sub(r'\s+',' ',s).strip()


def load_env():
    p=REPO/'.env'
    if p.exists():
        for line in p.read_text().splitlines():
            line=line.strip()
            if line and not line.startswith('#') and '=' in line:
                k,v=line.split('=',1);os.environ.setdefault(k.strip(),v.strip().strip('"').strip("'"))


def config(path=DEFAULT_CONFIG):
    c=json.loads(Path(path).read_text());c['_hash']=digest(c)
    c['_root']=REPO/c['output'];c['_extension']=REPO/c['extension']
    amendment=c['_root']/'infrastructure_amendment.json'
    if amendment.exists():
        a=json.loads(amendment.read_text())
        c['generator']=a['generator'];c['validators']=a['validators']
        c['models']+=a.get('additional_models',[])
        c['_amendment_sha256']=digest(amendment.read_bytes())
        c['_abort_reserve']=a.get('aborted_inflight_gateway_reserve_usd',0)
    supplement=c['_root']/'bounded_reasoning_amendment.json'
    if supplement.exists():
        a=json.loads(supplement.read_text())
        c['models']+=a['additional_models']
        c['_supplemental_amendment_sha256']=digest(supplement.read_bytes())
    replacement=c['_root']/'model_replacement_amendment.json'
    if replacement.exists():
        a=json.loads(replacement.read_text())
        c['_discontinued_models']=a.get('discontinued_models',[])
        c['models']=[m for m in c['models'] if m['name'] not in c['_discontinued_models']]
        c['models']+=a.get('additional_models',[])
        c['_replacement_amendment_sha256']=digest(replacement.read_bytes())
    return c


def json_answer(text):
    decoder=json.JSONDecoder()
    for m in re.finditer(r'[\[{]',text):
        try:return decoder.raw_decode(text[m.start():])[0]
        except json.JSONDecodeError:continue
    return None


def parse_answer(task,text,scale=None):
    if task=='graph':
        from fact_reasoner.locoeval.graph_miner import parse_graph_output
        rels,err=parse_graph_output(text)
        return rels if err is None else None
    if task in ('generate','validate'):
        value=json_answer(text)
        return value if isinstance(value,dict) else None
    if task=='pair':
        values=re.findall(r'\[\s*(A|B|=)\s*\]',text)
        return values[-1] if values else None
    values=re.findall(r'\[\s*(\d{1,3})\s*\]',text)
    if not values:return None
    n=int(values[-1]);lo,hi=(1,5) if scale==5 else (0,100)
    return n if lo<=n<=hi else None


def information(item,condition):
    if condition=='text':return ''
    return '\nClaims:\n'+'\n'.join(f"{i+1}. {a['text']}"+
        (f" [{'TRUE' if a['factual'] else 'FALSE'}]" if condition=='truth' else '')
        for i,a in enumerate(item['atoms']))+'\n'


def rating_prompt(item,condition,scale):
    anchor=('1 (lowest), 3 (intermediate), and 5 (highest)' if scale==5 else
            '0 (lowest), 50 (intermediate), and 100 (highest)')
    return (RUBRIC+'\n\nQuestion:\n'+item['meta']['framing']+'\n'+information(item,condition)+
            '\nResponse:\n'+item['response']+f'\n\nUse the integer rating scale with anchors {anchor}. '
            'Reason briefly, then give exactly one integer in square brackets. Do not rate any other dimension.')


def pair_prompt(a,b,condition):
    return (RUBRIC+'\n\nQuestion:\n'+a['meta']['framing']+'\n'+information(a,condition)+
            '\nResponse A:\n'+a['response']+'\n\nResponse B:\n'+b['response']+
            '\n\nWhich is more logically coherent under the definition above? Reason briefly, '
            'then answer [A], [B], or [=] if equally coherent.')


def make_job(c,model,task,key,prompt,**meta):
    return dict(key=[task,model['name'],*key],model=model,task=task,prompt=prompt,
                prompt_sha256=digest(prompt.encode()),config_sha256=c['_hash'],**meta)


def marker_phrases():
    import arr_slot3_eval as E
    return sorted(set(E.MARKERS_INF_FULL+E.MARKERS_INC_FULL),key=lambda s:(-len(s),s))


def marker_hits(text):
    return [p for p in marker_phrases() if re.search(r'\b'+re.escape(p)+r'\b',text,re.I)]


def prepare(c):
    root=c['_root'];root.mkdir(parents=True,exist_ok=True)
    if (root/'panel.json').exists():
        panel=json.loads((root/'panel.json').read_text())
        assert panel['config_sha256']==c['_hash'],'Existing panel belongs to another configuration'
        print('Existing frozen panel:',len(panel['families']),'families');return
    source=REPO/c['source'];items={x['id']:x for x in read_jsonl(source/'items.jsonl')}
    families=json.loads((source/'families.json').read_text())['families']
    state=json.loads((source/'state.json').read_text())['families']
    groups=defaultdict(list)
    for f in families:groups[(f['primary'],f['domain'])].append(f)
    selected=[];seen=set()
    for cell in sorted(groups):
        ordered=sorted(groups[cell],key=lambda f:digest([c['seed'],f['family_id']]))
        chosen=[]
        for f in ordered:
            q=f['framing'].strip()
            if q in seen:continue
            chosen.append(f);seen.add(q)
            if len(chosen)==c['families_per_type_domain']:break
        assert len(chosen)==c['families_per_type_domain'],cell
        selected+=chosen
    selected.sort(key=lambda f:f['family_id']);ids=sorted({i for f in selected for l in f['ladders'] for i in l['item_ids']})
    panel=dict(created_utc=utc(),config_sha256=c['_hash'],families=selected,items={i:items[i] for i in ids},
               source_sha256={str(p.relative_to(REPO)):digest(p.read_bytes()) for p in
                              (source/'items.jsonl',source/'families.json',source/'state.json')})
    units={};excluded={}
    from fact_reasoner.locobench.slots import slot_links,expected_label
    for f in selected:
        if f['primary']=='ORDER':continue
        art=state[f['family_id']]['artifacts'];lad=next(l for l in f['ladders'] if l['type']==f['primary'])
        originals=[items[i] for i in lad['item_ids']];slots={s['id']:s for s in art['plan']['slots']}
        active=[sid for sid in originals[0]['expected']['assignment'] if
                len({it['expected']['assignment'][sid] for it in originals})>1]
        for sid in active:
            slot=slots[sid];kinds=sorted({it['expected']['assignment'][sid] for it in originals})
            claims=[art['plan']['atoms'][slot[k]-1]['text'] for k in ('source_pos','target_pos')]
            target=max([len(art['fillers'][sid][k].split()) for k in kinds]+[sum(len(x.split()) for x in claims)+8])
            for kind in kinds:
                old=art['fillers'][sid][kind]
                relevant=[it for it in originals if it['expected']['assignment'][sid]==kind]
                if any(normalize(it['response']).count(normalize(old))!=1 for it in relevant):
                    excluded[f['family_id']]='Stored filler does not occur uniquely in released response';continue
                key=f"{f['family_id']}:{sid}:{kind}"
                units[key]=dict(family_id=f['family_id'],slot_id=sid,kind=kind,original=old,
                    source_pos=slot['source_pos'],target_pos=slot['target_pos'],claims=claims,
                    expected_label=expected_label(slot_links(slot)[kind]),
                    source_stance='asserted',target_stance='denied' if f['primary']=='SIGN' and kind=='support' else 'asserted',
                    targets={'short':target,'long':target+12,'original_length':len(old.split())},
                    context=relevant[0]['response'],strength_band=slot.get('strength_band','strong'))
    # A source mismatch excludes its entire extension family, but never its core observations.
    units={k:v for k,v in units.items() if v['family_id'] not in excluded}
    panel['extension_source_exclusions']=excluded;panel['units']=units
    dump(root/'panel.json',panel)
    protected={str(p.relative_to(REPO)):digest(p.read_bytes()) for folder in
        ('data/locobench-slot3-test','docs/arr2027/locobench/study','docs/arr2027/coherence')
        for p in (REPO/folder).rglob('*') if p.is_file()}
    dump(root/'protected_sha256.json',protected)
    dump(root/'frozen_config.json',{k:v for k,v in c.items() if not k.startswith('_')})
    print('Frozen panel:',len(selected),'families;',len(ids),'responses;',len(units),'filler units;',len(excluded),'source exclusions')


class CallRunner:
    def __init__(self,c):
        load_env();self.c=c;self.path=c['_root']/c.get('_call_file','calls.jsonl');self.lock=threading.Lock()
        self.rows=read_jsonl(self.path);self.spent=c.get('_abort_reserve',0)+sum(
            0 if r.get('error')=='HTTP 403' else r.get('cost_accounted_usd',0) for r in self.rows)
        self.reserved=0.;self.stop=threading.Event()
        self.budget=threading.Condition(self.lock)
        (c['_root']/'prompts').mkdir(exist_ok=True)
        self.rits={m['name']:m for m in json.loads((REPO/'configs/rits_models.json').read_text())}

    def one(self,job):
        spec=job['model'];paid=spec['endpoint']=='gateway';reserve=.45 if paid else 0
        if self.stop.is_set():return None
        prompt_path=self.c['_root']/'prompts'/(job['prompt_sha256']+'.txt')
        try:
            with prompt_path.open('x') as f:f.write(job['prompt'])
        except FileExistsError:pass
        with self.budget:
            while self.spent+self.reserved+reserve>self.c['max_gateway_cost_usd']:
                if self.spent+reserve>self.c['max_gateway_cost_usd'] or self.stop.is_set():
                    self.stop.set();return None
                self.budget.wait(timeout=1)
            self.reserved+=reserve
        if paid:
            url=os.environ['ANTHROPIC_BASE_URL'].rstrip('/')+'/chat/completions'
            headers={'Authorization':'Bearer '+os.environ['ANTHROPIC_AUTH_TOKEN']};model=spec['model']
        elif spec['endpoint']=='cb':
            url=os.environ['CB_BASE_URL'].rstrip('/')+'/chat/completions'
            headers={'Authorization':'Bearer '+os.environ['CB_AUTH_TOKEN']};model=spec['model']
        else:
            m=self.rits[spec['model']];url=m['base_url'].rstrip('/')+'/v1/chat/completions'
            headers={'RITS_API_KEY':os.environ['RITS_API_KEY']};model=m['model_id']
        cap=self.c[{'rating':'rating','pair':'rating','graph':'graph','generate':'generation','validate':'validation'}[job['task']]+'_max_tokens']
        body={'model':model,'messages':[{'role':'user','content':job['prompt']}],'max_tokens':cap,
              'cache':{'no-cache':True},**spec.get('params',{})}
        reqid=str(uuid.uuid4());headers.update({'Content-Type':'application/json','Cache-Control':'no-cache','X-Request-ID':reqid})
        req=urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers)
        row={k:v for k,v in job.items() if k not in ('prompt','model')}
        row.update(model=spec['name'],requested_model=model,request_uuid=reqid,started_utc=utc(),
                   requested_params={k:v for k,v in body.items() if k not in ('messages',)},ok=False)
        t=time.monotonic();cost=None
        try:
            with urllib.request.urlopen(req,timeout=240) as response:
                d=json.load(response);cost=response.headers.get('x-litellm-response-cost')
            ch=d['choices'][0];msg=ch.get('message') or {};content=msg.get('content') or ''
            value=parse_answer(job['task'],content,job.get('scale'))
            row.update(content=content,value=value,ok=value is not None and ch.get('finish_reason')!='length',
                       served_model=d.get('model'),response_id=d.get('id'),system_fingerprint=d.get('system_fingerprint'),
                       usage=d.get('usage'),finish=ch.get('finish_reason'),reasoning_characters=len(msg.get('reasoning_content') or ''))
            if cost not in (None,'','None'):cost=float(cost)
            else:cost=None
        except urllib.error.HTTPError as exc:
            # Provider errors can contain request details; retain status, not headers or bodies.
            row['error']=f'HTTP {exc.code}'
            if exc.code in (401,402,403):self.stop.set()
        except Exception as exc:
            row['error']=type(exc).__name__+': '+str(exc)[:180]
            if local_network_failure(row):self.stop.set()
        row.update(finished_utc=utc(),seconds=round(time.monotonic()-t,3),cost_usd=cost,
                   cost_accounted_usd=(cost if cost is not None else reserve) if paid else 0.)
        if row.get('error')=='HTTP 403':row['cost_accounted_usd']=0.
        row['infrastructure_amendment_sha256']=self.c.get('_amendment_sha256')
        row['supplemental_amendment_sha256']=self.c.get('_supplemental_amendment_sha256')
        row['replacement_amendment_sha256']=self.c.get('_replacement_amendment_sha256')
        if paid and cost is None and row.get('ok'):
            # A conservative reservation is charged when provider cost metadata is absent.
            row['cost_note']='Gateway cost unavailable; charged conservative reservation to local cap.'
        with self.budget:
            self.reserved-=reserve;self.spent+=row['cost_accounted_usd']
            with self.path.open('a') as out:out.write(json.dumps(row,ensure_ascii=False)+'\n')
            self.budget.notify_all()
        return row

    def run(self,jobs):
        jobs=list(jobs);keys=[tuple(j['key']) for j in jobs];assert len(keys)==len(set(keys)),'Duplicate request keys'
        old=read_jsonl(self.path);done={tuple(r['key']):r for r in old if r.get('ok')}
        fails=Counter(tuple(r['key']) for r in old if not r.get('ok') and not local_network_failure(r))
        for j in jobs:
            if tuple(j['key']) in done:
                r=done[tuple(j['key'])];assert r['prompt_sha256']==j['prompt_sha256'] and r['config_sha256']==j['config_sha256'],'Resume drift'
        for attempt in range(self.c['max_call_attempts']):
            todo=[j for j in jobs if tuple(j['key']) not in done and fails[tuple(j['key'])]<self.c['max_call_attempts']]
            if not todo or self.stop.is_set():break
            todo.sort(key=lambda j:digest([self.c['seed'],j['key']]))
            print(utc(),'jobs',len(jobs),'remaining',len(todo),'gateway accounted $',round(self.spent,3),flush=True)
            with ThreadPoolExecutor(max_workers=self.c['workers']) as pool:
                pending={pool.submit(self.one,j):j for j in todo}
                for i,f in enumerate(as_completed(pending),1):
                    r=f.result()
                    if r:
                        k=tuple(r['key'])
                        if r.get('ok'):done[k]=r
                        elif not local_network_failure(r):fails[k]+=1
                    if i%50==0 or i==len(todo):
                        print(utc(),f'{i}/{len(todo)} attempts; {sum(k in done for k in keys)}/{len(keys)} valid; gateway ${self.spent:.3f}',flush=True)
            if self.stop.is_set():break
        print('Finished batch:',sum(k in done for k in keys),'/',len(keys),'valid; stop=',self.stop.is_set(),flush=True)
        return {k:done[k] for k in keys if k in done}


def core_jobs(c,panel):
    from fact_reasoner.locoeval.graph_miner import build_prompt
    for spec in c['models']:
        for iid,item in sorted(panel['items'].items()):
            fam=item['expected']['family_id']
            for condition in c['inputs']:
                for scale in c['scales']:
                    n=9 if condition=='truth' and scale==5 else 3
                    for run in range(n):
                        yield make_job(c,spec,'rating',['core',iid,condition,scale,run],rating_prompt(item,condition,scale),
                                       population='core',item_id=iid,family_id=fam,condition=condition,scale=scale,run=run)
            for run in range(c['graph_samples_per_aggregate']*c['independent_aggregates']):
                yield make_job(c,spec,'graph',['core',iid,run],build_prompt(item,'graph',taxonomy='v2'),
                               population='core',item_id=iid,family_id=fam,run=run)
        for f in panel['families']:
            for lad in f['ladders']:
                for i,j in itertools.combinations(range(3),2):
                    a,b=[panel['items'][lad['item_ids'][r]] for r in (i,j)]
                    for condition in c['inputs']:
                        for order in ('ij','ji'):
                            x,y=(a,b) if order=='ij' else (b,a)
                            yield make_job(c,spec,'pair',['core',lad['ladder_id'],i,j,condition,order],pair_prompt(x,y,condition),
                                           population='core',ladder_id=lad['ladder_id'],family_id=f['family_id'],type=lad['type'],
                                           i=i,j=j,condition=condition,order=order)


def generated(c,panel):
    found={};attempts=defaultdict(list)
    for r in read_jsonl(c['_root']/'calls.jsonl'):
        if r['task']!='generate' or not r.get('ok'):continue
        unit=r['unit'];u=panel['units'][unit]
        for version,text in r['value'].items():
            if version not in REGIMES or not isinstance(text,str):continue
            errors=[]
            if len(text.split())!=u['targets'][version]:errors.append(f"{len(text.split())} words, need {u['targets'][version]}")
            hits=marker_hits(text)
            if hits:errors.append('Forbidden markers: '+', '.join(hits))
            if '\n\n' in text:errors.append('New paragraph')
            attempts[(unit,version)].append(dict(attempt=r['attempt'],text=text,errors=errors))
            if not errors:found.setdefault((unit,version),normalize(text))
    return found,attempts


def generate(c,panel):
    if (c['_extension']/'manifest.json').exists():raise ValueError('Extension already frozen; generation cannot continue')
    runner=CallRunner(c)
    for attempt in range(c['generation_attempts']):
        found,previous=generated(c,panel);jobs=[]
        completed_attempts={tuple(r['key']) for r in read_jsonl(c['_root']/'calls.jsonl')
                            if r['task']=='generate' and r.get('ok')}
        for key,u in sorted(panel['units'].items()):
            if ('generate',c['generator']['name'],key,attempt) in completed_attempts:continue
            missing=[v for v in REGIMES if (key,v) not in found]
            if not missing:continue
            p=GENERATION+'\nForbidden phrases (case insensitive whole phrases): '+json.dumps(marker_phrases())
            p+='\nFull response context:\n'+u['context']+'\nOriginal passage:\n'+u['original']
            p+='\nClaim i: '+u['claims'][0]+'\nClaim j: '+u['claims'][1]
            p+='\nRequired relation: '+u['expected_label']+f"; local stances: i {u['source_stance']}, j {u['target_stance']}; strength {u['strength_band']}."
            p+='\nRequired versions and EXACT word counts: '+json.dumps({v:u['targets'][v] for v in missing})
            if attempt:
                p+='\nPrevious failed passages and structural feedback: '+json.dumps({v:previous.get((key,v),[])[-1:] for v in missing})
            jobs.append(make_job(c,c['generator'],'generate',[key,attempt],p,unit=key,attempt=attempt))
        runner.run(jobs)
        if runner.stop.is_set():break
    found,previous=generated(c,panel)
    dump(c['_extension']/'generation.json',dict(versions={k+'|'+v:t for (k,v),t in found.items()},
        attempts={k+'|'+v:rows for (k,v),rows in previous.items()},config_sha256=c['_hash']))
    candidates=extension_candidates(panel,found)
    dump(c['_extension']/'candidates.json',candidates)
    print('Generated',len(found),'valid filler variants;',len(candidates),'complete response candidates',flush=True)


def extension_candidates(panel,found):
    candidates={};byfamily=defaultdict(dict)
    for k,u in panel['units'].items():byfamily[u['family_id']][(u['slot_id'],u['kind'])]=(k,u)
    for f in panel['families']:
        if f['primary']=='ORDER' or f['family_id'] in panel['extension_source_exclusions']:continue
        lad=next(l for l in f['ladders'] if l['type']==f['primary'])
        active={sid for sid,kind in byfamily[f['family_id']]}
        for rung,iid in enumerate(lad['item_ids']):
            original=panel['items'][iid]
            for version in REGIMES:
                text=normalize(original['response']);edits=[]
                for sid in sorted(active):
                    kind=original['expected']['assignment'][sid];key,u=byfamily[f['family_id']][(sid,kind)]
                    if (key,version) not in found:break
                    old=normalize(u['original']);new=found[(key,version)]
                    assert text.count(old)==1
                    text=text.replace(old,new,1)
                    edits.append(dict(slot_id=sid,text=new,source_pos=u['source_pos'],target_pos=u['target_pos'],
                        expected_label=u['expected_label'],source_stance=u['source_stance'],target_stance=u['target_stance'],unit=key))
                else:
                    item=json.loads(json.dumps(original));eid=f"arr-control-v1-{f['family_id']}-r{rung}-{version}"
                    item.update(id=eid,response=text)
                    item['extension']=dict(source_item=iid,family_id=f['family_id'],type=f['primary'],rung=rung,regime=version,edits=edits)
                    candidates[eid]=item
    return candidates


def validation_jobs(c,candidates):
    for iid,item in sorted(candidates.items()):
        spans=[{k:e[k] for k in ('slot_id','text','source_pos','target_pos')} for e in item['extension']['edits']]
        p=VALIDATION+'\nClaims:\n'+information(item,'claims')+'\nResponse:\n'+item['response']+'\nEdited spans:\n'+json.dumps(spans)
        for spec in c['validators']:
            yield make_job(c,spec,'validate',[iid],p,item_id=iid,family_id=item['extension']['family_id'])


def validation_pass(item,value):
    if not isinstance(value,dict) or not isinstance(value.get('readings'),list):return False
    readings=value['readings'];by={r.get('slot_id'):r for r in readings if isinstance(r,dict)}
    expected=item['extension']['edits']
    if len(by)!=len(readings) or set(by)!={e['slot_id'] for e in expected}:return False
    for e in expected:
        r=by[e['slot_id']]
        if any(r.get(k)!=e[k] for k in ('source_stance','target_stance')):return False
        if r.get('label')!=e['expected_label']:return False
        if r.get('claims_preserved') is not True or r.get('extra_links') is not False:return False
        if not isinstance(r.get('fluency'),(int,float)) or r['fluency']<4:return False
    return True


def freeze_extension(c,panel):
    ext=c['_extension']
    if (ext/'manifest.json').exists():print('Extension already frozen');return
    candidates=json.loads((ext/'candidates.json').read_text());rows=read_jsonl(c['_root']/'calls.jsonl')
    if not candidates:raise ValueError('No candidates: an infrastructure failure cannot freeze an empty experiment')
    valid={tuple(r['key']):r for r in rows if r['task']=='validate' and r.get('ok')}
    items={};decisions={}
    for iid,it in candidates.items():
        votes={v['name']:validation_pass(it,valid.get(('validate',v['name'],iid),{}).get('value')) for v in c['validators']}
        admitted=sum(votes.values())>=2
        decisions[iid]=dict(votes=votes,admitted=admitted)
        if admitted:items[iid]=it
    # Missing validator outputs cannot silently pass, but are distinguished from rejection.
    missing=[(iid,v['name']) for iid in candidates for v in c['validators'] if ('validate',v['name'],iid) not in valid]
    manifest=dict(version=c['version'],frozen_utc=utc(),config_sha256=c['_hash'],
                  infrastructure_amendment_sha256=c.get('_amendment_sha256'),
                  candidate_sha256=digest((ext/'candidates.json').read_bytes()),decisions=decisions,
                  missing_validation_outputs=missing,items=items,contrasts=extension_contrasts(items))
    dump(ext/'manifest.json',manifest)
    print('Frozen extension:',len(items),'/',len(candidates),'responses admitted;',len(manifest['contrasts']),'comparisons',flush=True)


def extension_contrasts(items):
    groups=defaultdict(dict)
    for iid,it in items.items():
        e=it['extension'];groups[e['family_id']][(e['rung'],e['regime'])]=iid
    out=[]
    for fam,g in sorted(groups.items()):
        typ=items[next(iter(g.values()))]['extension']['type']
        for i,j in itertools.combinations(range(3),2):
            for name,a,b in [('matched_short',(i,'short'),(j,'short')),('matched_long',(i,'long'),(j,'long')),
                             ('length_favors_later',(i,'short'),(j,'long')),('length_favors_earlier',(i,'long'),(j,'short'))]:
                if a in g and b in g:out.append(dict(id=f'{fam}:{i}{j}:{name}',family_id=fam,type=typ,i=i,j=j,kind=name,a=g[a],b=g[b],declared='increase'))
        for i in range(3):
            if (i,'short') in g and (i,'long') in g:
                out.append(dict(id=f'{fam}:{i}:length_invariance',family_id=fam,type=typ,i=i,j=i,kind='length_invariance',
                                a=g[(i,'short')],b=g[(i,'long')],declared='invariant'))
            if (i,'original_length') in g:
                b=g[(i,'original_length')];a=items[b]['extension']['source_item']
                out.append(dict(id=f'{fam}:{i}:marker_paraphrase',family_id=fam,type=typ,i=i,j=i,kind='marker_paraphrase',a=a,b=b,declared='invariant'))
    return out


def extension_jobs(c,panel,manifest):
    from fact_reasoner.locoeval.graph_miner import build_prompt
    all_items={**panel['items'],**manifest['items']}
    for spec in c['models']:
        for iid,it in sorted(manifest['items'].items()):
            for run in range(3):
                yield make_job(c,spec,'rating',['extension',iid,'truth',5,run],rating_prompt(it,'truth',5),
                               population='extension',item_id=iid,family_id=it['extension']['family_id'],condition='truth',scale=5,run=run)
            for run in range(5):
                yield make_job(c,spec,'graph',['extension',iid,run],build_prompt(it,'graph',taxonomy='v2'),
                               population='extension',item_id=iid,family_id=it['extension']['family_id'],run=run)
        for pair in manifest['contrasts']:
            for order in ('ij','ji'):
                a,b=(pair['a'],pair['b']) if order=='ij' else (pair['b'],pair['a'])
                yield make_job(c,spec,'pair',['extension',pair['id'],'truth',order],pair_prompt(all_items[a],all_items[b],'truth'),
                               population='extension',contrast_id=pair['id'],family_id=pair['family_id'],condition='truth',order=order)


def status(c):
    paths=sorted(c['_root'].glob('calls*.jsonl'))
    rows=[r for p in paths for r in read_jsonl(p)];ok={tuple(r['key']):r for r in rows if r.get('ok')}
    print(json.dumps(dict(attempts=len(rows),unique_valid=len(ok),valid_by_task_model=dict(Counter(r['task']+'/'+r['model'] for r in ok.values())),
         accounted_gateway_cost=c.get('_abort_reserve',0)+sum(0 if r.get('error')=='HTTP 403' else r.get('cost_accounted_usd',0) for r in rows),
         reported_cb_cost=sum(r.get('cost_usd') or 0 for r in rows if r['model'] in {m['name'] for m in c['models'] if m['endpoint']=='cb'}),
         errors=dict(Counter(r.get('error','parse/length') for r in rows if not r.get('ok')))),indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['prepare','generate','validate','freeze-extension','run-core','run-extension','run-evaluators','status','inventory'])
    ap.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    ap.add_argument('--workers',type=int)
    ap.add_argument('--models',help='Comma-separated configured model names; never changes their settings.')
    ap.add_argument('--call-file',help='Append-only JSONL basename in the configured output directory.')
    args=ap.parse_args();c=config(args.config)
    if args.workers:c['workers']=args.workers # scheduling only; statistical config hash is unchanged
    if args.models:
        names=set(args.models.split(','));known={m['name'] for m in c['models']}
        if not names<=known:ap.error('Unknown model names: '+','.join(sorted(names-known)))
        c['models']=[m for m in c['models'] if m['name'] in names]
    if args.call_file:
        if Path(args.call_file).name!=args.call_file or not args.call_file.endswith('.jsonl'):
            ap.error('--call-file must be a JSONL basename, not a path')
        c['_call_file']=args.call_file
    if args.command=='prepare':prepare(c);return
    if args.command=='status':status(c);return
    panel=json.loads((c['_root']/'panel.json').read_text());assert panel['config_sha256']==c['_hash']
    if args.command=='generate':generate(c,panel)
    elif args.command=='validate':CallRunner(c).run(validation_jobs(c,json.loads((c['_extension']/'candidates.json').read_text())))
    elif args.command=='freeze-extension':freeze_extension(c,panel)
    elif args.command=='run-core':CallRunner(c).run(core_jobs(c,panel))
    elif args.command=='run-extension':CallRunner(c).run(extension_jobs(c,panel,json.loads((c['_extension']/'manifest.json').read_text())))
    elif args.command=='run-evaluators':
        manifest=json.loads((c['_extension']/'manifest.json').read_text())
        runner=CallRunner(c);runner.run(core_jobs(c,panel))
        if runner.stop.is_set():raise SystemExit('Core collection stopped for infrastructure/budget.')
        runner=CallRunner(c);runner.run(extension_jobs(c,panel,manifest))
        if runner.stop.is_set():raise SystemExit('Extension collection stopped for infrastructure/budget.')
    elif args.command=='inventory':
        jobs=list(core_jobs(c,panel));print(json.dumps(dict(total=len(jobs),by_task=dict(Counter(j['task'] for j in jobs)),
            by_model=dict(Counter(j['model']['name'] for j in jobs)),families=len(panel['families']),items=len(panel['items'])),indent=2))

if __name__=='__main__':main()
