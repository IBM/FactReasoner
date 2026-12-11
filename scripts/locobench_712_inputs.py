"""Frozen original-text transformations and request manifests for E7--E12."""
from collections import Counter
from copy import deepcopy
import math
import random
import re
import locobench_712_common as C
from locobench_next_construction import aligned

BOUNDARY=r'(?<=[.!?])\s+(?=[A-Z"“])'


def sentences(text):
    ends=[0]+[m.end() for m in re.finditer(BOUNDARY,text)]+[len(text)]
    return [(a,b,text[a:b].strip()) for a,b in zip(ends,ends[1:]) if text[a:b].strip()]


def tokens(text):return [t for t in re.findall(r'[^\W_]+',text.casefold()) if len(t)>=2]


def local(text,question,claims,spans):
    ss=sentences(text);docs=[tokens(s[2]) for s in ss];n=len(docs)
    assert n,'No sentences'
    query=set(tokens(question+' '+' '.join(a['text'] for a in claims)))
    df=Counter(t for doc in docs for t in set(doc));avg=sum(map(len,docs))/n
    scores=[]
    for doc in docs:
        tf=Counter(doc);score=0.
        for t in query:
            if tf[t] and avg:
                idf=math.log(1+(n-df[t]+.5)/(df[t]+.5))
                score+=idf*tf[t]*2.2/(tf[t]+1.2*(.25+.75*len(doc)/avg))
        scores.append(score)
    words=lambda ids:sum(len(ss[j][2].split()) for j in ids)
    order=sorted(range(n),key=lambda j:(-scores[j],j));auto=set()
    for j in order:
        candidate=auto|set(range(max(0,j-1),min(n,j+2)))
        if words(candidate)<=150:auto=candidate
    if not auto:
        auto=next(({j} for j in order if words({j})<=150),set())
    assert auto,'automatic_overflow'
    needed={j for j,(a,b,_) in enumerate(ss) if any(a<y and b>x for x,y in spans)}
    assert needed,'oracle_alignment_empty'
    assert words(needed)<=150,'oracle_overflow'
    oracle=set(needed)
    for j in sorted({k for j in needed for k in (j-1,j+1) if 0<=k<n}):
        if words(oracle|{j})<=150:oracle.add(j)
    result={}
    for name,ids in [('automatic',auto),('oracle',oracle)]:
        ordered=sorted(ids)
        result[name]=dict(response=' '.join(ss[j][2] for j in ordered),sentences=ordered,
            offsets=[[ss[j][0],ss[j][1]] for j in ordered],words=words(ids),
            target_sentence_coverage=len(ids&needed)/len(needed),
            gaps=sum(b>a+1 for a,b in zip(ordered,ordered[1:])),bm25_scores=scores if name=='automatic' else None)
    return result


def view(item,order=None,response=None):
    canonical=deepcopy(item);canonical['atoms']=sorted(canonical['atoms'],key=lambda a:a['pos'])
    byid={a['id']:a for a in canonical['atoms']}
    order=order or list(byid)
    assert len(order)==len(byid) and set(order)==set(byid)
    shown=deepcopy(canonical);shown['atoms']=[dict(byid[a],pos=j+1) for j,a in enumerate(order)]
    if response is not None:shown['response']=canonical['response']=response
    return dict(item=shown,canonical_item=canonical,
                display_to_canonical_position={str(j+1):byid[a]['pos'] for j,a in enumerate(order)})


def remap(sample,v):
    mapping=v['display_to_canonical_position']
    return [dict(e,source=mapping[str(e['source'])],target=mapping[str(e['target'])]) for e in sample]


def permutation(row,item,arm):
    if 'claim_order_views' in row:return row['claim_order_views'][arm]['display_order_canonical_ids']
    canonical=[a['id'] for a in sorted(item['atoms'],key=lambda a:a['pos'])]
    rng=random.Random(int(C.hashed([C.SEED,'pilot',row['family_id'],arm]),16))
    while True:
        order=rng.sample(canonical,len(canonical))
        if order!=canonical:return order


def rating_prompt(item,variant='baseline'):
    if variant=='baseline':return C.OLD.rating_prompt(item,'truth',101)
    filename={'structured':'E12_STRUCTURED_RATING_PROPOSED.txt','paraphrased':'E12_PARAPHRASED_RATING_PROPOSED.txt'}[variant]
    template=(C.PAPER/'prompts'/filename).read_text()
    # Match the baseline's shared input block, including whitespace separators.
    rubric=C.OLD.RUBRIC if variant=='structured' else template.split('\n\nQuestion:\n')[0]
    suffix=template.split('\n\nUse the integer rating scale',1)[1].strip()
    return (rubric+'\n\nQuestion:\n'+item['meta']['framing']+'\n'+C.OLD.information(item,'truth')+
            '\nResponse:\n'+item['response']+'\n\nUse the integer rating scale'+suffix)


def make_original_manifest(development=False):
    selected=C.selection()['development_families' if development else 'selected_families']
    dataset='locobench-slot3-pilot' if development else 'locobench-slot3-test'
    items,_,state=C.source(dataset);inputs={};ladders=[];excluded=[]
    def add_input(ex,condition,iid,row,order=None,response=None,tasks=None,repeats=None,models=None):
        key=f'{ex}/{condition}/{iid}'
        value=view(items[iid],order,response)
        value.update(experiment=ex,condition=condition,family_id=row['family_id'],question=row['question'],
                     primary=row['primary'],domain=row['domain'],tasks=tasks or ['graph','rating'],
                     repeats=repeats or [0],models=models or [m['key'] for m in C.design()['models']])
        inputs[key]=value;return key
    def add_ladder(ex,condition,row,typ,ids):
        ladders.append(dict(experiment=ex,condition=condition,family_id=row['family_id'],question=row['question'],
                            primary=row['primary'],domain=row['domain'],type=typ,
                            declared='invariant' if typ in ('ORDER','CONTROL') else 'increase',input_ids=ids))
    for row in selected:
        if development:
            for iid in row['primary_item_ids']:
                for variant in ('baseline','structured','paraphrased'):
                    key=add_input('DEV_E12',variant,iid,row,tasks=['rating']);inputs[key]['samples']=1
            if row['E8_smoke']:
                iid=row['primary_item_ids'][1]
                for arm in ('permutation_1','permutation_2'):
                    key=add_input('DEV_E8',arm,iid,row,order=permutation(row,items[iid],arm),tasks=['graph'],models=['gpt6'])
                    inputs[key]['samples']=2
            continue
        if row['E8']:
            for arm in ('canonical','permutation_1','permutation_2'):
                for iid in row['all_item_ids']:
                    order=None if arm=='canonical' else permutation(row,items[iid],arm)
                    repeats=list(range(5)) if arm=='canonical' and row['E10_repeat'] else [0]
                    add_input('E8',arm,iid,row,order=order,repeats=repeats)
                for typ,ids in [(row['primary'],row['primary_item_ids']),('CONTROL',row['control_item_ids'])]:
                    add_ladder('E8',arm,row,typ,[f'E8/{arm}/{i}' for i in ids])
        if row['E12']:
            for variant in ('baseline','structured','paraphrased'):
                for iid in row['all_item_ids']:
                    add_input('E12',variant,iid,row,tasks=['graph','rating'] if variant=='baseline' else ['rating'])
                for typ,ids in [(row['primary'],row['primary_item_ids']),('CONTROL',row['control_item_ids'])]:
                    add_ladder('E12',variant,row,typ,[f'E12/{variant}/{i}' for i in ids])
        if row['E11_local']:
            family_inputs={};family_audit=[]
            try:
                art=state[row['family_id']]['artifacts'];rungs=[items[i] for i in row['primary_item_ids']]
                changed={s for it in rungs for s in it['expected']['assignment'] if len({x['expected']['assignment'].get(s) for x in rungs})>1}
                for iid in row['primary_item_ids']:
                    text,spans=aligned(items[iid],art)
                    result=local(text,row['question'],items[iid]['atoms'],[spans[s] for s in sorted(changed)])
                    for arm,rr in result.items():
                        family_inputs[(arm,iid)]=rr['response'];family_audit.append(dict(item_id=iid,view=arm,**rr))
            except (AssertionError,KeyError,ValueError) as exc:
                excluded.append(dict(family_id=row['family_id'],reason=str(exc)));continue
            for (arm,iid),response in family_inputs.items():
                key=add_input('E11a',arm,iid,row,response=response)
                inputs[key]['selection_audit']=next(a for a in family_audit if a['item_id']==iid and a['view']==arm)
            for arm in ('automatic','oracle'):
                add_ladder('E11a',arm,row,row['primary'],[f'E11a/{arm}/{i}' for i in row['primary_item_ids']])
    return dict(created_utc=C.utc(),development=development,inputs=inputs,ladders=ladders,excluded_local=excluded,
                repeat_alias='E10b repeat 0 is exactly E8/canonical repeat 0; repeat 1--4 are new disjoint calls')


def jobs_for(manifest):
    models={m['key']:C.model_spec(m) for m in C.design()['models']}
    for vid,v in manifest['inputs'].items():
        it=v['item']
        for task in v['tasks']:
            prompt=C.build_prompt(it,mode='graph',taxonomy='v2') if task=='graph' else rating_prompt(it,v['condition'] if v['experiment'] in ('E12','DEV_E12') else 'baseline')
            for model in v['models']:
                for rep in v['repeats']:
                    for sample in range(v.get('samples',5)):
                        yield C.job(models[model],task,[vid,rep,sample],prompt,input_id=vid,experiment=v['experiment'],condition=v['condition'],
                                    family_id=v['family_id'],repeat=rep,sample=sample,max_tokens=16000 if task=='graph' else 4096,
                                    claim_positions=[a['pos'] for a in it['atoms']])


def save_manifest(name,manifest):
    path=C.OUT/(name+'_manifest.json')
    if path.exists():return C.read(path)
    jobs=list(jobs_for(manifest));keys=[tuple(j['key']) for j in jobs];assert len(keys)==len(set(keys))
    manifest['request_count']=len(jobs)
    manifest['request_manifest']=[{k:v for k,v in j.items() if k not in ('model','prompt')} for j in jobs]
    for j in jobs:
        pathp=C.OUT/'prompts'/(j['prompt_sha256']+'.txt');pathp.parent.mkdir(exist_ok=True)
        if pathp.exists():assert pathp.read_text()==j['prompt']
        else:pathp.write_text(j['prompt'])
    C.dump(path,manifest);return manifest
