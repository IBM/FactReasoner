"""Prospective E4/E5 construction, blinded admission, and deterministic local views."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
import re
import locobench_next_common as C
from fact_reasoner.locobench.slots import BAND_RANGE, label_matches
from locobench_next_extraction import annotations, edited_pairs

GEN_HEADER='''Write controlled academic benchmark passages in natural subject-matter prose.
Return ONLY a JSON object, no markdown. Preserve all supplied claim meanings, factual
precision, stance and fixed background links. Do not introduce claims, attributions, or
cross-links to third claims. Never merely announce compatibility/incompatibility of
"claims", "statements", "accounts" or "propositions". Express the intended relation in
ordinary prose about the actual subject. Match EXACT whitespace-delimited word counts.
You may rewrite only indicated spans unless the task explicitly requests movable blocks.
Do not include any forbidden marker phrase in a newly written edited filler. Count words
and revise internally before returning the final object. Repeated state/regime entries
must use identical fillers. Output the complete requested unit, including all cells.
'''
VALIDATION_VERSION='span_scope_v2'
VALIDATOR='''Read this one response independently. The numbered claims specify meanings;
read the text to determine their stance (asserted, denied, retracted, entertained).
For every indicated endpoint pair, return one label: i_supports_j, j_supports_i,
incompatible (author endorses mutual incompatibility), equivalent, exactly_one,
at_least_one, contrast_only, concedes, precedes, follows, or unlinked.
An author can endorse an inference even when its conclusion is false. Bare denial alone
does not establish a refutation grounded in another claim. Quotation, negation and temporal
wording do not automatically remove a relation. Read the whole response, including scope
and coreference. Do not infer a relation just because two claims are topically related.
Check every claim meaning and stance, and flag newly introduced factual assertions,
fabricated attributions, extra connections involving edited passages, omitted claims,
unnatural metadiscourse that merely announces relations, or ambiguous scope/references.
For pairs with distant endpoints, check that the supplied endpoint quotes are complete
mentions and that the missing endpoint is not restated locally near the other endpoint.
Return JSON {"readings":[{"id":"p0","label":"..."}],
"stances":[{"pos":1,"stance":"asserted"}],"claims_preserved":true,
"extra_links":false,"new_claims":false,"fabricated_attribution":false,
"metadiscourse":false,"scope_problem":false,"local_endpoint_restatement":false,
"fluency":4,"evidence":"brief explanation"}. Fluency is 1--5; 4 means good.
Include EVERY indicated pair and EVERY supplied claim, including unedited ones.
Use the EXACT labels listed above: never abbreviate i_supports_j as 'supports',
or contrast_only as 'contrasts'. When inspect_scope is 'spans', new content,
fabricated attribution, metadiscourse and new-link flags concern only inspect_spans;
the surrounding context is fixed source text, not a new addition. Read the complete
response to resolve the spans' meanings and references. When inspect_scope is 'full',
these checks apply throughout the response. A logical disjunction alone does not deny
either disjunct; explicit denial must be present to report the stance as denied.
'''


def words(s):return len(s.split())

def markers(s):return {p:len(re.findall(r'\b'+re.escape(p)+r'\b',s,re.I)) for p in C.OLD.marker_phrases()}

def dump_lines(path,rows):
    with path.open('w') as f:
        for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')


def units(dataset):
    items,fs,state=C.source(dataset);fm={f['family_id']:f for f in fs}
    if dataset=='locobench-slot3-test':selected=C.read(C.OUT/'selection.json')['selected_families']
    else:
        selected=[]
        for j,f in enumerate(f for f in fs if f['primary']!='ORDER'):
            l=next(l for l in f['ladders'] if l['type']==f['primary'])
            selected.append(dict(family_id=f['family_id'],primary=f['primary'],domain=f['domain'],generator=('gpt61' if j%2==0 else 'deepseek_off'),primary_item_ids=l['item_ids'],distance_subpanel=True,repeat_subpanel=False,within_cell_rank=j%2))
    result=[]
    for sf in selected:
        fid=sf['family_id'];f=fm[fid];a=state[fid]['artifacts'];rungs=[items[i] for i in sf['primary_item_ids']]
        changed={s for x in rungs for s in x['expected']['assignment'] if len({y['expected']['assignment'].get(s) for y in rungs})>1}
        slots=[s for s in a['plan']['slots'] if s['id'] in changed]
        for kind in ('matched','decoy','distance'):
            if kind=='distance' and not sf['distance_subpanel']:continue
            result.append(dict(id=f'{dataset}:{fid}:{kind}',dataset=dataset,kind=kind,selection=sf,family=f,artifacts=a,rungs=rungs,slots=slots))
    return result


def aligned(item,artifacts):
    text=C.OLD.normalize(item['response']);template=artifacts['template'];spans={}
    for sid,kind in item['expected']['assignment'].items():template=template.replace('{{'+sid+'}}',artifacts['fillers'][sid][kind])
    assert C.OLD.normalize(template)==text,'Template reconstruction differs'
    for sid,kind in item['expected']['assignment'].items():
        filler=C.OLD.normalize(artifacts['fillers'][sid][kind]);assert text.count(filler)==1,('Ambiguous filler',sid)
        start=text.index(filler);spans[sid]=(start,start+len(filler))
    return text,spans


def splice(item,a,fillers):
    text,spans=aligned(item,a)
    for sid,(start,end) in sorted(spans.items(),key=lambda x:-x[1][0]):
        if sid in fillers:text=text[:start]+C.OLD.normalize(fillers[sid])+text[end:]
    return text


def target(u,s):
    pos={a['pos']:a for a in u['rungs'][0]['atoms']};original=u['artifacts']['fillers'][s['id']]
    kinds={i['expected']['assignment'][s['id']] for i in u['rungs']}
    return max(max(words(original[k]) for k in kinds),words(pos[s['source_pos']]['text'])+words(pos[s['target_pos']]['text'])+8)


def requirements(u):
    kind=u['kind'];req=[]
    if kind=='matched':
        for regime in ('short','long'):
            for j,it in enumerate(u['rungs']):
                req.append(dict(id=f'r{j}-{regime}',rung=j,regime=regime,slots=[dict(id=s['id'],source_pos=s['source_pos'],target_pos=s['target_pos'],label=C.expected_label(C.slot_links(s)[it['expected']['assignment'][s['id']]]),words=target(u,s)+(12 if regime=='long' else 0),original=u['artifacts']['fillers'][s['id']][it['expected']['assignment'][s['id']]]) for s in u['slots']]))
    elif kind=='decoy':
        s=u['slots'][0];typ=u['selection']['primary']
        labels=['incompatible','contrast_only'] if typ=='CONFLICT' else ['unlinked','incompatible'] if typ=='SIGN' else ['contrast_only','i_supports_j']
        for j,label in enumerate(labels):req.append(dict(id=f'd{j}',rung=1,slots=[dict(id=s['id'],source_pos=s['source_pos'],target_pos=s['target_pos'],label=label,words=target(u,s))]))
    else:
        req=[dict(id=f'r{j}',rung=j,designated_pair={k:u['slots'][0][k] for k in ('source_pos','target_pos')},placement='early' if u['selection']['within_cell_rank']%2==0 else 'late') for j in range(3)]
    return req


# Per-kind task instructions of the surface-control generator (exported to the supplement by
# scripts/locobench_export_prompts.py): matched ladders, stance-preserving decoys, distance layouts.
TASK_MATCHED='Return {"cells":[{"id":"r0-short","fillers":{"S1":"..."}} , ...]}.\nOnly rewrite the listed slots. Exactly six cells. Preserve each rung\'s original stance.\nAcross all three rungs of a regime, each slot has its listed exact word count, and every\nforbidden marker count is zero. Preserve references to earlier slots rather than\nreintroducing claims already owned by them. Short and long differ by 12 words per slot.'
TASK_DECOY='Return {"cells":[{"id":"d0","fillers":{"S1":"..."}}, {"id":"d1","fillers":{"S1":"..."}}]}.\nUse the provided actual slot ID. Exactly two cells, replacing only that slot of original\nrung 1. Match words and all marker counts. Keep surface phrasing misleadingly similar.\nThe pair must differ in the requested semantic relation. For SIGN, explicitly DENY the\nsame false endpoint in BOTH cells: bare denial without a link from the true claim versus\nrefutation grounded in that true claim. Other claim stances must remain unchanged.\nFor CHAIN/CONFLICT, preserve the original stance and all factual precision.'
TASK_DISTANCE='Create three new responses expressing exactly the corresponding original\nrung\'s supplied claims, stances and graph. Organize each into self-contained movable\nblocks. Return {"cells":[{"id":"r0","blocks":[{"id":"b0","text":"..."},...],\n"near":["b0",...],"far":["b0",...],"source_quote":"exact full endpoint mention",\n"target_quote":"exact full endpoint mention"},...]}.\nEach layout must contain every identical block exactly once; no wording changes between\nnear and far. The designated source and target quotes must be unique, complete endpoint\nmentions in different blocks. Near has 0--30 whitespace words BETWEEN the quotes; far has\n120--180. Move existing subject-matter blocks as the intervening material. Do not pad with\nnew facts or relation metadiscourse. Do not restate the distant endpoint locally. A\nrelation-bearing target clause may refer clearly to the earlier source via an anaphor;\nits full wording stays identical between layouts. Keep every other intended relation and\nstance. Make both layouts fluent with unambiguous scope/references. Early placement means\nthe earlier quote begins before the text midpoint in both layouts; late means after the\nmidpoint in the near layout (far may start earlier to fit the gap). The far and near\norders must differ. Exactly three entries, from which the six texts will be rendered.'


def generation_prompt(u,feedback):
    req=requirements(u);a=u['artifacts'];kind=u['kind']
    payload=dict(question=u['rungs'][0]['meta']['framing'],claims=u['rungs'][0]['atoms'],original_rungs=[dict(response=i['response'],stances={a['pos']:a['stance'] for a in i['atoms']},relations=i['relations']) for i in u['rungs']],required_cells=req,forbidden_markers=C.OLD.marker_phrases(),feedback=feedback)
    if kind=='matched':
        task=TASK_MATCHED
    elif kind=='decoy':
        task=TASK_DECOY
    else:
        task=TASK_DISTANCE
    return GEN_HEADER+'\n'+task+'\n'+json.dumps(payload,ensure_ascii=False)


def set_decoy_gold(item,u,j):
    s=u['slots'][0];pos={a['pos']:a['id'] for a in item['atoms']};p=C.pair(pos[s['source_pos']],pos[s['target_pos']]);label=requirements(u)[j]['slots'][0]['label']
    item['relations']=[r for r in item['relations'] if C.pair(r['source_id'],r['target_id'])!=p]
    item['non_relations']=[r for r in item.get('non_relations',[]) if C.pair(r['source_id'],r['target_id'])!=p]
    sense={'incompatible':'Refutation','i_supports_j':s['sense'],'contrast_only':'Contrast','unlinked':None}[label]
    if sense:
        item['relations'].append(dict(source_id=pos[s['source_pos']],target_id=pos[s['target_pos']],level2_sense=sense,level1_coupling=C.coupling_for_sense(sense,taxonomy='v2'),directed=C.is_directed(sense,taxonomy='v2'),strength_range=list(BAND_RANGE[s['strength_band']]),slot_id=s['id'],filler='decoy',provenance='prospective_decoy'))
    else:item['non_relations'].append(dict(source_id=pos[s['source_pos']],target_id=pos[s['target_pos']]))
    if u['selection']['primary']=='SIGN':
        for atom in item['atoms']:
            if atom['pos']==s['target_pos']:atom['stance']='denied'
    return item


def mechanical(u,value):
    errors=[];result={};audit=[]
    try:
        cells=value['cells'];assert isinstance(cells,list)
        byid={x['id']:x for x in cells};assert len(cells)==len(byid)
        req=requirements(u);assert set(byid)=={x['id'] for x in req},'Wrong cell IDs'
        for r in req:
            cell=byid[r['id']];base=u['rungs'][r['rung']]
            if u['kind'] in ('matched','decoy'):
                fill=cell['fillers'];assert set(fill)=={s['id'] for s in r['slots']},'Wrong edited slots'
                for s in r['slots']:
                    assert isinstance(fill[s['id']],str)
                    assert words(fill[s['id']])==s['words'],f"{r['id']} {s['id']}: words {words(fill[s['id']])}, require {s['words']}"
                    assert not C.OLD.marker_hits(fill[s['id']]),f"{r['id']} {s['id']}: forbidden markers {C.OLD.marker_hits(fill[s['id']])}"
                it=deepcopy(base);it['response']=splice(base,u['artifacts'],fill)
                if u['kind']=='decoy':it=set_decoy_gold(it,u,int(r['id'][1:]))
                result[r['id']]=it
                audit.append(dict(cell=r['id'],words=words(it['response']),markers=markers(it['response']),sentence_count=len(re.findall(r'[.!?](?:\s|$)',it['response'])),fillers=fill))
            else:
                blocks={b['id']:C.OLD.normalize(b['text']) for b in cell['blocks']};assert len(blocks)==len(cell['blocks']) and len(blocks)>=3
                for layout in ('near','far'):
                    order=cell[layout];assert len(order)==len(blocks) and set(order)==set(blocks),'Block inventory changed'
                    text='\n\n'.join(blocks[b] for b in order);sq,tq=cell['source_quote'],cell['target_quote'];assert sq and tq and text.count(sq)==text.count(tq)==1,'Ambiguous endpoint quotes'
                    si,ti=text.index(sq),text.index(tq);left,right=(si+len(sq),ti) if si<ti else (ti+len(tq),si);assert left<=right
                    distance=words(text[left:right]);lo,hi=(0,30) if layout=='near' else (120,180);assert lo<=distance<=hi,f"{r['id']} {layout}: distance {distance} outside {lo}--{hi}"
                    first=words(text[:min(si,ti)]);total=words(text)
                    if r['placement']=='early':assert first<total/2,'Early placement missed'
                    elif layout=='near':assert first>=total/2,'Late placement missed'
                    it=deepcopy(base);it['response']=text;name=r['id']+'-'+layout;result[name]=it
                    audit.append(dict(cell=name,words=total,markers=markers(text),distance=distance,first_endpoint_word=first,source_quote=sq,target_quote=tq,order=order))
                assert cell['near']!=cell['far'],'Identical layouts'
        if u['kind']=='matched':
            for regime in ('short','long'):
                xx=[x for x in audit if x['cell'].endswith(regime)];assert len({x['words'] for x in xx})==1 and len({C.hashed(x['markers']) for x in xx})==1,'Rung counts differ'
            # Identical relation states receive identical text; no accidental extra edits.
            for s in u['slots']:
                for regime in ('short','long'):
                    for i,j in C.PAIRS:
                        if u['rungs'][i]['expected']['assignment'][s['id']]==u['rungs'][j]['expected']['assignment'][s['id']]:assert byid[f'r{i}-{regime}']['fillers'][s['id']]==byid[f'r{j}-{regime}']['fillers'][s['id']],'Same state has different wording'
        elif u['kind']=='decoy':
            assert audit[0]['words']==audit[1]['words'] and audit[0]['markers']==audit[1]['markers'],'Decoy counts differ'
            assert result['d0']['atoms']==result['d1']['atoms'],'Decoy stance mismatch'
        groups=[['d0','d1']] if u['kind']=='decoy' else [[f'r{i}-{regime}' for i in range(3)] for regime in (('short','long') if u['kind']=='matched' else ('near','far'))]
        for gg in groups:
            sc=[C.score(result[k],C.gold(result[k]))['lcs'] for k in gg]
            assert all(C.outcome(sc[i],sc[j])=='rise' for i,j in combinations(range(len(sc)),2)),'Gold order failed'
        for name,it in result.items():
            it['id']='arr-control-v2-'+u['dataset']+'-'+u['selection']['family_id']+'-'+u['kind']+'-'+name
            it['meta']['next_package']=dict(unit=u['id'],cell=name,generator=u['selection']['generator'])
        return result,audit,errors
    except (KeyError,TypeError,ValueError,AssertionError,IndexError) as exc:return {},audit,[str(exc) or type(exc).__name__]


def validation_prompt(u,item,audit):
    pairs={}
    for r in item['relations']:
        s,t=r['source_id'],r['target_id'];pairs[C.pair(s,t)]=(s,t,C.expected_label(r['level2_sense']))
    for r in item.get('non_relations',[]):
        p=C.pair(r['source_id'],r['target_id'])
        if p not in pairs:pairs[p]=(r['source_id'],r['target_id'],'unlinked')
    for s in u['slots']:
        pos={a['pos']:a['id'] for a in item['atoms']};p=C.pair(pos[s['source_pos']],pos[s['target_pos']])
        if p not in pairs:pairs[p]=(pos[s['source_pos']],pos[s['target_pos']],'unlinked')
    idtopos={a['id']:a['pos'] for a in item['atoms']}
    if u['kind']!='distance':
        pos={a['pos']:a['id'] for a in item['atoms']}
        edited={C.pair(pos[s['source_pos']],pos[s['target_pos']]) for s in u['slots']}
        positives={C.pair(e['source'],e['target']) for e in C.gold(item)}
        # Fixed, performance-independent sentinel rule for untouched context.
        background=sorted(positives-edited,key=lambda p:tuple(sorted(idtopos[a] for a in p)))[:2]
        pairs={p:v for p,v in pairs.items() if p in edited or p in background}
    ordered=sorted(pairs.values());targets={f'p{i}':label for i,(s,t,label) in enumerate(ordered)}
    payload=dict(question=item['meta']['framing'],response=item['response'],claims=[dict(pos=a['pos'],text=a['text']) for a in item['atoms']],pairs=[dict(id=f'p{i}',i=idtopos[s],j=idtopos[t]) for i,(s,t,_) in enumerate(ordered)])
    payload['inspect_spans']=list(audit.get('fillers',{}).values()) or [audit.get('source_quote',''),audit.get('target_quote','')]
    payload['inspect_scope']='full' if u['kind']=='distance' else 'spans'
    if 'source_quote' in audit:payload['endpoint_quotes']=[audit['source_quote'],audit['target_quote']]
    # No unit ID, type, rung, intended label, generator, factual tag or condition in prompt.
    return VALIDATOR+'\n'+json.dumps(payload,ensure_ascii=False),targets


def valid_reading(value,targets,item,distance=False,stance_positions=None):
    if not isinstance(value,dict):return False,['missing']
    flags=[]
    readings={x.get('id'):x.get('label') for x in value.get('readings',[]) if isinstance(x,dict)}
    if len(readings)!=len(value.get('readings',[])) or set(readings)!=set(targets):flags.append('pair_coverage')
    for key,label in targets.items():
        if not label_matches(label,readings.get(key,'')):flags.append('relation:'+key)
    st={x.get('pos'):x.get('stance') for x in value.get('stances',[]) if isinstance(x,dict)}
    if len(st)!=len(value.get('stances',[])) or set(st)!={a['pos'] for a in item['atoms']}:flags.append('stance_coverage')
    required={a['pos'] for a in item['atoms']} if stance_positions is None else set(stance_positions)
    if any(st.get(a['pos'])!=a['stance'] for a in item['atoms'] if a['pos'] in required):flags.append('stance')
    if value.get('claims_preserved') is not True:flags.append('claims')
    for field in ('extra_links','new_claims','fabricated_attribution','metadiscourse','scope_problem'):
        if value.get(field) is not False:flags.append(field)
    if distance and value.get('local_endpoint_restatement') is not False:flags.append('local_endpoint_restatement')
    if not isinstance(value.get('fluency'),(int,float)) or value['fluency']<4:flags.append('fluency')
    return not flags,flags


def construct(runner,dataset):
    folder=C.DATA/('development' if dataset.endswith('pilot') else 'test');folder.mkdir(exist_ok=True)
    allunits=units(dataset);generators={x['name']:x for x in C.design()['construction']['generators']};validators=C.design()['construction']['validators']
    records={};admitted={}
    for attempt in range(3):
        todo=[u for u in allunits if u['id'] not in admitted]
        gjobs=[]
        for u in todo:
            old=records.get(u['id'],[]);feedback=old[-1]['feedback'] if old else []
            gjobs.append(C.job(generators[u['selection']['generator']],'generate',[u['id'],attempt],generation_prompt(u,feedback),max_tokens=16384,max_attempts=1,unit=u['id'],unit_attempt=attempt))
        runner.run(gjobs)
        candidates={};vjobs=[];vinfo={}
        for u,j in zip(todo,gjobs):
            row=runner.good.get(tuple(j['key']));value=row['value'] if row else {};its,aud,errors=mechanical(u,value)
            entry=dict(attempt=attempt,mechanical_errors=errors,audit=aud,items=its,feedback=errors,admitted=False)
            records.setdefault(u['id'],[]).append(entry)
            if not its:continue
            candidates[u['id']]=(u,entry)
            for name,it in its.items():
                audit=next(a for a in aud if a['cell']==name);prompt,targets=validation_prompt(u,it,audit)
                for spec in validators:
                    key=[VALIDATION_VERSION,u['id'],attempt,name];vj=C.job(spec,'validate',key,prompt,max_tokens=8192,unit=u['id'],unit_attempt=attempt,cell=name)
                    vjobs.append(vj);vinfo[tuple(vj['key'])]=(u,name,it,targets)
        runner.run(vjobs)
        for uid,(u,entry) in candidates.items():
            cellpass={};details={}
            for name,it in entry['items'].items():
                votes=[];flags=[]
                for spec in validators:
                    key=('validate',spec['name'],VALIDATION_VERSION,uid,attempt,name);row=runner.good.get(key);targets=vinfo[key][3]
                    positions=None if u['kind']=='distance' else {s[k] for s in u['slots'] for k in ('source_pos','target_pos')}
                    ok,fl=valid_reading(row['value'] if row else None,targets,it,u['kind']=='distance',positions);votes.append(ok);flags.append(dict(validator=spec['name'],pass_=ok,flags=fl))
                cellpass[name]=sum(votes)>=2;details[name]=flags
            entry.update(committee=details,cell_pass=cellpass,admitted=all(cellpass.values()),feedback=[dict(cell=n,flags=sorted({f for v in details[n] for f in v['flags']})) for n,ok in cellpass.items() if not ok])
            if entry['admitted']:admitted[uid]=dict(unit={k:u[k] for k in ('id','dataset','kind','selection')},attempt=attempt,items=entry['items'],audit=entry['audit'])
        C.dump(folder/'attempts.json',records);C.dump(folder/'admission.json',admitted)
        print(C.utc(),dataset,'construction attempt',attempt,'admitted',len(admitted),'/',len(allunits),'by kind',dict(Counter(x['unit']['kind'] for x in admitted.values())),flush=True)
        if runner.stop.is_set():break
    report=dict(complete=not runner.stop.is_set(),total_units=len(allunits),admitted_units=len(admitted),by_kind=dict(Counter(x['unit']['kind'] for x in admitted.values())),rejected=[u['id'] for u in allunits if u['id'] not in admitted],frozen_utc=C.utc(),attempts_sha256=C.sha(folder/'attempts.json'))
    C.dump(folder/'report.json',report)
    return admitted


def local_views():
    rows=[];items={};excluded=[]
    for u in units('locobench-slot3-test'):
        if u['kind']!='matched':continue
        familyitems={};aud=[]
        try:
            allowed={C.pair(next(a['id'] for a in u['rungs'][0]['atoms'] if a['pos']==s['source_pos']),next(a['id'] for a in u['rungs'][0]['atoms'] if a['pos']==s['target_pos'])) for s in u['slots']}
            subgraph_scores=[C.score(it,[e for e in C.gold(it) if C.pair(e['source'],e['target']) in allowed])['lcs'] for it in u['rungs']]
            assert all(C.outcome(subgraph_scores[i],subgraph_scores[j])=='rise' for i,j in C.PAIRS),'Local intended subgraph order failed'
            for rung,it in enumerate(u['rungs']):
                text,allspans=aligned(it,u['artifacts']);spans=sorted(allspans[s['id']] for s in u['slots']);passages=' '.join(text[a:b] for a,b in spans)
                # A deterministic sentence boundary heuristic, frozen before collection.
                boundaries=[0]+[m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z"\u201c])',text)]+[len(text)]
                windows=[]
                for a,b in spans:
                    indices=[k for k in range(len(boundaries)-1) if boundaries[k]<b and boundaries[k+1]>a]
                    lo=max(0,min(indices)-1);hi=min(len(boundaries)-1,max(indices)+2);windows.append((boundaries[lo],boundaries[hi]))
                merged=[]
                for a,b in sorted(windows):
                    if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
                    else:merged.append((a,b))
                window=' '.join(text[a:b].strip() for a,b in merged)
                for view,response in [('passages',passages),('windows',window)]:
                    copy=deepcopy(it);copy['id']=f'arr-control-v2-local-{u["selection"]["family_id"]}-r{rung}-{view}';copy['response']=response
                    familyitems[copy['id']]=copy;aud.append(dict(item_id=copy['id'],source_item_id=it['id'],rung=rung,view=view,words=words(response),full_words=words(text),effective=words(response)<words(text),spans=spans,windows=merged))
            items.update(familyitems);rows.append(dict(family_id=u['selection']['family_id'],selection=u['selection'],audit=aud))
        except (AssertionError,KeyError,ValueError) as exc:excluded.append(dict(family_id=u['selection']['family_id'],reason=str(exc)))
    C.dump(C.DATA/'local_views.json',dict(items=items,families=rows,excluded=excluded,frozen_utc=C.utc()))
    print('Local views',len(rows),'families;',len(excluded),'excluded',flush=True)
    return items,rows
