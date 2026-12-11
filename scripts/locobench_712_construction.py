"""Complete-unit generation and blinded admission for E7, E9 and E11b."""
from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
from itertools import combinations
import json
import re
import random
import unicodedata
import locobench_712_common as C
import locobench_712_inputs as I
from locobench_next_construction import aligned, splice, markers, VALIDATOR, valid_reading
from fact_reasoner.locobench.slots import BAND_RANGE

HEADER='''Write controlled academic benchmark prose about the actual subject.
Return ONLY the requested JSON, without markdown. Preserve all supplied claim
meanings, truth labels, stances and background relations. Do not invent factual
assertions, attribution, third-claim links, or wording that merely announces that
"claims/statements/propositions" are compatible or incompatible. Relations must
be expressed in natural subject-matter prose. Return the entire requested unit.
'''
INTERVENTIONS={
    'CHAIN':'A: no inference between the target claims (unlinked or discourse-only). B: the author endorses an inference from the true source to the true target. Both claims keep the same stance.',
    'CONFLICT':'A: the author endorses mutual incompatibility of the two true target claims. B: those claims are unlinked or linked only by discourse contrast. Their stance is unchanged.',
    'SIGN':'A: explicitly deny the false target without grounding that denial in the true source. B: explicitly deny the SAME false target by grounding a refutation in the true source. The false target is denied in BOTH; all other stances are unchanged.'}


def target_gold(item,slot,typ,state):
    it=deepcopy(item);pos={a['pos']:a['id'] for a in it['atoms']}
    pair=C.pair(pos[slot['source_pos']],pos[slot['target_pos']])
    it['relations']=[r for r in it['relations'] if C.pair(r['source_id'],r['target_id'])!=pair]
    it['non_relations']=[r for r in it.get('non_relations',[]) if C.pair(r['source_id'],r['target_id'])!=pair]
    sense=('Refutation' if state=='A' else None) if typ=='CONFLICT' else ('Evidence' if typ=='CHAIN' else 'Refutation') if state=='B' else None
    if sense:
        it['relations'].append(dict(source_id=pos[slot['source_pos']],target_id=pos[slot['target_pos']],
            level2_sense=sense,level1_coupling=C.coupling_for_sense(sense,taxonomy='v2'),
            directed=C.is_directed(sense,taxonomy='v2'),strength_range=list(BAND_RANGE[slot['strength_band']]),slot_id=slot.get('id','target')))
    else:it['non_relations'].append(dict(source_id=pos[slot['source_pos']],target_id=pos[slot['target_pos']]))
    if typ=='SIGN':
        for a in it['atoms']:
            if a['pos']==slot['target_pos']:a['stance']='denied'
    return it


def source_units(arm,development):
    selected=C.selection()['development_families' if development else 'selected_families']
    dataset='locobench-slot3-pilot' if development else 'locobench-slot3-test'
    items,_,state=C.source(dataset);result=[]
    for row in selected:
        if not row['E7' if arm=='E7' else 'E11_distance']:continue
        rungs=[items[i] for i in row['primary_item_ids']];art=state[row['family_id']]['artifacts']
        changed={s for it in rungs for s in it['expected']['assignment'] if len({x['expected']['assignment'].get(s) for x in rungs})>1}
        slots=[s for s in art['plan']['slots'] if s['id'] in changed]
        slot=min(slots,key=lambda s:__import__('hashlib').sha256(f'{C.SEED}:target:{row["family_id"]}:{s["id"]}'.encode()).hexdigest())
        if row.get('designated_slot'):assert slot['id']==row['designated_slot']['id']
        result.append(dict(id=f'{arm}:{dataset}:{row["family_id"]}',arm=arm,row=row,artifacts=art,base=rungs[1],slot=slot))
    return result


def generation_prompt(u,feedback):
    typ=u['row']['primary'];slot=u['slot'];base=u['base']
    graphs={s:target_gold(base,slot,typ,s) for s in ('A','B')}
    payload=dict(question=base['meta']['framing'],claims=graphs['A']['atoms'],target=slot,
        intended_graphs={s:it['relations'] for s,it in graphs.items()},intervention=INTERVENTIONS[typ],feedback=feedback)
    if u['arm']=='E7':
        payload.update(original_response=base['response'],replace_only=slot['id'],original_filler=u['artifacts']['fillers'][slot['id']][base['expected']['assignment'][slot['id']]],
                       marker_phrases=C.OLD.marker_phrases())
        task='''Return {"cells":[{"id":"A","filler":"..."},{"id":"B","filler":"..."}]}.
Only the indicated filler may change; preserve all outside words. Jointly compose
two natural versions with equal whitespace word counts, equal sentence counts,
and equal counts of EACH supplied marker phrase (case-insensitive). Markers need
not be absent. There is no imposed absolute filler length. End sentence boundaries
consistently. Keep references to claims already introduced outside the filler.
Review word and marker counts before submitting both versions.'''
    elif u['arm']=='E11b':
        placement=u['row'].get('distance_midpoint','early' if u['row']['generator']=='gpt61' else 'late')
        payload['midpoint_assignment']=placement
        task='''Return {"cells":[{"id":"A","blocks":[{"id":"b0","text":"..."},...],
"near":["b0",...],"far":["b0",...],"source_quote":"...","target_quote":"...",
"target_clause":"..."},{"id":"B", ...}]}.
Write a new common block scaffold using all the supplied claims. Background
relations must stay internal to blocks. A and B change only the target relation
state; preserve the same background content. Within each state near/far use
EXACTLY the same blocks and target-bearing clause, only their order changes.
Endpoint quotes must be unique full mentions in distinct blocks. Do not repeat
the distant endpoint locally; use unambiguous reference where needed. Between
the endpoint quotes, near has 0--30 whitespace words and far has 120--180.
The average of the two endpoint-mention centers must differ by at most 5 words
between near and far. Early requires that midpoint at 25--40% of text length;
late at 60--75%, in both layouts. Make fluent natural prose without introducing
new factual assertions as padding. Return the two states in full.'''
    else:
        payload['paraphrase_pair']=u['control_pair']
        task='''Return {"cells":[{"id":"A","response":"..."},{"id":"B","response":"..."},
{"id":"C","response":"..."}]}.
Independently write your own complete template from this plan. Each text must
contain 350--650 whitespace words and express every supplied claim at its fixed
stance. A and B differ only in the intended target relation. C paraphrases the
specified background relation of B, preserving B's entire intended graph.
Do not add other logical relations or new claims. All three must read naturally.
There is no need to match word counts or marker counts. The graphs describe
meaning, not text that should be literally announced to the reader.'''
    return HEADER+'\n'+task+'\n'+json.dumps(payload,ensure_ascii=False)


def mechanical(u,value):
    items={};audit=[]
    try:
        cells=value['cells'];byid={c['id']:c for c in cells};needed={'A','B','C'} if u['arm']=='E9' else {'A','B'}
        assert len(cells)==len(byid) and set(byid)==needed,'Wrong/duplicate cell IDs'
        for name in sorted(needed):
            cell=byid[name];it=target_gold(u['base'],u['slot'],u['row']['primary'],'B' if name=='C' else name)
            if u['arm']=='E7':
                assert isinstance(cell['filler'],str) and cell['filler'].strip(),'Empty filler'
                fill={u['slot']['id']:cell['filler']};it['response']=splice(u['base'],u['artifacts'],fill)
                audit.append(dict(cell=name,fillers=fill,words=len(it['response'].split()),sentence_count=len(I.sentences(it['response'])),markers=markers(it['response'])))
                items[name]=it
            elif u['arm']=='E9':
                text=cell['response'];assert isinstance(text,str) and 350<=len(text.split())<=650,'Response length outside 350--650'
                it['response']=text;items[name]=it;audit.append(dict(cell=name,words=len(text.split())))
            else:
                blocks={b['id']:C.OLD.normalize(b['text']) for b in cell['blocks']}
                assert len(blocks)==len(cell['blocks']) and len(blocks)>=3,'Invalid blocks'
                positions=[]
                for layout in ('near','far'):
                    order=cell[layout];assert len(order)==len(blocks) and set(order)==set(blocks),'Block inventory changed'
                    text='\n\n'.join(blocks[b] for b in order);sq,tq=cell['source_quote'],cell['target_quote'];clause=cell['target_clause']
                    assert sq and tq and clause and text.count(sq)==text.count(tq)==text.count(clause)==1,'Ambiguous endpoint/clause'
                    assert not any(sq in b and tq in b for b in blocks.values()),'Endpoints in same block'
                    si,ti=text.index(sq),text.index(tq);left,right=(si+len(sq),ti) if si<ti else (ti+len(tq),si)
                    assert left<=right,'Overlapping endpoints'
                    distance=len(text[left:right].split());lo,hi=(0,30) if layout=='near' else (120,180)
                    assert lo<=distance<=hi,f'{name}/{layout}: distance {distance}'
                    mid=(len(text[:si].split())+len(sq.split())/2+len(text[:ti].split())+len(tq.split())/2)/2
                    placement=u['row'].get('distance_midpoint','early' if u['row']['generator']=='gpt61' else 'late')
                    low,high=(.25,.40) if placement=='early' else (.60,.75)
                    assert low<=mid/len(text.split())<=high,f'{name}/{layout}: midpoint proportion {mid/len(text.split()):.3f}'
                    key=name+'-'+layout;items[key]=dict(it,response=text)
                    audit.append(dict(cell=key,words=len(text.split()),blocks=blocks,order=order,source_quote=sq,target_quote=tq,target_clause=clause,midpoint=mid,distance=distance))
                    positions.append(mid)
                assert abs(positions[0]-positions[1])<=5,'Midpoint shifts more than five words'
                assert cell['near']!=cell['far'],'Identical layouts'
        if u['arm']=='E7':
            assert all(audit[0][k]==audit[1][k] for k in ('words','sentence_count','markers')),'Unequal words/sentences/marker vector'
        assert all(it['atoms']==next(iter(items.values()))['atoms'] for it in items.values()),'Claim/stance drift'
        groups=[('A','B')] if u['arm']!='E11b' else [('A-near','B-near'),('A-far','B-far')]
        scores={k:C.score(it,C.gold(it))['lcs'] for k,it in items.items()}
        for a,b in groups:assert C.outcome(scores[a],scores[b])=='rise','Gold rise fails'
        if u['arm']=='E9':assert C.outcome(scores['B'],scores['C'])=='tie','Gold paraphrase invariance fails'
        if u['arm']=='E11b':
            for s in ('A','B'):assert scores[s+'-near']==scores[s+'-far'],'Gold layout invariance fails'
        for k,it in items.items():it['id']=u['id']+':'+k
        return items,audit,[]
    except (KeyError,TypeError,ValueError,AssertionError,IndexError) as exc:return {},audit,[str(exc) or type(exc).__name__]


def validation_prompt(u,it,audit):
    pos={a['id']:a['pos'] for a in it['atoms']};bypos={a['pos']:a['id'] for a in it['atoms']}
    target=C.pair(bypos[u['slot']['source_pos']],bypos[u['slot']['target_pos']])
    labels={C.pair(r['source_id'],r['target_id']):(r['source_id'],r['target_id'],C.expected_label(r['level2_sense'])) for r in it['relations']}
    for r in it.get('non_relations',[]):labels.setdefault(C.pair(r['source_id'],r['target_id']),(r['source_id'],r['target_id'],'unlinked'))
    labels.setdefault(target,(bypos[u['slot']['source_pos']],bypos[u['slot']['target_pos']],'unlinked'))
    if u['arm']=='E7':
        positives={C.pair(e['source'],e['target']) for e in C.gold(it)}
        sentinels=sorted(positives-{target},key=lambda p:tuple(sorted(pos[a] for a in p)))[:2]
        labels={p:v for p,v in labels.items() if p in {target,*sentinels}}
    pairs=[];targets={}
    for j,(s,t,label) in enumerate(sorted(labels.values())):
        pairs.append(dict(id=f'p{j}',i=pos[s],j=pos[t]));targets[f'p{j}']=label
    payload=dict(question=it['meta']['framing'],response=it['response'],claims=[dict(pos=a['pos'],text=a['text']) for a in it['atoms']],pairs=pairs,
                 inspect_scope='spans' if u['arm']=='E7' else 'full',inspect_spans=list(audit.get('fillers',{}).values()))
    if u['arm']=='E11b':payload['endpoint_quotes']=[audit['source_quote'],audit['target_quote']]
    return VALIDATOR+'\n'+json.dumps(payload,ensure_ascii=False),targets


def construct_units(runner,arm,development,units):
    folder=C.DATA/('development' if development else 'test')/arm
    folder.mkdir(parents=True,exist_ok=True);ap=folder/'attempts.json';ad=folder/'admission.json'
    histories=C.read(ap) if ap.exists() else {};admitted=C.read(ad) if ad.exists() else {}
    generators={m['name']:m for m in C.design()['semantic_generators']+C.design()['transfer_writers']}
    validators=C.design()['validators']
    for attempt in range(3):
        todo=[u for u in units if u['id'] not in admitted and not any(e['attempt']==attempt and e.get('complete') for e in histories.get(u['id'],[]))]
        feedbacks={}
        for u in todo:
            current=next((e for e in histories.get(u['id'],[]) if e['attempt']==attempt),None)
            feedbacks[u['id']]=current['generation_feedback'] if current else (histories.get(u['id']) or [{}])[-1].get('feedback',[])
        gjobs=[C.job(generators[u['row']['generator']],'generate',[u['id'],attempt],generation_prompt(u,feedbacks[u['id']]),max_tokens=16384,max_attempts=1,unit=u['id'],unit_attempt=attempt,experiment=arm,development=development) for u in todo]
        runner.run(gjobs)
        pending=[];vjobs=[]
        for u,j in zip(todo,gjobs):
            prior=next((e for e in histories.get(u['id'],[]) if e['attempt']==attempt),None)
            if prior and prior.get('complete'):continue
            answer=runner.good.get(tuple(j['key']));its,audit,errors=mechanical(u,answer['value'] if answer else {})
            entry=dict(attempt=attempt,mechanical_errors=errors,items=its,audit=audit,feedback=errors,generation_feedback=feedbacks[u['id']],complete=False)
            if prior:histories[u['id']].remove(prior)
            histories.setdefault(u['id'],[]).append(entry)
            for cell,it in its.items():
                prompt,targets=validation_prompt(u,it,next(a for a in audit if a['cell']==cell))
                for spec in validators:
                    vjobs.append(C.job(spec,'validate',[u['id'],attempt,cell],prompt,max_tokens=8192,unit=u['id'],unit_attempt=attempt,cell=cell,experiment=arm,development=development))
            pending.append((u,entry))
        C.dump(ap,histories);runner.run(vjobs)
        for u,entry in pending:
            committee={};passed={}
            for cell,it in entry['items'].items():
                audit=next(a for a in entry['audit'] if a['cell']==cell);_,targets=validation_prompt(u,it,audit);votes=[]
                for spec in validators:
                    key=('validate',spec['name'],u['id'],attempt,cell);record=runner.good.get(key)
                    ok,flags=valid_reading(record['value'] if record else None,targets,it,u['arm']=='E11b',None)
                    votes.append(dict(validator=spec['name'],pass_=ok,flags=flags))
                committee[cell]=votes;passed[cell]=sum(v['pass_'] for v in votes)>=2
            entry.update(committee=committee,cell_pass=passed,admitted=bool(passed) and all(passed.values()),complete=not runner.stop.is_set())
            entry['feedback']=entry['mechanical_errors']+[dict(cell=cell,flags=sorted({f for v in votes for f in v['flags']})) for cell,votes in committee.items() if not passed[cell]]
            if entry['admitted']:admitted[u['id']]=dict(unit={k:u[k] for k in ('id','arm','row','slot')},attempt=attempt,items=entry['items'],audit=entry['audit'])
        C.dump(ap,histories);C.dump(ad,admitted)
        print(C.utc(),arm,'development' if development else 'test','attempt',attempt,'admitted',len(admitted),'/',len(units),flush=True)
        if runner.stop.is_set():break
    report=admission_report(arm,list(admitted.values()),units,development)
    report.update(complete=not runner.stop.is_set(),attempts_sha256=C.sha(ap) if ap.exists() else None)
    C.dump(folder/'report.json',report);return admitted,report


def admission_report(arm,admitted,units,development):
    rows=[a['unit']['row'] for a in admitted];types=Counter(r['primary'] for r in rows);gens=Counter(r['generator'] for r in rows);cells=Counter((r['primary'],r['domain']) for r in rows)
    if arm=='E7':
        passed=(len(rows)>=8 and min([types[t] for t in INTERVENTIONS])>=2 and min([gens[g] for g in ('gpt61','deepseek_off')])>=3) if development else (len(rows)>=24 and min([types[t] for t in INTERVENTIONS])>=6 and min([gens[g] for g in ('gpt61','deepseek_off')])>=8 and len(cells)==12)
    elif arm=='E11b':passed=(len(rows)>=4 and all(types[t]>=1 for t in INTERVENTIONS)) if development else (len(rows)>=12 and all(types[t]>=3 for t in INTERVENTIONS) and len({r['domain'] for r in rows})==4)
    else:
        planwriters={}
        for r in rows:planwriters.setdefault(r['plan_id'],set()).add(r['generator'])
        common={p for p,ws in planwriters.items() if len(ws)==2};cr=[r for r in rows if r['plan_id'] in common and r['generator']=='deepseek_off'];ct=Counter(r['primary'] for r in cr)
        passed=(len(common)>=3 and all(ct[t]>=1 for t in INTERVENTIONS) and all(gens[g]>=4 for g in ('deepseek_off','glm'))) if development else (len(common)>=16 and all(ct[t]>=4 for t in INTERVENTIONS) and len({r['domain'] for r in cr})==4)
    return dict(arm=arm,development=development,candidates=len(units),admitted=len(rows),gate_pass=passed,feasibility_limited=not passed,types=dict(types),generators=dict(gens),cells={str(k):v for k,v in cells.items()},common_plans=sorted(common) if arm=='E9' else None)


def norm_question(s):return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))


def neighbors(question,existing):
    a=norm_question(question);ta=set(a.split());out=[]
    for q in existing:
        b=norm_question(q);tb=set(b.split());jac=len(ta&tb)/max(1,len(ta|tb));ratio=SequenceMatcher(None,a,b,autojunk=False).ratio()
        if jac>=.5 or ratio>=.9 or a==b:out.append(dict(question=q,jaccard=jac,sequence_ratio=ratio,duplicate=a==b or jac>=.8 or ratio>=.9))
    return sorted(out,key=lambda x:(-x['jaccard'],-x['sequence_ratio'],x['question']))


PLAN_PROMPT='''Design one NEW controlled logical-coherence benchmark question and plan.
Return ONLY JSON {"question":"...", "atoms":[{"text":"...","factual":true,
"stance":"asserted","verifiable":"world or stipulated"},...],
"target":{"source_pos":1,"target_pos":2,"strength_band":"moderate"},
"background_relations":[{"source_pos":3,"target_pos":4,"sense":"Evidence",
"strength_band":"moderate"},...]}.
Use 12--14 distinct claims, exactly TWO false. The target source is true; its
target is false for SIGN and true otherwise. Explicitly deny the false SIGN
target in both semantic states. Keep every other claim's stance fixed. World
claims must have defensible truth labels; when using a hypothetical case, make
its stipulated facts explicit in the question and tag its claims stipulated.
Do not accidentally make a false claim true in the stipulations. Provide a small
background graph (3--6 relations) that can be naturally expressed, excluding the
target pair. Include at least one background relation suitable for a paraphrase
that leaves meaning unchanged. Relations use Evidence, Cause-Effect, Refutation,
Equivalence, Alternative, Disjunction, Contrast, Concession, or Precedence.
Do not write responses or refer to any existing benchmark templates.
'''
PLAN_VALIDATE='''Assess this proposed benchmark plan, not an evaluator score.
Check every claim's truth label against the question, explicit stipulations and
your knowledge. Flag disputed or unsupported world claims. Check whether the
specified two target states and fixed background relations can be expressed
with every claim's stipulated stance unchanged. Check neighboring question
strings for substantive restatement, not merely a shared topic.
Return JSON {"claims_sound":true,"consistent_stipulations":true,
"graph_well_formed":true,"target_feasible":true,"no_duplicate":true,
"issues":[]}. Every boolean must reflect the complete plan; explain failures.
'''


def plan_item(plan,slotrow):
    assert isinstance(plan['question'],str) and norm_question(plan['question']),'Empty question'
    atoms=plan['atoms'];assert 12<=len(atoms)<=14 and sum(a['factual'] is False for a in atoms)==2,'Require 12--14 claims and two false'
    assert len({norm_question(a['text']) for a in atoms})==len(atoms),'Duplicate claims'
    atoms=[dict(a,id=f'a{j}',pos=j+1) for j,a in enumerate(atoms)]
    for a in atoms:
        assert type(a['factual']) is bool and a['stance'] in ('asserted','denied','retracted','entertained') and a['verifiable'] in ('world','stipulated'),'Invalid claim labels'
    target=dict(plan['target'],id='target');assert target['strength_band'] in BAND_RANGE
    s,t=target['source_pos'],target['target_pos'];assert type(s) is int and type(t) is int and 1<=s<=len(atoms) and 1<=t<=len(atoms) and s!=t
    assert atoms[s-1]['factual'] and atoms[t-1]['factual']==(slotrow['primary']!='SIGN'),'Wrong target truth values'
    if slotrow['primary']=='SIGN':assert atoms[t-1]['stance']=='denied','SIGN target must be denied'
    rels=[];seen={C.pair(s,t)}
    assert 3<=len(plan['background_relations'])<=6,'Need 3--6 background relations'
    for r in plan['background_relations']:
        a,b=r['source_pos'],r['target_pos'];assert type(a) is int and type(b) is int and 1<=a<=len(atoms) and 1<=b<=len(atoms) and a!=b
        assert C.pair(a,b) not in seen,'Duplicate/target background pair';seen.add(C.pair(a,b))
        sense=r['sense'];assert r['strength_band'] in BAND_RANGE
        rels.append(dict(source_id=atoms[a-1]['id'],target_id=atoms[b-1]['id'],level2_sense=sense,
            level1_coupling=C.coupling_for_sense(sense,taxonomy='v2'),directed=C.is_directed(sense,taxonomy='v2'),strength_range=list(BAND_RANGE[r['strength_band']])))
    base=dict(id=slotrow['unit_id'],response='',atoms=atoms,num_atoms=len(atoms),relations=rels,non_relations=[],meta={'framing':plan['question']},expected={'family_id':slotrow['unit_id']})
    return base,target


def construct_plans(runner,development):
    folder=C.DATA/('development' if development else 'test')/'E9_plans';folder.mkdir(parents=True,exist_ok=True)
    slots=C.selection()['development_transfer_plan_slots' if development else 'new_transfer_plan_slots']
    histories=C.read(folder/'attempts.json') if (folder/'attempts.json').exists() else {};accepted=C.read(folder/'admission.json') if (folder/'admission.json').exists() else {}
    existing=[f['framing'] for dataset in ('locobench-slot3-test','locobench-slot3-pilot') for f in C.source(dataset)[1]]
    if not development:
        pp=C.DATA/'development/E9_plans/attempts.json'
        if pp.exists():existing += [e['plan']['question'] for es in C.read(pp).values() for e in es if isinstance(e.get('plan'),dict) and isinstance(e['plan'].get('question'),str)]
    # Freeze plans in ascending ID order so duplicate screening is deterministic.
    for slotrow in slots:
        uid=slotrow['unit_id']
        if uid in accepted:existing.append(accepted[uid]['plan']['question']);continue
        for attempt in range(3):
            prior=next((e for e in histories.get(uid,[]) if e['attempt']==attempt),None)
            if prior and prior.get('complete'):continue
            feedback=prior['generation_feedback'] if prior else (histories.get(uid) or [{}])[-1].get('feedback',[])
            payload=dict(assignment=slotrow,intervention=INTERVENTIONS[slotrow['primary']],feedback=feedback)
            j=C.job(C.design()['transfer_planner'],'generate',['E9plan',uid,attempt],PLAN_PROMPT+'\n'+json.dumps(payload),max_tokens=16384,max_attempts=1,unit=uid,experiment='E9plan',development=development)
            runner.run([j]);record=runner.good.get(tuple(j['key']));plan=record['value'] if record else {};errors=[];near=[]
            try:
                base,target=plan_item(plan,slotrow);near=neighbors(plan['question'],existing)
                assert not any(x['duplicate'] for x in near),'Duplicate question'
                for state in ('A','B'):C.score(base,C.gold(target_gold(base,target,slotrow['primary'],state)))
            except (AssertionError,KeyError,TypeError,ValueError) as exc:errors=[str(exc) or type(exc).__name__]
            vjobs=[]
            if not errors:
                prompt=PLAN_VALIDATE+'\n'+json.dumps(dict(plan=plan,intervention=INTERVENTIONS[slotrow['primary']],nearby_questions=near),ensure_ascii=False)
                vjobs=[C.job(spec,'validate',['E9plan',uid,attempt],prompt,max_tokens=8192,unit=uid,experiment='E9plan',development=development) for spec in C.design()['validators']]
                runner.run(vjobs)
            votes=[]
            for vj in vjobs:
                vr=runner.good.get(tuple(vj['key']));value=vr['value'] if vr else {}
                ok=all(value.get(k) is True for k in ('claims_sound','consistent_stipulations','graph_well_formed','target_feasible','no_duplicate'))
                votes.append(dict(validator=vj['model']['name'],pass_=ok,reading=value))
            passed=not errors and sum(v['pass_'] for v in votes)>=2
            entry=dict(attempt=attempt,plan=plan,mechanical_errors=errors,neighbors=near,committee=votes,admitted=passed,complete=not runner.stop.is_set(),generation_feedback=feedback,feedback=errors+[v['reading'] for v in votes if not v['pass_']])
            if prior:histories[uid].remove(prior)
            histories.setdefault(uid,[]).append(entry)
            if passed:
                accepted[uid]=dict(plan=plan,base=base,target=target,selection=slotrow,attempt=attempt);existing.append(plan['question'])
            C.dump(folder/'attempts.json',histories);C.dump(folder/'admission.json',accepted)
            if passed or runner.stop.is_set():break
        if runner.stop.is_set():break
    return accepted


def transfer_units(plans):
    units=[]
    for uid,entry in sorted(plans.items()):
        base=entry['base'];row=entry['selection'];pairs=[C.pair(r['source_id'],r['target_id']) for r in base['relations']]
        control=min(pairs,key=lambda p:C.hashed([C.SEED,uid,p]));pos={a['id']:a['pos'] for a in base['atoms']}
        order=random.Random(int(C.hashed([C.SEED,'transfer-order',uid]),16)).sample([a['id'] for a in base['atoms']],len(base['atoms']))
        for writer in row['writers']:
            sf=dict(row,family_id=uid,plan_id=uid,question=base['meta']['framing'],generator=writer,claim_order=order)
            units.append(dict(id=f'E9:{uid}:{writer}',arm='E9',row=sf,base=base,slot=entry['target'],control_pair=[pos[a] for a in control]))
    return units


def construction_manifest(alladmitted):
    inputs={};ladders=[]
    for arm,admitted in alladmitted.items():
        for uid,entry in sorted(admitted.items()):
            u=entry['unit'];row=u['row']
            for cell,it in entry['items'].items():
                vid=f'{arm}/{uid}/{cell}';v=I.view(it,row.get('claim_order'))
                v.update(experiment=arm,condition=cell,family_id=row['family_id'],question=row['question'],primary=row['primary'],domain=row['domain'],generator=row['generator'],tasks=['graph','rating'],repeats=[0],models=[m['key'] for m in C.design()['models']],target_slot=u['slot'])
                inputs[vid]=v
            groups=[('pair',['A','B'],'increase')] if arm=='E7' else [('rise',['A','B'],'increase'),('paraphrase',['B','C'],'invariant')] if arm=='E9' else [('near',['A-near','B-near'],'increase'),('far',['A-far','B-far'],'increase')]
            for condition,cells,declared in groups:
                ladders.append(dict(experiment=arm,condition=condition,family_id=row['family_id'],question=row['question'],primary=row['primary'],type='CONTROL' if declared=='invariant' else row['primary'],domain=row['domain'],generator=row['generator'],declared=declared,input_ids=[f'{arm}/{uid}/{cell}' for cell in cells]))
    return dict(created_utc=C.utc(),development=False,inputs=inputs,ladders=ladders)
