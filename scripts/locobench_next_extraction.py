"""X1: offline, assessed-universe extraction diagnostics. Never creates an API client."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import locobench_next_common as C
import locobench_reference as REF

DEST=C.OUT/'extraction'


def edited_pairs(items, ladder, artifacts):
    if ladder['type']=='ORDER':return set()
    assignments=[items[i]['expected']['assignment'] for i in ladder['item_ids']]
    changed={s for a in assignments for s in a if len({x.get(s) for x in assignments})>1}
    pos={a['pos']:a['id'] for a in items[ladder['item_ids'][0]]['atoms']}
    return {C.pair(pos[s['source_pos']],pos[s['target_pos']]) for s in artifacts['plan']['slots'] if s['id'] in changed}


def annotations(item,artifacts):
    pos={a['pos']:a['id'] for a in item['atoms']};positive=defaultdict(list);negative=defaultdict(set)
    for r in C.gold(item):positive[C.pair(r['source'],r['target'])].append(r)
    for r in item.get('non_relations',[]):negative[C.pair(r['source_id'],r['target_id'])].add('declared_non_relation')
    for r in item['relations']:
        if r['level1_coupling']=='none':negative[C.pair(r['source_id'],r['target_id'])].add('discourse_only')
    for s in artifacts['plan']['slots']:
        kind=item['expected']['assignment'].get(s['id'])
        if kind in C.slot_links(s) and C.slot_links(s)[kind] is None:
            negative[C.pair(pos[s['source_pos']],pos[s['target_pos']])].add('unlinked_slot')
    # Release corrections override the old plan. A documented dropped/unlinked edge
    # is explicit negative evidence; no absent, unreviewed pair is made negative.
    for x in artifacts.get('gold_corrections',[]):
        if x.get('action')=='dropped' and x.get('reading') in ('unlinked','contrast_only','precedes','succeeds'):
            p=C.pair(*(pos[z] for z in x['pair']))
            if p not in positive:negative[p].add('committee_corrected_unlinked')
    quarantine={p for p in positive if p in negative or len({C.edgekey(r) for r in positive[p]})!=1}
    return {p:r for p,r in positive.items() if p not in quarantine},{p:sorted(v) for p,v in negative.items() if p not in quarantine},quarantine


def group(rels):
    d=defaultdict(list)
    for r in rels:d[C.pair(r['source'],r['target'])].append(r)
    return d


def category(g,p):
    if not p:return 'missed'
    if len(p)!=1:return 'ambiguous'
    if C.edgekey(g[0])==C.edgekey(p[0]):return 'exact'
    if g[0]['type']==p[0]['type']:return 'wrong_direction'
    return 'wrong_coupling'


def hybrid(rels,pos,neg,repair):
    assessed=set(pos)|set(neg);repair=set(repair)&assessed
    return [r for r in rels if C.pair(r['source'],r['target']) not in repair]+[r for p in sorted(repair) for r in pos.get(p,[])]


def drift(a,b,stable):
    ga,gb=group(a),group(b);changes=0;adds=0;drops=0;flips=0;weights=[]
    for p in stable:
        ea={C.edgekey(r):r['probability'] for r in ga[p]};eb={C.edgekey(r):r['probability'] for r in gb[p]}
        changes+=set(ea)!=set(eb);adds+=bool(eb) and not ea;drops+=bool(ea) and not eb
        flips+=bool(ea) and bool(eb) and set(ea)!=set(eb)
        weights.extend(abs(ea[k]-eb[k]) for k in ea.keys()&eb.keys())
    return dict(structure_changes=changes,assessed_pairs=len(stable),additions=adds,drops=drops,type_direction_flips=flips,
                weight_abs_sum=sum(weights),matched_weights=len(weights))


def load_inputs():
    items,families,state=C.source();ext=C.read(C.ROOT/'data/locobench-arr-controls-v1/manifest.json')
    items.update(ext['items']);inputs=[];snapshot={};invalid=[]
    for arm in ('graph_gpt6','graph_gptoss','graph_llama','pair_gptoss','pair_llama'):
        root=C.ROOT/'results/arr2027_slot3_test/arms'/arm/'records'
        for path in sorted(root.glob('*.json')):
            snapshot[str(path.relative_to(C.ROOT))]=C.sha(path);r=C.read(path)
            if r.get('error') or r.get('call_error_rate',0) or (arm.startswith('graph') and r.get('graph_samples')!=5):
                invalid.append(dict(arm=arm,item_id=r.get('item_id'),reason='error_or_incomplete'));continue
            # Historical records' `lcs` field contains older marginal metrics.
            # The current paper rebuilds odds-evidence LCS with this reference routine.
            inputs.append(dict(population='historical_full_release',model=arm,repeat=0,item_id=r['item_id'],relations=r['relations'],saved_lcs=REF.lcs_item(items[r['item_id']],r['relations'])['lcs']))
    old=C.ROOT/'results/locobench_arr_experiments_20261209'
    for p in [old/'aggregate_graphs.json',old/'aggregate_scores.json',old/'panel.json',old/'analysis.json',C.ROOT/'data/locobench-arr-controls-v1/manifest.json']:
        snapshot[str(p.relative_to(C.ROOT))]=C.sha(p)
    scores=C.read(old/'aggregate_scores.json')
    for key,rels in C.read(old/'aggregate_graphs.json').items():
        model,iid,rep=key.split('/');rep=int(rep)
        inputs.append(dict(population='fresh_core' if iid.startswith('locobench-slot3-test') else 'fresh_extension',model=model,repeat=rep,item_id=iid,relations=rels,
                           saved_lcs=scores[f'{model}/lcs/{rep}'][iid],saved_weighted=scores[f'{model}/weighted/{rep}'][iid]))
    return items,families,state,ext,inputs,snapshot,invalid


def main():
    C.prepare();DEST.mkdir(parents=True,exist_ok=True)
    items,families,state,ext,inputs,snapshot,invalid=load_inputs();familymap={f['family_id']:f for f in families}
    fedit={};ann={};q={};types={}
    for iid,it in items.items():
        fid=it['expected']['family_id'];a=state[fid]['artifacts'];ann[iid]=annotations(it,a);q[iid]=it['meta']['framing'];types[iid]=familymap[fid]['primary']
        relevant=[l for l in familymap[fid]['ladders'] if iid in l['item_ids']]
        if not relevant:relevant=[l for l in familymap[fid]['ladders'] if l['type']==familymap[fid]['primary']]
        # Shared rungs count once; their response-level edited stratum is the union
        # of declared passages. Contrasts below retain ladder-specific definitions.
        fedit[iid]=set().union(*(edited_pairs(items,l,a) for l in relevant))
    boot=C.Bootstrap(q.values());stats=defaultdict(list);records={};examples={};max_error=0.;quarantined=[]
    pairpath=DEST/'pairs.jsonl';pairout=pairpath.open('w')
    for index,r in enumerate(inputs):
        iid=r['item_id'];it=items[iid];pos,neg,quarantine=ann[iid];g=group(r['relations']);edited=fedit[iid];assessed=set(pos)|set(neg)
        known_ids={a['id'] for a in it['atoms']}
        assert all(e['source'] in known_ids and e['target'] in known_ids and e['source']!=e['target'] and e['type'] in C.VIOLATED and 0<=e['probability']<1 for e in r['relations'])
        assert not set(pos)&set(neg)
        observed=C.score(it,r['relations']);err=abs(observed['lcs']-r['saved_lcs']);max_error=max(max_error,err)
        assert err<1e-8,(iid,r['model'],observed['lcs'],r['saved_lcs'])
        if 'saved_weighted' in r:assert abs(observed['weighted']-r['saved_weighted'])<1e-8
        values={'observed':observed}
        for label,repair in [('edited',edited),('background',assessed-edited),('both',assessed)]:values[label]=C.score(it,hybrid(r['relations'],pos,neg,repair))
        wrels=[]
        for e in r['relations']:
            p=C.pair(e['source'],e['target']);e=dict(e)
            if p in pos and category(pos[p],g[p])=='exact':e['probability']=pos[p][0]['probability']
            wrels.append(e)
        values['weight_only']=C.score(it,wrels)
        cats={p:category(gg,g[p]) for p,gg in pos.items()}
        unassessed=set(g)-assessed-quarantine
        rec={**r,'scores':values,'edited_exact':all(cats.get(p)=='exact' if p in pos else not g[p] for p in edited&assessed),
             'unassessed_additions':len(unassessed),'categories':dict(Counter(cats.values()))}
        key=(r['population'],r['model'],r['repeat'],iid);assert key not in records;records[key]=rec
        # Response-level rows; repeats are averaged before family-balanced summaries.
        for stratum,universe in [('all',assessed),('edited',assessed&edited),('background',assessed-edited)]:
            pp=set(pos)&universe;nn=set(neg)&universe;counts=Counter(cats[p] for p in pp)
            stats[(r['population'],r['model'],types[iid],stratum)].append(dict(question=q[iid],family=it['expected']['family_id'],item=iid,repeat=r['repeat'],
                tp=sum(bool(g[p]) for p in pp),fp=sum(bool(g[p]) for p in nn),fn=sum(not g[p] for p in pp),positive=len(pp),negative=len(nn),
                unassessed=len(unassessed),possible_unassessed=len(known_ids)*(len(known_ids)-1)//2-len(assessed)-len(quarantine),**{k:counts[k] for k in ('missed','wrong_coupling','wrong_direction','ambiguous','exact')},
                **{label+suffix:sum((bool(g[p]) if suffix=='_fp' else 1) for p in nn if label in neg[p]) for label in ('unlinked_slot','declared_non_relation','discourse_only','committee_corrected_unlinked') for suffix in ('_fp','_n')}))
        for p in sorted(assessed|set(g)|quarantine):
            label=cats[p] if p in pos else 'negative_fp' if p in neg and g[p] else 'negative_correct' if p in neg else 'quarantined' if p in quarantine else 'unassessed_addition'
            row={k:r[k] for k in ('population','model','repeat','item_id')};row.update(pair=list(p),edited=p in edited,category=label,gold=pos.get(p,[]),negative_sources=neg.get(p,[]),predicted=g[p],provenance=[e.get('provenance') for e in it['relations'] if C.pair(e['source_id'],e['target_id'])==p])
            pairout.write(json.dumps(row)+'\n')
            if p in quarantine:quarantined.append(row)
            if label not in ('negative_correct','unassessed_addition','quarantined'):
                h=hashlib.sha256(f'{C.SEED}:extraction-example:{r["population"]}:{iid}:{",".join(p)}'.encode()).hexdigest()
                ek=(r['population'],label)
                if ek not in examples or h<examples[ek]['selection_hash']:
                    examples[ek]=dict(**row,selection_hash=h,response=it['response'],claims=[a for a in it['atoms'] if a['id'] in p],scores=values)
        if index%1000==0:print('X1 scored',index,'/',len(inputs),flush=True)
    pairout.close()
    # Collapse repeats per response, then responses per family, for balanced rates.
    def summarize(rows):
        metrics={'existence_precision':('tp',lambda r:r['tp']+r['fp']), 'existence_recall':('tp',lambda r:r['tp']+r['fn']),
                 'existence_f1':(lambda r:2*r['tp'],lambda r:2*r['tp']+r['fp']+r['fn']), 'negative_fp':('fp','negative'),
                 **{k:(k,'positive') for k in ('exact','missed','wrong_coupling','wrong_direction','ambiguous')}}
        metrics.update({label+'_fp_rate':(label+'_fp',label+'_n') for label in ('unlinked_slot','declared_non_relation','discourse_only','committee_corrected_unlinked')})
        response=defaultdict(list)
        for r in rows:response[r['item']].append(r)
        collapsed=[]
        for rr in response.values():
            collapsed.append({**rr[0],**{k:sum(x[k] for x in rr)/len(rr) for k in rr[0] if k not in ('question','family','item','repeat')}})
        out={'responses':len(response),'families':len({r['family'] for r in rows}),'raw_aggregates':len(rows)}
        for name,(a,b) in metrics.items():
            fn=lambda r,k:k(r) if callable(k) else r[k]
            triples=[(r['question'],fn(r,a),fn(r,b)) for r in collapsed]
            out[name]=boot.estimate(triples)
            ff=defaultdict(list)
            for r in collapsed:
                if fn(r,b):ff[r['family']].append((r['question'],fn(r,a)/fn(r,b)))
            out[name+'_family_balanced']=boot.estimate([(rr[0][0],sum(x[1] for x in rr)/len(rr),1) for rr in ff.values()])
        out['counts']={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','positive','negative','unassessed','possible_unassessed')}
        return out
    # Overall plus primary-type strata.
    for key,rows in list(stats.items()):stats[(key[0],key[1],'ALL',key[3])].extend(rows)
    summary={'/'.join(k):summarize(v) for k,v in stats.items() if v}
    contrasts=[];ladders=[]
    configs=sorted({k[:3] for k in records})
    for pop,model,rep in configs:
        for f in families:
            for l in f['ladders']:
                ids=l['item_ids'];rr=[records.get((pop,model,rep,i)) for i in ids]
                if not all(rr):continue
                ed=edited_pairs(items,l,state[f['family_id']]['artifacts'])
                # Shared primary/control rungs require ladder-specific edited repairs.
                ss=[]
                for iid,r in zip(ids,rr):
                    p,n,_=ann[iid];ass=set(p)|set(n);vv={'observed':r['scores']['observed'],'both':r['scores']['both'],'weight_only':r['scores']['weight_only']}
                    for name,repair in [('edited',ed),('background',ass-ed)]:vv[name]=C.score(items[iid],hybrid(r['relations'],p,n,repair))
                    ss.append(vv)
                target='rise' if l['declared']=='increase' else 'tie';base=dict(population=pop,model=model,repeat=rep,family_id=f['family_id'],type=l['type'],question=q[ids[0]],ladder_id=l['ladder_id'])
                flags=[]
                for i,j in combinations(range(len(ids)),2):
                    pa,na,_=ann[ids[i]];pb,nb,_=ann[ids[j]]
                    anomalies=[list(p) for p in (set(pa)|set(na)|set(pb)|set(nb))-ed if {C.edgekey(e) for e in pa.get(p,[])}!={C.edgekey(e) for e in pb.get(p,[])}]
                    stable={p for p in (set(pa)|set(na))&(set(pb)|set(nb))-ed if {C.edgekey(e) for e in pa.get(p,[])}=={C.edgekey(e) for e in pb.get(p,[])}}
                    dd=drift(rr[i]['relations'],rr[j]['relations'],stable)
                    outcomes={name:{score:C.outcome(ss[i][name][score],ss[j][name][score]) for score in ('lcs','weighted')} for name in ss[i]}
                    changed_unknown=set(group(rr[i]['relations']))-(set(pa)|set(na));other_unknown=set(group(rr[j]['relations']))-(set(pb)|set(nb))
                    row={**base,'a':ids[i],'b':ids[j],'declared':l['declared'],**dd,'specification_anomaly_pairs':anomalies,'unassessed_set_changed':changed_unknown!=other_unknown,'outcomes':outcomes,
                         'score_change':{s:ss[j]['observed'][s]-ss[i]['observed'][s] for s in ('lcs','weighted')}}
                    contrasts.append(row);flags.append(row)
                edit_correct=True
                for iid,r in zip(ids,rr):
                    p,n,_=ann[iid];gg=group(r['relations'])
                    edit_correct &= all(category(p[e],gg[e])=='exact' if e in p else not gg[e] for e in ed&(set(p)|set(n)))
                passes={name:{s:all(x['outcomes'][name][s]==target for x in flags) for s in ('lcs','weighted')} for name in ss[0]}
                ladders.append({**base,'passes':passes,'edited_exact':edit_correct,'background_drift':any(x['structure_changes'] for x in flags),'weight_drift':any(x['weight_abs_sum']>1e-10 for x in flags),'unassessed_drift':any(x['unassessed_set_changed'] for x in flags)})
    # Identical-text stochastic graph drift: average repeat comparisons within item.
    repeat_rows=[]
    for model in sorted({k[1] for k in records if k[0]=='fresh_core'}):
        for iid in sorted(items):
            rr=[records.get(('fresh_core',model,r,iid)) for r in range(3)];p,n,_=ann[iid];ds=[]
            for i,j in C.PAIRS:
                if rr[i] and rr[j]:ds.append(drift(rr[i]['relations'],rr[j]['relations'],set(p)|set(n)))
            if ds:repeat_rows.append(dict(model=model,item_id=iid,question=q[iid],pairs=len(ds),**{k:sum(d[k] for d in ds)/len(ds) for k in ds[0]}))
    repair_summary={};drift_summary={}
    for config in sorted({(x['population'],x['model'],x['type']) for x in ladders}):
        rows=[x for x in ladders if (x['population'],x['model'],x['type'])==config];label='/'.join(config);repair_summary[label]={}
        for method in ('lcs','weighted'):
            result={};byfam=defaultdict(list)
            for x in rows:byfam[x['family_id']].append(x)
            for repair in ('observed','edited','background','both','weight_only'):
                result[repair]={}
                for measure,fn in [('pass',lambda x:float(x['passes'][repair][method])),('delta',lambda x:float(x['passes'][repair][method])-float(x['passes']['observed'][method])),('rescue',lambda x:float(x['passes'][repair][method] and not x['passes']['observed'][method])),('new_failure',lambda x:float(x['passes']['observed'][method] and not x['passes'][repair][method]))]:
                    result[repair][measure]=boot.estimate([(v[0]['question'],sum(fn(x) for x in v)/len(v),1) for v in byfam.values()])
            repair_summary[label][method]=result
        repair_summary[label]['overlapping_diagnostic_counts']={str(k):n for k,n in Counter((x['passes']['observed']['lcs'],x['edited_exact'],x['background_drift'],x['weight_drift'],x['unassessed_drift']) for x in rows).items()}
        repair_summary[label]['diagnostic_count_columns']=['observed_pass','edited_exact','background_drift','weight_drift','unassessed_drift']
        cc=[x for x in contrasts if (x['population'],x['model'],x['type'])==config]
        drift_summary[label]={name:boot.estimate([(x['question'],x[a],x[b]) for x in cc],scale=scale) for name,a,b,scale in [('structure','structure_changes','assessed_pairs',100),('weights','weight_abs_sum','matched_weights',1)]}
    for model in sorted({x['model'] for x in repeat_rows}):
        rows=[x for x in repeat_rows if x['model']==model]
        drift_summary['fresh_same_text/'+model]={name:boot.estimate([(x['question'],x[a],x[b]) for x in rows],scale=scale) for name,a,b,scale in [('structure','structure_changes','assessed_pairs',100),('weights','weight_abs_sum','matched_weights',1)]}
    # Extension contrasts retain original/rewritten populations explicitly.
    extension=[]
    for model in sorted({k[1] for k in records if k[0]=='fresh_extension'}):
        for ct in ext['contrasts']:
            a,b=ct['a'],ct['b'];ra=records.get(('fresh_extension' if a.startswith('arr-') else 'fresh_core',model,0,a));rb=records.get(('fresh_extension' if b.startswith('arr-') else 'fresh_core',model,0,b))
            if not ra or not rb:continue
            pa,na,_=ann[a];pb,nb,_=ann[b];stable={p for p in (set(pa)|set(na))&(set(pb)|set(nb)) if {C.edgekey(e) for e in pa.get(p,[])}=={C.edgekey(e) for e in pb.get(p,[])}}
            extension.append(dict(model=model,**ct,**drift(ra['relations'],rb['relations'],stable)))
    for name,rows in [('contrasts',contrasts),('ladders',ladders),('same_text_repeats',repeat_rows),('extension_contrasts',extension)]:
        with (DEST/(name+'.jsonl')).open('w') as f:
            for r in rows:f.write(json.dumps(r)+'\n')
    # Deterministic non-improvement example, including newly caused failures when present.
    for x in contrasts:
        target='rise' if x['declared']=='increase' else 'tie'
        if x['outcomes']['both']['lcs']==target:continue
        label='oracle_new_failure' if x['outcomes']['observed']['lcs']==target else 'oracle_does_not_rescue'
        iid=x['a'];pairs=sorted(set(ann[iid][0])|set(ann[iid][1]))
        if not pairs:continue
        p=pairs[0];h=hashlib.sha256(f'{C.SEED}:extraction-example:{x["population"]}:{iid}:{",".join(p)}'.encode()).hexdigest();key=(x['population'],label)
        if key not in examples or h<examples[key]['selection_hash']:examples[key]=dict(**x,category=label,selection_hash=h,response_a=items[iid]['response'],response_b=items[x['b']]['response'])
    assert all(C.sha(C.ROOT/p)==h for p,h in snapshot.items()),'Historical extraction inputs changed during analysis'
    result=dict(created_utc=C.utc(),scope='Exploratory agreement with model-derived released annotations; not human accuracy.',snapshot=snapshot,invalid_records=invalid,
                aggregate_records=len(records),max_saved_lcs_error=max_error,quarantined_pair_observations=len(quarantined),summaries=summary,oracle=repair_summary,drift=drift_summary)
    C.dump(DEST/'analysis.json',result);C.dump(DEST/'examples.json',list(examples.values()));C.dump(DEST/'quarantine.json',quarantined)
    from locobench_next_extraction_plot import render
    render(DEST)
    lines=['# X1 extraction analysis','',f'{len(records):,} saved aggregate graphs; maximum saved-score discrepancy {max_error:.3g}.',
           f'{len(quarantined)} conflicting pair observations quarantined. Unknown pairs are unassessed, not false positives.',
           '', 'Agreement is with released model-derived annotations. Bootstrap intervals use 5,000 question-cluster draws; repeated outputs are averaged before family-balanced recovery summaries.',
           '', '| Historical single-response extractor | Edited exact recovery | Background exact recovery |', '|---|---:|---:|']
    for arm,name in [('graph_gpt6','GPT-6'),('graph_gptoss','gpt-oss'),('graph_llama','Llama 3.3')]:
        vals=[]
        for st in ('edited','background'):
            x=summary[f'historical_full_release/{arm}/ALL/{st}']['exact_family_balanced'];vals.append(f"{x['value']:.1f}% [{x['lo']:.1f}, {x['hi']:.1f}]")
        lines.append('| '+name+' | '+' | '.join(vals)+' |')
    lines+=['','Oracle changes replace both structure and weights on assessed pairs, retain unassessed factors, and can introduce failures. See analysis.json for paired rescues/new failures and separate historical, fresh-core and extension populations.',
            'The archived closed-world whole-graph F1 remains unchanged. No human-study information is used.']
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    C.protected_check();print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
