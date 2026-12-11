"""Question-cluster E7--E12 analysis, including offline E10a."""
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import math
import numpy as np
import locobench_712_common as C
import locobench_712_inputs as I

METHODS=('lcs','rating','weighted')


def bootstrap(questions,strata=None,draws=5000):
    keys=sorted(set(questions));index={q:j for j,q in enumerate(keys)}
    w=np.zeros((draws,len(keys)),dtype=np.int16);rng=np.random.default_rng(C.SEED)
    cells=defaultdict(list)
    for q in keys:cells[strata[q] if strata else 'all'].append(index[q])
    for cell,indices in sorted(cells.items()):
        indices=np.array(indices);samples=rng.integers(len(indices),size=(draws,len(indices)))
        w[:,indices]=np.asarray([np.bincount(x,minlength=len(indices)) for x in samples])
    return keys,index,w


def wilson(successes,n):
    if not n:return None
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-half,center+half]


def estimate(rows,scale=100,binary=False,stratified=True):
    # rows: question, value, primary, domain; one already-averaged value per family.
    if not rows:return dict(value=None,lo=None,hi=None,families=0,questions=0)
    qs=[r['question'] for r in rows];strata={r['question']:(r['primary'],r['domain']) for r in rows}
    keys,idx,w=bootstrap(qs,strata if stratified else None);num=np.zeros(len(keys));den=num.copy()
    for r in rows:num[idx[r['question']]]+=r['value'];den[idx[r['question']]]+=1
    vals=scale*(w@num)/(w@den);point=scale*num.sum()/den.sum()
    result=dict(value=float(point),lo=float(np.quantile(vals,.025)) if len(keys)>1 else None,
                hi=float(np.quantile(vals,.975)) if len(keys)>1 else None,families=len(rows),questions=len(keys),
                singleton_cells=[str(c) for c,n in Counter(strata.values()).items() if n==1])
    if stratified and result['singleton_cells']:result['ordinary_bootstrap_sensitivity']=estimate(rows,scale,binary,False)
    if binary and all(r['value'] in (0,1) for r in rows) and num.sum() in (0,den.sum()):
        result['degenerate_bootstrap']=True;result['wilson_95']=[scale*x for x in wilson(num.sum(),den.sum())]
    return result


def outcomes(values,declared):
    pairs=list(combinations(range(len(values)),2));labels=[C.outcome(values[a],values[b]) for a,b in pairs]
    target='rise' if declared=='increase' else 'tie'
    return dict(joint=float(all(x==target for x in labels)),rise=labels.count('rise')/len(labels),
                fall=labels.count('fall')/len(labels),kept=labels.count('tie')/len(labels),
                mean_gap=float(np.mean([values[b]-values[a] for a,b in pairs])),values=values,
                deltas=[values[b]-values[a] for a,b in pairs])


def repeat_diagnostic(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);assert len(a)==len(b)>=2
    d=float(np.abs(a[:,None]-b[None,:]).mean())
    pairs=list(combinations(range(len(a)),2))
    baseline=float(np.mean([abs(a[r]-a[t]) for r,t in pairs]+[abs(b[r]-b[t]) for r,t in pairs]))
    return dict(cross_text=d,same_text=baseline,excess=d-baseline)


def sign_test(rows):
    sums=defaultdict(float)
    for r in rows:sums[r['question']]+=r['value']
    x=np.asarray([sums[q] for q in sorted(sums) if abs(sums[q])>1e-15]);target=abs(x.sum())
    if not len(x):return 1.
    if len(x)<=20:
        values=np.array(list(product((-1,1),repeat=len(x))),dtype=np.int8)@x
        return float(np.mean(np.abs(values)>=target-1e-12))
    rng=np.random.default_rng(C.SEED);extreme=0
    for _ in range(100):
        val=(rng.integers(2,size=(1000,len(x)))*2-1)@x;extreme+=int((np.abs(val)>=target-1e-12).sum())
    return (extreme+1)/100001


def view_test(values):
    a=np.asarray(values,float);n=len(a)
    if not n:return None
    effects=(a.sum(axis=1)[:,None]-3*a)/2;target=abs(effects[:,0].sum());rng=np.random.default_rng(C.SEED)
    if 3**n<=1000000:
        choices=np.array(list(product(range(3),repeat=n)));v=effects[np.arange(n),choices].sum(axis=1)
        return float(np.mean(np.abs(v)>=target-1e-12))
    extreme=0
    for _ in range(100):
        choices=rng.integers(3,size=(1000,n));v=effects[np.arange(n),choices].sum(axis=1);extreme+=int((np.abs(v)>=target-1e-12).sum())
    return (extreme+1)/100001


def holm(ps):
    out={};last=0.
    for j,k in enumerate(sorted(ps,key=ps.get)):
        last=max(last,min(1.,(len(ps)-j)*ps[k]));out[k]=last
    return out


def delta_distribution(records,boot):
    keys,index,w=boot;values=np.array([r['delta'] for r in records]);qidx=np.array([index[r['question']] for r in records])
    weights=np.array([r.get('weight',1.) for r in records]);order=np.argsort(values,kind='stable');values=values[order];qidx=qidx[order];weights=weights[order]
    if not len(values):return {}
    result={'pairs':len(values),'questions':len(set(qidx)),'zero_mass':float(np.sum(weights[values==0])/weights.sum()),'quantiles':{}}
    bw=w[:,qidx]*weights;cum=np.cumsum(bw,axis=1);total=cum[:,-1];valid=total>0
    pointcum=np.cumsum(weights)
    for q in (.5,.9,.95):
        point=values[min(np.searchsorted(pointcum,q*pointcum[-1]),len(values)-1)]
        idx=np.argmax(cum[valid]>=q*total[valid,None],axis=1);vv=values[idx]
        result['quantiles'][str(q)]=dict(value=float(point),lo=float(np.quantile(vv,.025)),hi=float(np.quantile(vv,.975)))
    bz=(bw[:,values==0].sum(axis=1)/total)[valid]
    result['zero_mass_95']=[float(np.quantile(bz,.025)),float(np.quantile(bz,.975))]
    return result


def separation(inc,inv,boot):
    if not inc or not inv:return dict(value=None,lo=None,hi=None)
    _,idx,w=boot
    a=np.array([r['thresholded'] for r in inc]);b=np.abs([r['thresholded'] for r in inv]);order=np.argsort(b);b=b[order]
    ai=np.array([idx[r['question']] for r in inc]);bi=np.array([idx[inv[j]['question']] for j in order])
    wa=w[:,ai].astype(float);wb=w[:,bi].astype(float)
    below=np.searchsorted(b,a,'left');above=np.searchsorted(b,a,'right')
    cumulative=np.pad(np.cumsum(wb,axis=1),((0,0),(1,0)))
    numerator=((cumulative[:,below]+cumulative[:,above])*.5*wa).sum(axis=1)
    den=wa.sum(axis=1)*wb.sum(axis=1);values=numerator[den>0]/den[den>0]
    return dict(value=float(np.mean((below+above)/2/len(b))),lo=float(np.quantile(values,.025)),hi=float(np.quantile(values,.975)),increasing_pairs=len(a),invariant_pairs=len(b))


def offline():
    dest=C.OUT/'E10a';dest.mkdir(exist_ok=True)
    if (dest/'analysis.json').exists():return C.read(dest/'analysis.json')
    old=C.ROOT/'results/locobench_arr_next_package_20261210';agg=C.read(old/'aggregate_scores.json');manifest=C.read(old/'evaluation_manifest.json')
    ladders=[l for l in manifest['ladders'] if l['experiment']=='E6'];boot=bootstrap([l['question'] for l in ladders]);report={};observations=[]
    for model in [m['key'] for m in C.design()['models']]:
        for method in METHODS:
            for budget in (1,3,5):
                records=[];exact=[]
                for l in ladders:
                    if not all(method in agg.get(f'{model}/full/{i}/0/5',{}) for i in l['item_ids']):continue
                    values=[agg[f'{model}/full/{i}/0/{budget}'][method] for i in l['item_ids']]
                    for a,b in combinations(range(len(values)),2):
                        delta=values[b]-values[a];thresholded=0. if C.outcome(values[a],values[b])=='tie' else delta
                        row=dict(model=model,method=method,budget=budget,family_id=l['family_id'],question=l['question'],type=l['type'],declared=l['declared'],delta=delta,thresholded=thresholded,weight=1/3)
                        records.append(row);observations.append(row)
                    if l['declared']=='invariant':exact.append(dict(question=l['question'],value=outcomes(values,'invariant')['kept'],primary=l['type'],domain='all'))
                result={'distributions':{},'separation':{},'exact_kept':estimate(exact,stratified=False),
                        'exact_kept_by_type':{t:estimate([r for r in exact if r['primary']==t],stratified=False) for t in ('ORDER','CONTROL')}}
                for typ in ('INCREASE','ORDER','CONTROL'):
                    rr=[r for r in records if r['declared']=='increase'] if typ=='INCREASE' else [r for r in records if r['type']==typ]
                    if typ!='INCREASE':rr=[dict(r,delta=abs(r['delta'])) for r in rr]
                    result['distributions'][typ]=delta_distribution(rr,boot)
                inc=[r for r in records if r['declared']=='increase'];inv=[r for r in records if r['declared']=='invariant']
                for typ in ('POOLED','ORDER','CONTROL'):
                    result['separation'][typ]=separation(inc,inv if typ=='POOLED' else [r for r in inv if r['type']==typ],boot)
                # Equal-type sensitivity: draw paired subtype statistics together.
                for it in ('CHAIN','CONFLICT','SIGN'):
                    for vt in ('ORDER','CONTROL'):result['separation'][it+'/'+vt]=separation([r for r in inc if r['type']==it],[r for r in inv if r['type']==vt],boot)
                result['equal_type_separation']=float(np.mean([result['separation'][it+'/'+vt]['value'] for it in ('CHAIN','CONFLICT','SIGN') for vt in ('ORDER','CONTROL')]))
                report[f'{model}/{method}/{budget}']=result
    output=dict(created_utc=C.utc(),new_model_calls=0,bootstrap_draws=5000,seed=C.SEED,conditional_on_saved_calls=True,
                source_sha256={str(p.relative_to(C.ROOT)):C.sha(p) for p in (old/'aggregate_scores.json',old/'evaluation_manifest.json')},summaries=report)
    C.dump(dest/'analysis.json',output);C.dump(dest/'pair_changes.json',observations)
    print(C.utc(),'E10a offline analysis complete',len(report),'model/method/budget summaries',flush=True)
    return output


def aggregate_calls(manifest,rows):
    good={tuple(r['key']):r for r in rows if r.get('ok')};aggregates={};coverage=[]
    for vid,v in manifest['inputs'].items():
        for model in v['models']:
            for rep in v['repeats']:
                value={};counts={}
                for task in v['tasks']:
                    records=[good.get((task,model,vid,rep,s)) for s in range(5)]
                    counts[task]=sum(r is not None for r in records)
                    if counts[task]!=5:continue
                    if task=='rating':value['rating']=sum(r['value'] for r in records)/5
                    else:value.update(C.aggregate(v['canonical_item'],[I.remap(r['value'],v) for r in records]))
                aggregates[f'{model}|{vid}|{rep}']=value
                coverage.append(dict(model=model,input_id=vid,repeat=rep,experiment=v['experiment'],condition=v['condition'],successful_samples=counts))
    return aggregates,coverage


def summary_rows(observations):
    groups=defaultdict(list)
    for o in observations:
        tags=[o['type'],'ALL_INCREASE' if o['declared']=='increase' else 'ALL_INVARIANT',
              'domain='+o['domain'],'primary='+o['primary']]
        if o.get('generator'):tags.append('generator='+o['generator'])
        for tag in tags:groups[(o['experiment'],o['condition'],o['model'],o['method'],tag)].append(o)
    summaries={}
    for k,rr in groups.items():
        summaries['/'.join(k)]={metric:estimate([dict(o,value=o['result'][metric]) for o in rr],scale=1 if metric=='mean_gap' else 100,binary=metric=='joint') for metric in ('joint','rise','fall','kept','mean_gap')}
    return summaries


def repeat_results(manifest,agg):
    result={};records=[];selection={r['family_id']:r for r in C.selection()['selected_families']}
    for model in [m['key'] for m in C.design()['models']]:
        for method in METHODS:
            cache={}
            for l in manifest['ladders']:
                if l['experiment']!='E8' or l['condition']!='canonical' or not selection[l['family_id']]['E10_repeat']:continue
                vids=l['input_ids']
                if not all(method in agg.get(f'{model}|{vid}|{rep}',{}) for vid in vids for rep in range(5)):continue
                scores={vid:[agg[f'{model}|{vid}|{rep}'][method] for rep in range(5)] for vid in vids};cache.update(scores)
                rounds=[outcomes([scores[vid][r] for vid in vids],l['declared']) for r in range(5)]
                entry=dict(l,model=model,method=method,rounds=rounds)
                if l['declared']=='invariant':
                    pairs=[repeat_diagnostic(scores[a],scores[b]) for a,b in combinations(vids,2)]
                    entry['repeat_changes']={k:float(np.mean([p[k] for p in pairs])) for k in pairs[0]}
                    sensitivity=[repeat_diagnostic(scores[a][1:],scores[b][1:]) for a,b in combinations(vids,2)]
                    entry['excluding_repeat_0']={k:float(np.mean([p[k] for p in sensitivity])) for k in sensitivity[0]}
                entry['joint_agreement']=float(np.mean([a['joint']==b['joint'] for a,b in combinations(rounds,2)]))
                records.append(entry)
            for typ in ('CONTROL','ORDER'):
                rr=[r for r in records if r['model']==model and r['method']==method and r['type']==typ]
                out={'families':len(rr),'primary':typ=='CONTROL','diagnostic_only':True}
                for k in ('cross_text','same_text','excess'):
                    out[k]=estimate([dict(r,value=r['repeat_changes'][k]) for r in rr],scale=1)
                    out['excluding_repeat_0_'+k]=estimate([dict(r,value=r['excluding_repeat_0'][k]) for r in rr],scale=1)
                if rr:
                    rng=np.random.default_rng(C.SEED);vids=sorted({i for r in rr for i in r['input_ids']});ix={v:j for j,v in enumerate(vids)}
                    # Every response keeps its selected pair wherever it reappears.
                    pairs=np.array(list(combinations(range(5),2)));choices=pairs[rng.integers(10,size=(5000,len(vids)))];matrix=np.array([cache[v] for v in vids])
                    selected=matrix[np.arange(len(vids))[None,:,None],choices];unit=[]
                    for r in rr:
                        vals=[]
                        for a,b in combinations(r['input_ids'],2):
                            x=selected[:,ix[a],:];y=selected[:,ix[b],:]
                            d=np.abs(x[:,:,None]-y[:,None,:]).mean(axis=(1,2));base=(np.abs(x[:,0]-x[:,1])+np.abs(y[:,0]-y[:,1]))/2
                            vals.append(d-base)
                        unit.append(np.mean(vals,axis=0))
                    dist=np.mean(unit,axis=0);out['two_aggregate_run_sensitivity_range']=[float(np.quantile(dist,.025)),float(np.quantile(dist,.975))]
                result[f'{model}/{method}/{typ}']=out
    return result,records


def extraction(manifest,agg):
    selected={r['family_id']:r for r in C.selection()['selected_families']};source_items,_,states=C.source();records=[]
    for vid,v in manifest['inputs'].items():
        if 'graph' not in v['tasks']:continue
        it=v['canonical_item'];pos={a['pos']:a['id'] for a in it['atoms']}
        if v.get('target_slot'):slots=[v['target_slot']]
        elif v['primary']!='ORDER':
            row=selected[v['family_id']];art=states[v['family_id']]['artifacts'];rungs=[source_items[i] for i in row['primary_item_ids']]
            changed={s for item in rungs for s in item['expected']['assignment'] if len({x['expected']['assignment'].get(s) for x in rungs})>1}
            slots=[s for s in art['plan']['slots'] if s['id'] in changed]
        else:slots=[]
        target={C.pair(pos[s['source_pos']],pos[s['target_pos']]) for s in slots}
        g=defaultdict(set)
        for edge in C.gold(it):g[C.pair(edge['source'],edge['target'])].add(C.edgekey(edge))
        negative={C.pair(r['source_id'],r['target_id']) for r in it.get('non_relations',[])}|{C.pair(r['source_id'],r['target_id']) for r in it['relations'] if r['level1_coupling']=='none'}
        negative-=set(g)
        for model in v['models']:
            scores=agg.get(f'{model}|{vid}|0',{})
            if 'edges' not in scores:continue
            pred=defaultdict(set)
            for edge in scores['edges']:pred[C.pair(edge['source'],edge['target'])].add(C.edgekey(edge))
            row=dict(input_id=vid,experiment=v['experiment'],condition=v['condition'],family_id=v['family_id'],question=v['question'],model=model)
            for name,universe in [('target',target),('background',set(g)-target)]:
                positive=universe&set(g);neg=universe&negative
                row[name]=dict(positive=len(positive),exact=sum(g[p]==pred[p] for p in positive),negative=len(neg),false_positive=sum(bool(pred[p]) for p in neg))
            row['assessed_negatives']=dict(n=len(negative),false_positive=sum(bool(pred[p]) for p in negative));records.append(row)
    return records


def resources(rows):
    result={}
    for r in rows:
        key=r['model']+'/'+r['task'];v=result.setdefault(key,dict(attempts=0,successful=0,accounted_tokens=0,accounted_gateway_usd=0,seconds=0,errors={},truncations=0,reasoning_characters=0))
        v['attempts']+=1;v['successful']+=bool(r.get('ok'));v['accounted_tokens']+=r.get('accounted_tokens',0);v['accounted_gateway_usd']+=r.get('accounted_usd',0);v['seconds']+=r.get('seconds',0);v['truncations']+=r.get('finish')=='length';v['reasoning_characters']+=r.get('reasoning_characters',0)
        if r.get('error'):v['errors'][r['error']]=v['errors'].get(r['error'],0)+1
        for k in ('prompt_tokens','completion_tokens','total_tokens'):v[k]=v.get(k,0)+(r.get('usage') or {}).get(k,0)
    return result


def analyze(original,constructed,rows):
    manifest=dict(inputs={**original['inputs'],**constructed['inputs']},ladders=original['ladders']+constructed['ladders'])
    agg,coverage=aggregate_calls(manifest,rows);C.dump(C.OUT/'aggregate_scores.json',agg);C.dump(C.OUT/'coverage.json',coverage)
    observations=[]
    for l in manifest['ladders']:
        for model in [m['key'] for m in C.design()['models']]:
            for method in METHODS:
                values=[agg.get(f'{model}|{vid}|0',{}).get(method) for vid in l['input_ids']]
                if any(v is None for v in values):continue
                observations.append(dict(l,model=model,method=method,result=outcomes(values,l['declared'])))
    C.dump(C.OUT/'ladder_observations.json',observations)
    contrasts={};formal=defaultdict(dict);admission=C.read(C.OUT/'test_admission.json')
    def get(ex,condition,model,method,declared='increase'):
        return {(o['family_id'],o.get('generator','')):o for o in observations if o['experiment']==ex and o['condition']==condition and o['model']==model and o['method']==method and o['declared']==declared}
    def put(name,effect,eligible,pvalue=None,family=None):
        result=estimate(effect);result['eligible_families']=eligible;missing=eligible-len(effect)
        assert missing>=0
        result['missing_evaluation_bounds']=[100*(sum(r['value'] for r in effect)-missing)/eligible,100*(sum(r['value'] for r in effect)+missing)/eligible] if eligible else None
        result['unit_effects']=effect
        if pvalue is not None:result['p_raw']=pvalue;formal[family][name]=pvalue
        contrasts[name]=result
    for model in [m['key'] for m in C.design()['models']]:
        for method in METHODS:
            maps=[get('E8',c,model,method) for c in ('canonical','permutation_1','permutation_2')]
            common=sorted(set(maps[0])&set(maps[1])&set(maps[2]));vals=[[m[k]['result']['joint'] for m in maps] for k in common]
            effect=[dict(maps[0][k],value=(v[1]+v[2])/2-v[0]) for k,v in zip(common,vals)]
            put(f'E8/{model}/{method}',effect,36,view_test(vals) if method=='lcs' and vals else None,'E8')
            for j in (1,2):put(f'E8/permutation_{j}/{model}/{method}',[dict(maps[0][k],value=v[j]-v[0]) for k,v in zip(common,vals)],36)
            for ex,aa,bb in [('E11a','automatic','oracle'),('E11b','far','near')]:
                a,b=get(ex,aa,model,method),get(ex,bb,model,method);common=sorted(set(a)&set(b))
                effect=[dict(a[k],value=a[k]['result']['joint']-b[k]['result']['joint']) for k in common]
                eligible=(24-len(original['excluded_local'])) if ex=='E11a' else admission['E11b']['admitted']
                gate=ex=='E11a' or not admission['E11b'].get('feasibility_limited',True)
                put(f'{ex}/{model}/{method}',effect,eligible,sign_test(effect) if method=='lcs' and effect and gate else None,ex)
        # E9: both methods, both writers, and the complete A/B/C triple.
        maps=[get('E9',cond,model,method,decl) for method in ('lcs','rating') for cond,decl in [('rise','increase'),('paraphrase','invariant')]]
        keys=set.intersection(*(set(m) for m in maps));plans=sorted({k[0] for k in keys if (k[0],'deepseek_off') in keys and (k[0],'glm') in keys})
        effect=[]
        for p in plans:
            diffs=[maps[0][(p,w)]['result']['rise']-maps[2][(p,w)]['result']['rise'] for w in ('deepseek_off','glm')]
            effect.append(dict(maps[0][(p,'deepseek_off')],value=float(np.mean(diffs))))
        eligible=len(admission['E9'].get('common_plans',[]) or [])
        gate=not admission['E9'].get('feasibility_limited',True)
        put(f'E9/{model}/lcs_minus_rating',effect,eligible,sign_test(effect) if effect and gate else None,'E9')
        maps=[get('E12',c,model,'rating') for c in ('baseline','structured','paraphrased')];common=sorted(set.intersection(*(set(m) for m in maps)))
        for j,name in ((1,'structured'),(2,'paraphrased')):
            effect=[dict(maps[0][k],value=maps[j][k]['result']['joint']-maps[0][k]['result']['joint']) for k in common]
            put(f'E12/{model}/{name}',effect,24,sign_test(effect) if effect else None,'E12')
        # Same-input LCS/rating comparisons, secondary unless specified for E9.
        for ex,condition in sorted({(o['experiment'],o['condition']) for o in observations}):
            a,b=get(ex,condition,model,'lcs'),get(ex,condition,model,'rating');common=sorted(set(a)&set(b))
            if not common:continue
            effect=[dict(a[k],value=a[k]['result']['joint']-b[k]['result']['joint']) for k in common]
            put(f'secondary/{ex}/{condition}/{model}/lcs_minus_rating',effect,len(set(a)|set(b)))
    # Missing formal tests retain their multiplicity slots without displaying fake estimates.
    for family in ('E8','E9','E11a','E11b','E12'):
        target=6 if family=='E12' else 3;ps=dict(formal[family])
        for n in range(target-len(ps)):ps[f'unassessed_{n}']=1.
        for key,value in holm(ps).items():
            if key in contrasts:contrasts[key]['p_holm']=value
    reps,rep_records=repeat_results(manifest,agg);C.dump(C.OUT/'repeat_observations.json',rep_records)
    extracted=extraction(manifest,agg);C.dump(C.OUT/'extraction_diagnostics.json',extracted)
    # Preserve every pairwise drift observation for magnitude/context plots.
    drift=[]
    for model in [m['key'] for m in C.design()['models']]:
        for vid,v in original['inputs'].items():
            if v['experiment']!='E8' or v['condition']=='canonical':continue
            canonical='E8/canonical/'+v['item']['id'];a=agg.get(f'{model}|{vid}|0',{});b=agg.get(f'{model}|{canonical}|0',{})
            for method in METHODS:
                if method in a and method in b:drift.append(dict(model=model,method=method,input_id=vid,question=v['question'],family_id=v['family_id'],condition=v['condition'],absolute_change=abs(a[method]-b[method])))
    C.dump(C.OUT/'claim_order_score_drift.json',drift)
    graph_drift=[]
    for l in manifest['ladders']:
        if l['declared']!='invariant':continue
        for model in [m['key'] for m in C.design()['models']]:
            for a,b in combinations(l['input_ids'],2):
                aa=agg.get(f'{model}|{a}|0',{});bb=agg.get(f'{model}|{b}|0',{})
                if 'edges' not in aa or 'edges' not in bb:continue
                ga={C.edgekey(e) for e in aa['edges']};gb={C.edgekey(e) for e in bb['edges']}
                graph_drift.append(dict(experiment=l['experiment'],condition=l['condition'],family_id=l['family_id'],generator=l.get('generator'),model=model,a=a,b=b,edge_symmetric_difference=len(ga^gb),edge_union=len(ga|gb),same_graph=ga==gb))
    for vid,v in manifest['inputs'].items():
        if v['experiment']=='E8' and v['condition']!='canonical':reference='E8/canonical/'+v['item']['id']
        elif v['experiment']=='E11b' and v['condition'].endswith('-far'):reference=vid[:-3]+'near'
        else:continue
        for model in v['models']:
            aa=agg.get(f'{model}|{vid}|0',{});bb=agg.get(f'{model}|{reference}|0',{})
            if 'edges' not in aa or 'edges' not in bb:continue
            ga={C.edgekey(e) for e in aa['edges']};gb={C.edgekey(e) for e in bb['edges']}
            graph_drift.append(dict(experiment=v['experiment'],condition=v['condition'],family_id=v['family_id'],model=model,a=vid,b=reference,edge_symmetric_difference=len(ga^gb),edge_union=len(ga|gb),same_graph=ga==gb,score_changes={m:aa[m]-bb[m] for m in METHODS if m in aa and m in bb}))
    C.dump(C.OUT/'invariant_graph_drift.json',graph_drift)
    planned={tuple(j['key']) for m in (original,constructed) for j in I.jobs_for(m)}
    good={tuple(r['key']) for r in rows if r.get('ok')};missing=planned-good
    result=dict(created_utc=C.utc(),scope='Full E7--E12; conditional on admission and recorded calls; human study pending',
                coverage=dict(planned_test_keys=len(planned),successful_test_keys=len(planned&good),missing_keys=[list(k) for k in sorted(missing)]),
                admission=admission,local_admission=C.read(C.OUT/'local_view_admission.json'),summaries=summary_rows(observations),
                contrasts=contrasts,repeats=reps,resources=resources(rows),source_sha256={str(p.relative_to(C.ROOT)):C.sha(p) for p in (C.OUT/'calls.jsonl',C.OUT/'original_manifest.json',C.OUT/'constructed_manifest.json')})
    C.dump(C.OUT/'analysis.json',result);write_report(result);plots(result)
    return result


def write_report(result):
    def fmt(x):return 'unavailable' if x.get('value') is None else f"{x['value']:.1f} [{x['lo']:.1f}, {x['hi']:.1f}]" if x.get('lo') is not None else f"{x['value']:.1f}"
    names={'gpt6':'GPT-6','gptoss':'gpt-oss','muse_none':'Muse'}
    lines=['# E7–E12 experiment report','',f"Updated: {result['created_utc']}",'',
        f"Completed test keys: {result['coverage']['successful_test_keys']:,}/{result['coverage']['planned_test_keys']:,}. Construction failures and missing evaluation are reported separately. Human study: pending.",'',
        '## Admission','', '| Arm | Admitted test units | Interpretation |','|---|---:|---|']
    for ex,r in result['admission'].items():lines.append(f"| {ex} | {r['admitted']} | {r.get('status','feasibility-limited' if r.get('feasibility_limited') else 'gate passed')} |")
    lines +=[f"| E11a | {result['local_admission']['eligible_families']}/24 families | Fixed automatic/oracle budget |",'',
        '## E7 semantic-pair sensitivity','', '| Model | LCS pair rise (%) | Rating pair rise (%) |','|---|---:|---:|']
    for model,name in names.items():
        lines.append('| '+name+' | '+' | '.join(fmt(result['summaries'].get(f'E7/pair/{model}/{method}/ALL_INCREASE',{}).get('rise',{})) for method in ('lcs','rating'))+' |')
    lines +=['',
        '## Primary paired effects','', 'Percentage-point differences with pointwise 95% question-cluster intervals. LCS is primary. These are diagnostic panels, not equivalence trials.','',
        '| Contrast | GPT-6 | gpt-oss | Muse |','|---|---:|---:|---:|']
    for ex,label,suffix in [('E8','Permuted minus canonical LCS joint pass','lcs'),('E9','Transfer LCS minus rating rise','lcs_minus_rating'),('E11a','Automatic minus oracle LCS joint pass','lcs'),('E11b','Far minus near LCS pair rise','lcs'),('E12','Structured minus baseline rating joint pass','structured'),('E12','Paraphrased minus baseline rating joint pass','paraphrased')]:
        lines.append('| '+label+' | '+' | '.join(fmt(result['contrasts'].get(f'{ex}/{model}/{suffix}',{})) for model in names)+' |')
    lines+=['','## Repeat variability','', 'CONTROL compares cross-text absolute movement with same-text repeat movement. Five independent five-call aggregates are used; the 25 cross comparisons are not independent observations. Values below use each method’s raw score scale.','',
            '| Model | LCS excess movement | Rating excess movement (0–100) |','|---|---:|---:|']
    for model,name in names.items():
        cells=[]
        for method in ('lcs','rating'):
            v=result['repeats'].get(f'{model}/{method}/CONTROL',{}).get('excess',{});cells.append('unavailable' if v.get('value') is None else f"{v['value']:.5f} [{v['lo']:.5f}, {v['hi']:.5f}]")
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines+=['','## Files and limits','',
            '- `analysis.json`: all model/method/type/domain estimates, primary contrasts, Holm tests, missingness bounds and resources.',
            '- `E10a/analysis.json` and `E10a/pair_changes.json`: offline distributions and separation at 1/3/5 calls.',
            '- `aggregate_scores.json`, `ladder_observations.json`, `repeat_observations.json`, `coverage.json`: complete underlying observations.',
            '- Construction attempts and committee readings are in `data/locobench-arr-controls-v3/`.',
            '- `extraction_diagnostics.json` separates target/background recovery and assessed negatives; labels are model-derived.',
            '- Existing-family panels are released-data diagnostics. E9 tests new plans realized by two writers; writers are not independent question samples.',
            '- Intervals condition on saved calls and admission. Degenerate/singleton intervals and run sensitivity are labeled in JSON. Small or null differences do not establish equivalence.',
            '- Dollar totals cover accounted gateway usage only. Unknown CB/RITS pricing is not zero. No paper or human-study file is revised by collection.']
    (C.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


def plots(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['GPT-6','gpt-oss','Muse'];keys=['gpt6','gptoss','muse_none'];colors=['#c9def2','#f4d8b5','#d6e8cf']
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,(ex,title,suffix) in zip(axs.flat,[('E8','Claim order: permuted − canonical','lcs'),('E11a','Localization: automatic − oracle','lcs'),('E12','Structured − baseline rating','structured'),('E12','Paraphrased − baseline rating','paraphrased')]):
        for j,(model,name,color) in enumerate(zip(keys,names,colors)):
            r=result['contrasts'].get(f'{ex}/{model}/{suffix}',{})
            if r.get('value') is None:continue
            v=r['value'];ax.barh(j,v,color=color,edgecolor='#555555',label=name)
            if r.get('lo') is not None:ax.errorbar(v,j,xerr=[[max(0,v-r['lo'])],[max(0,r['hi']-v)]],fmt='none',ecolor='#202020',capsize=4)
        ax.axvline(0,color='#777777',linewidth=.8);ax.set(title=title,yticks=range(3),yticklabels=names,xlabel='Difference (percentage points)');ax.legend(fontsize=8)
    fig.savefig(C.OUT/'paired_effects.pdf');plt.close(fig)
    data=C.read(C.OUT/'E10a/pair_changes.json');fig,axs=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for col,(model,name) in enumerate(zip(keys,names)):
        for row,method in enumerate(('lcs','rating')):
            ax=axs[row,col]
            for typ,color in zip(('INCREASE','ORDER','CONTROL'),('#407ba7','#bd803e','#4e8556')):
                values=[r['delta'] if typ=='INCREASE' else abs(r['delta']) for r in data if r['model']==model and r['method']==method and r['budget']==5 and (r['declared']=='increase' if typ=='INCREASE' else r['type']==typ)]
                if method=='rating':values=[x/100 for x in values]
                values=np.sort(values)
                if len(values):ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',color=color,label=typ.title())
            ax.set(title=f'{name}: {"LCS" if method=="lcs" else "rating / 100"}',xlabel='Signed improving / absolute invariant change',ylabel='Cumulative fraction');ax.legend(fontsize=8)
    fig.savefig(C.OUT/'E10a/score_change_cdfs.pdf');plt.close(fig)
