"""Prespecified paired analysis for fresh LoCoBench E4--E6 outputs."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import numpy as np
import locobench_next_common as C


class StratifiedBootstrap(C.Bootstrap):
    """Resample questions within observed type/domain cells, as specified for E4/E5."""
    def __init__(self, strata, draws=5000):
        self.keys=sorted(strata);self.index={q:i for i,q in enumerate(self.keys)}
        self.W=np.zeros((draws,len(self.keys)),dtype=np.int16)
        rng=np.random.default_rng(C.SEED)
        for cell in sorted(set(strata.values())):
            indices=np.array([self.index[q] for q in self.keys if strata[q]==cell])
            sampled=rng.integers(len(indices),size=(draws,len(indices)))
            self.W[:,indices]=np.asarray([np.bincount(x,minlength=len(indices)) for x in sampled])


def experiment_bootstraps(manifest, observations):
    ordinary=C.Bootstrap([x['question'] for x in manifest['ladders']])
    selected={r['family_id']:r for r in C.read(C.OUT/'selection.json')['selected_families']} if (C.OUT/'selection.json').exists() else {}
    result={'E6':ordinary}
    for ex in ('E4a','E4b','E5a','E5b'):
        strata={r['question']:(selected[r['family_id']]['primary'],selected[r['family_id']]['domain']) for r in observations if r['experiment']==ex}
        result[ex]=StratifiedBootstrap(strata)
    return result


def aggregates(manifest,rows):
    good={tuple(r['key']):r for r in rows if r.get('ok')};result={};coverage=[]
    for p,items in manifest['populations'].items():
        reps=[0,1] if p=='controls' else [0]
        for model in [x['key'] for x in C.design()['models']]:
            for iid,it in items.items():
                for rep in reps:
                    if rep==1 and iid not in manifest['repeat_items']:continue
                    for budget in (1,3,5):
                        key=f'{model}/{p}/{iid}/{rep}/{budget}'
                        samples={task:[good.get((task,model,p,iid,rep,s)) for s in range(budget)] for task in ('graph','rating')}
                        row={}
                        if all(samples['graph']):
                            try:row.update(C.aggregate(it,[x['value'] for x in samples['graph']]))
                            except (KeyError,TypeError,ValueError,AssertionError) as exc:row['graph_error']=str(exc)
                        if all(samples['rating']):row['rating']=sum(x['value'] for x in samples['rating'])/budget
                        if row:result[key]=row
                        if budget==5:coverage.append(dict(model=model,population=p,item_id=iid,repeat=rep,graph='lcs' in row,rating='rating' in row))
    return result,coverage


def get_values(agg,model,entry,rep,budget,method):
    kk=[f'{model}/{entry["population"]}/{i}/{rep}/{budget}' for i in entry['item_ids']]
    if any(method not in agg.get(k,{}) for k in kk):return None
    return [agg[k][method] for k in kk]


def ladder_result(values,declared):
    outcomes=[C.outcome(values[i],values[j]) for i,j in combinations(range(len(values)),2)];n=len(outcomes)
    desired='rise' if declared=='increase' else 'tie'
    return dict(joint=float(all(x==desired for x in outcomes)),rise=outcomes.count('rise')/n,fall=outcomes.count('fall')/n,tie=outcomes.count('tie')/n,
                kept=outcomes.count('tie')/n,mean_gap=float(np.mean([values[j]-values[i] for i,j in combinations(range(len(values)),2)])))


def holm(pvalues):
    ordered=sorted(pvalues,key=pvalues.get);adjusted={};last=0
    for j,k in enumerate(ordered):last=max(last,min(1,(len(ordered)-j)*pvalues[k]));adjusted[k]=last
    return adjusted


def attrition_details(rows):
    """Keep endpoint/output failures distinct from semantic rejection."""
    path=C.DATA/'test/attempts.json'
    if not path.exists():return {}
    attempts=C.read(path);details={}
    for uid,entries in attempts.items():
        history=[]
        for e in entries:
            generation=[r for r in rows if r.get('task')=='generate' and r.get('unit')==uid and r.get('unit_attempt')==e['attempt']]
            if not any(r.get('ok') for r in generation):reason='generation_request_or_output_unavailable'
            elif e.get('mechanical_errors'):reason='mechanical_or_format_rejection'
            elif e.get('admitted'):reason='admitted'
            else:
                failed=[vs for cell,vs in e.get('committee',{}).items() if not e.get('cell_pass',{}).get(cell)]
                # Two actual negative readings establish a semantic rejection;
                # a missing third vote cannot be described as a negative reading.
                reason='semantic_rejection' if any(sum(not v['pass_'] and 'missing' not in v['flags'] for v in vs)>=2 for vs in failed) else 'insufficient_validator_coverage'
            history.append(dict(attempt=e['attempt'],classification=reason))
        details[uid]=dict(kind=uid.rsplit(':',1)[-1],history=history,admitted=any(x['classification']=='admitted' for x in history))
    return details


def analyze():
    manifest=C.read(C.OUT/'evaluation_manifest.json');rows=C.lines(C.OUT/'calls.jsonl');agg,coverage=aggregates(manifest,rows)
    C.dump(C.OUT/'aggregate_scores.json',agg);C.dump(C.OUT/'coverage.json',coverage)
    observations=[]
    source_items,source_families,source_state=C.source();source_families={f['family_id']:f for f in source_families}
    from locobench_next_extraction import edited_pairs, group, category
    def recovery(e,model,budget):
        f=source_families[e['family_id']];ladder=next(l for l in f['ladders'] if l['type']==e['type']);art=source_state[e['family_id']]['artifacts'];targets=edited_pairs(source_items,ladder,art)
        if e['experiment'] in ('E4b','E5b') and targets:
            positions={a['pos']:a['id'] for a in source_items[ladder['item_ids'][0]]['atoms']}
            targets={next(C.pair(positions[s['source_pos']],positions[s['target_pos']]) for s in art['plan']['slots'] if C.pair(positions[s['source_pos']],positions[s['target_pos']]) in targets)}
        exact=positive=fp=negative=0
        for iid in e['item_ids']:
            it=manifest['populations'][e['population']][iid];gg=group(C.gold(it));pred=group(agg[f'{model}/{e["population"]}/{iid}/0/{budget}']['edges'])
            for pair in targets:
                if gg[pair]:positive+=1;exact+=category(gg[pair],pred[pair])=='exact'
                else:negative+=1;fp+=bool(pred[pair])
        return dict(exact=exact,positive=positive,false_positive=fp,negative=negative)
    for e in manifest['ladders']:
        for model in [x['key'] for x in C.design()['models']]:
            for budget in (1,3,5):
                values={m:get_values(agg,model,e,0,budget,m) for m in ('lcs','rating','weighted')}
                # Complete-case pairing across methods is fixed within each model/condition.
                if any(v is None for v in values.values()):continue
                observations.append(dict(**e,model=model,budget=budget,results={m:ladder_result(v,e['declared']) for m,v in values.items()},target_recovery=recovery(e,model,budget)))
    # Complete admission does not imply complete evaluator coverage. Keep paired
    # regimes on the same families and fixed-five-call cases on all prefix curves.
    keep=[]
    for r in observations:
        if r['experiment'] in ('E4a','E5b'):
            other=({'short':'long','long':'short'} if r['experiment']=='E4a' else {'near':'far','far':'near'})[r['condition']]
            if not any(x['experiment']==r['experiment'] and x['condition']==other and x['family_id']==r['family_id'] and x['model']==r['model'] and x['budget']==r['budget'] for x in observations):continue
        if r['experiment']=='E6' and r['budget']!=5:
            if not any(x['experiment']=='E6' and x['family_id']==r['family_id'] and x['type']==r['type'] and x['model']==r['model'] and x['budget']==5 for x in observations):continue
        keep.append(r)
    observations=keep
    combined=[]
    for r in observations:
        if r['experiment']=='E4a' and r['condition']=='short':
            long=next(x for x in observations if x['experiment']=='E4a' and x['condition']=='long' and x['family_id']==r['family_id'] and x['model']==r['model'] and x['budget']==r['budget'])
            results={m:{k:(r['results'][m][k]*long['results'][m][k] if k=='joint' else (r['results'][m][k]+long['results'][m][k])/2) for k in r['results'][m]} for m in r['results']}
            combined.append({**r,'condition':'combined','results':results,'target_recovery':{k:(r['target_recovery'][k]+long['target_recovery'][k])/2 for k in r['target_recovery']}})
    observations.extend(combined)
    bootstraps=experiment_bootstraps(manifest,observations)
    C.dump(C.OUT/'ladder_observations.json',observations)
    groups=defaultdict(list)
    for r in observations:
        for typ in (r['type'],'ALL_INCREASE' if r['declared']=='increase' else 'ALL_INVARIANT'):
            groups[(r['experiment'],r['condition'],r['model'],r['budget'],typ)].append(r)
        if r.get('generator'):groups[(r['experiment'],r['condition'],r['model'],r['budget'],'generator='+r['generator'])].append(r)
    # Question-cluster estimates of family-balanced rates; no independence assumption for rung pairs.
    summaries={};formal={}
    for k,rr in groups.items():
        boot=bootstraps[k[0]]
        summary=dict(families=len({r['family_id'] for r in rr}),ladders=len(rr),methods={},paired={})
        summary['target_edge_recovery']=boot.estimate([(r['question'],r['target_recovery']['exact'],r['target_recovery']['positive']) for r in rr])
        summary['target_negative_fp']=boot.estimate([(r['question'],r['target_recovery']['false_positive'],r['target_recovery']['negative']) for r in rr])
        for method in ('lcs','rating','weighted'):
            summary['methods'][method]={metric:boot.estimate([(r['question'],r['results'][method][metric],1) for r in rr],scale=1 if metric=='mean_gap' else 100) for metric in ('joint','rise','fall','tie','kept','mean_gap')}
        for compare in ('rating','weighted'):
            summary['paired']['lcs_minus_'+compare]={metric:boot.estimate([(r['question'],r['results']['lcs'][metric]-r['results'][compare][metric],1) for r in rr]) for metric in ('joint','rise','kept')}
        label='/'.join(map(str,k));summaries[label]=summary
    # Cross-condition differences, using the same completed families, model and budget.
    matched={};contrast_rows={}
    specs=[('E4a','short','long','short_minus_long'),('E5a','full','passages','full_minus_passages'),('E5a','full','windows','full_minus_windows'),('E5b','far','near','far_minus_near')]
    for ex,a,b,label in specs:
        boot=bootstraps[ex]
        for model in [m['key'] for m in C.design()['models']]:
            for budget in (1,3,5):
                aa={r['family_id']:r for r in observations if r['experiment']==ex and r['condition']==a and r['model']==model and r['budget']==budget}
                bb={r['family_id']:r for r in observations if r['experiment']==ex and r['condition']==b and r['model']==model and r['budget']==budget}
                common=sorted(aa.keys()&bb.keys());key=f'{ex}/{label}/{model}/{budget}';out={'families':len(common),'methods':{}}
                for method in ('lcs','rating','weighted'):
                    out['methods'][method]={metric:boot.estimate([(aa[f]['question'],aa[f]['results'][method][metric]-bb[f]['results'][method][metric],1) for f in common]) for metric in ('joint','rise','fall','tie')}
                if ex=='E5a':
                    # Diagnostic subgroup: at least one rung loses words, with
                    # fewer retained words summed over the full three-rung unit.
                    nontrivial=[]
                    for f in common:
                        local=bb[f];full=aa[f]
                        count=lambda e:sum(len(manifest['populations'][e['population']][i]['response'].split()) for i in e['item_ids'])
                        if count(local)<count(full):nontrivial.append(f)
                    out['nontrivial_view_subgroup']=dict(families=len(nontrivial),rule='Total retained words across three rungs is smaller than full text',methods={method:boot.estimate([(aa[f]['question'],aa[f]['results'][method]['joint']-bb[f]['results'][method]['joint'],1) for f in nontrivial]) for method in ('lcs','rating','weighted')})
                matched[key]=out;contrast_rows[key]=[(aa[f]['question'],aa[f]['results']['lcs']['joint']-bb[f]['results']['lcs']['joint'],1) for f in common]
    # Same-rung surface/layout changes and independent repeats (two aggregates only).
    stability=defaultdict(list)
    for pair in manifest['stability_pairs']:
        for model in [m['key'] for m in C.design()['models']]:
            if not any(r['experiment']==pair['experiment'] and r['family_id']==pair['family_id'] and r['model']==model and r['budget']==5 for r in observations):continue
            if pair.get('repeat_b'):
                ids=set(i for e in manifest['ladders'] if e['experiment']==pair['experiment'] and e['family_id']==pair['family_id'] for i in e['item_ids'])
                if any(m not in agg.get(f'{model}/{pair["population"]}/{i}/{rep}/5',{}) for i in ids for rep in (0,1) for m in ('lcs','rating')):continue
            for method in ('lcs','rating','weighted'):
                ka=f'{model}/{pair["population"]}/{pair["a"]}/0/5';kb=f'{model}/{pair["population"]}/{pair["b"]}/{pair.get("repeat_b",0)}/5'
                if method not in agg.get(ka,{}) or method not in agg.get(kb,{}):continue
                va,vb=agg[ka][method],agg[kb][method]
                stability[(pair['experiment'],pair['kind'],model,method)].append(dict(question=pair['question'],family_id=pair['family_id'],kept=float(C.outcome(va,vb)=='tie'),absolute=abs(vb-va)))
    stab={}
    for k,rr in stability.items():
        boot=bootstraps[k[0]]
        ff=defaultdict(list)
        for r in rr:ff[r['family_id']].append(r)
        stab['/'.join(k)]={metric:boot.estimate([(v[0]['question'],sum(r[metric] for r in v)/len(v),1) for v in ff.values()],scale=100 if metric=='kept' else 1) for metric in ('kept','absolute')}
        stab['/'.join(k)].update(families=len(ff),pairs=len(rr))
    # Flip question-cluster sums, preserving the reported family-balanced estimand.
    # Shared questions/families stay together. Holm is applied within experiment.
    primary=defaultdict(dict)
    for k,rr in groups.items():
        ex,cond,model,budget,typ=k
        if ex=='E6' and budget==5 and typ in ('ALL_INCREASE','ORDER','CONTROL'):
            metric='joint' if typ=='ALL_INCREASE' else 'kept'
            primary[ex][f'{model}/{typ}']=[(r['question'],r['results']['lcs'][metric]-r['results']['rating'][metric],1) for r in rr]
    for key,rr in contrast_rows.items():
        if key.endswith('/5'):primary[key.split('/')[0]][key]=rr
    rng=np.random.default_rng(C.SEED)
    for ex,tests in primary.items():
        pv={};details={}
        for label,rr in tests.items():
            byq=defaultdict(list)
            for q,v,_ in rr:byq[q].append(v)
            values=np.array([np.sum(v) for _,v in sorted(byq.items())]);den=len(rr)
            estimate=float(values.sum()/den) if den else None
            if len(values):
                perm=rng.choice([-1,1],size=(5000,len(values)))@values/den;p=(1+np.sum(np.abs(perm)>=abs(estimate)-1e-14))/5001
                pv[label]=float(p);details[label]=dict(p_two_sided=float(p),clusters=len(values),null='Symmetric paired question-cluster differences',difference=estimate,estimand='Family-balanced paired difference')
            else:details[label]=dict(p_two_sided=None,p_holm=None,clusters=0,difference=None,status='not_estimable_no_admitted_cases')
        adjusted=holm(pv)
        for label in adjusted:details[label]['p_holm']=adjusted[label]
        formal[ex]=details
    resources={}
    for spec in C.design()['models']:
        model=spec['key'];resources[model]={}
        for budget in (1,3,5):
            for task in ('graph','rating'):
                rr=[r for r in rows if r.get('model')==model and r.get('task')==task and r.get('population')=='full' and r.get('sample',999)<budget]
                resources[model][f'{task}/{budget}']=dict(attempts=len(rr),successful=sum(r.get('ok',False) for r in rr),input_tokens=sum((r.get('usage') or {}).get('prompt_tokens',0) or 0 for r in rr),output_tokens=sum((r.get('usage') or {}).get('completion_tokens',0) or 0 for r in rr),accounted_tokens=sum(r.get('accounted_tokens',0) for r in rr),reported_usd=sum(r.get('cost_usd') or 0 for r in rr) if spec['endpoint']=='gateway' else None,accounted_gateway_usd=sum(r.get('accounted_usd',0) for r in rr))
                reasoning=[((r.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens') for r in rr]
                resources[model][f'{task}/{budget}'].update(reasoning_tokens_reported=sum(v for v in reasoning if v is not None) if any(v is not None for v in reasoning) else None,reasoning_token_coverage_attempts=sum(v is not None for v in reasoning))
    report=dict(created_utc=C.utc(),analysis_source_sha256=C.sha(__file__),status='complete' if all(r['graph'] and r['rating'] for r in coverage) else 'incomplete_fixed_budget',coverage=coverage,admission=manifest['admission_summary'],construction_attrition=attrition_details(rows),summaries=summaries,paired_conditions=matched,stability=stab,formal_primary_tests=formal,resources=resources,resource_population='E6 full release only; includes every attempt at the indicated sample prefixes',limits=C.read(C.OUT/'resource_ledger.json'),notes=['Five calls each is primary; 1/3/5 prefixes are nested descriptive curves on common five-call cases.','Confidence intervals condition on the collected calls.','Dollar prices are unknown for CB and RITS.','Human study is pending and unused.','Oracle local views retain the full supplied claim list.','E4 and local views canonicalize whitespace; E6 full views keep released formatting.','Near-layout placement is counterbalanced; far layouts can also shift placement.'])
    report['bootstrap_protocol']={'draws':5000,'seed':C.SEED,'E6':'Ordinary question-cluster resampling over the full release','E4_E5':'Question resampling within admitted/eligible primary-type/domain cells; conditional on admission','intervals':'Pointwise percentile intervals conditional on saved model outputs'}
    C.dump(C.OUT/'analysis.json',report)
    plot(report)
    lines=['# LoCoBench prospective package results','',f"Collection status: {report['status']}.",'','## Full release: five calls per method','', '| Model | Joint pass: LCS | Joint pass: rating | Paired difference (95% CI) | Families |','|---|---:|---:|---:|---:|']
    for model,name in [('gpt6','GPT-6'),('gptoss','gpt-oss'),('muse_none','Muse')]:
        s=summaries.get(f'E6/full/{model}/5/ALL_INCREASE')
        if not s:continue
        a=s['methods']['lcs']['joint'];b=s['methods']['rating']['joint'];d=s['paired']['lcs_minus_rating']['joint']
        lines.append(f"| {name} | {a['value']:.1f}% | {b['value']:.1f}% | {d['value']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] | {s['families']} |")
    lines+=['','Admission and attrition are in the frozen evaluation manifest. Feasibility-limited manipulations cannot support broad robustness claims. Detailed paired differences, invariance results, exact coverage and all-endpoint resource accounting are in analysis.json.','', 'The pending human study remains a placeholder.']
    (C.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    evidence=['# Claim-to-evidence map','', '| Experiment | Checked evidence | Interpretation limit |','|---|---|---|',
        '| X1 | Saved-graph recovery, drift and paired oracle recomputations in extraction/analysis.json | Agreement with published model-derived annotations; oracle changes jointly alter structure and weights. |']
    for ex,kind in [('E4a','matched'),('E4b','decoy'),('E5b','distance')]:
        a=report['admission'].get(kind,{})
        if not a:continue
        status='Feasibility limited; no broad robustness claim.' if a['feasibility_limited'] else 'Inference is restricted to admitted families and the specified manipulation.'
        if ex=='E5b':status+=' Distance also changes placement and discourse organization.'
        evidence.append(f"| {ex} | {a['admitted_units']}/{a['candidate_units']} complete units admitted; see paired estimates, target-edge recovery and coverage | {status} |")
    evidence+=['| E5a | Paired full/local joint pass, nontrivial-view subgroup and target-edge recovery | Oracle localization with a full supplied claim list; whitespace formatting also differs from the released full view. Similar rates do not establish equivalence. |',
               '| E6 | Fresh five-call graph and fine-rating procedures, common-family differences, ORDER/CONTROL stability and measured-resource curves | Equal calls are not equal tokens or reasoning effort. Results compare evaluator procedures, not only the LCS formula. |',
               '| Human study | Pending | No human findings are reported or inferred. |']
    (C.OUT/'CLAIM_EVIDENCE.md').write_text('\n'.join(evidence)+'\n')
    # Keep the human-readable account in step with every offline analysis rerun.
    if (C.OUT/'selection.json').exists():
        from locobench_next_report import write_report
        write_report(report)
    return report


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models=[('gpt6','GPT-6'),('gptoss','gpt-oss'),('muse_none','Muse')];colors={'lcs':'#b8d4eb','rating':'#f0c9b2','weighted':'#c9ddbd'}
    fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    for ax,(typ,metric,title) in zip(axs,[('ALL_INCREASE','joint','Improving ladders'),('ORDER','kept','Paragraph order'),('CONTROL','kept','Paraphrase control')]):
        for j,(method,label) in enumerate([('lcs','LCS'),('rating','Direct rating')]):
            for i,(model,_) in enumerate(models):
                s=report['summaries'].get(f'E6/full/{model}/5/{typ}')
                if not s:continue
                v=s['methods'][method][metric]
                ax.bar(i+(j-.5)*.32,v['value'],.30,color=colors[method],edgecolor='#666666',linewidth=.4,label=label if i==0 else None)
                ax.errorbar(i+(j-.5)*.32,v['value'],yerr=[[max(0,v['value']-v['lo'])],[max(0,v['hi']-v['value'])]],fmt='none',ecolor='#333333',capsize=3,linewidth=1)
        ax.set(title=title,xticks=range(3),xticklabels=[n for _,n in models],ylim=(0,103),ylabel='Joint pass (%)' if metric=='joint' else 'Exact kept (%)');ax.legend(fontsize=8)
    fig.savefig(C.OUT/'full_release_comparison.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
    for ax,(model,name) in zip(axs,models):
        for method,label,task in [('lcs','LCS','graph'),('rating','Direct rating','rating')]:
            xs=[];ys=[];lower=[];upper=[]
            for budget in (1,3,5):
                s=report['summaries'].get(f'E6/full/{model}/{budget}/ALL_INCREASE')
                if not s:continue
                rr=report['resources'][model][f'{task}/{budget}'];xs.append(rr['accounted_tokens']/1e6)
                v=s['methods'][method]['joint'];ys.append(v['value']);lower.append(max(0,v['value']-v['lo']));upper.append(max(0,v['hi']-v['value']))
            ax.errorbar(xs,ys,yerr=[lower,upper],fmt='o-',color=colors[method],markeredgecolor='#333333',ecolor='#333333',capsize=3,label=label)
            for x,y,b in zip(xs,ys,(1,3,5)):ax.annotate(str(b),(x,y),xytext=(3,5),textcoords='offset points',fontsize=8)
        ax.set(title=name,xlabel='Accounted tokens (millions)',ylabel='Joint pass (%)',ylim=(0,103));ax.legend(fontsize=8)
    fig.savefig(C.OUT/'resource_curves.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,3.7),layout='constrained')
    for ax,(ex,condition,title,admission) in zip(axs,[('E4a','combined','Matched short/long ladders','matched'),('E4b','pair','Stance-preserving decoys','decoy')]):
        for j,(method,label) in enumerate([('lcs','LCS'),('rating','Direct rating')]):
            for i,(model,_) in enumerate(models):
                s=report['summaries'].get(f'{ex}/{condition}/{model}/5/ALL_INCREASE')
                if not s:continue
                v=s['methods'][method]['rise'];x=i+(j-.5)*.32
                ax.bar(x,v['value'],.30,color=colors[method],edgecolor='#666666',linewidth=.4,label=label if i==0 else None)
                ax.errorbar(x,v['value'],yerr=[[max(0,v['value']-v['lo'])],[max(0,v['hi']-v['value'])]],fmt='none',ecolor='#333333',capsize=3,linewidth=1)
        a=report['admission'][admission];subtitle=f"{a['admitted_units']}/{a['candidate_units']} families admitted"
        if a['feasibility_limited']:subtitle+='; feasibility limited'
        ax.set(title=title+'\n'+subtitle,xticks=range(3),xticklabels=[n for _,n in models],ylim=(0,103),ylabel='Strict rise (%)')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        else:
            ax.clear();ax.set_axis_off();ax.text(.5,.55,title+'\n'+subtitle+'\nNo estimate',transform=ax.transAxes,ha='center',va='center')
    fig.savefig(C.OUT/'surface_controls.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,(ex,contrast,title) in zip(axs,[('E5a','full_minus_passages','Full minus edited passages'),('E5a','full_minus_windows','Full minus local windows'),('E5b','far_minus_near','Far minus near')]):
        ax.axhline(0,color='#777777',linewidth=.7)
        for j,(method,label) in enumerate([('lcs','LCS'),('rating','Direct rating')]):
            for i,(model,_) in enumerate(models):
                s=report['paired_conditions'].get(f'{ex}/{contrast}/{model}/5')
                if not s or not s['families']:continue
                v=s['methods'][method]['joint'];x=i+(j-.5)*.32
                ax.bar(x,v['value'],.30,color=colors[method],edgecolor='#666666',linewidth=.4,label=label if i==0 else None)
                ax.errorbar(x,v['value'],yerr=[[max(0,v['value']-v['lo'])],[max(0,v['hi']-v['value'])]],fmt='none',ecolor='#333333',capsize=3,linewidth=1)
        ax.set(title=title+'\n48 paired families' if ex=='E5a' else title,xticks=range(3),xticklabels=[n for _,n in models],ylim=(-65,20),ylabel='Joint-pass difference (points)')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        else:
            ax.clear();ax.set_axis_off();ax.text(.5,.55,'Far versus near\n0/24 families admitted\nNo distance estimate',transform=ax.transAxes,ha='center',va='center')
    fig.savefig(C.OUT/'context_controls.pdf');plt.close(fig)

if __name__=='__main__':analyze()
