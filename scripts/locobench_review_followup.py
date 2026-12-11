"""Offline ARR review diagnostics for LoCoBench; never makes model calls.

Definitions are fixed in docs/arr2027/locobench/ARR_ANALYSIS_SPEC.md. Reads the
published reference arms and saved answers, writes a JSON report and LaTeX tables.
Run: .venv/bin/python scripts/locobench_review_followup.py --out /private/tmp/lb-review
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

import numpy as np
import locobench_reference as R

PAIRS = ((0, 1), (0, 2), (1, 2))
PROTOCOL = {'geval': 'G-Eval', 'direct': 'Direct', 'absverd': 'Truth rating',
            'pair': 'Pair/text', 'pairverd': 'Pair/truth'}
ARM_LABEL = {'gold': 'Gold', 'graph_gpt6': 'Graph/GPT-6', 'graph_gptoss': 'Graph/gpt-oss',
             'graph_llama': 'Graph/Llama', 'pair_gptoss': 'Pair/gpt-oss', 'pair_llama': 'Pair/Llama'}


def votes(path):
    answers = {}
    for row in R.read_jsonl(str(path)):
        if row.get('ok'):
            lid, i, j, order = row['key']
            assert order in ('ij', 'ji') and row['choice'] in ('A', 'B', '=')
            later = 'B' if order == 'ij' else 'A'
            answers[(lid, i, j, order)] = 0 if row['choice'] == '=' else (1 if row['choice'] == later else -1)
    keys = {k[:3] for k in answers}
    return {k: (answers[(*k, 'ij')], answers[(*k, 'ji')]) for k in keys
            if (*k, 'ij') in answers and (*k, 'ji') in answers}


def vote_category(v):
    if v == (0, 0):
        return 'equal_both'
    if v[0] == -v[1]:
        return 'cancel'
    if 0 in v:
        return 'mixed'
    assert v[0] == v[1]
    return 'same_preference'


def raw_ratings(path):
    rows = {}
    for row in R.read_jsonl(str(path)):
        if row.get('ok'):
            rows[tuple(row['key'])] = row['rating']
    by = defaultdict(dict)
    for (iid, run), rating in rows.items():
        by[iid][run] = rating
    # Preserve missing run indices: first-k never substitutes a later successful run.
    return {iid: [v.get(k) for k in range(max(v)+1)] for iid, v in by.items()}


def ladder_cases(out, ladders):
    c = Counter()
    for lad in ladders:
        if lad['type'] not in R.INC:
            continue
        x = [out.get((lad['ladder_id'], i, j)) for i, j in PAIRS]
        if None in x:
            c['missing'] += 1
            continue
        c['n'] += 1
        c['strict' if all(o == 'r' for o in x) else 'weak_tied' if 'f' not in x else 'reversed'] += 1
        a, ac, b = x
        c['cycles'] += int((a == b == 'r' and ac == 'f') or (a == b == 'f' and ac == 'r'))
    assert c['strict'] + c['weak_tied'] + c['reversed'] == c['n']
    return dict(c)


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


class Analysis:
    def __init__(self):
        self.items, self.families, self.ladders = R.E.load()
        self.fam2c, _ = R.clusters(self.items, self.families)
        self.boot = R.Boot(self.fam2c)
        print('Reading saved systems and enumerating graph scores...', flush=True)
        self.S, self.meta, self.scores, self.sd, self.values = R.build_systems(self.items, self.ladders)
        self.lad = {l['ladder_id']: l for l in self.ladders}
        self.cfg = {j['tag']: j for j in json.load(open(R.SWEEP_CONFIG))['judges']}

    def estimate(self, observations, scale=100):
        """Family-clustered ratio: observations are (family, numerator, denominator)."""
        num = np.zeros(len(self.boot.fams)); den = num.copy()
        for fam, a, b in observations:
            idx = self.boot.fidx[fam]; num[idx] += a; den[idx] += b
        if den.sum() == 0:
            return {'value': None, 'lo': None, 'hi': None, 'n': 0, 'families': 0, 'clusters': 0}, None
        bd = self.boot.W @ den; bn = self.boot.W @ num
        bs = np.full(len(bd), np.nan); np.divide(scale*bn, bd, out=bs, where=bd > 0)
        f = [self.boot.fams[i] for i in np.flatnonzero(den)]
        return dict(value=float(scale*num.sum()/den.sum()), lo=float(np.nanpercentile(bs,2.5)),
                    hi=float(np.nanpercentile(bs,97.5)), n=float(den.sum()), families=len(f),
                    clusters=len({self.fam2c[x] for x in f})), bs

    def pair_estimate(self, out, predicate, success=lambda o: o == 'r'):
        obs = [(l['family_id'], success(out[k]), 1) for l,i,j in R.pair_keys(self.ladders)
               if (k := (l['ladder_id'], i,j)) in out and predicate(l,k)]
        return self.estimate(obs)

    def rates(self, out, values=None, pairwise=False, ci=False):
        r = R.rates(out, self.ladders)
        r['counts'] = {t: dict(Counter(o for k,o in out.items() if self.lad[k[0]]['type'] in types))
                       for t,types in [('inc',R.INC),('inv',R.INV)]}
        c = r['counts']['inc']; n = sum(c.values()); nt = c.get('r',0)+c.get('f',0)
        r['non_tie_coverage'] = 100*nt/n if n else None
        r['conditional_rise'] = 100*c.get('r',0)/nt if nt else None
        r['ladder_cases'] = ladder_cases(out,self.ladders)
        r['equal_type_inv'] = (r['ORDER_kept']+r['CONTROL_kept'])/2
        if values is not None:
            r['sep'] = 100*R.separation(values,self.ladders,pairwise)
            cells = [100*R.separation(values,[l for l in self.ladders if l['type'] in (inc,inv)],pairwise)
                     for inc in R.INC for inv in R.INV]
            r['equal_type_sep'] = float(np.mean(cells))
        if ci:
            r['rise_ci'] = self.pair_estimate(out,lambda l,k:l['type'] in R.INC)[0]
            r['inv_ci'] = self.pair_estimate(out,lambda l,k:l['type'] in R.INV,lambda o:o=='t')[0]
            r['joint_ci'] = R.Boot.share(self.boot,self.ladders,R.joint_pass(out))
            if values is not None:
                r['sep_ci'] = R.boot_separation(self.boot,values,self.ladders,pairwise)
        return r

    def label(self,key):
        if key.startswith('sw:'):
            _,proto,tag = key.split(':'); j=self.cfg[tag]
            short={'DeepSeek-V4.1-Flash':'DeepSeek', 'Nemotron-3-Ultra-550B':'Nemotron',
                   'Muse-Spark-Open-816B':'Muse', 'Inkling-2-Small':'Inkling',
                   'Llama-3.3-70B-Instruct':'Llama', 'Claude Haiku 5.5':'Haiku'}
            name=short.get(j['label'],j['label'])
            mode=f" ({j['reasoning']})" if name in ('DeepSeek','Nemotron') else ''
            return f"{name}{mode} / {PROTOCOL[proto]}"
        return {'geval':'GPT-6 / G-Eval, 5', 'direct':'GPT-6 / Direct, 5',
                'gevaloss':'gpt-oss / G-Eval, weighted 5', 'directoss':'gpt-oss / Direct, weighted 5',
                'absverd':'GPT-6 / Truth rating, 3', 'pair':'GPT-6 / Pair/text',
                'pairverd':'GPT-6 / Pair/truth'}.get(key,self.meta[key]['label'])

    def pairwise(self):
        report={}
        for key in self.S:
            if key in ('pair','pairverd') or key.startswith('sw:') and key.split(':')[1] in R.SWEEP_PAIRWISE:
                proto,tag=(key,'gpt-6-sol') if ':' not in key else key.split(':')[1:]
                if tag=='gpt-6-sol':
                    name='pairwise' if proto=='pair' else 'pairwise_verdicts'
                    path=Path(R.FAIR)/f'{name}__gpt-6-sol.jsonl'
                else:path=Path(R.SWEEP)/f'{proto}__{tag}.jsonl'
                v=votes(path)
                expected={k: 'r' if sum(x)>0 else 'f' if sum(x)<0 else 't' for k,x in v.items() if k[0] in self.lad}
                assert expected==self.S[key],key
                row={'label':self.label(key),'groups':{},'ladder_cases':ladder_cases(expected,self.ladders)}
                for group,types in [('ORDER',('ORDER',)),('CONTROL',('CONTROL',)),('inc',R.INC)]:
                    sub={k:x for k,x in v.items() if k[0] in self.lad and self.lad[k[0]]['type'] in types}
                    counts=Counter(vote_category(x) for x in sub.values())
                    n=len(sub); total=3*sum(l['type'] in types for l in self.ladders)
                    cell={str((a,b)):sum(x==(a,b) for x in sub.values()) for a,b in itertools.product((-1,0,1),repeat=2)}
                    eq={k:'r' if x==(0,0) else 'f' for k,x in sub.items()}
                    ci=self.pair_estimate(eq,lambda l,k:True)[0]
                    row['groups'][group]=dict(counts=counts,n=n,missing=total-n,joint_answers=cell,equal_ci=ci,
                                             consistent=sum(a==b for a,b in sub.values()))
                    assert sum(counts.values())==n and sum(cell.values())==n
                    assert counts['equal_both']+counts['cancel']==sum(sum(x)==0 for x in sub.values())
                report[key]=row
        return report

    def scalar(self):
        return {key:dict(label=self.label(key),**self.rates(out,self.values[key])) for key,out in self.S.items()
                if key in R.SHARED_JUDGES or key=='absverd' or key.startswith('sw:') and key.split(':')[1] in ('direct','absverd','geval')}

    def repeats(self):
        base=R.E.load_baselines(); sources={}
        for key,(name,_,_) in R.SHARED_JUDGES.items():
            sources[key]={iid:row['diagnostics']['ratings'] for iid,row in base[name].items()
                          if row.get('diagnostics',{}).get('ratings')}
        sources['absverd']=raw_ratings(Path(R.FAIR)/'absolute__gpt-6-sol.jsonl')
        for key in self.scalar():
            if not key.startswith('sw:'):continue
            _,proto,tag=key.split(':')
            if tag=='gpt-6-sol':continue  # same source as reference, already included
            sources[key]=raw_ratings(Path(R.SWEEP)/f'{proto}__{tag}.jsonl')
        report={}
        for key,raw in sources.items():
            raw={i:v for i,v in raw.items() if i in self.items}
            aggs={}; nmax=max(map(len,raw.values()),default=0)
            for k in (1,3,5):
                if k>nmax:continue
                v={i:statistics.mean(x[:k]) for i,x in raw.items()
                   if len(x)>=k and all(y is not None for y in x[:k])}
                aggs[str(k)]=dict(items=len(v),**self.rates(R.decide_single(v.get,self.ladders),v))
            obs_eq=[];obs_abs=[]
            for iid,x in raw.items():
                x=[y for y in x if y is not None]
                if len(x)<2:continue
                pairs=list(itertools.combinations(x,2)); fam=self.items[iid]['expected']['family_id']
                obs_eq.append((fam,sum(a==b for a,b in pairs)/len(pairs),1))
                obs_abs.append((fam,sum(abs(a-b) for a,b in pairs)/len(pairs),1))
            row={'label':self.label(key),'runs_histogram':dict(Counter(sum(y is not None for y in x) for x in raw.values())),
                 'aggregates':aggs,'same_text_equal':self.estimate(obs_eq)[0],
                 'same_text_absolute_difference':self.estimate(obs_abs,scale=1)[0]}
            if key in ('gevaloss','directoss'):
                common={i for i,x in raw.items() if len(x)>=5 and i in self.values[key]}
                weighted={i:self.values[key][i] for i in common}
                plain={i:statistics.mean(raw[i][:5]) for i in common}
                row['matched_weighting']={kind:dict(items=len(v),**self.rates(R.decide_single(v.get,self.ladders),v))
                                          for kind,v in [('weighted',weighted),('plain',plain)]}
            # Correctly scaled raw averages must recover the integer reference decisions.
            if key in ('geval','direct','absverd'):
                n=3 if key=='absverd' else 5
                v={i:statistics.mean(x[:n]) for i,x in raw.items() if len(x)>=n}
                assert R.decide_single(v.get,self.ladders)==self.S[key],key
            report[key]=row
        return report

    def graphs(self):
        report={}; examples=[]
        for arm,sc in self.scores.items():
            values={k:{} for k in ('lcs','lambda','weight_of_evidence','count','weighted')}
            for iid,x in sc.items():
                lam=x['lambda']; u=2.0**(-x['n']); p=u*math.exp(lam)
                assert 0<p<1
                values['lcs'][iid]=x['lcs'];values['lambda'][iid]=lam
                values['weight_of_evidence'][iid]=lam+math.log1p(-u)-math.log1p(-p)
                signed=[(1 if (int(x['xv'][s]),int(x['xv'][t])) not in R.E.A.VIOLATED[k] else -1,pr)
                        for s,t,k,pr in x['graph']]
                values['count'][iid]=sum(s for s,p in signed)
                values['weighted'][iid]=sum(s*p for s,p in signed)
            outcomes={name:R.decide_single(v.get,self.ladders) for name,v in values.items()}
            incomparable=set()
            for l,i,j in R.pair_keys(self.ladders):
                if l['type'] not in R.INC:continue
                a,b=sc[l['item_ids'][i]],sc[l['item_ids'][j]]
                forward=R.E.A.dominates(b['graph'],a['graph'],b['xv'])
                backward=R.E.A.dominates(a['graph'],b['graph'],b['xv'])
                if forward not in ('strict','equal') and backward!='strict':incomparable.add((l['ladder_id'],i,j))
            stats={}
            for name,v in values.items():
                out=outcomes[name];r=self.rates(out,v,ci=True)
                r['incomparable']=self.pair_estimate(out,lambda l,k:k in incomparable)[0]
                r['decisions_differ_from_lcs']=sum(out[k]!=outcomes['lcs'][k] for k in out)
                if arm=='gold':assert r['inc_rise']==100 and r['inv_kept']==100
                if name in ('lambda','weight_of_evidence'):
                    # Monotone readouts may change tie decisions, never reverse a resolved order.
                    assert all(not ({out[k],outcomes['lcs'][k]}=={'r','f'}) for k in out)
                r['rise_minus_lcs']=self.estimate([
                    (l['family_id'],int(out[k]=='r')-int(outcomes['lcs'][k]=='r'),1)
                    for l,i,j in R.pair_keys(self.ladders)
                    if l['type'] in R.INC and (k:=(l['ladder_id'],i,j)) in out])[0]
                stats[name]=r
            for name in ('count','weighted'):
                for winner in ('lcs',name):
                    for k in sorted(incomparable):
                        a=outcomes['lcs'][k]=='r';b=outcomes[name][k]=='r'
                        if a==b or (a != (winner=='lcs')):continue
                        l=self.lad[k[0]];i,j=k[1:];ia,ib=l['item_ids'][i],l['item_ids'][j]
                        examples.append(dict(arm=arm,ladder=k[0],step=[i,j],winner=winner,compared=name,
                                             scores={n:[v[ia],v[ib]] for n,v in values.items()},
                                             counts=[len(sc[ia]['graph']),len(sc[ib]['graph'])],
                                             added=[r for r in sc[ib]['graph'] if r not in sc[ia]['graph']],
                                             removed=[r for r in sc[ia]['graph'] if r not in sc[ib]['graph']]))
                        break
            report[arm]=stats
        return report,examples

    def subgroups(self):
        world=R.world_ladders(self.items,self.ladders)
        groups={'world':[l for l in self.ladders if l['ladder_id'] in world],
                'other':[l for l in self.ladders if l['type'] in R.INC and l['ladder_id'] not in world]}
        composition={g:dict(ladders=len(ls),pairs=3*len(ls),clusters=len({self.fam2c[l['family_id']] for l in ls}),
                            types=dict(Counter(l['type'] for l in ls))) for g,ls in groups.items()}
        assert composition['world']['pairs']==489 and composition['other']['pairs']==51
        report={}
        for key,out in self.S.items():
            result={}; draws={}
            for g,ls in groups.items():
                lids={l['ladder_id'] for l in ls}
                result[g],draws[g]=self.pair_estimate(out,lambda l,k:l['ladder_id'] in lids)
            d=draws['world']-draws['other']
            result['difference']=dict(value=result['world']['value']-result['other']['value'],
                                      lo=float(np.nanpercentile(d,2.5)),hi=float(np.nanpercentile(d,97.5)))
            result['by_type']={}; ds=[];ps=[]
            for t in R.INC:
                w,bw=self.pair_estimate(out,lambda l,k:l['type']==t and l['ladder_id'] in world)
                o,bo=self.pair_estimate(out,lambda l,k:l['type']==t and l['ladder_id'] not in world)
                result['by_type'][t]={'world':w,'other':o}
                if bw is not None and bo is not None:
                    ds.append(bw-bo);ps.append(w['value']-o['value'])
            if ds:
                db=np.mean(ds,axis=0)
                result['equal_overlap_type_difference']=dict(value=float(np.mean(ps)),lo=float(np.nanpercentile(db,2.5)),
                                                              hi=float(np.nanpercentile(db,97.5)),types=len(ds))
            report[key]=result
        return composition,report

    def coverage_and_steps(self):
        coverage={};steps={}
        for key,out in self.S.items():
            r=R.rates(out,self.ladders);pw=key in ('pair','pairverd') or key.startswith('sw:') and key.split(':')[1] in R.SWEEP_PAIRWISE
            if pw:
                touched={self.lad[k[0]]['item_ids'][idx] for k in out for idx in k[1:]}
                ni=len(touched)
            elif key in self.values:ni=len(self.values[key])
            else:ni=len(self.items)
            coverage[key]=dict(label=self.label(key),items=ni,inc=r['inc_n'],inv=r['inv_n'],joint=r['joint_n'],pairwise=pw,
                               rise_bounds=[r['inc_rise']*r['inc_n']/540,(r['inc_rise']*r['inc_n']+100*(540-r['inc_n']))/540],
                               joint_bounds=[r['joint']*r['joint_n']/180,(r['joint']*r['joint_n']+100*(180-r['joint_n']))/180])
            steps[key]={}
            for t in R.INC:
                for i,j in PAIRS:
                    r=self.pair_estimate(out,lambda l,k:l['type']==t and k[1:]==(i,j))[0]
                    counts=Counter(v for k,v in out.items() if self.lad[k[0]]['type']==t and k[1:]==(i,j))
                    steps[key][f'{t}:{i}{j}']={**r,'counts':dict(counts)}
        precision_stance={}
        for t in R.INC:
            for i,j in PAIRS:
                cc=Counter()
                for l in self.ladders:
                    if l['type']!=t:continue
                    a,b=[self.items[l['item_ids'][k]] for k in (i,j)]
                    aa={x['id']:x['stance'] for x in a['atoms']};bb={x['id']:x['stance'] for x in b['atoms']}
                    cc['stance_changes']+=aa!=bb
                    cc['precision_rises']+=R.E.precision_score(b)>R.E.precision_score(a)
                    cc['n']+=1
                precision_stance[f'{t}:{i}{j}']=dict(cc)
        paired={}
        for other in ('comp','compplus','absverd','pairverd'):
            a,b=self.S['lcsgpt'],self.S[other]
            common=set(a)&set(b)
            pairs=self.pair_estimate({k:a[k] for k in common},lambda l,k:l['type'] in R.INC)[0]['n']
            diff=self.boot.share(self.ladders,R.paired_diff(a,b,self.ladders))
            paired[other]=dict(pairs=pairs,difference=diff)
        return coverage,steps,precision_stance,paired


def tex(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('≥',r'$\ge$')


def fmt(x,d=0):
    if x is None or not math.isfinite(x):return '--'
    value=f'{x:.{d}f}'
    return value.lstrip('-') if float(value)==0 else value


def interval(x):
    return f"{fmt(x['value'])} [{fmt(x['lo'])}, {fmt(x['hi'])}]"


def table(path,label,caption,header,rows,spec=None,chunk=28):
    blocks=[]
    for start in range(0,len(rows),chunk):
        part=rows[start:start+chunk];idx=start//chunk
        lab=label if idx==0 else f'{label}-{idx+1}'
        cap=caption if idx==0 else r'Continuation of Table~\ref{'+label+r'}; definitions and settings are unchanged.'
        blocks += [r'\begin{table*}[tp]',r'\centering\small',r'\setlength{\tabcolsep}{3.2pt}',
                   r'\begin{tabular}{@{}'+(spec or 'l'+'r'*(len(header)-1))+r'@{}}',r'\toprule',
                   ' & '.join(header)+r' \\',r'\midrule']
        blocks += [' & '.join(map(str,row))+r' \\' for row in part]
        blocks += [r'\bottomrule',r'\end{tabular}',r'\caption{'+cap+'}',r'\label{'+lab+'}',r'\end{table*}','']
    path.write_text('% Generated by scripts/locobench_review_followup.py.\n'+'\n'.join(blocks))


def write(report,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'review_followup.json').write_text(json.dumps(clean(report),indent=1,allow_nan=False)+'\n')
    labels=report['labels']
    for group in ('ORDER','CONTROL'):
        rows=[]
        for k,r in report['pairwise'].items():
            if k in ('pair','pairverd'):continue # present once in sweep GPT-6 rows
            g=r['groups'][group];c=g['counts']
            rows.append([tex(r['label']),g['n'],c.get('equal_both',0),c.get('cancel',0),c.get('mixed',0),
                         c.get('same_preference',0),g['missing']])
        table(out/f'tab_review_pairwise_{group.lower()}.tex',f'tab:review-pair-{group.lower()}',
              r'Pairwise '+group+r' answer decomposition (counts). Equal: both orders answer equality; cancel: opposed preferences; mixed: one equality and one preference; same: the same response preferred twice. Net ties are Equal + Cancel. Missing means either order lacks an answer. GPT-6 rows are shared with the reference set.',
              ['Model / protocol','$N$','Equal','Cancel','Mixed','Same','Missing'],rows)
    rows=[]
    for k,r in report['pairwise'].items():
        if k in ('pair','pairverd'):continue
        g=r['groups']['inc'];c=g['counts'];l=r['ladder_cases']
        rows.append([tex(r['label']),g['n'],c.get('equal_both',0),c.get('cancel',0),
                     c.get('mixed',0),c.get('same_preference',0),fmt(100*g['consistent']/g['n']),
                     l.get('cycles',0),l['n']])
    table(out/'tab_review_pairwise_increase.tex','tab:review-pair-inc',
          r'Increase-pair order diagnostics. Equal/Cancel/Mixed/Same follow Tables~\ref{tab:review-pair-order}--\ref{tab:review-pair-control}. Consistency is the percentage with identical normalized answers in both orders (Equal + Same); cycles counts strict three-way net-preference cycles among $L$ complete ladders. Opposed answers alone do not distinguish position effects from stochastic variation.',
          ['Model / protocol','$N$','Equal','Cancel','Mixed','Same','Cons.','Cycles','$L$'],rows)
    rows=[]
    for k,r in report['scalar'].items():
        c=r['ladder_cases'];den=c['n']
        rows.append([tex(r['label']),r['inc_n'],r['counts']['inc'].get('r',0),r['counts']['inc'].get('f',0),r['counts']['inc'].get('t',0),
                     fmt(r['non_tie_coverage']),fmt(r['conditional_rise']),den,
                     fmt(100*c.get('strict',0)/den),fmt(100*c.get('weak_tied',0)/den),fmt(100*c.get('reversed',0)/den)])
    table(out/'tab_review_resolution.tex','tab:review-resolution',
          r'Rating resolution. Rise, fall and tie are pair counts; Cov. and Cond. are non-tie coverage and rise conditional on a non-tie, in percent. Complete ladders ($L$) split into percentages with strict success, nondecreasing with ties (Weak), and at least one reversal (Rev.). These categories partition their respective available populations. Reference run counts follow the slash label; sweep settings follow Table~\ref{tab:config}.',
          ['Model / protocol','$N$','Rise','Fall','Tie','Cov.','Cond.','$L$','Strict','Weak','Rev.'],rows,chunk=28)
    rows=[]
    for k,r in report['repeats'].items():
        if max(map(int,r['aggregates']))<3:continue
        for n,a in r['aggregates'].items():
            rows.append([tex(r['label']),n,a['items'],fmt(a['inc_rise']),fmt(a['inc_tie']),fmt(a['inv_kept']),fmt(a['joint']),fmt(a['sep'])])
    table(out/'tab_review_aggregation.tex','tab:review-aggregation',
          r'Prespecified first-$k$ unweighted integer-rating aggregates. Each row requires valid outputs for the first $k$ numbered calls; $N$ is the number of responses. Reference gpt-oss labels name the original weighted configuration, but the aggregates here are all unweighted. No new calls or favorable run selection. Kept uses the original relative tie rule.',
          ['Source / protocol','$k$','$N$','Rise','Tie','Kept','Joint','Sep.'],rows,chunk=30)
    rows=[]
    for k,r in report['repeats'].items():
        for weighting,a in r.get('matched_weighting',{}).items():
            rows.append([tex(r['label']),weighting,a['items'],fmt(a['inc_rise']),fmt(a['inc_tie']),
                         fmt(a['inv_kept']),fmt(a['joint']),fmt(a['sep'])])
    table(out/'tab_review_weighting.tex','tab:review-weighting',
          r'Probability weighting at a fixed five-call budget on identical responses and saved calls. Plain uses the integer ratings; weighted uses the original probability-weighted aggregate. Entries are percentages. This isolates weighting from run count for these configurations.',
          ['Source / protocol','Aggregate','$N$','Rise','Tie','Kept','Joint','Sep.'],rows)
    rows=[]
    for k,r in report['repeats'].items():
        s=r['same_text_equal'];a=r['same_text_absolute_difference']
        if not s['n']:continue
        rows.append([tex(r['label']),int(s['n']),interval(s),f"{fmt(a['value'],2)} [{fmt(a['lo'],2)}, {fmt(a['hi'],2)}]"])
    table(out/'tab_review_repeats.tex','tab:review-repeats',
          r'Same-response single-call repeat diagnostics from saved integer ratings. All unordered run pairs are averaged within each response, then responses are averaged. Equality is a percentage; mean absolute difference (MAD) is in 1--5 rating points. Brackets: 95\% question-cluster intervals conditional on these recorded runs. This is not a repeat of the three/five-call aggregate or of five-sample graph mining.',
          ['Source / protocol','$N$ responses','Same-text equality','MAD'],rows,chunk=36)
    rows=[]
    for arm,sc in report['graphs'].items():
        for name in ('count','weighted','lcs'):
            r=sc[name]
            rows.append([tex(ARM_LABEL[arm]),tex({'count':'Signed count','weighted':'Weighted count','lcs':'LCS'}[name]),
                         interval(r['rise_ci']),interval(r['inv_ci']),fmt(r['joint']),fmt(r['sep']),interval(r['incomparable'])])
    table(out/'tab_review_graphs.tex','tab:review-graphs',
          r'Scorers on identical mined graphs, supplied claims and verdicts. Rise/kept brackets are 95\% question-cluster intervals. Incomp. is rise on incomparable Increase graph pairs; it is undefined for gold. Each mined arm covers 540 Increase pairs, 888 Invariance pairs and 180 increasing ladders. All scorers share the original relative tie rule.',
          ['Graph source','Score','Rise [CI]','Kept [CI]','Joint','Sep.','Incomp. [CI]'],rows,chunk=24)
    rows=[]
    for arm,sc in report['graphs'].items():
        for name in ('count','weighted','lcs'):
            r=sc[name]
            rows.append([tex(ARM_LABEL[arm]),tex(name),fmt(r['CONFLICT_rise']),fmt(r['CHAIN_rise']),
                         fmt(r['SIGN_rise']),fmt(r['ORDER_kept']),fmt(r['CONTROL_kept']),interval(r['rise_minus_lcs'])])
    table(out/'tab_review_graph_types.tex','tab:review-graph-types',
          r'Matched-graph per-type rise/kept percentages. The final column is the paired difference in overall Increase rise rate from LCS (points, 95\% question-cluster interval). All scorers use the same 1,192 responses per arm. Count and weighted denote signed counts, without and with the stored probability weights.',
          ['Graph source','Score','CONFLICT','CHAIN','SIGN','ORDER','CONTROL',r'$\Delta$ rise [CI]'],rows)
    rows=[]
    for arm,sc in report['graphs'].items():
        for name in ('lambda','weight_of_evidence','lcs'):
            r=sc[name]
            rows.append([tex(ARM_LABEL[arm]),{'lambda':r'$\Lambda$','weight_of_evidence':'$W$','lcs':'LCS'}[name],fmt(r['sep']),fmt(r['equal_type_sep']),r['decisions_differ_from_lcs'],fmt(r['ORDER_kept']),fmt(r['CONTROL_kept']),fmt(r['equal_type_inv'])])
    table(out/'tab_review_scales.tex','tab:review-scales',
          r'Readout sensitivity on identical graphs. Equal-type separation averages the six Increase-type $\times$ Invariance-type separations; equal-type kept averages ORDER and CONTROL. Changed counts pair decisions differing from LCS under the relative tie convention; no resolved direction reverses. Pooled separation preserves the original empirical pair weighting.',
          ['Graph source','Readout','Sep.','Equal-type','Changed','ORDER','CONTROL','Equal kept'],rows)
    rows=[]
    selected=['length','markers','precision','comp','compplus','absverd','pair','pairverd','lcsgpt','lcsoss','lcspaiross','lcspairllama','lcsllama']
    for k in selected + [k for k in report['subgroups'] if k.startswith('sw:') and k not in ('sw:pair:gpt-6-sol','sw:pairverd:gpt-6-sol')]:
        r=report['subgroups'][k]
        rows.append([tex(labels[k]),interval(r['world']),interval(r['other']),interval(r['difference']),interval(r['equal_overlap_type_difference'])])
    table(out/'tab_review_world.tex','tab:review-world',
          r'Disjoint edited-claim groups: 489 world-verifiable pairs (163 ladders) versus 51 other pairs (17 ladders). Entries are rise percentages and 95\% question-cluster intervals; differences are world minus other in points. Adjusted is the equal-weight mean of differences in types present in both groups. Other claims may be stipulated in either group. Reference rows are followed by the sweep; per-type counts are in the accompanying report.',
          ['System','World [CI]','Other [CI]','Difference [CI]','Adjusted [CI]'],rows)
    rows=[]
    for k,r in report['coverage'].items():
        if (r['items'],r['inc'],r['inv'],r['joint'])==(1192,540,888,180):continue
        if k.startswith('sw:') and k.endswith(':gpt-6-sol'):continue
        rows.append([tex(r['label']),r['items'],r['inc'],r['inv'],r['joint'],f"{fmt(r['rise_bounds'][0],1)}--{fmt(r['rise_bounds'][1],1)}"])
    table(out/'tab_review_coverage.tex','tab:review-coverage',
          r'Exceptions to full coverage: all other reference/sweep configurations have 1,192 scored responses (or responses touched by answered pairwise comparisons), 540 Increase pairs, 888 Invariance pairs and 180 complete increasing ladders. GPT-6 sweep pairwise rows reuse the corresponding reference row. Bounds treat every missing Increase pair as a failure/success; observed rates exclude missing pairs.',
          ['Configuration','Items','Increase','Invariance','Ladders','Rise bounds'],rows)
    rows=[]
    for k in selected:
        r=report['steps'][k]
        rows.append([tex(labels[k])]+[fmt(r[f'{t}:{i}{j}']['value']) for t in R.INC for i,j in ((0,1),(1,2))])
    table(out/'tab_review_steps.tex','tab:review-steps',
          r'Adjacent Increase steps (rise \%, 60 available pairs per type/step for the listed systems). CONFLICT removes the two conflicts; CHAIN adds the two links; SIGN removes the derivation (01), then adds refutation/denial (12). The 02 comparisons and intervals are retained in the accompanying JSON. No conditional analysis can separate the perfectly aligned CONFLICT cues.',
          ['System','CONFLICT 01','12','CHAIN 01','12','SIGN 01','12'],rows)
    # Numerals used in prose are generated from the same report as the tables.
    pw=report['pairwise']['pairverd']['groups'];eq=sum(pw[t]['counts'].get('equal_both',0) for t in R.INV)
    cancel=sum(pw[t]['counts'].get('cancel',0) for t in R.INV);n=sum(pw[t]['n'] for t in R.INV)
    g=report['graphs']['graph_gpt6']; w=report['subgroups']['lcsgpt']
    vals={'PairExplicit':100*eq/n,'PairCancel':100*cancel/n,'PairEqualN':eq,'PairCancelN':cancel,
          'CountGptRise':g['count']['inc_rise'],'CountGptJoint':g['count']['joint'],'CountGptKept':g['count']['inv_kept'],
          'WeightedGptRise':g['weighted']['inc_rise'],'WeightedGptJoint':g['weighted']['joint'],
          'WeightedGptKept':g['weighted']['inv_kept'],'GptLambdaSep':g['lambda']['sep'],
          'GptWSep':g['weight_of_evidence']['sep'],'GptLcsSep':g['lcs']['sep'],
          'GptWorldRise':w['world']['value'],'GptOtherRise':w['other']['value']}
    (out/'numbers_review.tex').write_text('% Generated offline review diagnostics.\n'+''.join(r'\newcommand{\rv'+k+'}{'+fmt(v)+'}\n' for k,v in vals.items()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path(R.PAPER));args=ap.parse_args()
    assert vote_category((-1,1))=='cancel' and vote_category((0,0))=='equal_both'
    assert vote_category((0,1))=='mixed' and vote_category((1,1))=='same_preference'
    a=Analysis();print('Pairwise and rating diagnostics...',flush=True)
    pairwise=a.pairwise();scalar=a.scalar();repeats=a.repeats()
    print('Matched graphs and readouts...',flush=True);graphs,examples=a.graphs()
    print('Disjoint groups and coverage...',flush=True);composition,subgroups=a.subgroups()
    coverage,steps,stance,paired=a.coverage_and_steps()
    report=dict(labels={k:a.label(k) for k in a.S},pairwise=pairwise,scalar=scalar,repeats=repeats,
                graphs=graphs,graph_examples=examples,composition=composition,subgroups=subgroups,
                coverage=coverage,steps=steps,stance_precision=stance,paired=paired,
                bootstrap=dict(resamples=R.N_BOOT,seed=0,clusters=len(set(a.fam2c.values()))),
                unavailable=['independent repeat five-sample graph aggregate','per-run probability-weighted ratings'],
                models=[j for tag,j in a.cfg.items() if any(k.endswith(':'+tag) for k in a.S)])
    paths=[Path(R.E.DATA)/'items.jsonl',Path(R.E.DATA)/'families.json',Path(R.SWEEP_CONFIG),Path(R.NLI)]
    for folder in ('baselines','fair_judges','sweep'):paths.extend(sorted((Path(R.E.ROOT)/folder).glob('*.jsonl')))
    for arm in a.scores:
        if arm!='gold':paths.extend(sorted((Path(R.E.ROOT)/'arms'/arm/'records').glob('*.json')))
    report['input_sha256']={str(p.relative_to(R.REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write(report,args.out)
    print(json.dumps(clean({'pairwise_gpt6':pairwise['pairverd']['groups'],'graphs_gpt6':graphs['graph_gpt6'],
                           'composition':composition,'stance':stance}),indent=1),flush=True)
    print('Wrote',args.out,flush=True)

if __name__=='__main__':main()
