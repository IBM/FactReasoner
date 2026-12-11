"""Freeze an offline design/selection for E7--E12. Does not make model calls."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'docs/arr2027/locobench'
RUN=ROOT/'results/locobench_arr_next_package_20261210'
SEED=20261211


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(s):return hashlib.sha256(f'{SEED}:{s}'.encode()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')


def main():
    data=ROOT/'data/locobench-slot3-test'
    families=read(data/'families.json')['families']
    items={x['id']:x for x in map(json.loads,(data/'items.jsonl').read_text().splitlines())}
    state=read(data/'state.json')['families']
    e1=read(ROOT/'results/locobench_arr_experiments_20261209/panel.json')
    e4=read(PAPER/'next_experiments_selection.json')
    old1={f['framing'].strip() for f in e1['families']}
    old4={f['question'].strip() for f in e4['selected_families']}
    cells=defaultdict(list)
    for f in families:
        if any(l['type']=='CONTROL' for l in f['ladders']):cells[(f['primary'],f['domain'])].append(f)
    chosen=[];used=set();availability={}
    for cell_index,(cell,ff) in enumerate(sorted(cells.items())):
        typ,domain=cell;n=3 if typ=='ORDER' else 4
        availability[' / '.join(cell)]=dict(all_families=len(ff),unexposed_distinct_questions=len({f['framing'].strip() for f in ff}-{*old1,*old4}))
        ordered=sorted(ff,key=lambda f:(f['framing'].strip() in old1|old4,key('panel:'+f['family_id'])))
        accepted=0
        for f in ordered:
            q=f['framing'].strip()
            if q in used:continue
            rank=accepted;fid=f['family_id'];primary=next(l for l in f['ladders'] if l['type']==typ);control=next(l for l in f['ladders'] if l['type']=='CONTROL')
            ids=sorted(set(primary['item_ids'])|set(control['item_ids']));assert len(ids)==5
            source=items[primary['item_ids'][0]]
            atoms=sorted(source['atoms'],key=lambda a:a['pos']);canonical=[a['id'] for a in atoms]
            for iid in ids:
                assert [(a['id'],a['pos'],a['text'],a['factual']) for a in sorted(items[iid]['atoms'],key=lambda a:a['pos'])]==[(a['id'],a['pos'],a['text'],a['factual']) for a in atoms]
            maps={};perms=[]
            for arm in ['permutation_1','permutation_2']:
                rng=random.Random(int(key(f'{arm}:{fid}'),16))
                while True:
                    perm=rng.sample(canonical,len(canonical))
                    if perm!=canonical and perm not in perms:break
                perms.append(perm)
                maps[arm]={'display_order_canonical_ids':perm,'canonical_id_to_display_position':{a:j+1 for j,a in enumerate(perm)},'seed_sha256':key(f'{arm}:{fid}')}
                assert sorted(perm)==sorted(canonical)
                assert [perm[maps[arm]['canonical_id_to_display_position'][a]-1] for a in canonical]==canonical
            row=dict(family_id=fid,dataset='locobench-slot3-test',question=q,primary=typ,domain=domain,topic=f['canonical_topic'],within_cell_rank=rank,
                     selection_hash=key('panel:'+fid),prior_panel_membership=[name for name,qs in [('E1_E3',old1),('E4_E5',old4)] if q in qs],
                     E7=typ!='ORDER',E8=rank<3,E10_repeat=rank<2,E11_local=typ!='ORDER' and rank<2,E11_distance=typ!='ORDER' and rank<2,E12=typ!='ORDER' and rank<2,
                     primary_item_ids=primary['item_ids'],control_item_ids=control['item_ids'],all_item_ids=ids,canonical_claim_ids=canonical,claim_order_views=maps)
            if typ!='ORDER':
                a=state[fid]['artifacts'];changed={s for it in (items[i] for i in primary['item_ids']) for s in it['expected']['assignment'] if len({items[i]['expected']['assignment'].get(s) for i in primary['item_ids']})>1}
                slots=[s for s in a['plan']['slots'] if s['id'] in changed]
                slot=min(slots,key=lambda s:key(f'target:{fid}:{s["id"]}'))
                row['designated_slot']={k:slot[k] for k in ['id','source_pos','target_pos','sense','strength_band']}
                row['generator']='gpt61' if rank%2==0 else 'deepseek_off'
                row['distance_midpoint']='early' if (rank+cell_index)%2==0 else 'late'
            chosen.append(row);used.add(q);accepted+=1
            if accepted==n:break
        assert accepted==n,(cell,accepted,n)
    assert len(chosen)==60 and len(used)==60
    for name,n in [('E7',48),('E8',48),('E10_repeat',32),('E11_local',24),('E11_distance',24),('E12',24)]:assert sum(r[name] for r in chosen)==n,name
    assert Counter(r['generator'] for r in chosen if r['E7'])=={'gpt61':24,'deepseek_off':24}
    panel8=[r for r in chosen if r['E8']]
    assert Counter(r['primary'] for r in panel8)=={'CHAIN':12,'CONFLICT':12,'SIGN':12,'ORDER':12}
    newplans=[]
    for (typ,domain),ff in sorted(cells.items()):
        if typ=='ORDER':continue
        topics=sorted({f['canonical_topic'] for f in ff},key=lambda t:key('transfer-topic:'+typ+':'+domain+':'+t))
        assert len(topics)>=2
        for rank in range(2):newplans.append(dict(unit_id=f'transfer-{len(newplans)+1:03d}',primary=typ,domain=domain,topic=topics[rank],writers=['deepseek_off','glm'],status='question_claims_and_template_not_generated'))
    assert len(newplans)==24
    pilotdata=ROOT/'data/locobench-slot3-pilot'
    pilotfamilies=read(pilotdata/'families.json')['families']
    pilot=[]
    for typ in ('CHAIN','CONFLICT','SIGN'):
        ff=sorted((f for f in pilotfamilies if f['primary']==typ),key=lambda f:key('pilot:'+f['family_id']))
        assert len(ff)==4
        for rank,f in enumerate(ff):
            assert f['framing'].strip() not in used
            primary=next(l for l in f['ladders'] if l['type']==typ)
            pilot.append(dict(dataset=pilotdata.name,family_id=f['family_id'],primary=typ,domain=f['domain'],
                              question=f['framing'].strip(),primary_item_ids=primary['item_ids'],
                              generator='gpt61' if rank%2==0 else 'deepseek_off',
                              E7=True,E11_distance=rank<2,E12_format=True,
                              E8_smoke=rank==0,smoke_graph_samples_per_view=2 if rank==0 else 0))
    # One pilot family/type x two graph samples x two permutations = 12 API smoke keys.
    # Gold remapping/canonical rendering tests are offline and need no additional calls.
    devplans=[];domain_use=Counter()
    usedtopics={(p['primary'],p['domain'],p['topic']) for p in newplans}
    for typ in ('CHAIN','CONFLICT','SIGN'):
        candidates=[(domain,t) for (kind,domain),ff in sorted(cells.items()) if kind==typ
                    for t in sorted({f['canonical_topic'] for f in ff}) if (typ,domain,t) not in usedtopics]
        for rank in range(2):
            domain,topic=min(candidates,key=lambda c:(domain_use[c[0]],key(f'transfer-dev:{typ}:{c[0]}:{c[1]}')))
            candidates.remove((domain,topic));domain_use[domain]+=1
            devplans.append(dict(unit_id=f'transfer-dev-{len(devplans)+1:03d}',primary=typ,domain=domain,topic=topic,
                                 writers=['deepseek_off','glm'],status='question_claims_and_template_not_generated'))
    assert len(pilot)==12 and sum(r['E11_distance'] for r in pilot)==6 and len(devplans)==6
    assert Counter((r['generator'],r['distance_midpoint']) for r in chosen if r['E11_distance'])=={
        ('gpt61','early'):6,('gpt61','late'):6,('deepseek_off','early'):6,('deepseek_off','late'):6}
    paths=[data/'families.json',data/'items.jsonl',data/'state.json',pilotdata/'families.json',pilotdata/'items.jsonl',pilotdata/'state.json',ROOT/'results/locobench_arr_experiments_20261209/panel.json',PAPER/'next_experiments_selection.json',RUN/'runtime_config.json',RUN/'analysis.json']
    selection=dict(version='locobench-E7-E12-design-v1-20261211',status='design_only',seed=SEED,
                   selection_rule='Within lexicographically ordered primary/domain cells: prioritize questions absent from both prior panels, then SHA256(20261211:panel:<family_id>); require CONTROL and globally distinct stripped questions. Select four per increasing cell and three per ORDER cell. E8 uses first three; E10 first two; E11/E12 first two increasing families.',
                   eligible_cells=availability,selected_families=chosen,new_transfer_plan_slots=newplans,
                   development_families=pilot,development_transfer_plan_slots=devplans,
                   pilot_caveat='The released pilot has one domain per increasing type; these are development feasibility/format checks, not an estimate of cross-domain validity.',
                   counts={name:dict(families=sum(r[name] for r in chosen),questions_seen_in_prior_panels=sum(bool(r['prior_panel_membership']) for r in chosen if r[name])) for name in ['E7','E8','E10_repeat','E11_local','E11_distance','E12']},
                   caveat='Existing-response panels are diagnostics on the released benchmark, not held-out data. SIGN/Social Sciences has no questions unused by both prior panels; overlap is selected before outcomes and recorded explicitly.',
                   source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths})
    selpath=PAPER/'experiments_7_12_selection.json';dump(selpath,selection)
    config=read(RUN/'runtime_config.json');analysis=read(RUN/'analysis.json')
    requests={'E7_semantic_pairs':2880,'E8_canonical_shared':7200,'E8_two_permutations':14400,'E10b_four_additional_repeats':19200,
              'E9_transfer':4320,'E11a_two_local_views':4320,'E11b_distance':2880,'E12_two_rating_prompts':3600,'E12_contemporaneous_graph_rating_anchor':3600}
    total=sum(requests.values());assert total==62400
    # Only the extra E12 prompts use ratings without graphs. Counts are per model.
    graph_per_model=(total-requests['E12_two_rating_prompts'])//6
    rating_per_model=graph_per_model+requests['E12_two_rating_prompts']//3
    projections={}
    for m in config['models']:
        k=m['key'];r=analysis['resources'][k]
        def estimate(field):return sum(r[f'{t}/5'][field]/r[f'{t}/5']['successful']*n for t,n in [('graph',graph_per_model),('rating',rating_per_model)])
        projections[k]=dict(graph_calls=graph_per_model,rating_calls=rating_per_model,accounted_tokens=round(estimate('accounted_tokens')),accounted_gateway_usd=round(estimate('accounted_gateway_usd'),2) if m['endpoint']=='gateway' else None)
    design=dict(version='locobench-E7-E12-design-v1-20261211',status='design_only_no_calls',seed=SEED,
        protocol='EXPERIMENTS_7_12_PROTOCOL_20261211.md',analysis_spec='EXPERIMENTS_7_12_ANALYSIS_SPEC_20261211.md',selection_file=selpath.name,selection_sha256=sha(selpath),
        evaluator_models=config['models'],semantic_generators=config['construction']['generators'],validators=config['construction']['validators'],
        transfer_planner=config['construction']['generators'][0],transfer_writers=[config['construction']['generators'][1],dict(name='glm',model='rits/zai-org/glm-5-3',endpoint='cb',params={'reasoning_effort':'low'})],
        collection=dict(graph_samples=5,rating_samples=5,rating_scale=[0,100],graph_max_tokens=16000,rating_max_tokens=4096,generator_max_tokens=16384,validator_max_tokens=8192,bootstrap_draws=5000,
                        provider_attempts_per_evaluator_key=3,provider_attempts_per_validator_key=3,complete_unit_generation_attempts=3,provider_attempts_per_generation_key=1,max_global_workers=64,max_workers_per_endpoint=24,cache='disabled'),
        priority_order=['E10a_offline','development_and_freeze','E8_claim_order','E10b_repeats','E7_admitted_semantic_pairs','E9_independent_transfer','E11a_localization','E11b_admitted_distance','E12_prompt_robustness'],
        stages={'core':['E10a','E7','E8','E10b'],'extension':['E9','E11a','E11b','E12']},
        primary_estimands={'E7':'Strict rise on admitted semantic pairs, within model; pooled equal-family and assigned-generator descriptions',
            'E8':'Mean LCS joint pass over two fixed permutations minus canonical LCS joint pass, on 36 increasing families, within model; rating secondary',
            'E9':'LCS-minus-baseline-rating rise on new improving pairs, averaged over two writers on common complete plans, within model',
            'E10a':'Separation and distributions of improving/invariant score changes from saved E6 aggregates',
            'E10b':'Cross-text minus same-text absolute score change on CONTROL; ORDER descriptive because only eight families',
            'E11a':'Automatic-minus-oracle local-view LCS joint pass; rating secondary; full view is a shared descriptive anchor',
            'E11b':'Far-minus-near LCS strict rise on a complete four-text semantic unit; rating secondary',
            'E12':'Alternative-minus-baseline rating joint pass, separately for each of two fixed prompts'},
        planned_output_paths={'results':'results/locobench_arr_experiments_7_12_20261211','controls':'data/locobench-arr-controls-v3'},
        nominal_evaluator_requests=requests,total_nominal_evaluator_requests=total,core_nominal_evaluator_requests=43680,extension_nominal_evaluator_requests=18720,
        development_evaluator_requests={'claim_order_smoke':12,'rating_prompt_smoke':324},
        construction_maxima={'E7':{'generation_keys':180,'validation_keys':1080},'E9':{'generation_keys':270,'validation_keys':1890},'E11b':{'generation_keys':90,'validation_keys':1080}},
        max_generation_keys=540,max_validation_keys=4050,max_neutral_probe_requests=24,max_all_provider_attempts=200922,
        technical_ceilings={'accounted_and_reserved_gateway_usd':400,'accounted_and_reserved_all_endpoint_tokens':350000000,'note':'Proposed package limits, not a user-specified spending budget. Include failures, probes, development, construction and in-flight reservations. Stop without raising limits.'},
        evaluation_resource_projection=projections,resource_caveat='E6 per-successful-key accounted usage extrapolation, including its observed failure overhead. Excludes development, construction and probes; structured ratings and new lengths may cost more. CB/RITS dollar prices are unknown, not zero.',
        inference='See analysis specification: question clustering, complete paired units, fixed strata, within-experiment Holm families, independent complete repeats, and no missing-sample substitution.',
        implementation_state='Design and deterministic selection only. No runner, candidate response, new analysis result, model call or manuscript numerical revision is produced.')
    artifacts=[PAPER/design['protocol'],PAPER/design['analysis_spec'],
               PAPER/'prompts/E12_STRUCTURED_RATING_PROPOSED.txt',PAPER/'prompts/E12_PARAPHRASED_RATING_PROPOSED.txt',
               PAPER/'prompts/EXPERIMENT_RUBRIC.txt',Path(__file__),ROOT/'scripts/locobench_experiments.py',
               ROOT/'scripts/locobench_next_common.py',ROOT/'scripts/locobench_reference.py',
               ROOT/'src/fact_reasoner/locoeval/graph_miner.py',ROOT/'scripts/arr_slot3_eval.py']
    design['specification_sha256']={str(p.relative_to(ROOT)):sha(p) for p in artifacts}
    design['rating_prompt_templates']={'baseline':'Exact E6 rating_prompt(item, truth, 101)',
        'structured':'prompts/E12_STRUCTURED_RATING_PROPOSED.txt','paraphrased':'prompts/E12_PARAPHRASED_RATING_PROPOSED.txt'}
    assert total*3+336*3+540+4050*3+24==design['max_all_provider_attempts']
    dump(PAPER/'experiments_7_12_design.json',design)
    print(json.dumps({'selection_counts':selection['counts'],'nominal_evaluator_calls':total,'core_calls':43680,'extension_calls':18720,'projection':projections},indent=2))


if __name__=='__main__':main()
