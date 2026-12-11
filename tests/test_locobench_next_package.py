"""Substantive checks for the prospective package; no network calls."""
import sys
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import locobench_next_common as C
import locobench_next_construction as B
import locobench_next_extraction as X
import locobench_reference as R


def test_exact_score_saved_graphs():
    items,_,_=C.source()
    for arm in ('graph_gpt6','graph_gptoss','pair_gptoss'):
        for p in sorted((C.ROOT/'results/arr2027_slot3_test/arms'/arm/'records').glob('*.json'))[::170]:
            r=C.read(p);it=items[r['item_id']]
            assert abs(C.score(it,r['relations'])['lcs']-R.lcs_item(it,r['relations'])['lcs'])<1e-10


def test_directed_symmetric_unknown_and_ambiguous():
    e=dict(source='a',target='b',type='entailment',probability=.72)
    rev=dict(e,source='b',target='a')
    assert X.category([e],[rev])=='wrong_direction'
    sym=dict(e,type='contradiction');assert X.category([sym],[dict(sym,source='b',target='a')])=='exact'
    assert X.category([e],[e,sym])=='ambiguous'
    unknown=dict(source='b',target='c',type='entailment',probability=.5)
    repaired=X.hybrid([sym,unknown],{('a','b'):[e]},{('a','c'):['declared']},{('a','b')})
    assert unknown in repaired and sym not in repaired and e in repaired


def test_vote_prefix_denominator():
    items,_,_=C.source();it=next(iter(items.values()))
    rel=dict(source_pos=1,target_pos=2,sense='Evidence',band='strong',resolved=False)
    # Use actual parser format to exercise strict majority at each prefix.
    from fact_reasoner.locoeval.graph_miner import parse_graph_output
    parsed,error=parse_graph_output('{"relations":[{"source":1,"target":2,"sense":"Evidence","coupling":"entailment","band":"strong","resolved":false}]}')
    assert error is None
    assert C.aggregate(it,[parsed])['edges']
    assert not C.aggregate(it,[parsed,[],[]])['edges']
    assert C.aggregate(it,[parsed,[],[],parsed,parsed])['edges']


def test_local_alignment_and_fixed_metadata(tmp_path,monkeypatch):
    monkeypatch.setattr(C,'DATA',tmp_path)
    items,rows=B.local_views();original,_,_=C.source()
    assert len(rows)==48
    for r in rows:
        for a in r['audit']:
            copy=deepcopy(items[a['item_id']]);source=deepcopy(original[a['source_item_id']])
            copy.pop('id');source.pop('id');copy.pop('response');source.pop('response')
            assert copy==source
            assert a['words']<=a['full_words']


def test_whole_unit_rejection():
    u=B.units('locobench-slot3-pilot')[0]
    items,audit,errors=B.mechanical(u,{'cells':[{'id':'r0-short','fillers':{}}]})
    assert not items and errors


def test_selection_disjoint_and_budget():
    ss=C.read(C.OUT/'selection.json')['selected_families'];assert len(ss)==48
    assert len({x['question'].strip() for x in ss})==48
    assert Counter(x['generator'] for x in ss)=={'gpt61':24,'deepseek_off':24}
    assert C.design()['total_nominal_evaluator_requests']==63120
    assert C.outcome(1.,1.+1e-12)=='tie'
    assert C.outcome(1.,1.+1e-8)=='rise'

from collections import Counter


def test_cluster_bootstrap_preserves_pairing_and_undefined():
    b=C.Bootstrap(['q1','q2','q3'],draws=500)
    z=b.estimate([('q1',0,1),('q2',0,1)])
    assert z['value']==z['lo']==z['hi']==0
    assert b.estimate([('q1',0,0)])['value'] is None


def test_stratified_bootstrap_does_not_resample_cell_composition():
    from locobench_next_analysis import StratifiedBootstrap
    # All failures in one cell and all successes in another: only a change in
    # cell composition could move this balanced-panel estimate away from 50%.
    b=StratifiedBootstrap({'q1':('CHAIN','A'),'q2':('CHAIN','A'),
                           'q3':('SIGN','B'),'q4':('SIGN','B')},draws=500)
    result=b.estimate([('q1',0,1),('q2',0,1),('q3',1,1),('q4',1,1)])
    assert result['value']==result['lo']==result['hi']==50
    paired=b.estimate([('q1',0,1),('q2',0,1),('q3',0,1),('q4',0,1)])
    assert paired['value']==paired['lo']==paired['hi']==0
    assert StratifiedBootstrap({}).estimate([])['value'] is None


def test_model_ratings_and_prefixes_missing_not_substituted():
    import locobench_next_analysis as A
    items,_,_=C.source();iid=next(iter(items));it=items[iid]
    manifest={'populations':{'full':{iid:it}},'repeat_items':[]}
    rows=[]
    for s in range(5):
        for task in ('rating','graph'):
            rows.append(dict(key=[task,'gpt6','full',iid,0,s],ok=not(task=='rating' and s==2),value=s*10 if task=='rating' else []))
    agg,cov=A.aggregates(manifest,rows)
    assert agg[f'gpt6/full/{iid}/0/1']['rating']==0
    assert 'rating' not in agg[f'gpt6/full/{iid}/0/3']
    assert 'rating' not in agg[f'gpt6/full/{iid}/0/5']
    assert agg[f'gpt6/full/{iid}/0/5']['lcs']==.5


def test_controller_lock_and_conservative_orphan_attempt(tmp_path,monkeypatch):
    import fcntl
    monkeypatch.setattr(C,'OUT',tmp_path)
    orphan={'request_uuid':'unfinished','key':['rating','gpt6','full','id',0,0],'usd':1.5,'tokens':5000}
    C.dump(tmp_path/'resource_ledger.json',{'in_flight':{'unfinished':orphan}})
    r=C.Runner(workers=1)
    try:
        assert r.spent==1.5 and r.tokens==5000 and r.attempts[tuple(orphan['key'])]==1
        import pytest
        with pytest.raises(BlockingIOError):C.Runner(workers=1)
        # Resource ceiling is checked before any provider request.
        r.limit['all_endpoint_total_tokens']=5000
        j=C.job({'name':'gpt6','model':'azure/gpt-6-sol','endpoint':'gateway','params':{}},'probe',['synthetic'],'READY')
        assert r.one(j) is None and r.stop.is_set()
        assert not (tmp_path/'calls.jsonl').exists()
    finally:r.close()


def test_end_to_end_analysis_known_ladder(tmp_path,monkeypatch):
    import locobench_next_analysis as A
    items,families,_=C.source();family=next(f for f in families if f['primary']=='CONFLICT');ladder=next(l for l in family['ladders'] if l['type']=='CONFLICT');ids=ladder['item_ids'];selected={i:items[i] for i in ids}
    models=[m['key'] for m in C.design()['models']]
    monkeypatch.setattr(C,'OUT',tmp_path);monkeypatch.setattr(A,'plot',lambda report:None)
    m=dict(populations={'full':selected},repeat_items=[],ladders=[dict(experiment='E6',condition='full',population='full',family_id=family['family_id'],type='CONFLICT',item_ids=ids,declared='increase',question=items[ids[0]]['meta']['framing'])],stability_pairs=[],admission_summary={})
    C.dump(tmp_path/'evaluation_manifest.json',m);C.dump(tmp_path/'resource_ledger.json',{})
    with (tmp_path/'calls.jsonl').open('w') as f:
        for model in models:
            for rung,iid in enumerate(ids):
                for sample in range(5):
                    for task in ('graph','rating'):
                        row=dict(key=[task,model,'full',iid,0,sample],ok=True,value=[] if task=='graph' else rung*20,model=model,task=task,population='full',sample=sample)
                        f.write(__import__('json').dumps(row)+'\n')
    report=A.analyze();s=report['summaries']['E6/full/gpt6/5/ALL_INCREASE']
    assert report['status']=='complete'
    assert s['methods']['lcs']['joint']['value']==0
    assert s['methods']['rating']['joint']['value']==100
    assert s['paired']['lcs_minus_rating']['joint']['value']==-100


def test_validator_scope_does_not_gate_fixed_background_stance():
    item={'atoms':[{'pos':1,'stance':'asserted'},{'pos':2,'stance':'asserted'},{'pos':3,'stance':'asserted'}]}
    value={'readings':[{'id':'p0','label':'i_supports_j'}],'stances':[{'pos':1,'stance':'asserted'},{'pos':2,'stance':'asserted'},{'pos':3,'stance':'entertained'}], 'claims_preserved':True,'extra_links':False,'new_claims':False,'fabricated_attribution':False,'metadiscourse':False,'scope_problem':False,'local_endpoint_restatement':False,'fluency':4}
    assert B.valid_reading(value,{'p0':'i_supports_j'},item,stance_positions={1,2})[0]
    assert not B.valid_reading(value,{'p0':'i_supports_j'},item,distance=True)[0]


def test_evaluator_job_rendering_uses_standard_graph_prompt():
    items,_,_=C.source();iid=next(iter(items));item=items[iid]
    jobs=list(C.evaluator_jobs({iid:item},'full'))
    assert len(jobs)==30 and len({tuple(j['key']) for j in jobs})==30
    for j in jobs:
        expected=C.build_prompt(item,mode='graph',taxonomy='v2') if j['task']=='graph' else C.OLD.rating_prompt(item,'truth',101)
        assert j['prompt']==expected
        assert iid not in j['prompt']
        assert j['sample'] in range(5)
    repeat=list(C.evaluator_jobs({iid:item},'full',rep=1))
    assert not {tuple(j['key']) for j in jobs}&{tuple(j['key']) for j in repeat}


def test_source_check_ignores_only_finder_metadata(tmp_path,monkeypatch):
    import locobench_next_package as P
    import pytest
    monkeypatch.setattr(C,'ROOT',tmp_path)
    monkeypatch.setattr(C,'OUT',tmp_path/'results')
    paper=tmp_path/'paper.tex';paper.write_text('unchanged paper')
    study=tmp_path/'study.json';study.write_text('{}')
    finder=tmp_path/'.DS_Store';finder.write_bytes(b'finder before')
    C.dump(C.OUT/'source_manifest.json',{'protected':{p.name:C.sha(p) for p in (paper,study,finder)}})
    finder.write_bytes(b'finder after')
    assert P.protected_sources()==2
    report=C.read(C.OUT/'protected_source_check.json')
    assert report['changed_finder_metadata'][0]['path']=='.DS_Store'
    assert not report['changed_scientific_files']
    study.write_text('{"changed":true}')
    with pytest.raises(AssertionError,match='Protected scientific files changed'):P.protected_sources()
