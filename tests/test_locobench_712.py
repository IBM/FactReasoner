"""Offline safeguards for expensive E7--E12 data collection."""
import sys
from pathlib import Path
from copy import deepcopy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import locobench_712_common as C
import locobench_712_inputs as I
import locobench_712_construction as B
import locobench_712_analysis as A


def toy():
    return dict(id='toy',response='A test response.',atoms=[dict(id='a0',pos=1,text='Alpha.',factual=True,stance='asserted'),dict(id='a1',pos=2,text='Beta.',factual=False,stance='denied'),dict(id='a2',pos=3,text='Gamma.',factual=True,stance='asserted')],relations=[],non_relations=[],meta={'framing':'Which?'},expected={'family_id':'toy'})


def test_remap_before_vote_and_score():
    it=toy();v=I.view(it,['a2','a0','a1'])
    canonical=[dict(source=1,target=2,sense='Evidence',strength_band='strong'),dict(source=2,target=3,sense='Refutation',strength_band='moderate')]
    shown=[dict(canonical[0],source=2,target=3),dict(canonical[1],source=3,target=1)]
    mapped=I.remap(shown,v)
    assert mapped==canonical
    assert C.aggregate(it,[canonical]*5)==C.aggregate(v['canonical_item'],[mapped]*5)
    assert [a['factual'] for a in v['item']['atoms']]==[True,True,False]
    assert v['item']['response']==it['response']


def test_local_ties_boundaries_and_overflow():
    text='First sentence. Second sentence! Third sentence? Fourth sentence.'
    out=I.local(text,'ZZZZ',[],[(16,32)])
    assert out['automatic']['sentences']==[0,1,2,3]
    assert out['automatic']['response']==text
    long=' '.join(['word']*151)+'.'
    with pytest.raises(AssertionError,match='automatic_overflow'):I.local(long,'',[],[(0,1)])
    text=long+' Tiny sentence.'
    with pytest.raises(AssertionError,match='oracle_overflow'):I.local(text,'',[],[(0,100)])
    out=I.local(text,'Tiny',[],[(len(long)+1,len(text))])
    assert out['automatic']['response']=='Tiny sentence.'


def test_target_gold_preserves_stance_and_correct_direction():
    it=toy();slot=dict(id='s',source_pos=1,target_pos=2,strength_band='moderate')
    a=B.target_gold(it,slot,'SIGN','A');b=B.target_gold(it,slot,'SIGN','B')
    assert a['atoms']==b['atoms'] and a['atoms'][1]['stance']=='denied'
    assert not C.gold(a) and C.outcome(C.score(a,C.gold(a))['lcs'],C.score(b,C.gold(b))['lcs'])=='rise'
    assert it['relations']==[]


def test_duplicate_questions_and_prompt_semantics():
    assert B.neighbors('HELLO, world?', ['Hello world!'])[0]['duplicate']
    assert not B.neighbors('Quantum teleportation?', ['Medieval pottery?'])
    for variant in ('baseline','structured','paraphrased'):
        prompt=I.rating_prompt(toy(),variant)
        assert '0 (lowest), 50 (intermediate), and 100 (highest)' in prompt
        assert '1. Alpha. [TRUE]' in prompt and '2. Beta. [FALSE]' in prompt
        assert 'Which?' in prompt and 'A test response.' in prompt
        assert C.OLD.parse_answer('rating','Some reasoning, then [75]',101)==75
        assert C.OLD.parse_answer('rating','[101]',101) is None


def test_admission_not_partial():
    u=dict(arm='E9',base=toy(),slot=dict(source_pos=1,target_pos=2,strength_band='moderate'),row={'primary':'SIGN'})
    items,_,errors=B.mechanical(u,{'cells':[{'id':'A','response':'a'}]})
    assert not items and errors


def test_original_request_counts_and_disjoint_repeats(monkeypatch):
    selection=C.read(C.PAPER/'experiments_7_12_selection.json')
    design=C.read(C.PAPER/'experiments_7_12_design.json');design['models']=design['evaluator_models']
    monkeypatch.setattr(C,'selection',lambda:selection);monkeypatch.setattr(C,'design',lambda:design)
    m=I.make_original_manifest();jobs=list(I.jobs_for(m));keys=[tuple(j['key']) for j in jobs]
    assert len(keys)==len(set(keys))
    assert sum(j['experiment']=='E8' and j['repeat']==0 for j in jobs)==21600
    assert sum(j['experiment']=='E8' and j['repeat']>0 for j in jobs)==19200
    assert sum(j['experiment']=='E12' for j in jobs)==7200
    assert all(j['condition']=='canonical' for j in jobs if j['repeat']>0)
    for v in m['inputs'].values():
        if v['experiment']=='E11a':assert len(v['item']['response'].split())<=150
    dev=I.make_original_manifest(True);assert len(list(I.jobs_for(dev)))==336


def test_source_permutations_roundtrip_all_gold(monkeypatch):
    s=C.read(C.PAPER/'experiments_7_12_selection.json');items,_,_=C.source()
    for row in s['selected_families']:
        it=items[row['primary_item_ids'][0]];pos={a['id']:a['pos'] for a in it['atoms']}
        original=[dict(source=pos[e['source_id']],target=pos[e['target_id']],sense=e['level2_sense'],strength_band='moderate') for e in it['relations']]
        for perm in row['claim_order_views'].values():
            v=I.view(it,perm['display_order_canonical_ids']);reverse={x:int(k) for k,x in v['display_to_canonical_position'].items()}
            shown=[dict(e,source=reverse[e['source']],target=reverse[e['target']]) for e in original]
            assert I.remap(shown,v)==original


def test_repeat_changes_separate_sampling_from_text():
    same=A.repeat_diagnostic([1,1,1,1,1],[1,1,1,1,1])
    assert same=={'cross_text':0.,'same_text':0.,'excess':0.}
    shifted=A.repeat_diagnostic([0,0,0,0,0],[1,1,1,1,1])
    assert shifted=={'cross_text':1.,'same_text':0.,'excess':1.}
    # Identical empirical distributions need not yield zero excess in this U-statistic.
    r=A.repeat_diagnostic([0,1],[0,1])
    assert r=={'cross_text':.5,'same_text':1.,'excess':-.5}


def test_no_missing_sample_substitution():
    v=I.view(toy());v.update(models=['m'],tasks=['rating'],repeats=[0],experiment='E12',condition='baseline')
    rows=[dict(key=['rating','m','v',0,s],ok=True,value=50) for s in (0,1,2,3,5)]
    agg,coverage=A.aggregate_calls({'inputs':{'v':v}},rows)
    assert 'rating' not in agg['m|v|0'] and coverage[0]['successful_samples']['rating']==4


def test_cluster_sign_sums_match_family_estimand():
    # A contributes three families; equal weighting of question means would give
    # a different null distribution. The family-balanced sums are +3,+1,-1.
    rows=[{'question':'a','value':1}]*3+[{'question':'b','value':1},{'question':'c','value':-1}]
    assert A.sign_test(rows)==.75
    assert A.view_test([[1,1,1],[0,0,0]])==1.


def test_constructed_manifest_preserves_independent_writers(monkeypatch):
    design=C.read(C.PAPER/'experiments_7_12_design.json');design['models']=design['evaluator_models']
    monkeypatch.setattr(C,'design',lambda:design)
    items={name:dict(toy(),id='plan:'+name) for name in ('A','B','C')}
    entries={}
    for writer in ('deepseek_off','glm'):
        row=dict(family_id='plan',question='New?',primary='SIGN',domain='D',generator=writer,claim_order=['a2','a0','a1'])
        entries[writer]=dict(unit=dict(row=row,slot={'source_pos':1,'target_pos':2}),items=deepcopy(items))
    manifest=B.construction_manifest({'E9':entries});keys=[tuple(j['key']) for j in I.jobs_for(manifest)]
    assert len(keys)==len(set(keys))==180
    assert len(manifest['ladders'])==4


def test_empty_arms_report_unavailable_not_zero(tmp_path,monkeypatch):
    design=C.read(C.PAPER/'experiments_7_12_design.json');design['models']=design['evaluator_models']
    selected=C.read(C.PAPER/'experiments_7_12_selection.json')
    monkeypatch.setattr(C,'OUT',tmp_path);monkeypatch.setattr(C,'ROOT',tmp_path);monkeypatch.setattr(C,'design',lambda:design);monkeypatch.setattr(C,'selection',lambda:selected)
    monkeypatch.setattr(A,'plots',lambda _:None)
    m=dict(inputs={},ladders=[],excluded_local=[{}]*24)
    C.dump(tmp_path/'original_manifest.json',m);C.dump(tmp_path/'constructed_manifest.json',m);(tmp_path/'calls.jsonl').write_text('')
    C.dump(tmp_path/'test_admission.json',{arm:dict(admitted=0,status='not_run_development_gate_failed') for arm in ('E7','E9','E11b')})
    C.dump(tmp_path/'local_view_admission.json',dict(eligible_families=0))
    result=A.analyze(m,m,[])
    assert result['contrasts']['E8/gpt6/lcs']['value'] is None
    assert result['contrasts']['E8/gpt6/lcs']['missing_evaluation_bounds']==[-100,100]
    assert result['contrasts']['E11b/gpt6/lcs']['missing_evaluation_bounds'] is None
    assert 'unavailable' in (tmp_path/'REPORT.md').read_text()
