"""Design/reliability checks for fresh LoCoBench experiment collection; no API calls."""
import importlib.util
from pathlib import Path

P=Path(__file__).resolve().parents[1]/'scripts/locobench_experiments.py'
spec=importlib.util.spec_from_file_location('loco_exp',P)
E=importlib.util.module_from_spec(spec);spec.loader.exec_module(E)


def item():
    return dict(id='x',response='A supports B.',atoms=[dict(text='A',factual=True),dict(text='B',factual=False)],
                meta={'framing':'Why?'})


def test_information_is_the_only_rubric_difference():
    prompts=[E.rating_prompt(item(),c,5) for c in ('text','claims','truth')]
    assert all(p.startswith(E.RUBRIC) for p in prompts)
    assert 'Claims:' not in prompts[0]
    assert '[TRUE]' not in prompts[1] and '[FALSE]' not in prompts[1]
    assert '[TRUE]' in prompts[2] and '[FALSE]' in prompts[2]
    assert all(p.split('Response:\n')[1]==prompts[0].split('Response:\n')[1] for p in prompts)


def test_rating_parser_does_not_round_or_clamp_invalid_outputs():
    assert E.parse_answer('rating','[100]',101)==100
    assert E.parse_answer('rating','[0]',101)==0
    for s in ('[101]','[-1]','[42.5]','42'):
        assert E.parse_answer('rating',s,101) is None
    assert E.parse_answer('rating','[6]',5) is None
    assert E.parse_answer('rating','reason [2] final [4]',5)==4


def test_validation_requires_all_edited_spans_and_no_extra_links():
    edit=dict(slot_id='S1',expected_label='incompatible',source_stance='asserted',target_stance='denied')
    it={'extension':{'edits':[edit]}}
    r=dict(slot_id='S1',label='incompatible',source_stance='asserted',target_stance='denied',
           claims_preserved=True,extra_links=False,fluency=4)
    assert E.validation_pass(it,{'readings':[r]})
    assert not E.validation_pass(it,{'readings':[r,r]})
    for field,value in [('label','unlinked'),('extra_links',True),('claims_preserved',False),('fluency',3),('target_stance','asserted')]:
        assert not E.validation_pass(it,{'readings':[{**r,field:value}]})
    assert not E.validation_pass(it,{'readings':[]})


def test_crossed_surface_pairs_do_not_swap_gold_direction():
    items={}
    for rung in range(3):
        for regime in E.REGIMES:
            iid=f'{rung}-{regime}'
            items[iid]={'extension':dict(family_id='f',type='SIGN',rung=rung,regime=regime,source_item=f'orig{rung}')}
    pairs=E.extension_contrasts(items)
    assert len(pairs)==18
    for p in pairs:
        if p['declared']=='increase':assert p['i']<p['j']
        if p['kind']=='length_favors_earlier':
            assert p['a'].endswith('long') and p['b'].endswith('short')
    assert sum(p['declared']=='invariant' for p in pairs)==6


def test_missing_variant_changes_coverage_not_the_declared_order():
    items={f'{r}-{v}':{'extension':dict(family_id='f',type='CHAIN',rung=r,regime=v,source_item=f'o{r}')}
           for r in range(3) for v in E.REGIMES if (r,v)!=(1,'short')}
    pairs=E.extension_contrasts(items)
    assert all(p['a']!='1-short' and p['b']!='1-short' for p in pairs)
    assert any(p['kind']=='matched_long' and p['i']==0 and p['j']==1 for p in pairs)


def test_only_local_dns_errors_are_excluded_from_model_attempts():
    assert E.local_network_failure({'error':'URLError: <urlopen error [Errno 8] nodename nor servname provided, or not known>'})
    for error in ('HTTP 502', 'HTTP 403', 'TimeoutError: timed out', 'URLError: connection reset'):
        assert not E.local_network_failure({'error':error})
