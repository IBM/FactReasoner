"""Statistical/scoring invariants for the fresh ARR package; no network calls."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import locobench_experiments_analysis as A


def test_pairwise_cancellation_is_distinct_from_explicit_equality():
    x = A.pair_answers('A', 'A')
    assert x['outcome'] == 't' and x['category'] == 'cancel'
    assert A.pair_answers('=', '=')['category'] == 'equal_both'
    assert A.pair_answers('B', 'A')['outcome'] == 'r'
    assert A.pair_answers('A', 'B')['outcome'] == 'f'
    assert A.pair_answers('=', 'A')['category'] == 'mixed'


def test_identical_text_noise_is_not_imputed_as_zero():
    x = A.Analysis.repeat_statistics([1, 2, 3], [1, 2, 3])
    # Independent cross-text products can coincide in value; within-text
    # comparisons must use distinct observed aggregate indices.
    assert np.isclose(x['same_mad'], 4/3)
    assert np.isclose(x['transformed_mad'], 8/9)
    assert x['same_equality'] == 0
    assert np.isclose(x['transformed_equality'], 1/3)
    assert x['excess_mad'] < 0


def test_run_subsampling_preserves_mean_repeat_estimands():
    a = np.array([1., 2., 4.]); b = np.array([2., 3., 5.])
    reference = A.Analysis.repeat_statistics(a, b)
    same, changed = [], []
    for i in A.PAIRS:
        for j in A.PAIRS:
            x, y = a[list(i)], b[list(j)]
            same.append((abs(x[0]-x[1])+abs(y[0]-y[1]))/2)
            changed.append(np.abs(x[:, None]-y[None, :]).mean())
    assert np.isclose(np.mean(same), reference['same_mad'])
    assert np.isclose(np.mean(changed), reference['transformed_mad'])


def test_cluster_ratio_and_difference_keep_pair_denominators():
    boot = A.Bootstrap([{'family_id': 'f1', 'framing': 'Q1'},
                        {'family_id': 'f2', 'framing': 'Q2'}], 2000, 20261209)
    x = boot.ratio([('f1', 1, 1), ('f1', 0, 1), ('f2', 1, 1)])
    assert np.isclose(x['value'], 200/3) and x['n'] == 3 and x['clusters'] == 2
    delta = boot.ratio([('f1', 1, 1), ('f1', -1, 1), ('f2', 0, 1)])
    assert delta['value'] == delta['lo'] == delta['hi'] == 0
    assert boot.ratio([])['value'] is None


def test_graph_vote_requires_strict_pair_majority_and_reuses_weights():
    item = {'atoms': [dict(id='a0', pos=1, factual=True), dict(id='a1', pos=2, factual=False)]}
    edge = dict(source=1, target=2, sense='Evidence', strength_band='strong')
    two = A.graph_scores(item, [[edge], [edge], [], [], []])
    assert two['count'] == two['weighted'] == 0 and two['lcs'] == .5
    three = A.graph_scores(item, [[edge], [edge], [edge], [], []])
    assert len(three['edges']) == 1
    assert three['count'] == -1 and three['weighted'] < 0 and three['lcs'] < .5
    assert np.isclose(three['weighted'], -0.6*A._band_mid('strong'))


def test_snapshot_only_defers_unfinished_final_record(tmp_path):
    path = tmp_path/'calls.jsonl'
    path.write_bytes(b'{"ok":true}\n{"unfinished":')
    rows, meta = A.snapshot(path)
    assert rows == [{'ok': True}] and meta['incomplete_final_bytes'] > 0
    path.write_bytes(b'bad line\n{"ok":true}\n')
    import pytest
    with pytest.raises(ValueError): A.snapshot(path)


def test_missing_fixed_indices_invalidate_only_their_aggregate(tmp_path):
    a=object.__new__(A.Analysis)
    a.c={'models':[{'name':'fixture'}],'inputs':['truth'],'scales':[5]}
    a.root=tmp_path
    it=dict(id='item',response='Unlinked claims.',relations=[],
            atoms=[dict(id='a0',pos=1,factual=True,stance='asserted',text='A'),
                   dict(id='a1',pos=2,factual=False,stance='asserted',text='B')])
    a.items={'item':it};a.panel={'items':a.items};a.scores={};a.graphs={};a.ok={}
    for run in range(16):
        if run!=4:a.ok[('graph','fixture','core','item',run)]={'value':[]}
    for run in range(10):
        if run!=1:a.ok[('rating','fixture','core','item','truth',5,run)]={'value':4}
    a.aggregate()
    assert ('fixture','lcs',0) not in a.scores
    assert ('fixture','rating_truth_5',0) not in a.scores
    for rep in (1,2):
        assert a.scores[('fixture','lcs',rep)]['item']==.5
        assert a.scores[('fixture','rating_truth_5',rep)]['item']==4
    # The extra run 15/9 must neither repair group zero nor create a fourth group.
    assert ('fixture','lcs',3) not in a.scores
    assert ('fixture','rating_truth_5',3) not in a.scores
