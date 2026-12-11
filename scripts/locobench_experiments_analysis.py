"""Offline analysis of the frozen ARR E1--E3 package (no model calls).

Run during collection for an explicitly incomplete snapshot; rerun after collection.
All comparisons require their original fixed sample indices. Failed outputs are not
imputed, and later samples never replace missing members of an aggregate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path

import numpy as np
import locobench_experiments as E
import locobench_reference as R
from fact_reasoner.locoeval.graph_miner import (vote, _band_mid, _clamp,
    DEFAULT_CONCESSION_DISCOUNT, LEVEL1_CONFLICT_COUPLINGS)

PAIRS = ((0, 1), (0, 2), (1, 2))
GRAPH_SCORES = ('lcs', 'count', 'weighted', 'lambda', 'weight_of_evidence')
LABELS = {'gpt6': 'GPT-6', 'gptoss': 'gpt-oss', 'deepseek': 'DeepSeek (default)', 'glm': 'GLM',
          'deepseek_off': 'DeepSeek (off)', 'nemotron_off': 'Nemotron (off)',
          'inkling_off': 'Inkling (minimum)', 'muse_none': 'Muse (minimum)',
          'inkling_disabled': 'Inkling (disable probe)'}


def snapshot(path):
    """Read a byte snapshot; only an unfinished final append may be deferred."""
    if not path.exists():
        return [], {'path': str(path), 'bytes': 0, 'sha256': None}
    data = path.read_bytes()
    committed = data[:data.rfind(b'\n')+1]
    return [json.loads(s) for s in committed.splitlines()], dict(
        path=str(path), bytes=len(committed), sha256=E.digest(committed),
        incomplete_final_bytes=len(data)-len(committed))


def decision(a, b):
    if a is None or b is None:
        return None
    if isinstance(a, (tuple, list)):
        return next((o for x, y in zip(a, b) if (o := decision(x, y)) != 't'), 't')
    eps = R.E._thr(a, b, R.E.REL_TIE, True)
    return 'r' if b-a > eps else 'f' if a-b > eps else 't'


def graph_scores(item, samples):
    """The published strict five-sample vote and five readouts on identical graphs."""
    assert len(samples) == 5
    edges = vote([{'relations': s} for s in samples],
                 {a['pos']: a['id'] for a in item['atoms']}, taxonomy='v2')
    rels = []
    for e in edges:
        p = e['vote_share']*_band_mid(e['band'])
        if e['resolved'] and e['coupling'] in LEVEL1_CONFLICT_COUPLINGS:
            p *= 1-DEFAULT_CONCESSION_DISCOUNT
        rels.append(dict(source=e['source_id'], target=e['target_id'], type=e['coupling'],
                         probability=_clamp(p)))
    return score_relations(item, rels)


def score_relations(item, rels):
    x = R.lcs_item(item, rels)
    lam, n = float(x['lambda']), x['n']
    u = 2.**(-n)
    p = u*math.exp(lam)
    assert 0 < p < 1
    signed = [(1 if (int(x['xv'][s]), int(x['xv'][t])) not in R.E.A.VIOLATED[k] else -1, pr)
              for s, t, k, pr in x['graph']]
    return dict(lcs=float(x['lcs']), count=sum(s for s, _ in signed),
                weighted=sum(s*pr for s, pr in signed), **{'lambda': lam},
                weight_of_evidence=lam+math.log1p(-u)-math.log1p(-p), edges=rels)


def pair_answers(a, b):
    """Normalize ij and ji judgments to the direction of the declared pair."""
    v = [0 if x == '=' else (1 if x == later else -1)
         for x, later in zip((a, b), ('B', 'A'))]
    category = ('equal_both' if v == [0, 0] else 'cancel' if v[0] == -v[1]
                else 'mixed' if 0 in v else 'same_preference')
    return dict(outcome='r' if sum(v) > 0 else 'f' if sum(v) < 0 else 't',
                delta=sum(v), category=category, votes=v)


class Bootstrap:
    def __init__(self, families, draws, seed):
        self.fams = sorted(f['family_id'] for f in families)
        self.index = {f: i for i, f in enumerate(self.fams)}
        # The frozen panel deliberately contains distinct exact questions.
        assert len({f['framing'].strip() for f in families}) == len(self.fams)
        self.draws, self.seed = draws, seed
        rng = np.random.default_rng(seed)
        self.indices = rng.integers(len(self.fams), size=(draws, len(self.fams)))
        self.W = np.array([np.bincount(x, minlength=len(self.fams)) for x in self.indices])

    @staticmethod
    def interval(point, bs, n, families):
        good = np.asarray(bs)[np.isfinite(bs)]
        return dict(value=float(point) if n else None,
                    lo=float(np.percentile(good, 2.5)) if len(good) else None,
                    hi=float(np.percentile(good, 97.5)) if len(good) else None,
                    n=int(n), families=int(families), clusters=int(families))

    def ratio(self, obs, scale=100, return_draws=False):
        num = np.zeros(len(self.fams)); den = num.copy()
        for family, a, b in obs:
            i = self.index[family]; num[i] += a; den[i] += b
        bn = np.einsum('ij,j->i', self.W, num)
        bd = np.einsum('ij,j->i', self.W, den)
        bs = np.divide(scale*bn, bd, out=np.full(self.draws, np.nan), where=bd > 0)
        n = den.sum()
        out = self.interval(scale*num.sum()/n if n else np.nan, bs, n, np.count_nonzero(den))
        return (out, bs) if return_draws else out

    def equal_type(self, groups, success):
        estimates = [self.ratio([(p['family_id'], success(v), 1) for p, v in g],
                                return_draws=True) for g in groups]
        if not estimates or any(e['value'] is None for e, _ in estimates):
            return self.interval(np.nan, [], 0, 0)
        bs = np.mean([d for _, d in estimates], axis=0)
        families = {p['family_id'] for g in groups for p, _ in g}
        return self.interval(np.mean([e['value'] for e, _ in estimates]), bs,
                             sum(e['n'] for e, _ in estimates), len(families))


class Analysis:
    def __init__(self, config):
        self.c = config
        self.root = config['_root']; self.ext = config['_extension']
        self.panel = json.loads((self.root/'panel.json').read_text())
        self.manifest = json.loads((self.ext/'manifest.json').read_text())
        self.items = {**self.panel['items'], **self.manifest['items']}
        self.rows = []; self.snapshots = []
        for path in sorted(self.root.glob('calls*.jsonl')):
            rows, meta = snapshot(path)
            self.rows.extend(rows); self.snapshots.append(meta)
        self.ok = {}
        for r in self.rows:
            if r.get('ok'):
                k = tuple(r['key'])
                if k in self.ok:
                    assert r['prompt_sha256'] == self.ok[k]['prompt_sha256']
                self.ok[k] = r
        self.boot = Bootstrap(self.panel['families'], config['bootstrap_draws'], config['seed'])
        self.ladders = [{**l, 'family_id': f['family_id']}
                        for f in self.panel['families'] for l in f['ladders']]
        self.core_pairs = [dict(id=f"{l['ladder_id']}:{i}{j}", ladder_id=l['ladder_id'],
                               family_id=l['family_id'], type=l['type'], i=i, j=j,
                               a=l['item_ids'][i], b=l['item_ids'][j], declared=l['declared'])
                           for l in self.ladders for i, j in PAIRS]
        self.scores = {}; self.graphs = {}

    def coverage(self):
        groups = defaultdict(lambda: dict(expected=0, valid=0, attempts=0, failures=Counter(),
                                         prompt_tokens=0, completion_tokens=0, reported_cost=0.,
                                         reported_cost_calls=0, seconds=0., local_dns_failures=0,
                                         missing=[], pending=[], exhausted=[]))
        attempts = Counter(tuple(r['key']) for r in self.rows if not E.local_network_failure(r))
        def group(r):
            return '/'.join(str(r.get(k, '-')) for k in ('model', 'population', 'task', 'condition', 'scale'))
        jobs = itertools.chain(E.core_jobs(self.c, self.panel), E.extension_jobs(self.c, self.panel, self.manifest))
        for j in jobs:
            g = groups[group({**j, 'model': j['model']['name']})]
            k = tuple(j['key']); g['expected'] += 1
            if k in self.ok:
                assert self.ok[k]['prompt_sha256'] == j['prompt_sha256'], f'Prompt drift: {k}'
                g['valid'] += 1
            else:
                g['missing'].append(list(k))
                g['exhausted' if attempts[k] >= self.c['max_call_attempts'] else 'pending'].append(list(k))
        for r in self.rows:
            g = groups[group(r)]
            if E.local_network_failure(r):
                g['local_dns_failures'] += 1; continue
            g['attempts'] += 1; g['seconds'] += r.get('seconds', 0)
            if not r.get('ok'):
                g['failures'][r.get('error') or f"parse/{r.get('finish')}"] += 1
            u = r.get('usage') or {}
            g['prompt_tokens'] += u.get('prompt_tokens', 0) or 0
            g['completion_tokens'] += u.get('completion_tokens', 0) or 0
            if r.get('cost_usd') is not None:
                g['reported_cost'] += r['cost_usd']; g['reported_cost_calls'] += 1
        expected = sum(g['expected'] for g in groups.values())
        valid = sum(g['valid'] for g in groups.values())
        ids = Counter(r['response_id'] for r in self.rows if r.get('ok') and r.get('response_id'))
        pending = sum(len(g['pending']) for g in groups.values())
        exhausted = sum(len(g['exhausted']) for g in groups.values())
        return dict(expected=expected, valid=valid, complete=expected == valid,
                    pending=pending, exhausted=exhausted, collection_finished=pending == 0, groups=dict(groups),
                    local_dns_failures=sum(E.local_network_failure(r) for r in self.rows),
                    discontinued={name:dict(status='discontinued; see replacement amendment',
                        valid=sum(r['model']==name for r in self.ok.values()),
                        recorded_attempts=sum(r['model']==name for r in self.rows))
                        for name in self.c.get('_discontinued_models',[])},
                    gateway_accounted_with_abort_reserve=self.c.get('_abort_reserve', 0)+sum(
                        0 if r.get('error') == 'HTTP 403' else r.get('cost_accounted_usd', 0) for r in self.rows),
                    repeated_response_ids={k: v for k, v in ids.items() if v > 1},
                    served_models={m['name']: sorted({r.get('served_model', '') for r in self.rows
                                  if r['model'] == m['name'] and r.get('ok')}) for m in self.c['models']})

    def aggregate(self):
        cache_path = self.root/'graph_score_cache.json'
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        built = 0
        for spec in self.c['models']:
            model = spec['name']
            for iid, item in sorted(self.items.items()):
                pop = 'core' if iid in self.panel['items'] else 'extension'
                for condition in self.c['inputs'] if pop == 'core' else ['truth']:
                    for scale in self.c['scales'] if pop == 'core' else [5]:
                        nruns = 3 if pop == 'core' and condition == 'truth' and scale == 5 else 1
                        for rep in range(nruns):
                            rows = [self.ok.get(('rating', model, pop, iid, condition, scale, 3*rep+r)) for r in range(3)]
                            if all(r is not None for r in rows):
                                self.scores.setdefault((model, f'rating_{condition}_{scale}', rep), {})[iid] = float(np.mean([r['value'] for r in rows]))
                for rep in range(3 if pop == 'core' else 1):
                    rows = [self.ok.get(('graph', model, pop, iid, 5*rep+r)) for r in range(5)]
                    if not all(r is not None for r in rows):
                        continue
                    key = E.digest(['graph-score-v2', item['atoms'], [r['value'] for r in rows]])
                    if key not in cache:
                        cache[key] = graph_scores(item, [r['value'] for r in rows]); built += 1
                    g = cache[key]
                    self.graphs[(model, iid, rep)] = g['edges']
                    for name in GRAPH_SCORES:
                        self.scores.setdefault((model, name, rep), {})[iid] = g[name]
            print('Aggregated', model, '; new graph scores:', built, flush=True)
            E.dump(cache_path, cache)
        for name, fun in {
            'length': lambda it: len(it['response'].split()),
            'sentences': lambda it: len(R.sentences(it['response'])),
            'phrases3': lambda it: -R.phrase_count(it['response'], R.PHRASES3),
            'markers': lambda it: R.E.marker_score(it['response'], R.E.MARKERS_INF_FULL, R.E.MARKERS_INC_FULL),
            'precision': R.E.precision_score,
            'composite': lambda it: (R.E.precision_score(it), -R.phrase_count(it['response'], R.PHRASES3)),
            'composite_full': lambda it: (R.E.precision_score(it), R.E.marker_score(it['response'], R.E.MARKERS_INF_FULL, R.E.MARKERS_INC_FULL), len(it['response'].split())),
        }.items():
            self.scores[('cue', name, 0)] = {iid: fun(it) for iid, it in self.items.items()}
        for iid, it in self.items.items():
            g = score_relations(it, R.E.gold_relations(it))
            for name in GRAPH_SCORES:
                self.scores.setdefault(('gold', name, 0), {})[iid] = g[name]

    def single(self, model, score, rep, pairs):
        values = self.scores.get((model, score, rep), {})
        out = {}
        for p in pairs:
            a, b = values.get(p['a']), values.get(p['b'])
            o = decision(a, b)
            if o is not None:
                out[p['id']] = dict(outcome=o, delta=(0. if o == 't' else b-a)
                                   if not isinstance(a, (tuple, list)) else None)
        return out

    def pairwise(self, model, condition, pairs, population):
        out = {}
        for p in pairs:
            base = ('pair', model, population)
            key = (p['ladder_id'], p['i'], p['j'], condition) if population == 'core' else (p['id'], condition)
            rows = [self.ok.get((*base, *key, order)) for order in ('ij', 'ji')]
            if all(r is not None for r in rows):
                out[p['id']] = pair_answers(*(r['value'] for r in rows))
        return out

    def summarize(self, pairs, out):
        groups = defaultdict(list)
        for p in pairs:
            if p['id'] not in out:
                continue
            v = out[p['id']]
            for name in ('all', p['type'], 'increase' if p['declared'] == 'increase' else 'invariant',
                         f"{p['type']}_{p['i']}{p['j']}"):
                groups[name].append((p, v))
        result = {}
        for name, g in groups.items():
            result[name] = {o: self.boot.ratio([(p['family_id'], v['outcome'] == o, 1) for p, v in g])
                            for o in ('r', 'f', 't')}
            result[name]['counts'] = dict(Counter(v['outcome'] for _, v in g))
            if any('category' in v for _, v in g):
                result[name]['answer_categories'] = dict(Counter(v['category'] for _, v in g))
                result[name]['explicit_equality'] = self.boot.ratio([(p['family_id'], v['category'] == 'equal_both', 1) for p, v in g])
        byladder = defaultdict(dict)
        for p in pairs:
            if p['declared'] == 'increase' and p['id'] in out:
                byladder[(p['family_id'], p.get('kind', 'core'))][(p['i'], p['j'])] = out[p['id']]['outcome']
        complete = [(fam, all(g[k] == 'r' for k in PAIRS), 1) for (fam, _), g in byladder.items() if all(k in g for k in PAIRS)]
        result['joint'] = self.boot.ratio(complete)
        result['equal_type_rise'] = self.boot.equal_type([groups[t] for t in R.INC], lambda v: v['outcome'] == 'r')
        result['equal_type_kept'] = self.boot.equal_type([groups[t] for t in R.INV], lambda v: v['outcome'] == 't')
        return result

    def paired_difference(self, pairs, a, b):
        """b minus a on exactly the same available pair IDs."""
        common = [p for p in pairs if p['id'] in a and p['id'] in b]
        result = {}
        for group in ('increase', 'invariant', *R.INC, *R.INV):
            ps = [p for p in common if (p['declared'] == group if group in ('increase', 'invariant') else p['type'] == group)]
            good = 't' if group in ('invariant', *R.INV) else 'r'
            result[group] = self.boot.ratio([(p['family_id'], int(b[p['id']]['outcome'] == good)-int(a[p['id']]['outcome'] == good), 1) for p in ps])
        return result

    def surface_audit(self):
        candidates = json.loads((self.ext/'candidates.json').read_text())
        generation = json.loads((self.ext/'generation.json').read_text())
        admitted = self.manifest['items']
        coverage = {}
        for typ in R.INC:
            coverage[typ] = {}
            for regime in E.REGIMES:
                a = [i for i in candidates.values() if i['extension']['type'] == typ and i['extension']['regime'] == regime]
                b = [i for i in a if i['id'] in admitted]
                coverage[typ][regime] = dict(candidates=len(a), admitted=len(b),
                    admitted_families=len({i['extension']['family_id'] for i in b}))
        byfamily = defaultdict(set)
        for i in admitted.values():
            e = i['extension']; byfamily[e['family_id']].add((e['rung'], e['regime']))
        full = [f for f, cells in byfamily.items() if len(cells) == 9]
        short_long = [f for f, cells in byfamily.items() if all((i, v) in cells for i in range(3) for v in ('short', 'long'))]
        flags = defaultdict(Counter)
        for iid, item in candidates.items():
            for spec in self.c['validators']:
                name = spec['name']; row = self.ok.get(('validate', name, iid))
                if row is None:
                    flags[name]['missing'] += 1; continue
                readings = row['value'].get('readings', [])
                by = {v.get('slot_id'): v for v in readings if isinstance(v, dict)}
                failure = set()
                if len(by) != len(readings) or set(by) != {e['slot_id'] for e in item['extension']['edits']}:
                    failure.add('reading_schema')
                for e in item['extension']['edits']:
                    v = by.get(e['slot_id'], {})
                    for field in ('source_stance', 'target_stance'):
                        if v.get(field) != e[field]: failure.add(field)
                    if v.get('label') != e['expected_label']: failure.add('relation')
                    if v.get('claims_preserved') is not True: failure.add('claim_preservation')
                    if v.get('extra_links') is not False: failure.add('extra_links')
                    fluency = v.get('fluency')
                    if not isinstance(fluency, (float, int)) or fluency < 4: failure.add('fluency')
                flags[name].update(failure or ['pass'])
        checks = []
        phrases=E.marker_phrases()
        marker_vectors={iid: [R.phrase_count(it['response'],[phrase]) for phrase in phrases]
                        for iid,it in self.items.items()}
        for p in self.manifest['contrasts']:
            a, b = [self.items[p[k]] for k in ('a', 'b')]
            wa, wb = [len(it['response'].split()) for it in (a, b)]
            ma, mb = [R.phrase_count(it['response'], E.marker_phrases()) for it in (a, b)]
            same_vector=marker_vectors[p['a']]==marker_vectors[p['b']]
            check = dict(id=p['id'], kind=p['kind'], words=[wa, wb], markers=[ma, mb],
                         identical_phrase_count_vectors=same_vector)
            if p['kind'].startswith('matched'):
                assert wa == wb and ma == mb and same_vector, check
            elif p['kind'] == 'marker_paraphrase':
                assert wa == wb, check
            else:
                assert ma == mb and same_vector, check
                assert (wa > wb) if p['kind'] == 'length_favors_earlier' else (wa < wb), check
            checks.append(check)
        # Verify exact splicing and all frozen structural constraints, independently of scores.
        for iid, item in candidates.items():
            e = item['extension']; source = self.panel['items'][e['source_item']]
            text = E.normalize(source['response'])
            for edit in e['edits']:
                u = self.panel['units'][edit['unit']]
                assert len(edit['text'].split()) == u['targets'][e['regime']]
                assert not E.marker_hits(edit['text'])
                old = E.normalize(u['original']); assert text.count(old) == 1
                text = text.replace(old, edit['text'], 1)
            assert text == item['response'] and item['atoms'] == source['atoms']
            assert item['relations'] == source['relations']
        return dict(candidate_responses=len(candidates), admitted_responses=len(admitted),
                    candidate_fillers=len(generation['versions']), possible_fillers=len(self.panel['units'])*3,
                    by_type_regime=coverage, validator_failure_flags=dict(flags),
                    complete_factorial_families=full, complete_short_long_families=short_long,
                    contrasts=len(checks), mechanical_checks=checks,
                    marker_paraphrases_changing_lexicon_count=sum(x['kind'] == 'marker_paraphrase' and x['markers'][0] != x['markers'][1] for x in checks),
                    missing_validation_outputs=self.manifest['missing_validation_outputs'])

    def experiment1(self, audit):
        pairs = self.manifest['contrasts']
        result = {'systems': {}, 'paired_crossings': {}}
        systems = [(m['name'], s) for m in self.c['models'] for s in ('rating_truth_5', 'pair_truth', *GRAPH_SCORES)]
        systems += [(m, s) for m, s, rep in self.scores if m == 'cue']
        systems += [('gold', s) for s in GRAPH_SCORES]
        for model, score in systems:
            out = self.pairwise(model, 'truth', pairs, 'extension') if score == 'pair_truth' else self.single(model, score, 0, pairs)
            if model=='gold':
                assert all(out[p['id']]['outcome']==('r' if p['declared']=='increase' else 't') for p in pairs)
            name = f'{model}/{score}'; result['systems'][name] = {}
            for kind in sorted({p['kind'] for p in pairs}):
                selected = [p for p in pairs if p['kind'] == kind]
                r = self.summarize(selected, out)
                r['available_pairs'] = sum(p['id'] in out for p in selected)
                r['eligible_pairs'] = len(selected)
                if kind == 'marker_paraphrase':
                    changed = {x['id'] for x in audit['mechanical_checks'] if x['kind'] == kind and x['markers'][0] != x['markers'][1]}
                    r['marker_count_changed_subset'] = self.summarize([p for p in selected if p['id'] in changed], out)
                # First aggregate on original versions of the very same rung contrasts.
                original = [{**p, 'a': self.items[p['a']].get('extension', {}).get('source_item', p['a']),
                             'b': self.items[p['b']].get('extension', {}).get('source_item', p['b'])} for p in selected]
                if kind in ('matched_short', 'matched_long', 'length_favors_earlier', 'length_favors_later'):
                    if score == 'pair_truth':
                        ref = self.pairwise(model, 'truth', self.core_pairs, 'core')
                        orig = {p['id']: ref[k] for p in selected if (k := f"{p['family_id']}-{p['type']}:{p['i']}{p['j']}") in ref}
                    else:
                        orig = self.single(model, score, 0, original)
                    r['change_from_original_common_pairs'] = self.paired_difference(selected, orig, out)
                # Do not disguise an empty complete-case population as a negative result.
                r['complete_factorial'] = self.summarize([p for p in selected if p['family_id'] in audit['complete_factorial_families']], out)
                r['complete_short_long'] = self.summarize([p for p in selected if p['family_id'] in audit['complete_short_long_families']], out)
                result['systems'][name][kind] = r
            crossing = {}
            for ka, kb in [('matched_short', 'matched_long'), ('length_favors_earlier', 'length_favors_later')]:
                by = {kind: {(p['family_id'], p['i'], p['j']): p for p in pairs if p['kind'] == kind and p['id'] in out} for kind in (ka, kb)}
                common = sorted(by[ka].keys() & by[kb].keys())
                crossing[kb+'-minus-'+ka] = self.boot.ratio([(k[0], int(out[by[kb][k]['id']]['outcome'] == 'r')-int(out[by[ka][k]['id']]['outcome'] == 'r'), 1) for k in common])
            result['paired_crossings'][name] = crossing
        return result

    def experiment3(self):
        result = {'systems': {}, 'paired_differences': {}, 'matched_graph_controls': {}}
        for spec in self.c['models']:
            model = spec['name']; outcomes = {}
            for condition in self.c['inputs']:
                for scale in self.c['scales']:
                    score = f'rating_{condition}_{scale}'
                    outcomes[score] = self.single(model, score, 0, self.core_pairs)
                outcomes[f'pair_{condition}'] = self.pairwise(model, condition, self.core_pairs, 'core')
            for score in GRAPH_SCORES:
                outcomes[score] = self.single(model, score, 0, self.core_pairs)
            for score, out in outcomes.items():
                result['systems'][f'{model}/{score}'] = self.summarize(self.core_pairs, out)
            differences = {}
            for scale in self.c['scales']:
                for ca, cb in [('text', 'claims'), ('claims', 'truth')]:
                    a, b = f'rating_{ca}_{scale}', f'rating_{cb}_{scale}'
                    differences[b+'-minus-'+a] = self.paired_difference(self.core_pairs, outcomes[a], outcomes[b])
            for condition in self.c['inputs']:
                a, b = f'rating_{condition}_5', f'rating_{condition}_101'
                differences[b+'-minus-'+a] = self.paired_difference(self.core_pairs, outcomes[a], outcomes[b])
            for ca, cb in [('text', 'claims'), ('claims', 'truth')]:
                a, b = f'pair_{ca}', f'pair_{cb}'
                differences[b+'-minus-'+a] = self.paired_difference(self.core_pairs, outcomes[a], outcomes[b])
            for a in ('rating_truth_5', 'rating_truth_101', 'pair_truth', 'count', 'weighted'):
                differences['lcs-minus-'+a] = self.paired_difference(self.core_pairs, outcomes[a], outcomes['lcs'])
            result['paired_differences'][model] = differences
            controls = {}
            for score in GRAPH_SCORES:
                changed = [p['id'] for p in self.core_pairs if p['id'] in outcomes[score] and p['id'] in outcomes['lcs'] and outcomes[score][p['id']]['outcome'] != outcomes['lcs'][p['id']]['outcome']]
                values = self.scores.get((model, score, 0), {})
                sep = R.separation(values, self.ladders) if values else np.nan
                cells = [R.separation(values, [l for l in self.ladders if l['type'] in (i, v)]) for i in R.INC for v in R.INV] if values else []
                controls[score] = dict(decisions_differ_from_lcs=changed,
                                      separation=100*sep if math.isfinite(sep) else None,
                                      equal_type_separation=100*float(np.mean(cells)) if cells and all(math.isfinite(x) for x in cells) else None)
            result['matched_graph_controls'][model] = controls
        return result

    @staticmethod
    def repeat_statistics(a, b, factor=1.):
        """Three independent aggregates at each of the two response texts."""
        a, b = np.asarray(a), np.asarray(b)
        eq = lambda x, y: np.abs(x-y) <= R.E.REL_TIE*np.maximum(np.abs(x), np.abs(y))
        same = np.mean([abs(x[i]-x[j]) for x in (a, b) for i, j in PAIRS])*factor
        transformed = float(np.mean(np.abs(a[:, None]-b[None, :])))*factor
        same_eq = np.mean([eq(x[i], x[j]) for x in (a, b) for i, j in PAIRS])
        transformed_eq = float(np.mean(eq(a[:, None], b[None, :])))
        return dict(same_mad=float(same), transformed_mad=transformed, excess_mad=transformed-same,
                    same_equality=float(same_eq), transformed_equality=transformed_eq,
                    excess_inequality=float(same_eq)-transformed_eq)

    def nested_repeat(self, pairs, values, factor):
        """Question bootstrap with an independent two-of-three inner run resample.

        An item uses the same selected runs wherever it recurs within a question.
        Two distinct observed runs avoid artificial self-comparisons. The four
        between-text products and the two within-text differences are unbiased
        subsamples of their nine and six observed comparisons, respectively.
        This is a small-run subsampling sensitivity interval, not a claim about
        unobserved provider drift or a precise population variance estimate.
        """
        metric_names = ('same_mad', 'transformed_mad', 'excess_mad', 'same_equality', 'transformed_equality', 'excess_inequality')
        sums = np.zeros((self.boot.draws, len(self.boot.fams), len(metric_names)))
        den = np.zeros(sums.shape[:2])
        rng = np.random.default_rng(self.c['seed'])
        eq = lambda x, y: np.abs(x-y) <= R.E.REL_TIE*np.maximum(np.abs(x), np.abs(y))
        for fam in sorted({p['family_id'] for p in pairs}):
            selected = [p for p in pairs if p['family_id'] == fam]
            ids = sorted({p[k] for p in selected for k in ('a', 'b')})
            row, slot = np.where(self.boot.indices == self.boot.index[fam])
            if not len(row): continue
            which = np.asarray(PAIRS)[rng.integers(3, size=(len(row), len(ids)))]
            draws = {iid: np.asarray(values[iid])[which[:, j]] for j, iid in enumerate(ids)}
            stats = np.zeros((len(row), len(metric_names)))
            for p in selected:
                a, b = draws[p['a']], draws[p['b']]
                same = (np.abs(a[:, 0]-a[:, 1])+np.abs(b[:, 0]-b[:, 1]))*.5*factor
                trans = np.mean(np.abs(a[:, :, None]-b[:, None, :]), axis=(1, 2))*factor
                sameeq = (eq(a[:, 0], a[:, 1]).astype(float)+eq(b[:, 0], b[:, 1]))*.5
                transeq = np.mean(eq(a[:, :, None], b[:, None, :]), axis=(1, 2))
                stats += np.stack([same, trans, trans-same, sameeq, transeq, sameeq-transeq], axis=1)
            sums[row, slot] = stats; den[row, slot] = len(selected)
        numerator = sums.sum(axis=1); denominator = den.sum(axis=1)
        bs = np.divide(numerator, denominator[:, None], out=np.full_like(numerator, np.nan), where=denominator[:, None] > 0)
        return {name: (bs[:, j]*(100 if 'equality' in name else 1)) for j, name in enumerate(metric_names)}

    def experiment2(self):
        result = {}
        for spec in self.c['models']:
            model = spec['name']
            for score in ('rating_truth_5', *GRAPH_SCORES):
                values = {iid: [self.scores.get((model, score, rep), {}).get(iid) for rep in range(3)] for iid in self.panel['items']}
                values = {iid: v for iid, v in values.items() if all(x is not None for x in v)}
                factor = .25 if score == 'rating_truth_5' else 1.
                entry = dict(complete_responses=len(values), expected_responses=len(self.panel['items']),
                             units='[0,1] rating endpoint scale' if score == 'rating_truth_5' else 'native '+score,
                             transformations={}, replicates=[])
                for typ in R.INV:
                    pairs = [p for p in self.core_pairs if p['type'] == typ and p['a'] in values and p['b'] in values]
                    observations = [(p, self.repeat_statistics(values[p['a']], values[p['b']], factor)) for p in pairs]
                    nested = self.nested_repeat(pairs, values, factor)
                    sub = dict(complete_pairs=len(pairs), expected_pairs=sum(p['type'] == typ for p in self.core_pairs))
                    for metric, draws in nested.items():
                        est = self.boot.ratio([(p['family_id'], s[metric], 1) for p, s in observations],
                                              scale=100 if 'equality' in metric else 1)
                        finite = draws[np.isfinite(draws)]
                        est['nested_lo'] = float(np.percentile(finite, 2.5)) if len(finite) else None
                        est['nested_hi'] = float(np.percentile(finite, 97.5)) if len(finite) else None
                        sub[metric] = est
                    entry['transformations'][typ] = sub
                # Identical complete-item population in all three ordering summaries.
                common_pairs = [p for p in self.core_pairs if p['a'] in values and p['b'] in values]
                outs = [self.single(model, score, rep, common_pairs) for rep in range(3)]
                entry['replicates'] = [self.summarize(common_pairs, out) for out in outs]
                entry['pair_outcome_agreement'] = self.boot.ratio([(p['family_id'],
                    sum(outs[i][p['id']]['outcome'] == outs[j][p['id']]['outcome'] for i, j in PAIRS)/3, 1) for p in common_pairs])
                entry['same_text_all_responses'] = {}
                for metric in ('mad', 'equality'):
                    obs = []
                    for iid, v in values.items():
                        val = np.mean([abs(v[i]-v[j])*factor if metric == 'mad' else decision(v[i], v[j]) == 't' for i, j in PAIRS])
                        obs.append((self.items[iid]['expected']['family_id'], val, 1))
                    entry['same_text_all_responses'][metric] = self.boot.ratio(obs, scale=100 if metric == 'equality' else 1)
                result[f'{model}/{score}'] = entry
        return result

    def write_scores(self):
        E.dump(self.root/'aggregate_scores.json', {
            '/'.join(map(str, k)): v for k, v in sorted(self.scores.items())})
        E.dump(self.root/'aggregate_graphs.json', {
            '/'.join(map(str, k)): v for k, v in sorted(self.graphs.items())})


def estimate(x, digits=1, interval=True):
    if not x or x.get('value') is None: return '--'
    s = f"{x['value']:.{digits}f}"
    if interval: s += f" [{x['lo']:.{digits}f}, {x['hi']:.{digits}f}]"
    return s


def get_stat(summary, group, outcome):
    return summary.get(group, {}).get(outcome, {})


def write_report(report, root):
    cov, audit = report['coverage'], report['surface_audit']
    lines = ['# LoCoBench fresh experiments 1–3', '',
             'Generated: '+report['created_utc'], '',
             ('Collection finished under the fixed attempt limit.' if cov['collection_finished'] else
              f"**Collection is ongoing: {cov['pending']:,} request keys still pending. These are interim results.**"), '',
             f"Coverage: {cov['valid']:,}/{cov['expected']:,} valid evaluator request keys. "
             f"{cov['exhausted']} keys exhausted their three attempts. "
             'Missing calls are retained as missing; see analysis.json for their IDs and error counts.', '',
             'Discontinued configurations: '+(str(cov.get('discontinued')) if cov.get('discontinued') else 'none')+'. '
             'Their records and resource usage are retained, but they are excluded from the active planned-call denominator.', '',
             'All intervals use 2,000 question-cluster draws, seed 20261209. Secondary contrasts are exploratory. '
             'The panel contains 48 distinct questions and 36 increasing families. No human-study results are used.', '',
             '## E1: surface controls', '',
             f"Admission: {audit['admitted_responses']}/{audit['candidate_responses']} candidate responses; "
             f"{audit['contrasts']} admitted contrasts. Full nine-cell families: {len(audit['complete_factorial_families'])}; "
             f"complete short/long families: {len(audit['complete_short_long_families'])}. "
             'Cellwise admission can select different families, so compare length regimes only on paired common cells.', '',
             '| Type | Short | Long | Original length |', '|---|---:|---:|---:|']
    for typ, g in audit['by_type_regime'].items():
        lines.append('| '+typ+' | '+' | '.join(f"{g[v]['admitted']}/{g[v]['candidates']}" for v in E.REGIMES)+' |')
    lines += ['', 'Increase rise and invariant kept percentages (95% intervals); N is the available pair count.', '',
              '| System | Contrast | Rise/kept | N |', '|---|---|---:|---:|']
    for name, kinds in report['e1']['systems'].items():
        if not any(name.endswith('/'+s) for s in ('lcs', 'count', 'weighted', 'rating_truth_5', 'pair_truth', 'length', 'markers', 'composite_full')): continue
        for kind, r in kinds.items():
            inv = kind in ('length_invariance', 'marker_paraphrase')
            v = get_stat(r, 'invariant' if inv else 'increase', 't' if inv else 'r')
            lines.append(f"| {name} | {kind} | {estimate(v)} | {v.get('n',0)} |")
    lines += ['', '## E2: independent complete-evaluator repeats', '',
              'Ratings use disjoint means of three; graphs use disjoint strict-majority votes of five. '
              'MAD is in native score units, with ratings normalized to [0,1]. Each variant pair first averages '
              'all nine between-text comparisons and the six within-text comparisons. Excess subtracts the latter. '
              'Question intervals condition on the three observed runs. Nested sensitivity intervals also '
              'sample two distinct aggregates per response within each resampled question, preserving response reuse; '
              'they are a small-run uncertainty diagnostic, not precise population variance estimates.', '',
              '| System | Edit | N | Same MAD | Edit MAD | Excess (question interval) | Nested interval |',
              '|---|---|---:|---:|---:|---:|---:|']
    for name, r in report['e2'].items():
        if name.endswith(('/lambda', '/weight_of_evidence')): continue
        for typ, s in r['transformations'].items():
            x = s['excess_mad']
            ni = '--' if x['nested_lo'] is None else f"[{x['nested_lo']:.3f}, {x['nested_hi']:.3f}]"
            lines.append(f"| {name} | {typ} | {s['complete_pairs']} | {estimate(s['same_mad'],3,False)} | {estimate(s['transformed_mad'],3,False)} | {estimate(x,3)} | {ni} |")
    lines += ['', '## E3: matched rubric, input and resolution', '',
              'Every rating mean requires all three original sample indices. Pairwise results require both orders. '
              'Core tables use first aggregates. Counts and LCS use identical mined graphs.', '',
              '| System | Increase rise | Joint | ORDER kept | CONTROL kept |', '|---|---:|---:|---:|---:|']
    for name, r in report['e3']['systems'].items():
        if name.endswith(('/lambda', '/weight_of_evidence')): continue
        lines.append('| '+name+' | '+' | '.join(estimate(x) for x in [get_stat(r,'increase','r'),r['joint'],get_stat(r,'ORDER','t'),get_stat(r,'CONTROL','t')])+' |')
    lines += ['', 'Paired differences below are percentage points on common available Increase pairs.', '',
              '| Model | Contrast (second minus first) | Rise difference | N |', '|---|---|---:|---:|']
    for model, contrasts in report['e3']['paired_differences'].items():
        for label, r in contrasts.items():
            x = r['increase']; lines.append(f"| {model} | {label} | {estimate(x)} | {x['n']} |")
    lines += ['', '## Collection and provenance', '',
              f"Gateway accounted total including interrupted-call reserve: ${cov['gateway_accounted_with_abort_reserve']:.2f}. "
              'Provider-reported CB costs and token counts are listed separately below; absent cost metadata is unpriced, not free.', '',
              '| Population / task / condition | Valid / planned | Attempts | Input tokens | Output tokens | Reported USD (priced calls) |',
              '|---|---:|---:|---:|---:|---:|']
    for label, g in sorted(cov['groups'].items()):
        price = f"{g['reported_cost']:.3f} ({g['reported_cost_calls']})" if g['reported_cost_calls'] else 'unpriced'
        lines.append(f"| {label} | {g['valid']}/{g['expected']} | {g['attempts']} | {g['prompt_tokens']} | {g['completion_tokens']} | {price} |")
    lines += ['', 'The JSON report additionally contains per-type/rung-step estimates, exact equality and cancellation, '
              'replicate-level ordering, paired matched-graph controls, readout sensitivity, structural checks, '
              'validator rejection flags, missing keys, requested/served model provenance and log snapshot hashes.', '']
    (root/'REPORT.md').write_text('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=E.DEFAULT_CONFIG)
    args = ap.parse_args()
    a = Analysis(E.config(args.config))
    coverage = a.coverage()
    audit = a.surface_audit()
    a.aggregate()
    report = dict(created_utc=E.utc(), config_sha256=a.c['_hash'],
                  configurations=a.c['models'],
                  amendment_sha256=a.c.get('_amendment_sha256'), snapshots=a.snapshots,
                  supplemental_amendment_sha256=a.c.get('_supplemental_amendment_sha256'),
                  replacement_amendment_sha256=a.c.get('_replacement_amendment_sha256'),
                  panel_sha256=E.digest((a.root/'panel.json').read_bytes()),
                  manifest_sha256=E.digest((a.ext/'manifest.json').read_bytes()),
                  coverage=coverage, surface_audit=audit)
    print('E1 analysis', flush=True); report['e1'] = a.experiment1(audit)
    print('E2 analysis', flush=True); report['e2'] = a.experiment2()
    print('E3 analysis', flush=True); report['e3'] = a.experiment3()
    a.write_scores()
    E.dump(a.root/'analysis.json', report)
    write_report(report, a.root)
    print('Wrote', a.root/'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
