"""Render fresh-experiment appendix tables from a fixed analysis.json snapshot.

No API calls. Does not regenerate historical reference results or human-study files.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path

import locobench_experiments as E
from locobench_experiments_analysis import estimate, get_stat
from locobench_model_names import PANEL_NAMES as LABELS
from locobench_review_followup import table, tex, fmt

SCORES = {'rating_truth_5': 'Rating/truth', 'pair_truth': 'Pair/truth', 'lcs': 'LCS',
          'count': 'Signed count', 'weighted': 'Weighted count', 'length': 'Length',
          'markers': 'Markers', 'composite_full': 'Composite/full'}


def name(system):
    model, score = system.split('/')
    return tex(LABELS.get(model, model.title())+' / '+SCORES.get(score, score))


def value_n(summary, group, outcome):
    x = get_stat(summary, group, outcome)
    return f"{estimate(x,1,False)} ({x.get('n',0)})"


def render(report, out):
    out.mkdir(parents=True, exist_ok=True)
    (out/'prompts').mkdir(exist_ok=True)
    for filename, prompt in [('EXPERIMENT_RUBRIC',E.RUBRIC), ('EXPERIMENT_GENERATION',E.GENERATION),
                             ('EXPERIMENT_VALIDATION',E.VALIDATION)]:
        (out/'prompts'/(filename+'.txt')).write_text(prompt.strip()+'\n')
    cov, audit = report['coverage'], report['surface_audit']
    macros = {}
    def macro(k, v): macros[k] = str(v)
    macro('CollectionStatus', ('Collection finished under the fixed three-attempt limit.'
         if cov['collection_finished'] else r'\textbf{Collection in progress:} these tables are an explicitly incomplete snapshot.'))
    macro('ValidCalls', f"{cov['valid']:,}"); macro('PlannedCalls', f"{cov['expected']:,}")
    macro('PendingCalls', f"{cov['pending']:,}"); macro('ExhaustedCalls', cov['exhausted'])
    macro('Admitted', audit['admitted_responses']); macro('Candidates', audit['candidate_responses'])
    macro('Contrasts', audit['contrasts']); macro('FullFamilies', len(audit['complete_factorial_families']))
    macro('MarkerChanged', audit['marker_paraphrases_changing_lexicon_count'])
    macro('GatewayCost', f"{cov['gateway_accounted_with_abort_reserve']:.2f}")
    macro('StoppedDeepseekCalls', cov.get('discontinued',{}).get('deepseek',{}).get('valid',0))
    model_tags = [('gpt6','Gpt'), ('gptoss','Oss'), ('deepseek_off','Deepseek'),
                  ('glm','Glm'), ('nemotron_off','Nemotron'),
                  ('inkling_off','Inkling'), ('muse_none','Muse')]
    for model, tag in model_tags:
        for score, stag in [('lcs','Lcs'), ('rating_truth_5','Coarse'), ('rating_truth_101','Fine'), ('pair_truth','Pair')]:
            r = report['e3']['systems'][f'{model}/{score}']
            for group, outcome, metric in [('increase','r','Rise'), ('ORDER','t','Order'), ('CONTROL','t','Control')]:
                macro(tag+stag+metric, estimate(get_stat(r,group,outcome),1,False))
            macro(tag+stag+'Joint', estimate(r['joint'],1,False))
        for score, stag in [('lcs','Lcs'), ('rating_truth_5','Rating')]:
            r = report['e2'][f'{model}/{score}']
            for typ, d in r['transformations'].items():
                x = d['excess_mad']; suffix=typ.title()
                macro(tag+stag+suffix+'Excess', fmt(x['value'],3))
                macro(tag+stag+suffix+'Nested', f"[{fmt(x['nested_lo'],3)}, {fmt(x['nested_hi'],3)}]")
        differences = report['e3']['paired_differences'][model]
        for key, suffix in [('rating_truth_101-minus-rating_truth_5','ResolutionGain'),
                            ('pair_truth-minus-pair_claims','TruthPairGain'),
                            ('rating_truth_5-minus-rating_claims_5','TruthRatingGain')]:
            macro(tag+suffix, estimate(differences[key]['increase']))
    # Synthesis uses paired contrasts, including Inkling's reduced common population.
    macro('ModelCount', len(model_tags))
    resolution = [report['e3']['paired_differences'][m]['rating_truth_101-minus-rating_truth_5']
                  for m, _ in model_tags]
    macro('ResolutionPositiveIntervals', sum(d['increase']['lo'] > 0 for d in resolution))
    for suffix, values in [
        ('ResolutionGain', [d['increase']['value'] for d in resolution]),
        ('ResolutionControlLoss', [-d['CONTROL']['value'] for d in resolution]),
        ('SurfaceLcsRise', [get_stat(report['e1']['systems'][m+'/lcs'][regime], 'increase', 'r')['value']
                            for m, _ in model_tags for regime in ('matched_short','matched_long')]),
        ('LcsWeightedDifference', [report['e3']['paired_differences'][m]['lcs-minus-weighted']['increase']['value']
                                   for m, _ in model_tags]),
    ]:
        macro(suffix+'Min', fmt(min(values),1)); macro(suffix+'Max', fmt(max(values),1))
    macro('GlmGraphMissing', sum(len(g['exhausted']) for label, g in cov['groups'].items()
                               if label.split('/')[0] == 'glm' and label.split('/')[2] == 'graph'))
    macro('GlmCoreRisePairs', get_stat(report['e3']['systems']['glm/lcs'],'increase','r')['n'])
    macro('GlmRepeatResponses', report['e2']['glm/lcs']['complete_responses'])
    for typ in ('ORDER','CONTROL'):
        macro('GlmRepeat'+typ.title()+'Pairs', report['e2']['glm/lcs']['transformations'][typ]['complete_pairs'])
    for regime, tag in [('matched_short','Short'), ('matched_long','Long')]:
        macro('GlmSurface'+tag+'Pairs', get_stat(report['e1']['systems']['glm/lcs'][regime],'increase','r')['n'])
    (out/'numbers_experiments.tex').write_text('% Generated from analysis.json; no manual numbers.\n'+
        '\n'.join(r'\newcommand{\ex'+k+'}{'+v+'}' for k,v in macros.items())+'\n')

    rows = []
    for typ, g in audit['by_type_regime'].items():
        rows.append([typ]+[f"{g[v]['admitted']}/{g[v]['candidates']}" for v in E.REGIMES])
    table(out/'tab_experiments_admission.tex','tab:ex-admission',
        r'Extension admission by primary type and surface regime (admitted/candidate responses). '
        r'The full 36-family candidate set contains three rungs per regime. Admission was frozen '
        r'before extension scoring; failed families were not replaced. No family has all nine '
        r'cells, or all six short/long cells, admitted.',
        ['Type','Short','Long','Original length'],rows)

    rows_inc, rows_inv = [], []
    for system, g in report['e1']['systems'].items():
        model, score = system.split('/')
        if score not in SCORES or (model == 'gold' and score != 'lcs'): continue
        rows_inc.append([name(system)]+[estimate(get_stat(g[k],'increase','r'),0)
            for k in ('matched_short','matched_long','length_favors_earlier','length_favors_later')])
        rows_inv.append([name(system)]+[estimate(get_stat(g[k],'invariant','t'),0)
            for k in ('length_invariance','marker_paraphrase')])
    table(out/'tab_experiments_surface_rise.tex','tab:ex-surface-rise',
        r'Increase rise percentages with 95\% question-cluster intervals on admitted extension pairs. '
        r'Short/long are matched within pair (26/17 eligible pairs); crossed conditions favor '
        r'the earlier/later rung in length (22/20). These columns have different admitted populations; '
        r'they are not paired estimates of a length effect. Table~\ref{tab:ex-surface-paired} uses common cells. '
        r'Gold is a design sanity check. Boundary bootstrap intervals can collapse and do not imply population certainty. '
        r'Missing calls further reduce available counts (Table~\ref{tab:ex-coverage}).',
        ['System','Short','Long','Earlier longer','Later longer'],rows_inc,chunk=25)
    table(out/'tab_experiments_surface_kept.tex','tab:ex-surface-kept',
        r'Exact kept percentages with 95\% intervals for same-graph short/long pairs (43 eligible) '
        r'and original-length paraphrases (65 eligible). Only 47 of the latter change the full-response '
        r'lexicon count. They test marker-neutralizing paraphrases, not an isolated token intervention. '
        r'Fresh extraction/rating noise contributes to these changes; E2 evaluates that noise on the original panel.',
        ['System','Short vs. long','Original vs. paraphrase'],rows_inv,chunk=25)
    rows = []
    for system, g in report['e1']['paired_crossings'].items():
        if system.split('/')[1] not in ('lcs','rating_truth_5','pair_truth'): continue
        a = g['matched_long-minus-matched_short']; b=g['length_favors_later-minus-length_favors_earlier']
        rows.append([name(system),a['n'],estimate(a),b['n'],estimate(b)])
    table(out/'tab_experiments_surface_paired.tex','tab:ex-surface-paired',
        r'Paired differences in Increase rise (points, 95\% intervals) using the same family/rung '
        r'cells in both conditions. $N$ counts common pairs. The sparse admitted overlap limits '
        r'inference; no complete factorial analysis is available.',
        ['System',r'$N$','Long minus short',r'$N$','Later-long minus earlier-long'],rows)

    rows = []
    for system, r in report['e2'].items():
        if system.split('/')[1] not in ('lcs','rating_truth_5'): continue
        for typ, x in r['transformations'].items():
            v=x['excess_mad']
            nested='--' if v['nested_lo'] is None else f"[{v['nested_lo']:.3f}, {v['nested_hi']:.3f}]"
            rows.append([name(system),typ,x['complete_pairs'],estimate(x['same_mad'],3,False),
                estimate(x['transformed_mad'],3,False),estimate(v,3),nested])
    table(out/'tab_experiments_repeats.tex','tab:ex-repeats',
        r'Independent complete-evaluator repeats: identical-text MAD, transformed-text MAD and their '
        r'difference. Ratings are normalized to $[0,1]$; LCS is in its native $[0,1]$ scale. '
        r'Question intervals condition on three observed aggregates. The final column also resamples '
        r'two distinct aggregates per response within each sampled question; it is a limited small-run '
        r'sensitivity interval. $N$ counts complete transformation pairs (36 ORDER, 144 CONTROL eligible).',
        ['System','Edit',r'$N$','Same','Edit','Excess [question CI]','Nested interval'],rows,chunk=20)
    rows = []
    for system, r in report['e2'].items():
        if system.split('/')[1] not in ('lcs','rating_truth_5'): continue
        for rep, s in enumerate(r['replicates']):
            rows.append([name(system),rep+1,value_n(s,'increase','r'),estimate(s['joint'],1,False),
                         value_n(s,'ORDER','t'),value_n(s,'CONTROL','t')])
    table(out/'tab_experiments_repeat_rates.tex','tab:ex-repeat-rates',
        r'Strict ordering and exact kept rates across the three disjoint aggregates. Each configuration '
        r'uses only responses complete in all three repeats, so replicate differences do not reflect changing '
        r'coverage. Parentheses give available pair counts. Joint requires all three rung comparisons.',
        ['System','Run','Rise (N)','Joint','ORDER (N)','CONTROL (N)'],rows,chunk=24)

    rows = []
    for system, r in report['e3']['systems'].items():
        model, score = system.split('/')
        if score in ('lambda','weight_of_evidence'): continue
        if score.startswith('rating_'):
            _, condition, scale=score.split('_'); label=condition+(' / 1--5' if scale=='5' else ' / 0--100')
        elif score.startswith('pair_'): label='pair / '+score[5:]
        else: label=SCORES[score]
        rows.append([tex(LABELS[model]),tex(label),value_n(r,'increase','r'),
            f"{estimate(r['joint'],1,False)} ({r['joint']['n']})",value_n(r,'ORDER','t'),value_n(r,'CONTROL','t')])
    table(out/'tab_experiments_factorial.tex','tab:ex-factorial',
        r'Matched-rubric input and resolution experiment. Percentages with available pair counts '
        r'(joint: complete ladder counts). Ratings are means of three; pairwise uses both orders; '
        r'graph scores share one five-sample aggregate. Core eligible counts are 108 Increase, '
        r'36 ORDER, 144 CONTROL pairs and 36 increasing ladders. DeepSeek uses reasoning disabled, a supplemental '
        r'coverage diagnostic; the default-reasoning run was stopped by request and is excluded. '
        r'Nemotron disables reasoning; Inkling and Muse use the lowest requested effort and still reason. These protocols have different '
        r'call budgets and are not equal-cost comparisons.',
        ['Model','Condition','Rise (N)','Joint (N)','ORDER (N)','CONTROL (N)'],rows,chunk=24)
    rows = []
    for model, g in report['e3']['paired_differences'].items():
        for key, d in g.items():
            if key.startswith('lcs-minus-'): continue
            b,a=key.split('-minus-')
            def compact(s): return s.replace('rating_','').replace('pair_','pair/').replace('_101','/100').replace('_5','/5')
            rows.append([tex(LABELS[model]),tex(compact(b))+r' $-$ '+tex(compact(a)),d['increase']['n'],
                         estimate(d['increase']),estimate(d['ORDER']),estimate(d['CONTROL'])])
    table(out/'tab_experiments_factorial_paired.tex','tab:ex-factorial-paired',
        r'Paired changes under fixed rubric (points, 95\% question-cluster intervals). Positive values '
        r'mean greater Increase rise or greater exact invariance kept. Each contrast uses common '
        r'available pairs; $N$ is the Increase denominator. All secondary intervals are unadjusted.',
        ['Model','Contrast',r'$N$','Rise difference','ORDER difference','CONTROL difference'],rows,chunk=22)

    rows=[]
    for system,r in report['e3']['systems'].items():
        model,score=system.split('/')
        if not score.startswith('pair_'): continue
        row=[tex(LABELS[model]),score[5:]]
        for group in ('increase','ORDER','CONTROL'):
            g=r.get(group,{})
            cats=g.get('answer_categories',{})
            row.append(f"{cats.get('equal_both',0)}/{cats.get('cancel',0)}/{sum(cats.values())}")
        rows.append(row)
    table(out/'tab_experiments_pairwise.tex','tab:ex-pairwise',
        r'Pairwise equality decomposition under the shared rubric. Each cell is explicit equality '
        r'in both orders / cancellation of opposed preferences / available pairs. The first two '
        r'counts sum to net ties. Cancellation alone does not distinguish positional effects from '
        r'stochastic variation. Table~\ref{tab:ex-factorial} reports net rise and kept.',
        ['Model','Input','Increase: E/C/N','ORDER: E/C/N','CONTROL: E/C/N'],rows)

    rows = []
    for model, g in report['e3']['paired_differences'].items():
        for key in ('lcs-minus-count','lcs-minus-weighted','lcs-minus-rating_truth_5','lcs-minus-rating_truth_101','lcs-minus-pair_truth'):
            d=g[key]
            rows.append([tex(LABELS[model]),tex(key.replace('lcs-minus-','LCS minus ').replace('_',' ')),
                         d['increase']['n'],estimate(d['increase']),estimate(d['ORDER']),estimate(d['CONTROL'])])
    table(out/'tab_experiments_score_controls.tex','tab:ex-score-controls',
        r'LCS minus matched controls on common available comparisons (points, 95\% intervals). '
        r'Count and weighted count use exactly the same graphs and weights as LCS. The rating '
        r'and pairwise rows are protocol comparisons, not isolated tests of the scoring function.',
        ['Model','Comparison',r'$N$','Rise difference','ORDER difference','CONTROL difference'],rows,chunk=25)

    groups=defaultdict(lambda: dict(expected=0,valid=0,attempts=0,prompt_tokens=0,completion_tokens=0,reported_cost=0.,reported_cost_calls=0))
    for label,g in cov['groups'].items():
        model,pop,task,*_=label.split('/')
        if pop=='-' or model in cov.get('discontinued',{}): continue
        for k in groups[(model,pop,task)]: groups[(model,pop,task)][k]+=g[k]
    rows=[]
    for (model,pop,task),g in sorted(groups.items()):
        cost='unpriced' if not g['reported_cost_calls'] else f"{g['reported_cost']:.2f} ({g['reported_cost_calls']})"
        rows.append([tex(LABELS[model]),pop+'/'+task,f"{g['valid']}/{g['expected']}",g['attempts'],
                     f"{g['prompt_tokens']/1e6:.2f}",f"{g['completion_tokens']/1e6:.2f}",cost])
    table(out/'tab_experiments_coverage.tex','tab:ex-coverage',
        r'Evaluator coverage and resources. Attempts include provider errors, invalid answers and '
        r'truncations; local blocked DNS lookups are excluded. Tokens are millions, including '
        r'unsuccessful responses. USD is provider-reported cost, with the number of priced calls in '
        r'parentheses; unpriced is not zero cost. Exhausted calls comprise '
        r'\exGlmGraphMissing{} GLM graph calls, seven Inkling ratings and one gpt-oss pair call. '
        r'The discontinued DeepSeek-default records are retained separately and '
        r'excluded from this active-configuration table.',
        ['Model','Population/task','Valid/planned','Attempts','Input M','Output M','USD (calls)'],rows,chunk=18)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json',type=Path,default=E.config()['_root']/'analysis.json')
    ap.add_argument('--out',type=Path,default=E.REPO/'docs/arr2027/locobench')
    args=ap.parse_args();render(json.loads(args.json.read_text()),args.out)


if __name__=='__main__': main()
