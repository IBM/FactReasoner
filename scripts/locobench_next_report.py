"""Readable completion report from the saved prospective analysis; no model calls."""
import locobench_next_common as C

MODELS=(('gpt6','GPT-6'),('gptoss','gpt-oss'),('muse_none','Muse'))


def interval(v, signed=False):
    if v['value'] is None:return 'Not estimable'
    spec='+.1f' if signed else '.1f'
    return f"{v['value']:{spec}} [{v['lo']:{spec}}, {v['hi']:{spec}}]"


def write_report(report):
    assert report['status']=='complete' and len(report['coverage'])==4500
    assert all(r['graph'] and r['rating'] for r in report['coverage'])
    lines=['# LoCoBench E4–E6 and X1: completed experiment package','',
        f"Collection status: **{report['status']}**. All 45,000 planned evaluator keys completed on 10 December 2026 at 21:52 UTC (Dublin time). The first analysis completed at 21:52:27; final offline verification and reporting followed on 11 December. No new model calls were needed for verification.",'',
        '## What the results establish','',
        'The LCS advantage over direct ratings persists on the full release with fresh samples, five calls per method and truth-aware integer 0–100 ratings. The advantage concerns the complete graph-extraction/scoring procedure. A simpler signed sum on the same graphs remains competitive with LCS. Exact score stability is still weak, particularly for gpt-oss.','',
        'Localizing the supplied text improves ordering descriptively, especially for ratings. These are oracle views that retain the full claim list; they do not show that a deployed evaluator can locate the relevant passages itself. The surface and distance construction arms remain feasibility-limited: no complete matched or distance units were admitted, and only nine decoy pairs were admitted.','',
        '## Collection and admission','',
        '| Component | Complete population | Successful evaluator calls |',
        '|---|---|---:|',
        '| E6 full release | 1,192 responses, 240 families | 35,760 |',
        '| E5a two local text views | 288 texts, 48 families; full views reuse E6 | 8,640 |',
        '| E4b decoys | 18 texts, 9 pairs | 540 |',
        '| E4b independent repeat | 2 texts, 1 admitted family | 60 |',
        '| **Total** | **Three models; 7,500 graphs and 7,500 ratings per model** | **45,000** |','',
        'All 4,500 five-call model/item/repeat groups have both complete graph and rating aggregates. There are no missing fixed-index samples. Failed attempts remain in the call log and resource accounting. Missing-outcome worst/best bounds therefore coincide with observed full-release rates.','',
        '| Construction arm | Admitted / planned families | Interpretation |',
        '|---|---:|---|',
        '| E4a matched six-cell ladders | 0 / 48 | No surface-matched ordering estimate |',
        '| E4b stance-preserving decoys | 9 / 48 | Small, selected diagnostic population |',
        '| E5b near/far six-cell units | 0 / 24 | No distance-effect estimate |',
        '| E5a local-view alignment | 48 / 48 | All selected families eligible |','',
        'All nine decoy pairs came from the assigned GPT-6.1 generator: two CHAIN, four CONFLICT and three SIGN. No score-driven replacement or post-result gate relaxation was performed. The admitted pilot examples are development diagnostics, not test evidence. Detailed attempt-level attrition is retained in `analysis.json`.','',
        '## E6: stronger single-response baseline','',
        'Joint pass means that all three responses in an improving family receive the intended strict ordering. Each method uses five fresh calls per response, on 180 improving families (175 distinct questions). Brackets are pointwise 95% question-cluster bootstrap intervals. Differences are in percentage points.','',
        '| Model | LCS joint pass (%) | Rating joint pass (%) | LCS minus rating (points) | Signed sum joint pass (%) |',
        '|---|---:|---:|---:|---:|']
    for model,name in MODELS:
        s=report['summaries'][f'E6/full/{model}/5/ALL_INCREASE']
        lines.append(f"| {name} | {interval(s['methods']['lcs']['joint'])} | {interval(s['methods']['rating']['joint'])} | {interval(s['paired']['lcs_minus_rating']['joint'],True)} | {interval(s['methods']['weighted']['joint'])} |")
    lines+=['',
        'Paired question-cluster sign-flip tests use the same family-balanced differences, with Holm correction across the nine E6 model/endpoint comparisons (joint pass, ORDER kept and CONTROL kept). All three joint-pass differences remain positive under that correction; exact adjusted values are in `analysis.json`. This does not establish an advantage unique to the LCS formula.','',
        'Exact kept is the family-balanced proportion of within-ladder score pairs equal under the fixed relative `1e-10` rule. ORDER has 60 families (58 questions); CONTROL has 236 families (227 questions). These are distinct endpoints from correct ordering.','',
        '| Model | ORDER: LCS / rating (%) | CONTROL: LCS / rating (%) |',
        '|---|---:|---:|']
    for model,name in MODELS:
        cells=[]
        for typ in ('ORDER','CONTROL'):
            s=report['summaries'][f'E6/full/{model}/5/{typ}']['methods']
            cells.append(f"{s['lcs']['kept']['value']:.1f} / {s['rating']['kept']['value']:.1f}")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines+=['','High ordering accuracy does not imply exact invariance. Small changes also count as failures under this strict tie rule; this table does not measure their practical magnitude. See [the full-release figure](full_release_comparison.pdf) for intervals.','',
        '## E5a: what surrounding prose contributes','',
        'Each contrast uses the same 48 complete families. Full views keep released formatting; local views use canonical whitespace. Both methods receive the same question and full claim list, with truth labels supplied to the rating prompt. Negative values below mean that localizing the text improves joint pass.','',
        '| Model | Full minus passages: LCS | Full minus passages: rating | Full minus windows: LCS | Full minus windows: rating |',
        '|---|---:|---:|---:|---:|']
    for model,name in MODELS:
        values=[]
        for contrast in ('full_minus_passages','full_minus_windows'):
            s=report['paired_conditions'][f'E5a/{contrast}/{model}/5']['methods']
            values.extend(interval(s[m]['joint'],True) for m in ('lcs','rating'))
        lines.append(f"| {name} | {' | '.join(values)} |")
    lines+=['',
        'All 48 families lose words in both local views, so the prespecified nontrivial-view subgroup equals the full panel. Intervals preserve the selected type/domain cells. None of the six primary LCS full-versus-local comparisons passes Holm correction at 0.05. Rating comparisons are descriptive secondary results. Similar rates do not establish equivalence; the supplied claims and oracle passage selection limit any conclusion about context. See [the context figure](context_controls.pdf).','',
        '## E4b: admitted decoys','',
        '| Model | LCS correct ordering | Rating correct ordering |',
        '|---|---:|---:|']
    for model,name in MODELS:
        s=report['summaries'][f'E4b/pair/{model}/5/ALL_INCREASE']['methods']
        lines.append(f"| {name} | {round(s['lcs']['rise']['value']*9/100)}/9 | {round(s['rating']['rise']['value']*9/100)}/9 |")
    lines+=['',
        'These nine pairs show that some accepted examples can be ordered after preserving stance and the selected surface counts. They cannot establish broad cue robustness or generalization across generators. Only one admitted family belongs to the prespecified repeat panel, so its two-text repeat is an individual diagnostic, not a stable noise estimate. Intervals in [the surface figure](surface_controls.pdf) condition on the observed admitted type/domain cells; tiny cells can give degenerate bootstrap intervals, which are not certainty about population performance. There is no estimate for E4a or E5b.','',
        '## Sampling budgets and resources','',
        'The first 1, 3 and 5 calls form nested prefixes on the same complete families. Each prefix recomputes graph voting with its own denominator. These are descriptive budget curves, not three independent replications.','',
        '| Model | LCS joint pass: 1 / 3 / 5 calls (%) | Rating joint pass: 1 / 3 / 5 calls (%) | Five-call graph / rating tokens (millions) |',
        '|---|---:|---:|---:|']
    for model,name in MODELS:
        cells=[' / '.join(f"{report['summaries'][f'E6/full/{model}/{b}/ALL_INCREASE']['methods'][method]['joint']['value']:.1f}" for b in (1,3,5)) for method in ('lcs','rating')]
        cells.append(' / '.join(f"{report['resources'][model][f'{task}/5']['accounted_tokens']/1e6:.2f}" for task in ('graph','rating')))
        lines.append(f"| {name} | {' | '.join(cells)} |")
    ledger=report['limits']
    lines+=['',
        f"The whole package accounts for **{ledger['accounted_tokens']:,} tokens** and **${ledger['accounted_usd']:.2f} gateway dollars**, including construction, validation, probes, failed attempts and conservative allowances where usage is unavailable. CB/RITS prices are unknown, not zero; this is not a total-price quote. No reservations remain in flight, and neither technical ceiling was reached.",'',
        'Equal call counts do not equalize tokens, price or reasoning effort. The graph procedure uses more accounted tokens in all three models. Requested minimum effort does not mean zero observed reasoning tokens. [Resource curves](resource_curves.pdf) show measured prefixes with pointwise intervals; input/output and reported reasoning-token coverage are retained separately in `analysis.json`.','',
        '## X1: inexpensive extraction analysis','',
        'X1 covers 11,865 retained saved graphs, keeping historical full-release, E1–E3 fresh core and extension populations separate. It excludes 56 historical records with recorded errors or incomplete sampling. Recomputed LCS matches the trusted reference to at most 8.33e-16. Historical edited/background exact recovery is 99.7%/98.0% for GPT-6, 96.8%/90.0% for gpt-oss, and 63.4%/57.9% for Llama 3.3.','',
        'These are agreements with published model-derived annotations, not human accuracy. Unassessed pairs are not false positives. Oracle repairs retain unassessed predictions and jointly change assessed structure and weights, so rescues and new failures are diagnostic rather than causal error attribution. See [the X1 report](extraction/REPORT.md), records, examples and intervals.','',
        '## Verification and remaining scope','',
        'Final checks compare exact planned and successful request keys, fixed sample indices, prompt hashes, aggregate coverage, score calculations, family denominators, resource totals and protected-file hashes. The final verification record is `final_verification.json`. The offline correction on 11 December restores the prespecified type/domain stratification for E4/E5 intervals and aligns formal tests with the reported family-balanced estimand. Original automatic analysis is retained in `analysis_before_final_verification_20261211/`; raw calls, admission, prompts and frozen construction files are unchanged.','',
        'The strongest supported addition is the full-release fine-rating comparison. Exact invariance remains weak, and broad surface/generator/distance robustness remains unresolved. The main paper and appendix have not yet incorporated this package. The human study remains pending, and its placeholders and materials are unchanged.','']
    (C.OUT/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':write_report(C.read(C.OUT/'analysis.json'))
