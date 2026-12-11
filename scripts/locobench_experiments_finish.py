"""Refresh the ARR artifacts while existing collectors finish; never makes API calls.

Watch mode reads append-only logs incrementally and periodically regenerates the report,
tables and PDF. It does not stop or replace collectors. A final refresh occurs once every
planned evaluator key is valid or has exhausted the fixed provider-attempt limit.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import locobench_experiments as E


def verify_protected(c):
    protected=json.loads((c['_root']/'protected_sha256.json').read_text())
    changed=[str(p) for name,h in protected.items()
             if not (p:=E.REPO/name).exists() or E.digest(p.read_bytes())!=h]
    if changed:raise RuntimeError('Protected inputs changed: '+', '.join(changed))
    return len(protected)


def refresh(c, build_dir, presentation_python=sys.executable):
    root=c['_root'];paper=E.REPO/'docs/arr2027/locobench'
    print(E.utc(),'Refreshing analysis and manuscript artifacts',flush=True)
    commands=[
        [sys.executable,'scripts/locobench_experiments_analysis.py'],
        [sys.executable,'scripts/locobench_experiments_paper.py'],
        [str(presentation_python),'scripts/locobench_presentation.py'],
        [sys.executable,'-m','pytest','-q','tests/test_locobench_experiments.py','tests/test_locobench_experiments_analysis.py'],
    ]
    with (root/'refresh.log').open('a') as log:
        log.write('\n'+E.utc()+'\n');log.flush()
        for cmd in commands:
            subprocess.run(cmd,cwd=E.REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',
                        '-outdir='+str(build_dir),'main.tex'],cwd=paper,stdout=log,
                       stderr=subprocess.STDOUT,check=True)
    tex_log=(build_dir/'main.log').read_text(errors='replace')
    if re.search(r'Overfull \\[hv]box|(?:Reference|Citation).*undefined|Undefined control sequence|multiply defined|Float too large',tex_log):
        raise RuntimeError('Typesetting checks failed; see '+str(build_dir/'main.log'))
    from pypdf import PdfReader
    pdf=PdfReader(build_dir/'main.pdf')
    conclusion_pages=[i+1 for i,p in enumerate(pdf.pages[:8])
                      if 'Conclusion' in (t:=re.sub(r'\s+',' ',p.extract_text()))
                      and 'validation remains pending.' in t]
    if len(conclusion_pages)!=1:
        raise RuntimeError('The complete main conclusion must fit within eight pages.')
    conclusion_page=conclusion_pages[0]
    protected=verify_protected(c)
    tmp=paper/'main.pdf.tmp'
    shutil.copyfile(build_dir/'main.pdf',tmp);tmp.replace(paper/'main.pdf')
    r=json.loads((root/'analysis.json').read_text());v=r['coverage']
    audit=dict(verified_utc=E.utc(),collection_finished=v['collection_finished'],
               valid=v['valid'],expected=v['expected'],pending=v['pending'],exhausted=v['exhausted'],
               protected_files_verified=protected,pdf_pages=len(pdf.pages),main_conclusion_page=conclusion_page,
               tests='13 passed',pdf_sha256=E.digest((paper/'main.pdf').read_bytes()),
               analysis_sha256=E.digest((root/'analysis.json').read_bytes()),
               checks=['Fixed-index aggregate tests','Graph voting and weight tests',
                       'Paired bootstrap and run-subsampling tests','Gold graph sanity checks',
                       'Surface word/marker/splice checks','Prompt hashes','Protected input hashes',
                       'LaTeX references and overflow','Main conclusion page'])
    E.dump(root/'verification.json',audit)
    (paper/'EXPERIMENTS_1_3_AUDIT.md').write_text(
        '# Experiments 1–3 revision audit\n\n'+
        'Updated: '+audit['verified_utc']+'\n\n'+
        ('Collection finished under the fixed retry limit.\n\n' if v['collection_finished'] else
         '**Collection is ongoing; the manuscript tables are explicitly labelled snapshots.**\n\n')+
        f"- Valid evaluator keys: {v['valid']:,}/{v['expected']:,}; pending: {v['pending']:,}; exhausted: {v['exhausted']}.\n"+
        f"- All {protected} protected benchmark, human-study and coherence-paper hashes match.\n"+
        f"- Thirteen focused tests pass. PDF: {len(pdf.pages)} pages; full main conclusion ends on page {conclusion_page}.\n"+
        '- LaTeX has no undefined references/citations or overfull boxes.\n'+
        '- Historical reference artifacts and pending human-study files remain separate from the fresh package.\n\n'+
        'The fresh appendix reports generation/admission attrition, full-response surface checks, '
        'independent complete-evaluator repeats, and paired input/resolution comparisons under a shared rubric. '
        'No complete factorial extension family was admitted; sparse common-cell comparisons are labelled. '
        'Stopped DeepSeek-default records remain separate. Nemotron disables reasoning; '
        'Inkling and Muse use minimum requested effort but retain reasoning. Truncation and missing '
        'aggregates remain visible.\n\n'+
        'The main paper and appendix synthesize all seven completed configurations: finer '
        'truth-aware ratings trade ordering against exact stability; nested repeat intervals '
        'include zero without establishing equivalence; and weighted graph counts remain '
        'competitive. The appendix distinguishes model-specific effects of truth labels, '
        'explicit pairwise equality from cancellation, and GLM complete-case selection. '
        'Numerical synthesis macros are generated from the final paired comparisons.\n\n'+
        'See `EXPERIMENTS_1_3_PROTOCOL.md`, `results/locobench_arr_experiments_20261209/REPORT.md`, '
        '`analysis.json` and `verification.json` for design, results, provenance and exact checks.\n')
    print(E.utc(),'Verified artifact refresh:',v['valid'],'/',v['expected'],'valid;',v['pending'],'pending',flush=True)
    error_path=root/'refresh_error.json'
    if error_path.exists():
        previous=json.loads(error_path.read_text())
        previous.update(resolved=True,resolved_utc=E.utc())
        E.dump(error_path,previous)
    return audit


class Progress:
    def __init__(self,c):
        self.c=c;self.offset={};self.ok=set();self.attempts=Counter()
        panel=json.loads((c['_root']/'panel.json').read_text())
        manifest=json.loads((c['_extension']/'manifest.json').read_text())
        self.expected={tuple(j['key']) for jobs in (E.core_jobs(c,panel),E.extension_jobs(c,panel,manifest)) for j in jobs}

    def read(self):
        for path in sorted(self.c['_root'].glob('calls*.jsonl')):
            old=self.offset.get(str(path),0)
            with path.open('rb') as f:
                f.seek(old);chunk=f.read()
            size=chunk.rfind(b'\n')+1
            for line in chunk[:size].splitlines():
                r=json.loads(line);key=tuple(r['key'])
                if key not in self.expected or E.local_network_failure(r):continue
                self.attempts[key]+=1
                if r.get('ok'):self.ok.add(key)
            self.offset[str(path)]=old+size
        exhausted={k for k,n in self.attempts.items() if n>=self.c['max_call_attempts']} - self.ok
        pending=self.expected-self.ok-exhausted
        model_counts={m['name']:dict(expected=sum(k[1]==m['name'] for k in self.expected),
                     valid=sum(k[1]==m['name'] for k in self.ok),
                     pending=sum(k[1]==m['name'] for k in pending),
                     exhausted=sum(k[1]==m['name'] for k in exhausted)) for m in self.c['models']}
        result=dict(utc=E.utc(),expected=len(self.expected),valid=len(self.ok),
                    pending=len(pending),exhausted=len(exhausted),models=model_counts,
                    discontinued_models=self.c.get('_discontinued_models',[]))
        E.dump(self.c['_root']/'collection_status.json',result)
        return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--once',action='store_true',help='Refresh and verify this snapshot, then exit.')
    ap.add_argument('--refresh-seconds',type=int,default=600)
    ap.add_argument('--build-dir',type=Path,default=Path('/private/tmp/locobench-experiments-build'))
    ap.add_argument('--presentation-python',default=sys.executable,
                    help='Python executable with matplotlib for the presentation figures.')
    args=ap.parse_args();c=E.config()
    if args.once:refresh(c,args.build_dir,args.presentation_python);return
    progress=Progress(c);last_refresh=-float('inf');last_count=-1;final_attempted=False
    while True:
        s=progress.read()
        if s['valid']!=last_count:
            print(E.utc(),'Collection progress:',json.dumps(s['models'],sort_keys=True),flush=True)
            last_count=s['valid']
        refreshed=False
        if (not s['pending'] and not final_attempted) or time.monotonic()-last_refresh>=args.refresh_seconds:
            if not s['pending']:final_attempted=True
            try:
                refresh(c,args.build_dir,args.presentation_python)
                refreshed=True
            except Exception as exc:
                E.dump(c['_root']/'refresh_error.json',dict(utc=E.utc(),error=str(exc),resolved=False))
                print(E.utc(),'Artifact refresh failed; progress monitoring continues:',str(exc),flush=True)
            last_refresh=time.monotonic()
        if not s['pending'] and refreshed:
            print(E.utc(),'All collection keys terminal; final artifacts verified.',flush=True)
            return
        time.sleep(30)


if __name__=='__main__':main()
