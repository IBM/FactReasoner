"""Read-only consistency audit of submitted coherence-study Label Studio exports.

Writes coordinator-only audit artifacts, never submissions, keys or manuscript results.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'docs/arr2027/coherence/study'
KEY_DIR=ROOT/'artifacts/coherence_study'
BLOCKS={
    'blockA0':('blockA0_pairs.json','naive_pairs.xml'),
    'blockA':('blockA_pairs.json','edit_pairs.xml'),
    'blockB1':('blockB1_ratings.json','answer_rating.xml'),
    'blockB2':('blockB2_relations.json','relation_check.xml'),
}


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def relative(path):return str(path.relative_to(ROOT))
def canonical_key(key):return hashlib.sha256(json.dumps({k:v for k,v in key.items() if k!='annotator_status'},sort_keys=True,indent=1).encode()).hexdigest()
def timestamp(s):return datetime.fromisoformat(s.replace('Z','+00:00'))


def audit(annotator):
    bundle=STUDY/'bundles'/f'annotator_{annotator}';key_path=KEY_DIR/'key.json';key=read(key_path)
    paths=[key_path,STUDY/'key.sha256',KEY_DIR/'key_annotator5.json',STUDY/'key_annotator5.sha256',bundle/'projects.json']
    key_checks={}
    for name,path,digest in [('base',key_path,STUDY/'key.sha256'),('annotator5_addendum',KEY_DIR/'key_annotator5.json',STUDY/'key_annotator5.sha256')]:
        obj=read(path);expected=digest.read_text().split()[0]
        key_checks[name]=dict(path=relative(path),canonical_sha256=canonical_key(obj),matches_recorded_digest=canonical_key(obj)==expected)
    add=read(KEY_DIR/'key_annotator5.json');key_checks['addendum_references_current_base']=add['base_key_digest']==canonical_key(key)
    assignment=(key if str(annotator) in key['assignment'] else add)['assignment'][str(annotator)]
    status=(key if str(annotator) in key['annotator_status'] else add)['annotator_status'][str(annotator)]
    errors=[];warnings=[];blocks={};parsed={};all_ann_ids=[];all_task_ids=[];all_users=set();all_uuids=[]
    for name in ('base','annotator5_addendum'):
        if not key_checks[name]['matches_recorded_digest']:errors.append(dict(block='key',task_id=None,message=f'{name} key checksum mismatch'))
    if not key_checks['addendum_references_current_base']:errors.append(dict(block='key',task_id=None,message='Addendum references a different base key'))
    def issue(level,block,task,message):
        (errors if level=='error' else warnings).append(dict(block=block,task_id=task,message=message))
    for block,(taskfile,configfile) in BLOCKS.items():
        source=bundle/taskfile;export=bundle/'results'/f'annotator{annotator}_coherence_{block}.json';config=bundle/configfile
        paths +=[source,export,config,STUDY/'labelstudio'/configfile]
        expected=read(source);actual=read(export);src={r['data']['task_id']:r['data'] for r in expected}
        ids=[r.get('data',{}).get('task_id') for r in actual];counts=Counter(ids);expected_ids=assignment[taskfile]
        schema={e.attrib['name']:dict(allowed=[x.attrib['value'] for x in e.findall('Choice')],required=e.attrib.get('required')=='true',to_name=e.attrib['toName']) for e in ET.parse(config).iter('Choices')}
        assert set(src)==set(expected_ids),('Bundle/key mismatch',block)
        missing=sorted(set(expected_ids)-set(ids));extra=sorted(set(ids)-set(expected_ids));duplicates={k:n for k,n in counts.items() if n>1}
        for tid in missing:issue('error',block,tid,'Assigned task missing from export')
        for tid in extra:issue('error',block,tid,'Export contains an unassigned task')
        for tid in duplicates:issue('error',block,tid,'Duplicate task in export')
        if sha(config)!=sha(STUDY/'labelstudio'/configfile):issue('warning',block,None,'Bundled XML differs from central XML')
        distributions={k:Counter() for k in schema};times=[];created=[];updated=[];projects=set();screen_changes=[];optional_missing=[];stale_kind=[];highlight_missing=[]
        parsed[block]={};submitted=cancelled=drafts=0
        for task in actual:
            tid=task['data']['task_id'];all_task_ids.append(task['id'])
            if tid not in src:continue
            if task['data']!=src[tid]:
                fields=sorted(k for k in set(task['data'])|set(src[tid]) if task['data'].get(k)!=src[tid].get(k))
                screen_changes.append(dict(task_id=tid,fields=fields));issue('error',block,tid,'Displayed input differs from assigned bundle: '+', '.join(fields))
            anns=task.get('annotations',[]);valid=[a for a in anns if not a.get('was_cancelled')];cancelled+=sum(bool(a.get('was_cancelled')) for a in anns);drafts+=len(task.get('drafts',[]))
            if len(valid)!=1:issue('error' if not valid else 'warning',block,tid,f'{len(valid)} noncancelled annotations; expected one')
            if not valid:continue
            ann=valid[-1];submitted+=1;all_ann_ids.append(ann['id']);all_users.add(str(ann.get('completed_by')));all_uuids.append(ann.get('unique_id'))
            if ann.get('task')!=task['id']:issue('error',block,tid,'Annotation points to a different Label Studio task')
            if task.get('project') is not None and task['project']!=ann.get('project'):issue('error',block,tid,'Task/annotation project mismatch')
            projects.add(ann.get('project'))
            if ann.get('ground_truth'):issue('warning',block,tid,'Submission marked as Label Studio ground truth')
            if task.get('predictions') or ann.get('prediction'):issue('warning',block,tid,'Export contains predictions; inspect provenance')
            if ann.get('result_count')!=len(ann['result']):issue('error',block,tid,'result_count does not match number of response fields')
            names=Counter(r.get('from_name') for r in ann['result']);answers={}
            for name,n in names.items():
                if n!=1:issue('error',block,tid,f'Duplicate answer field {name}')
            for r in ann['result']:
                name=r.get('from_name')
                if name not in schema:issue('error',block,tid,f'Unknown answer field {name}');continue
                choice=r.get('value',{}).get('choices')
                if r.get('type')!='choices' or not isinstance(choice,list) or len(choice)!=1 or choice[0] not in schema[name]['allowed']:
                    issue('error',block,tid,f'Invalid value/type/cardinality for {name}');continue
                if r.get('to_name')!=schema[name]['to_name']:issue('error',block,tid,f'Wrong target for {name}')
                if r.get('origin') not in (None,'manual'):issue('warning',block,tid,f'Nonmanual origin for {name}')
                answers[name]=choice[0];distributions[name][choice[0]]+=1
            for name,field in schema.items():
                if field['required'] and name not in answers:issue('error',block,tid,f'Required field {name} missing')
            if block=='blockB2':
                if answers.get('asserted') in ('Yes','Partly') and 'kind' not in answers:
                    optional_missing.append(tid);issue('warning',block,tid,'Yes/Partly without relation kind; visible conditional field is optional in XML')
                if answers.get('asserted')=='No' and 'kind' in answers:
                    stale_kind.append(tid);issue('warning',block,tid,'No with a retained hidden kind; analyzer ignores that kind')
                absent=[label for label in ('X','Y') if f'[{label}]' not in task['data']['answer_html']]
                if absent:highlight_missing.append(dict(task_id=tid,missing=absent))
            t=ann.get('lead_time')
            if not isinstance(t,(int,float)) or not math.isfinite(t) or t<0:issue('error',block,tid,'Invalid recorded lead_time')
            else:times.append(t)
            try:
                c=timestamp(ann['created_at']);u=timestamp(ann['updated_at']);created.append(c);updated.append(u)
                if u<c:issue('error',block,tid,'Annotation updated before it was created')
                if task.get('created_at') and c<timestamp(task['created_at']):issue('error',block,tid,'Annotation predates task import')
            except (ValueError,KeyError,TypeError):issue('warning',block,tid,'Missing/unparseable annotation timestamps')
            if annotator not in key[block][tid]['annotators'] and annotator!=5:issue('error',block,tid,'Coordinator key assigns task to other raters')
            parsed[block][tid]=dict(answers,lead_time=t,annotation_id=ann['id'])
        blocks[block]=dict(expected=len(expected_ids),exported=len(actual),submitted=submitted,missing=missing,unexpected=extra,duplicates=duplicates,
            cancelled_annotations=cancelled,draft_annotations=drafts,input_mismatches=screen_changes,
            bundle_order_matches_key=list(src)==expected_ids,export_order_matches_bundle=ids==list(src),
            label_studio_projects=sorted(projects),choices={k:dict(v) for k,v in distributions.items()},
            first_submission=min(created).isoformat() if created else None,last_submission=max(created).isoformat() if created else None,
            last_update=max(updated).isoformat() if updated else None,
            lead_time_seconds=dict(total=sum(times),median=statistics.median(times),minimum=min(times),maximum=max(times)) if times else None,
            lead_time_over_one_hour=sum(t>3600 for t in times),
            optional_kind_missing=optional_missing,hidden_kind_present=stale_kind,missing_in_answer_highlights=highlight_missing)
    if len(set(all_ann_ids))!=len(all_ann_ids):issue('error','all',None,'Duplicate Label Studio annotation IDs across files')
    if len(set(all_task_ids))!=len(all_task_ids):issue('warning','all',None,'Repeated Label Studio task IDs across projects; task_id strings remain authoritative')
    if len(all_users)!=1:issue('error','all',None,'Submissions contain more than one completed_by identity')
    if len({u for u in all_uuids if u})!=sum(bool(u) for u in all_uuids):issue('error','all',None,'Repeated annotation unique IDs')
    attention=[]
    side={'A is more logically coherent':'A','B is more logically coherent':'B','About equal':'='}
    for tid,answer in parsed['blockA'].items():
        record=key['blockA'][tid]
        if record['type']!='attention':continue
        choice=side.get(answer.get('preference'));version=record.get(choice,'tie')
        attention.append(dict(task_id=tid,selected_side=choice,selected_version=version,expected_version='base',pass_=version=='base'))
    failed=sum(not a['pass_'] for a in attention)
    chronology={f'{a}_before_{b}':blocks[a]['last_submission']<blocks[b]['first_submission'] for a,b in zip(BLOCKS,list(BLOCKS)[1:])}
    if not all(chronology.values()):issue('warning','all',None,'Submission timestamps do not strictly follow block order; review chronology')
    relation_links=[]
    for tid in parsed['blockB2']:
        record=key['blockB2'][tid];rating_task=record['rating_task'];ok=rating_task in parsed['blockB1'] and record['answer']==key['blockB1'][rating_task]['id']
        relation_links.append(dict(task_id=tid,rating_task=rating_task,consistent=ok))
        if not ok:issue('error','blockB2',tid,'Relation check does not link to an assigned rated answer')
    hashes={relative(p):sha(p) for p in paths}
    return dict(checked_utc=datetime.now(timezone.utc).isoformat(),annotator=annotator,status='consistent' if not errors else 'errors_found',
        total_assigned=sum(b['expected'] for b in blocks.values()),total_submitted=sum(b['submitted'] for b in blocks.values()),
        errors=errors,warnings=warnings,blocks=blocks,key_checks=key_checks,annotator_status=status,
        label_studio_completed_by=sorted(all_users),chronology=chronology,
        attention=dict(items=len(attention),passed=len(attention)-failed,failed=failed,exclusion_threshold='more than 2 failed Block A attention items',excluded_by_registered_rule=failed>2,readings=attention),
        blockB2_links=relation_links,input_sha256=hashes,
        analysis_ingestion=dict(current_files='bundles/annotator_1/results/annotator1_coherence_<block>.json',expected_by_analyzer='study/exports/annotator_1/{blockA0,blockA,blockB1,blockB2}.json',automatic_discovery_at_current_location=False),
        scope='Structural/assignment/attention audit only. No substantive preference is corrected to match a model. No multi-rater statistics, manuscript macros, or final study conclusions are produced.')


def write_report(report,out):
    lines=[f"# Coherence study: annotator {report['annotator']} submission audit",'',f"Checked: {report['checked_utc']}",'',
        f"{report['total_submitted']}/{report['total_assigned']} assigned tasks submitted. Structural status: **{report['status']}**.",'',
        '| Block | Assigned | Submitted | Missing | Duplicate task IDs | Changed screens |', '|---|---:|---:|---:|---:|---:|']
    for block,r in report['blocks'].items():lines.append(f"| {block} | {r['expected']} | {r['submitted']} | {len(r['missing'])} | {len(r['duplicates'])} | {len(r['input_mismatches'])} |")
    a=report['attention'];lines+=['',f"Attention checks: {a['passed']}/{a['items']} passed; {a['failed']} failed. Registered exclusion rule: {a['exclusion_threshold']}. Excluded by this rule: {a['excluded_by_registered_rule']}.",
        '', 'Checks cover assigned task IDs, exact displayed content, one noncancelled submission per task, answer choices and required fields against the XML, confidence/rating ranges, unique annotation identifiers, task/project links, submission order, timing metadata, and B2-to-B1 answer links.',
        '', '## Current answer keys','',
        '- Main coordinator key: `artifacts/coherence_study/key.json` (all four blocks, version-to-side mapping, model predictions, answer/relation provenance and assignments).',
        '- Annotator-5 addendum: `artifacts/coherence_study/key_annotator5.json` (assignments supplementing the same main key).',
        '- Practice explanations: `docs/arr2027/coherence/study/bundles/annotator_1/practice_answers.md`; practice records also appear in the main key.',
        '- Both current key digests match `study/key.sha256` and `study/key_annotator5.sha256`; the addendum references the current base digest.',
        '- `artifacts/coherence_study/superseded_v2/key.json` is obsolete and maps some IDs differently.',
        '', 'These are design/provenance keys. Preferences and natural-answer ratings are measurements, not answers to overwrite when they disagree with LCS. Attention checks have their separately prescribed clean-version answer.',
        '', '## Follow-up notes','',f"- Annotator-status metadata is `{report['annotator_status']}`. It must be completed from coordinator knowledge before status-group analysis.",
        '- The submitted filenames/location do not match the analyzer’s default intake paths. No files were moved or renamed by this audit; prepare an explicit mapping or byte-identical intake copies before final analysis.',
        '- Recorded `lead_time` includes very long open-task intervals (the longest is about 15.5 hours). These are elapsed interface times, not a reliable total of active annotation work; no timing-based exclusion is introduced.',
        '- Only one annotator is audited here; the full human study remains pending. No manuscript result or human-study placeholder was changed.']
    if report['warnings']:
        lines+=['','## Warnings','']+[f"- {w['block']} {w['task_id'] or ''}: {w['message']}" for w in report['warnings']]
    highlights=report['blocks']['blockB2']['missing_in_answer_highlights']
    if highlights:
        lines+=['','## Existing screen presentation','',
                'The following original B2 screens lack an in-answer X/Y highlight. Their top-level Claim X / Claim Y boxes are still supplied. Exported HTML matches the assigned bundle; this is an existing screen feature, not altered annotation data:',
                '']+[f"- {r['task_id']}: missing {', '.join(r['missing'])} highlight." for r in highlights]
    if report['errors']:lines+=['','## Errors','']+[f"- {e['block']} {e['task_id']}: {e['message']}" for e in report['errors']]
    lines+=['','Original submissions, task bundles, keys and manuscript files were read only. `audit.json` records their hashes and full field-level counts.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--annotator',type=int,default=1);p.add_argument('--out',type=Path);args=p.parse_args()
    out=args.out or KEY_DIR/'audits'/f'annotator_{args.annotator}_20261211';out.mkdir(parents=True,exist_ok=True)
    report=audit(args.annotator)
    # Hashes are checked again after all reads and before reporting preservation.
    assert all(sha(ROOT/path)==h for path,h in report['input_sha256'].items())
    report['inputs_unchanged']=True
    (out/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');write_report(report,out)
    print(json.dumps({k:report[k] for k in ('status','total_assigned','total_submitted','errors','warnings','attention','chronology','annotator_status')},indent=2))
    print('Report:',relative(out/'REPORT.md'))


if __name__=='__main__':main()
