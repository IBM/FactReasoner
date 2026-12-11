"""Finish offline reporting after the collection controller releases its lock."""
import argparse
import fcntl
import time
import locobench_712_common as C
import locobench_712_analysis as A


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        lock=(C.OUT/'controller.lock').open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            if not args.watch:return
            time.sleep(30);continue
        try:
            status=C.read(C.OUT/'status.json') if (C.OUT/'status.json').exists() else {}
            if status.get('stage') not in ('analysis','complete'):
                if args.watch and status.get('stage')=='test_evaluation':
                    # A crash is not completion; report it for recovery.
                    C.dump(C.OUT/'completion_watch.json',dict(checked_utc=C.utc(),status='collection_controller_exited_before_analysis',stage=status.get('stage')))
                return
            original=C.read(C.OUT/'original_manifest.json');constructed=C.read(C.OUT/'constructed_manifest.json')
            rows=C.lines(C.OUT/'calls.jsonl')
            result=A.analyze(original,constructed,rows);C.protected_check()
            C.dump(C.OUT/'status.json',dict(stage='complete',updated_utc=C.utc(),planned=result['coverage']['planned_test_keys'],successful=result['coverage']['successful_test_keys'],missing=len(result['coverage']['missing_keys']),accounted_tokens=sum(r.get('accounted_tokens',0) for r in rows),accounted_usd=sum(r.get('accounted_usd',0) for r in rows)))
            C.dump(C.OUT/'completion_watch.json',dict(checked_utc=C.utc(),status='analysis_and_preservation_complete'))
            print('E7--E12 analysis/report complete',flush=True);return
        finally:lock.close()


if __name__=='__main__':main()
