"""Atomic in-place cleanup of every JSONL/partial JSONL under results."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import gzip,hashlib,json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import orjson
from strict_window_guard import check,independent_count,contexts,policy,VERSION
INVALID=object()


def records(reader):
    """Recover literal newlines inside JSON strings without swallowing new rows."""
    pending=None;line_number=0
    while True:
        raw=pending if pending is not None else reader.readline()
        pending=None
        if not raw:return
        line_number+=1;start=line_number;repaired=False
        try:row=orjson.loads(raw)
        except orjson.JSONDecodeError:
            row=INVALID
            for _ in range(8):
                try:
                    row=json.loads(raw,strict=False);repaired=True;break
                except (ValueError,UnicodeDecodeError):pass
                if len(raw)>2*1024*1024:break
                following=reader.readline()
                if not following:break
                if following.lstrip().startswith(b'{'):
                    pending=following;break
                raw+=following;line_number+=1
            if row is INVALID:
                yield start,raw,INVALID,False
                continue
        yield start,raw,row,repaired


def clean_file(item):
    root,path,run=item;relative=path.relative_to(root);before=path.stat()
    archived=run/'rejected_records'/relative;archived=archived.with_name(archived.name+'.gz')
    archived.parent.mkdir(parents=True,exist_ok=True)
    staged=path.with_name(path.name+'.window7-edit.tmp')
    n=kept=repaired=windows=metadata_only=0;reasons=Counter();maximum=0;examples=[]
    source_hash=hashlib.sha256();output_hash=hashlib.sha256()
    with path.open('rb') as source,staged.open('wb') as output,gzip.open(archived,'wb',compresslevel=1) as reject:
        for line,raw,row,repair in records(source):
            n+=1;source_hash.update(raw)
            reason=None;field=None;largest=0;found=0
            if row is INVALID:reason='unrecoverable_json'
            else:
                for field,text in contexts(row):
                    found+=1;reason,count=check(text);largest=max(largest,count)
                    if reason:break
            if reason:
                reasons[reason]+=1;reject.write(raw)
                if len(examples)<3:examples.append({'line':line,'field':field,'reason':reason,'record_id':row.get('record_id') if isinstance(row,dict) else None})
                continue
            encoded=orjson.dumps(row)+b'\n' if repair or not raw.endswith(b'\n') else raw
            output.write(encoded);output_hash.update(encoded);kept+=1;repaired+=repair;windows+=found
            metadata_only+=not found;maximum=max(maximum,largest)
    # Reopen the staged JSONL and recount every stored text window independently.
    verified=0;verified_windows=0;independent_max=0;verified_hash=hashlib.sha256()
    with staged.open('rb') as source:
        for line in source:
            row=orjson.loads(line);verified+=1;verified_hash.update(line)
            for field,text in contexts(row):
                count=independent_count(text);verified_windows+=1;independent_max=max(independent_max,count)
                if count>7:
                    raise ValueError(f'{relative}: independent count {count} at row {verified}, field {field}')
    assert verified==kept and verified_windows==windows and verified_hash.hexdigest()==output_hash.hexdigest(),relative
    after=path.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
        staged.unlink();raise RuntimeError(f'Concurrent modification: {relative}')
    if source_hash.hexdigest()==output_hash.hexdigest():staged.unlink()
    else:staged.replace(path)
    if not reasons:archived.unlink()
    info={'path':str(relative),'status':'passed','records_before':n,'records_after':kept,
          'records_removed':n-kept,'removal_reasons':dict(reasons),'json_records_repaired':repaired,
          'text_windows_checked':windows,'metadata_only_records':metadata_only,
          'maximum_sentence_count':maximum,'independent_maximum_sentence_count':independent_max,
          'bytes_before':before.st_size,'bytes_after':path.stat().st_size,
          'sha256_before':source_hash.hexdigest(),'sha256_after':output_hash.hexdigest(),'examples':examples}
    checkpoint=run/'file_checkpoints'/relative;checkpoint=checkpoint.with_name(checkpoint.name+'.json')
    checkpoint.parent.mkdir(parents=True,exist_ok=True);checkpoint.write_text(json.dumps(info)+'\n')
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=32)
    args=parser.parse_args();root=ROOT/'results';run=args.run_directory
    paths=[*root.rglob('*.jsonl'),*root.rglob('*.jsonl.part')]
    paths.sort(key=lambda p:-p.stat().st_size)
    infos=[];errors=[];started=time.time();last=0
    ledger=run/'file_audit.jsonl'
    with ledger.open('w') as log,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(clean_file,(root,path,run)):path for path in paths}
        for future in as_completed(futures):
            try:info=future.result()
            except Exception as error:
                item={'file':str(futures[future]),'error':str(error)[:1000]};errors.append(item);print(json.dumps(item),flush=True);continue
            infos.append(info);log.write(json.dumps(info)+'\n');log.flush()
            if time.time()-last>15:
                print(json.dumps({'files_done':len(infos),'files_total':len(paths),'rows_checked':sum(x['records_after'] for x in infos),
                                  'removed':sum(x['records_removed'] for x in infos),'seconds':round(time.time()-started)}),flush=True)
                last=time.time()
    current={str(p.relative_to(root)) for pattern in ['*.jsonl','*.jsonl.part'] for p in root.rglob(pattern)}
    checked={x['path'] for x in infos}
    result={'status':'passed' if not errors and current==checked else 'incomplete',**policy(),
            'completed_at_utc':datetime.now(timezone.utc).isoformat(),'files_checked':len(infos),
            'rows_before_including_copies':sum(x['records_before'] for x in infos),
            'rows_after_including_copies':sum(x['records_after'] for x in infos),
            'rows_removed_including_copies':sum(x['records_removed'] for x in infos),
            'json_records_repaired':sum(x['json_records_repaired'] for x in infos),
            'text_windows_checked':sum(x['text_windows_checked'] for x in infos),
            'metadata_only_records':sum(x['metadata_only_records'] for x in infos),
            'maximum_sentence_count':max((x['maximum_sentence_count'] for x in infos),default=0),
            'independent_maximum_sentence_count':max((x['independent_maximum_sentence_count'] for x in infos),default=0),
            'file_audit':str(ledger),'rejected_records':str(run/'rejected_records'),
            'new_or_unchecked_files':sorted(current-checked),'disappeared_files':sorted(checked-current),'errors':errors,
            'seconds':round(time.time()-started)}
    (run/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'window_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if result['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
