"""Enforce the window cap on full or compact records without restoring fields."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
from pathlib import Path
import time
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import orjson
from sentence_windows import sentence_spans,window_rejection,window_config,BOUNDARY_VERSION
from audit_result_windows import reference_count


def process(item):
    root,path,archive=item
    before=path.stat();relative=path.relative_to(root)
    rejected=archive/relative;rejected=rejected.with_name(rejected.name+'.gz')
    rejected.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.window-final.tmp')
    reasons=Counter();maxima=Counter();n=kept=0;old_hash=hashlib.sha256();new_hash=hashlib.sha256()
    with path.open('rb') as reader,temp.open('wb') as writer,gzip.open(rejected,'wb',compresslevel=1) as reject:
        for line in reader:
            old_hash.update(line);row=orjson.loads(line);n+=1
            text=row['sentences'];spans=sentence_spans(text,limit=7)
            why='over_7' if spans is None else window_rejection(spans)
            independent=reference_count(text) if why is None else 0
            if why is None and independent>7:why='independent_over_7'
            if why:
                reasons[why]+=1;reject.write(line);continue
            changed=False
            if 'sentence_list' in row:
                values=[text[a:b] for a,b in spans]
                if any(reference_count(value)>1 for value in values):
                    reasons['ambiguous_boundary']+=1;reject.write(line);continue
                fields={'sentence_list':values,'sentence_count':len(spans)}
                if 'document_char_span' in row:
                    origin=row['document_char_span'][0]
                    fields['sentence_document_char_spans']=[[origin+a,origin+b] for a,b in spans]
                changed=any(row.get(k)!=v for k,v in fields.items());row.update(fields)
            encoded=orjson.dumps(row)+b'\n' if changed else line
            writer.write(encoded);new_hash.update(encoded);kept+=1
            for key,value in [('sentences',len(spans)),('independent_sentences',independent),
                              ('passage_characters',len(text)),('sentence_characters',max(b-a for a,b in spans))]:
                maxima[key]=max(maxima[key],value)
    verified=hashlib.sha256();actual_rows=0
    with temp.open('rb') as reader:
        for line in reader:verified.update(line);actual_rows+=1
    assert actual_rows==kept and verified.hexdigest()==new_hash.hexdigest(),str(path)
    after=path.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
        temp.unlink();return {'path':str(relative),'status':'changed_by_other_writer'}
    temp.replace(path)
    if not reasons:rejected.unlink()
    return {'path':str(relative),'status':'passed','rows_before':n,'rows_after':kept,
            'removed':n-kept,'reasons':dict(reasons),'maxima':dict(maxima),
            'bytes_before':before.st_size,'bytes_after':path.stat().st_size,
            'sha256_before':old_hash.hexdigest(),'sha256_after':new_hash.hexdigest()}


def atomic(path,value):
    temporary=path.with_name(path.name+'.verification.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=32)
    args=parser.parse_args();root=ROOT/'results';run=args.run_directory
    paths=[*root.rglob('*.jsonl'),*root.rglob('*.jsonl.part')]
    paths.sort(key=lambda p:(p.parent!=root/'dolma_v1_6_sample',-p.stat().st_size))
    infos=[];errors=[];began=time.time();last=0
    ledger=run/'live_file_audit.jsonl'
    with ledger.open('w') as log,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(process,(root,p,run/'live_rejected_records')):p for p in paths}
        for future in as_completed(futures):
            try:info=future.result()
            except Exception as error:
                errors.append({'path':str(futures[future]),'error':str(error)[:600]});print(json.dumps(errors[-1]),flush=True);continue
            if info['status']!='passed':errors.append(info);continue
            infos.append(info);log.write(json.dumps(info)+'\n');log.flush()
            if Path(info['path']).parent==Path('dolma_v1_6_sample'):
                print(json.dumps({'large_file_cleaned':info['path'],'rows':info['rows_after'],'max_sentences':info['maxima'].get('sentences',0)}),flush=True)
            if time.time()-last>15:
                progress={'status':'running','phase':'current_format_cleanup','files_checked':len(infos),
                          'files_total':len(paths),'rows_checked':sum(r['rows_after'] for r in infos),'seconds':round(time.time()-began)}
                print(json.dumps(progress),flush=True);last=time.time()
                atomic(root/'window_validation.json',progress)
    if errors:
        atomic(run/'live_errors.json',errors)
        raise SystemExit('Concurrent changes or failures are recorded in live_errors.json')
    lookup={r['path']:r for r in infos}
    # Only refresh counts/hashes that can be recovered from the current schema.
    # Compact records no longer carry IDs, so unique-passage/document counts are NA.
    for metadata in [*root.rglob('summary.json'),*root.rglob('stats.json')]:
        value=json.loads(metadata.read_text());directory=metadata.parent
        categories={p.stem:lookup[str(p.relative_to(root))] for p in directory.glob('*.jsonl')
                    if str(p.relative_to(root)) in lookup and p.stem!='preview'}
        if not categories:continue
        value['categories']={c:r['rows_after'] for c,r in categories.items()}
        value['output_sha256']={c:r['sha256_after'] for c,r in categories.items()}
        value['total_category_rows']=sum(r['rows_after'] for r in categories.values())
        value['window_validation']={'status':'passed',**window_config(),'all_rows_checked':value['total_category_rows']}
        if any(r['removed'] for r in categories.values()):
            value['unique_passages']=None
            for key in ['matched_passages','matched_documents']:
                if key in value.get('counts',{}):value['counts'][key]=None
            value['unique_count_note']='Unavailable after filtering compact records without record/document IDs.'
        atomic(metadata,value)
        if metadata.name=='summary.json' and (directory/'progress.json').exists():atomic(directory/'progress.json',value)
    json_files=0;embedded=0
    def walk(value):
        nonlocal embedded
        if isinstance(value,dict):
            if isinstance(value.get('sentences'),str):
                embedded+=1;spans=sentence_spans(value['sentences'],limit=7)
                assert spans is not None and window_rejection(spans) is None and reference_count(value['sentences'])<=7
            for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    for path in root.rglob('*.json'):
        walk(json.loads(path.read_bytes()));json_files+=1
    current={str(p.relative_to(root)) for pattern in ['*.jsonl','*.jsonl.part'] for p in root.rglob(pattern)}
    new_files=sorted(current-set(lookup));removed_files=sorted(set(lookup)-current)
    result={'status':'passed' if not new_files and not removed_files else 'inventory_changed',
            'method':BOUNDARY_VERSION,**window_config(),'jsonl_files_checked':len(infos),
            'json_metadata_files_checked':json_files,'embedded_json_records_checked':embedded,
            'rows_checked_including_copies':sum(r['rows_after'] for r in infos),
            'removed_in_final_pass':sum(r['removed'] for r in infos),'violations':0,
            'observed_maxima':{key:max(r['maxima'].get(key,0) for r in infos)
                               for key in ['sentences','independent_sentences','passage_characters','sentence_characters']},
            'new_files_during_audit':new_files,'removed_files_during_audit':removed_files,
            'all_retained_rows_checked_by_two_counters':True,'written_bytes_and_counts_verified':True,
            'preserved_current_record_schema':True,'sample_1000_restored':False,
            'file_audit':str(ledger),'seconds':round(time.time()-began)}
    atomic(root/'window_validation.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
