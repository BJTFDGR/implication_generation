"""Finish a completed data cleanup after external deletions interrupted its ledger."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
from pathlib import Path
import time

import remove_long_windows as clean
from audit_result_windows import reference_count
from window_rules import split_window, METHOD
from sentence_windows import window_rejection,window_config


def recover_file(item):
    path,old,run,category,primary,archive_root=item
    rel=str(path.relative_to(clean.RESULTS))
    cache=archive_root.parent/'completed_file_cache'/rel
    cache=cache.with_name(cache.name+'.json.gz');cache.parent.mkdir(parents=True,exist_ok=True)
    stat=path.stat();signature=[stat.st_ino,stat.st_size,stat.st_mtime_ns]
    if cache.exists():
        with gzip.open(cache,'rt') as reader:cached=json.load(reader)
        if cached['method']==METHOD and cached['signature']==signature:
            return cached['info']
    rejected=archive_root/rel
    rejected=rejected.with_name(rejected.name+'.gz')
    rejected.parent.mkdir(parents=True,exist_ok=True)
    original_stat=path.stat()
    temporary=path.with_name(path.name+'.v3-final.tmp')
    rows=0;events=[];flags=Counter();distribution=Counter();maxima=Counter();digest=hashlib.sha256()
    added_rejections=0
    with path.open('rb') as reader, temporary.open('wb') as writer, gzip.open(rejected,'ab',compresslevel=1) as archive:
        for line in reader:
            row=clean.orjson.loads(line);text=row['sentences'];spans=split_window(text)
            reason='sentence_count' if spans is None else window_rejection(spans)
            independent=reference_count(text)
            if reason or independent>7:
                archive.write(line);added_rejections+=1
                continue
            start,end=row['document_char_span']
            assert len(text)==end-start,(rel,row['record_id'],'passage span')
            sentences=[text[a:b] for a,b in spans]
            # A local recount must not expose a hidden sentence boundary.
            if any(reference_count(s)>1 for s in sentences):
                archive.write(line);added_rejections+=1
                continue
            for field in ['premise','conclusion']:
                a,b=row[field+'_document_char_span']
                assert start<=a<b<=end and text[a-start:b-start]==row[field],(rel,row['record_id'],field)
            fields={'sentence_count':len(spans),'sentence_list':sentences,
                    'sentence_document_char_spans':[[start+a,start+b] for a,b in spans]}
            changed=any(row.get(k)!=v for k,v in fields.items());row.update(fields)
            encoded=clean.orjson.dumps(row)+b'\n' if changed else line
            writer.write(encoded);digest.update(encoded);rows+=1;distribution[len(spans)]+=1
            flag=2*int(row['premise_contains_assumes'])+int(row['conclusion_contains_must_be'])
            flags[clean.FLAGS[flag]]+=1
            if primary:events.append((row['record_id'],row['shard_index'],row['line_number'],flag,row['connector'],tuple(row.get('conclusion_modal_keywords',[]))))
            for key,value in [('sentence_count',len(spans)),('reference_count',independent),
                              ('passage_characters',len(text)),('sentence_characters',max(map(len,sentences))),
                              ('jsonl_row_bytes',len(encoded))]:maxima[key]=max(maxima[key],value)
    written_hash=hashlib.sha256();written_rows=0
    with temporary.open('rb') as reader:
        for line in reader:written_hash.update(line);written_rows+=1
    assert written_rows==rows and written_hash.hexdigest()==digest.hexdigest(),rel
    current_stat=path.stat()
    assert (current_stat.st_ino,current_stat.st_size,current_stat.st_mtime_ns)==(original_stat.st_ino,original_stat.st_size,original_stat.st_mtime_ns),rel
    temporary.replace(path)
    result={'rows':rows,'sha256':digest.hexdigest(),'sentence_count_distribution':dict(distribution),
            'marker_flags':dict(flags),'observed_maxima':dict(maxima),'events':events}
    reasons=Counter()
    if rejected.exists():
        with gzip.open(rejected,'rb') as reader:
            for line in reader:
                row=clean.orjson.loads(line)
                spans=split_window(row['sentences'])
                reason='sentence_count' if spans is None else window_rejection(spans)
                if reason is None and reference_count(row['sentences'])>7:reason='sentence_count'
                if reason is None:
                    reason='ambiguous_or_earlier_boundary_rule'
                reasons[reason]+=1
    removed=sum(reasons.values())
    if not removed:rejected.unlink()
    assert old['rows_after']==result['rows']+removed,(rel,old['rows_after'],result['rows'],removed)
    info={'path':rel,'run':run,'category':category,'primary':primary,
          'rows_before':old['rows_after'],'rows_after':result['rows'],
          'bytes_before':old['bytes_after'],'bytes_after':path.stat().st_size,
          'sha256_before':old['sha256_after'],'sha256_after':result['sha256'],
          'removed_records':removed,'removed_over_7':reasons['sentence_count'],
          'removed_length':removed-reasons['sentence_count'],'rejection_counts':dict(reasons),
          'discarded_truncated_partial_tail':0,'verified_rows':result['rows'],
          'rejected_records_gzip':str(rejected) if removed else None,
          **{k:result[k] for k in ['sentence_count_distribution','marker_flags','observed_maxima','events']}}
    stat=path.stat()
    with gzip.open(cache,'wt',compresslevel=1) as writer:
        json.dump({'method':METHOD,'signature':[stat.st_ino,stat.st_size,stat.st_mtime_ns],'info':info},writer)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=24)
    args=parser.parse_args();run=args.run_directory;backup=run/'metadata_before'
    previous=json.loads((backup/'window_filter_report.json').read_text())
    old={r['path']:r for r in map(json.loads,Path(previous['file_operation_ledger']).read_text().splitlines())}
    paths=[*clean.RESULTS.rglob('*.jsonl'),*clean.RESULTS.rglob('*.jsonl.part')]
    # Main category files finish first; sharded/draft copies follow.
    paths.sort(key=lambda p:(p.parent!=clean.RUNS['base'],-p.stat().st_size))
    cats=sorted(json.loads((clean.RUNS['base']/'summary.json').read_text())['categories'])
    common=json.loads((clean.RUNS['base']/'window_filter.json').read_text())
    common={k:common[k] for k in ['max_sentences','method','run_id','metadata_backup_directory','operation',
                                 'rejected_record_directory','sentence_rule','limitations',
                                 'source_text_fields_changed','sentence_list_recomputed','llm_calls']}
    common.update(window_config());common['method']=METHOD
    items=[]
    for path in paths:
        name,category,primary=clean.classify(path,cats)
        items.append((path,old[str(path.relative_to(clean.RESULTS))],name,category,primary,run/'rejected_records'))
    infos=[];buckets={name:{} for name in clean.RUNS};id_sets={};locations={};started=time.time();failures=[]
    ledger=run/'file_operations_final.jsonl'
    with ledger.open('w') as log,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(recover_file,item):item[0] for item in items}
        last=0
        for future in as_completed(futures):
            try:
                info=future.result()
            except Exception as error:
                failure={'failed_file':str(futures[future]),'error':str(error)[:1000]}
                failures.append(failure);print(json.dumps(failure),flush=True)
                continue
            name=info['run'];category=info['category'];events=info.pop('events')
            if info['primary']:
                ids=id_sets.setdefault((name,category),set())
                for rid,*event in events:buckets[name][rid]=event;ids.add(rid)
                locations[(name,category)]={}
            infos.append(info);log.write(json.dumps(info)+'\n');log.flush()
            if info['primary'] and name=='base':
                print(json.dumps({'large_file_checked':info['path'],'rows':info['rows_after'],'removed':info['removed_records'],
                                  'max_sentences':info['observed_maxima'].get('sentence_count',0)}),flush=True)
            if time.time()-last>15:
                print(json.dumps({'files_checked':len(infos),'total_files':len(paths),
                                  'rows_checked':sum(r['rows_after'] for r in infos),'seconds':round(time.time()-started)}),flush=True)
                last=time.time()
    if failures:
        (run/'final_failures.json').write_text(json.dumps(failures,indent=2)+'\n')
        raise SystemExit(f'{len(failures)} files failed; successful files cached for resume')
    runs=clean.refresh_metadata(infos,buckets,id_sets,locations,cats,common)
    current={str(p.relative_to(clean.RESULTS)) for pattern in ['*.jsonl','*.jsonl.part'] for p in clean.RESULTS.rglob(pattern)}
    assert current=={r['path'] for r in infos},'Inventory changed during recovery'
    merged_checks=0
    for name in clean.MERGED:
        root=clean.RUNS[name];summary=json.loads((root/'summary.json').read_text())
        for category,expected in summary['output_sha256'].items():
            digest=hashlib.sha256()
            for shard in sorted((root/'shards').glob(f'*/{category}.jsonl')):
                with shard.open('rb') as f:
                    for chunk in iter(lambda:f.read(4*1024*1024),b''):digest.update(chunk)
            assert digest.hexdigest()==expected,(name,category,'merged vs shard bytes')
            merged_checks+=1
    json_files=0;embedded=0
    def inspect(value):
        nonlocal embedded
        if isinstance(value,dict):
            if isinstance(value.get('sentences'),str):
                embedded+=1
                spans=split_window(value['sentences'])
                assert spans is not None and window_rejection(spans) is None
            for child in value.values():inspect(child)
        elif isinstance(value,list):
            for child in value:inspect(child)
    for p in clean.RESULTS.rglob('*.json'):
        inspect(json.loads(p.read_bytes()));json_files+=1
    report={**common,'status':'complete','files_checked':len(infos),
            'rows_before_including_copies':sum(r['rows_before'] for r in infos),
            'rows_retained_including_copies':sum(r['rows_after'] for r in infos),
            'removed_records_including_copies':sum(r['removed_records'] for r in infos),
            'removed_over_7_including_copies':sum(r['removed_over_7'] for r in infos),
            'removed_length_including_copies':sum(r['removed_length'] for r in infos),
            'bytes_before':sum(r['bytes_before'] for r in infos),'bytes_after':sum(r['bytes_after'] for r in infos),
            'externally_removed_files_not_restored':sorted(set(old)-current),
            'verification':{'status':'passed','remaining_windows_over_7':0,
                            'independent_counter':'audit_result_windows.reference_count; no production splitter imports',
                            'rows_recounted':sum(r['verified_rows'] for r in infos),
                            'merged_category_hashes_verified_against_shards':merged_checks},
            'runs':runs,'file_operation_ledger':str(ledger),'recovery_seconds':round(time.time()-started)}
    clean.atomic_json(clean.RESULTS/'window_filter_report.json',report)
    validation={'status':'passed','method':common['method'],'max_sentences':7,
                'jsonl_and_partial_files_checked':len(infos),'json_metadata_files_checked':json_files,
                'embedded_json_passage_records_checked':embedded,
                'all_rows_checked_including_copies':sum(r['rows_after'] for r in infos),'violations':{},
                'observed_maxima':{k:max(r['observed_maxima'].get(k,0) for r in infos)
                                   for k in ['sentence_count','reference_count','passage_characters','sentence_characters','jsonl_row_bytes']},
                **report['verification'],'file_audit':str(ledger)}
    clean.atomic_json(clean.RESULTS/'window_validation.json',validation)
    print(json.dumps({k:v for k,v in report.items() if k not in ['runs','externally_removed_files_not_restored']}),flush=True)


if __name__=='__main__':main()
