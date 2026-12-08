"""Remove >7 sentence/unit windows recursively, atomically per JSONL file."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import orjson
from window_rules import METHOD, MAX_SENTENCES, split_window
from sentence_windows import window_rejection, window_config

RESULTS = ROOT/'results'
RUNS = {'base': RESULTS/'dolma_v1_6_sample',
        'expanded': RESULTS/'dolma_v1_6_sample/mandatory_expanded_markers',
        'strict': RESULTS/'dolma_v1_6_sample/mandatory_assumes_and_must_be',
        'sample': RESULTS/'dolma_v1_6_sample_1000',
        'draft': RESULTS/'draft_broad_category_tokens',
        'context7': RESULTS/'dolma_v1_6_sample/mandatory_expanded_markers_context7',
        'context7_attempt': RESULTS/'dolma_v1_6_sample/mandatory_expanded_markers_context7/attempt_1_incomplete_reporting',
        'corrected_sample': RESULTS/'dolma_v1_6_sample/mandatory_expanded_markers/sample_1k'}
RUNS = {name:path for name,path in RUNS.items() if path.is_dir()}
SUBSETS = [name for name,path in RUNS.items() if (path/'manifest.json').exists()]
MERGED = [name for name,path in RUNS.items() if (path/'summary.json').exists() and (path/'shards').exists()]
FLAGS = ['assumes_False_must_be_False','assumes_False_must_be_True',
         'assumes_True_must_be_False','assumes_True_must_be_True']


def atomic_json(path, value):
    tmp=path.with_name(path.name+'.max7-metadata.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def write_csv(path, headers, rows):
    tmp=path.with_name(path.name+'.max7-metadata.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(headers);writer.writerows(rows)
    tmp.replace(path)


def classify(path, cats):
    for name in sorted(RUNS,key=lambda n:len(RUNS[n].parts),reverse=True):
        root=RUNS[name]
        if path.is_relative_to(root):
            category=path.name.removesuffix('.part').removesuffix('.jsonl')
            primary=(path.parent==root and category in cats) or (name=='draft' and category in cats)
            return name, category, primary
    raise ValueError(str(path))


def filter_file(item):
    path_string, run, category, primary, targets, rejected_root = item
    path=Path(path_string)
    before=path.stat()
    temporary=path.with_name(path.name+'.max7.tmp')
    old_hash,new_hash=hashlib.sha256(),hashlib.sha256()
    rows=removed=kept=tail=0
    rejection_counts=Counter()
    maxima=Counter()
    rejected_path=Path(rejected_root)/path.relative_to(RESULTS)
    rejected_path=rejected_path.with_name(rejected_path.name+'.gz')
    rejected_path.parent.mkdir(parents=True,exist_ok=True)
    distribution=Counter();flags=Counter();events=[];locations={}
    with path.open('rb') as src, temporary.open('xb') as dst, gzip.open(rejected_path,'wb',compresslevel=1) as rejected:
        for line in src:
            old_hash.update(line)
            try:
                row=orjson.loads(line)
            except orjson.JSONDecodeError:
                if path.name.endswith('.jsonl.part') and src.tell()==before.st_size and not line.endswith(b'\n'):
                    tail+=1
                    continue
                raise
            rows+=1
            text=row['sentences']
            if not isinstance(text,str):
                raise ValueError(f'Non-text window: {path}:{rows}')
            spans=split_window(text)
            reason='sentence_count' if spans is None else window_rejection(spans)
            if reason:
                removed+=1
                rejection_counts[reason]+=1
                rejected.write(line)
                continue
            if not spans:
                raise ValueError(f'Empty window: {path}:{rows}')
            fields={'sentence_list':[text[a:b] for a,b in spans], 'sentence_count':len(spans),
                    'sentence_document_char_spans':[[row['document_char_span'][0]+a,row['document_char_span'][0]+b] for a,b in spans]}
            changed=any(row.get(k)!=v for k,v in fields.items())
            row.update(fields)
            encoded=orjson.dumps(row)+b'\n' if changed else line
            dst.write(encoded);new_hash.update(encoded)
            kept+=1;distribution[len(spans)]+=1
            for key,value in [('sentence_count',len(spans)),('passage_characters',len(text)),
                              ('sentence_characters',max(b-a for a,b in spans)),('jsonl_row_bytes',len(encoded))]:
                maxima[key]=max(maxima[key],value)
            flag=2*int(row['premise_contains_assumes'])+int(row['conclusion_contains_must_be'])
            flags[FLAGS[flag]]+=1
            rid=row['record_id']
            if primary:
                events.append((rid,row['shard_index'],row['line_number'],flag,row['connector'],
                               tuple(row.get('conclusion_modal_keywords',[]))))
            if rid in targets:
                locations[rid]=(kept,hashlib.sha256(encoded).hexdigest())
    # Verify actual staged bytes and every retained window before replacing input.
    verified=0;check_hash=hashlib.sha256()
    with temporary.open('rb') as f:
        for line in f:
            check_hash.update(line);r=orjson.loads(line)
            spans=split_window(r['sentences'])
            assert spans is not None and 1<=len(spans)<=MAX_SENTENCES
            assert window_rejection(spans) is None
            assert r['sentence_count']==len(spans)
            assert r['sentence_list']==[r['sentences'][a:b] for a,b in spans]
            verified+=1
    assert verified==kept and check_hash.hexdigest()==new_hash.hexdigest()
    after=path.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns), f'Concurrent change: {path}'
    temporary.replace(path)
    if not removed:
        rejected_path.unlink()
    return {'path':str(path.relative_to(RESULTS)), 'run':run,'category':category,'primary':primary,
            'rows_before':rows,'removed_over_7':rejection_counts['sentence_count'],
            'removed_records':removed,'removed_length':removed-rejection_counts['sentence_count'],
            'rejection_counts':dict(rejection_counts),
            'rejected_records_gzip':str(rejected_path) if removed else None,
            'discarded_truncated_partial_tail':tail,
            'rows_after':kept,'bytes_before':before.st_size,'bytes_after':path.stat().st_size,
            'sha256_before':old_hash.hexdigest(),'sha256_after':new_hash.hexdigest(),
            'sentence_count_distribution':dict(distribution),'marker_flags':dict(flags),
            'observed_maxima':dict(maxima),
            'verified_rows':verified,'events':events,'target_locations':locations}


def aggregate(events):
    shards={}
    for shard,line,flag,connector,modals in events.values():
        a=shards.setdefault(shard,{'matched_passages':0,'docs':set(),'marker_flags':Counter(),
                                  'connectors':Counter(),'conclusion_modals':Counter()})
        a['matched_passages']+=1;a['docs'].add(line);a['marker_flags'][FLAGS[flag]]+=1
        a['connectors'][connector]+=1;a['conclusion_modals'].update(modals)
    total={'matched_passages':len(events),'matched_documents':0,'marker_flags':Counter(),
           'connectors':Counter(),'conclusion_modals':Counter()}
    for a in shards.values():
        a['matched_documents']=len(a.pop('docs'))
        total['matched_documents']+=a['matched_documents']
        for k in ['marker_flags','connectors','conclusion_modals']:
            total[k].update(a[k]);a[k]=dict(a[k])
    for k in ['marker_flags','connectors','conclusion_modals']:total[k]=dict(total[k])
    return total,shards


def refresh_metadata(infos, buckets, id_sets, source_locations, cats, common):
    lookup={str((RESULTS/r['path']).resolve()):r for r in infos}
    def fi(path):return lookup[str(path.resolve())]
    totals={};run_reports={}
    empty={'matched_passages':0,'matched_documents':0,'marker_flags':{},'connectors':{},'conclusion_modals':{}}
    for run,root in RUNS.items():
        totals[run],shards=aggregate(buckets[run])
        affected=[r for r in infos if r['run']==run]
        run_reports[run]={'path':str(root),'files':len(affected),
                         **{k:sum(r[k] for r in affected) for k in ['rows_before','rows_after','removed_records','removed_over_7','removed_length','discarded_truncated_partial_tail','bytes_before','bytes_after']},
                         'distinct_remaining_connector_records':totals[run]['matched_passages']}
        atomic_json(root/'window_filter.json',{**common,'status':'complete',**run_reports[run]})
        config=root/'config.json'
        if config.exists():
            cfg=json.loads(config.read_text());cfg['post_filter']=common;cfg['generation_resume_allowed']=False
            atomic_json(config,cfg)
        # Refresh every completed shard's result counts/hashes; raw source coverage remains unchanged.
        for path in sorted((root/'shards').glob('*/stats.json')):
            stat=json.loads(path.read_text());index=int(path.parent.name)
            agg=shards.get(index,empty)
            stat['counts'].update({k:agg[k] for k in ['matched_passages','matched_documents']})
            stat['categories']={c:fi(path.parent/f'{c}.jsonl')['rows_after'] for c in cats}
            stat['output_sha256']={c:fi(path.parent/f'{c}.jsonl')['sha256_after'] for c in cats}
            for k in ['marker_flags','connectors','conclusion_modals']:
                if k in stat:stat[k]=agg[k]
            stat['window_filter']=common
            atomic_json(path,stat)
        if run in MERGED:
            summary_path=root/'summary.json';summary=json.loads(summary_path.read_text())
            summary['counts'].update({k:totals[run][k] for k in ['matched_passages','matched_documents']})
            summary['categories']={c:fi(root/f'{c}.jsonl')['rows_after'] for c in cats}
            summary['output_sha256']={c:fi(root/f'{c}.jsonl')['sha256_after'] for c in cats}
            summary['total_category_rows']=sum(summary['categories'].values())
            summary['unique_passages']=totals[run]['matched_passages']
            summary['window_filter']=common
            summary['context_window']=window_config()
            summary['observed_window_maxima']={key:max(fi(root/f'{c}.jsonl')['observed_maxima'].get(key,0) for c in cats)
                                               for key in ['sentence_count','passage_characters','sentence_characters','jsonl_row_bytes']}
            for k in ['marker_flags','connectors','conclusion_modals']:
                if k in summary:summary[k]=totals[run][k]
            if run!='base':
                summary['previous_strict_category_rows_retained']=sum(len(id_sets.get((run,c),set()) & id_sets.get(('strict',c),set())) for c in cats) if 'strict' in RUNS else None
                summary['current_strict_category_rows']=sum(len(id_sets.get(('strict',c),set())) for c in cats) if 'strict' in RUNS else None
                summary['verification_checks']=['all retained rows satisfy the seven-sentence cap and length guards','corrected sentence_list equals text slices','output SHA-256 and counts','current strict-subset overlap counted']
            atomic_json(summary_path,summary);atomic_json(root/'progress.json',summary)
            verification={'status':'passed','all_rows_checked':summary['total_category_rows'],
                          'category_files':len(cats),**window_config(),'method':METHOD,
                          'checks':['every staged retained row independently recounted','sentence_list equals source-window slices','output SHA-256 and counts'],
                          'source_text_fields_changed':False,'window_filter':common,
                          'categories':[{'category':c,'records':fi(root/f'{c}.jsonl')['rows_after'],
                                         'sha256':fi(root/f'{c}.jsonl')['sha256_after'],
                                         'marker_flags':fi(root/f'{c}.jsonl')['marker_flags']} for c in cats]}
            atomic_json(root/'verification.json',verification)
            if (root/'verification_context7.json').exists():
                atomic_json(root/'verification_context7.json',verification)
            if (root/'sample_replacement.json').exists():
                atomic_json(root/'sample_replacement.json',{
                    'status':'superseded_by_recursive_window_cleanup',
                    'historical_receipt':common['metadata_backup_directory']+'/'+str((root/'sample_replacement.json').relative_to(RESULTS)),
                    'current_verification':str(root/'verification.json'),
                    'current_sample_manifest':str(RUNS['corrected_sample']/'manifest.json') if 'corrected_sample' in RUNS else None})
            if run=='base':
                write_csv(root/'counts.csv',['category','records','assumes_and_must_be','assumes_only','must_be_only','neither'],
                    [(c,fi(root/f'{c}.jsonl')['rows_after'],*[fi(root/f'{c}.jsonl')['marker_flags'].get(FLAGS[i],0) for i in [3,2,1,0]]) for c in cats])
            else:
                write_csv(root/'counts.csv',['category','previous_exact_marker_rows','expanded_marker_rows'],
                    [(c,fi(RUNS['strict']/f'{c}.jsonl')['rows_after'] if 'strict' in RUNS else '',fi(root/f'{c}.jsonl')['rows_after']) for c in cats])
                audit=root/'window_audit.json'
                if audit.exists():
                    atomic_json(audit,{'status':'passed_after_cleanup',**window_config(),
                                      'observed_maxima':summary['observed_window_maxima'],
                                      'method':METHOD,'records_over_7':0,'window_filter':common,
                                      'old_audit_location':common['metadata_backup_directory']+'/'+str(audit.relative_to(RESULTS))})
        if run=='draft':
            progress_path=root/'progress.json';progress=json.loads(progress_path.read_text())
            stats=[json.loads(p.read_text()) for p in (root/'shards').glob('*/stats.json')]
            counts=Counter()
            for stat in stats:counts.update(stat['counts'])
            progress['counts']=dict(counts);progress['completed_shards']=len(stats);progress['window_filter']=common
            progress['partial_files_also_filtered']=sum(r['path'].endswith('.part') for r in affected)
            atomic_json(progress_path,progress)
        primary=[r for r in affected if r['primary']]
        per_category={c:{k:sum(r[k] for r in primary if r['category']==c) for k in ['rows_before','rows_after','removed_over_7','removed_length']} for c in cats}
        write_csv(root/'window_filter_counts.csv',['category','before','removed_over_7','removed_length','remaining'],
                  [(c,per_category[c]['rows_before'],per_category[c]['removed_over_7'],per_category[c]['removed_length'],per_category[c]['rows_after']) for c in cats])
        run_reports[run]['primary_category_rows_before']=sum(r['rows_before'] for r in primary)
        run_reports[run]['primary_category_rows_after']=sum(r['rows_after'] for r in primary)
        run_reports[run]['primary_category_rows_removed']=sum(r['removed_records'] for r in primary)
    # Re-link subset row coordinates and source hashes to the filtered full files.
    for run in SUBSETS:
        root=RUNS[run];path=root/'manifest.json';manifest=json.loads(path.read_text());rows=[]
        source_root=Path(manifest['source_directory'])
        source_run=next(name for name,path in RUNS.items() if path.resolve()==source_root.resolve())
        for c in cats:
            old=next(r for r in manifest['categories'] if r['category']==c)
            row={**old};record_ids=[];line_numbers=[]
            with (root/f'{c}.jsonl').open('rb') as f:
                for line in f:
                    record=orjson.loads(line);rid=record['record_id'];record_ids.append(rid)
                    line_number,digest=source_locations[(source_run,c)][rid]
                    assert hashlib.sha256(line).hexdigest()==digest, (run,c,rid)
                    line_numbers.append(line_number)
            source=fi(source_root/f'{c}.jsonl');current=fi(root/f'{c}.jsonl')
            row.update(source_records=source['rows_after'],source_sha256=source['sha256_after'],
                       source_line_numbers_1_based=line_numbers)
            if 'sample_records' in row:
                row.update(sample_records=current['rows_after'],sample_sha256=current['sha256_after'],bytes=current['bytes_after'])
            else:
                row.update(retained_records=current['rows_after'],output_sha256=current['sha256_after'],record_ids=record_ids)
            rows.append(row)
        manifest['categories']=rows;manifest['window_filter']=common
        if 'sample_records' in rows[0]:
            manifest['requested_records_per_file_before_window_filter']=manifest.get('records_per_file',1000)
            manifest['records_per_file']=None
            manifest['total_sample_records']=sum(r['sample_records'] for r in rows)
            manifest['sampling_after_window_filter']='Original samples filtered in place; no replacement or refilling.'
            write_csv(root/'counts.csv',['category','source_records','sample_records'],[(r['category'],r['source_records'],r['sample_records']) for r in rows])
        else:
            manifest['total_category_rows']=sum(r['retained_records'] for r in rows)
            manifest['unique_passages']=totals[run]['matched_passages']
            write_csv(root/'counts.csv',['category','source_records','retained_records'],[(r['category'],r['source_records'],r['retained_records']) for r in rows])
        atomic_json(path,manifest)
    # Completed shard counts must still sum exactly to each merged output.
    for run in MERGED:
        for c in cats:
            total=sum(r['rows_after'] for r in infos if r['run']==run and r['category']==c and not r['primary'])
            assert total==fi(RUNS[run]/f'{c}.jsonl')['rows_after'],(run,c,total)
    return run_reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--run-directory',type=Path)
    args=parser.parse_args()
    assert RESULTS.is_dir()
    cats=sorted(json.loads((RUNS['base']/'summary.json').read_text())['categories'])
    paths=sorted([*RESULTS.rglob('*.jsonl'),*RESULTS.rglob('*.jsonl.part')],key=lambda p:p.stat().st_size,reverse=True)
    assert paths and all(p.resolve().is_relative_to(RESULTS.resolve()) for p in paths)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_directory=args.run_directory or ROOT/'maintenance'/f'window_le7_{stamp}'
    backup=run_directory/'metadata_before'
    backup.mkdir(parents=True,exist_ok=False)
    for path in RESULTS.rglob('*'):
        if path.is_file() and path.suffix in {'.json','.csv'}:
            target=backup/path.relative_to(RESULTS);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    for name in ['filter_dolma.py','filter_expanded_markers.py','sentence_windows.py','window_rules.py','remove_long_windows.py','readme.md']:
        target=backup.parent/'code_used'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(ROOT/name,target)
    common={'max_sentences':MAX_SENTENCES,**window_config(),'method':METHOD,'run_id':stamp,
            'metadata_backup_directory':str(backup),'operation':'remove whole records; never truncate window text',
            'rejected_record_directory':str(run_directory/'rejected_records'),
            'sentence_rule':'v3 missing-space punctuation, Unicode, quotes, newlines, escaped breaks, and block markup',
            'limitations':window_config()['sentence_boundary_limitations'],
            'source_text_fields_changed':False,'sentence_list_recomputed':True,'llm_calls':0}
    for root in RUNS.values():atomic_json(root/'window_filter.json',{**common,'status':'running'})
    targets={}
    for run in SUBSETS:
        root=RUNS[run];m=json.loads((root/'manifest.json').read_text())
        source_root=Path(m['source_directory'])
        for c in cats:
            target=targets.setdefault(str((source_root/f'{c}.jsonl').resolve()),set())
            with (root/f'{c}.jsonl').open('rb') as f:
                for line in f:target.add(orjson.loads(line)['record_id'])
    items=[]
    for path in paths:
        run,c,primary=classify(path,cats)
        items.append((str(path),run,c,primary,targets.get(str(path.resolve()),set()),common['rejected_record_directory']))
    infos=[];buckets={run:{} for run in RUNS};id_sets={};source_locations={}
    started=time.time()
    with (backup.parent/'file_operations.jsonl').open('w') as ledger, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(filter_file,item) for item in items]
        last_print=0
        for future in as_completed(futures):
            info=future.result();run=info['run'];c=info['category'];events=info.pop('events')
            locations=info.pop('target_locations')
            if info['primary']:
                ids=id_sets.setdefault((run,c),set())
                for rid,*event in events:
                    buckets[run][rid]=event;ids.add(rid)
                source_locations[(run,c)]=locations
            infos.append(info);ledger.write(json.dumps(info)+'\n');ledger.flush()
            now=time.time()
            if now-last_print>10 or len(infos)==len(items):
                progress={'status':'running','files_completed':len(infos),'files_total':len(items),
                          'removed_over_7':sum(r['removed_over_7'] for r in infos),
                          'removed_records':sum(r['removed_records'] for r in infos),
                          'rows_retained':sum(r['rows_after'] for r in infos),'elapsed_seconds':round(now-started)}
                atomic_json(RESULTS/'window_filter_report.json',progress)
                print(json.dumps(progress),flush=True);last_print=now
    run_reports=refresh_metadata(infos,buckets,id_sets,source_locations,cats,common)
    assert len(list(RESULTS.rglob('*.jsonl')))+len(list(RESULTS.rglob('*.jsonl.part')))==len(paths)
    report={**common,'status':'complete','files_checked':len(infos),
            'rows_before_including_copies':sum(r['rows_before'] for r in infos),
            'removed_over_7_including_copies':sum(r['removed_over_7'] for r in infos),
            'removed_length_including_copies':sum(r['removed_length'] for r in infos),
            'removed_records_including_copies':sum(r['removed_records'] for r in infos),
            'rows_retained_including_copies':sum(r['rows_after'] for r in infos),
            'discarded_truncated_partial_tails':sum(r['discarded_truncated_partial_tail'] for r in infos),
            'bytes_before':sum(r['bytes_before'] for r in infos),'bytes_after':sum(r['bytes_after'] for r in infos),
            'verification':{'status':'passed','remaining_windows_over_7':0,
                'rows_recounted_from_staged_files':sum(r['verified_rows'] for r in infos),
                'subset_source_coordinates_and_bytes_checked':True,'merged_vs_shard_counts_checked':True},
            'runs':run_reports,'elapsed_seconds':round(time.time()-started),
            'file_operation_ledger':str(backup.parent/'file_operations.jsonl')}
    atomic_json(RESULTS/'window_filter_report.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
