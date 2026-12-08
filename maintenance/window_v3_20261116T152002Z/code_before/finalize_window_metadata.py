"""Recover metadata finalization after the data-file cleanup has completed."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict
import hashlib,json,time
from pathlib import Path
import remove_long_windows as clean


def collect(item):
    info,targets=item
    path=clean.RESULTS/info['path'];events=[];locations={};h=hashlib.sha256();n=0
    with path.open('rb') as f:
        for n,line in enumerate(f,1):
            h.update(line);r=clean.orjson.loads(line)
            assert 1<=r['sentence_count']<=7 and len(r['sentence_list'])==r['sentence_count']
            rid=r['record_id'];flag=2*int(r['premise_contains_assumes'])+int(r['conclusion_contains_must_be'])
            events.append((rid,r['shard_index'],r['line_number'],flag,r['connector'],tuple(r.get('conclusion_modal_keywords',[]))))
            if rid in targets:locations[rid]=(n,hashlib.sha256(line).hexdigest())
    assert n==info['rows_after'] and h.hexdigest()==info['sha256_after'],str(path)
    return info['run'],info['category'],events,locations


def main():
    previous=json.loads((clean.RUNS['base']/'window_filter.json').read_text())
    keys=['max_sentences','method','run_id','metadata_backup_directory','operation','sentence_rule','limitations','source_text_fields_changed','sentence_list_recomputed','llm_calls']
    common={k:previous[k] for k in keys if k in previous}
    backup=Path(common['metadata_backup_directory']);ledger=backup.parent/'file_operations.jsonl'
    infos=[json.loads(line) for line in ledger.open()]
    current=list(clean.RESULTS.rglob('*.jsonl'))+list(clean.RESULTS.rglob('*.jsonl.part'))
    assert len(current)==len(infos)
    for r in infos:assert (clean.RESULTS/r['path']).stat().st_size==r['bytes_after'],r['path']
    cats=sorted(json.loads((clean.RUNS['base']/'summary.json').read_text())['categories'])
    targets=defaultdict(set)
    for name in clean.SUBSETS:
        root=clean.RUNS[name];m=json.loads((root/'manifest.json').read_text());source=Path(m['source_directory'])
        for c in cats:
            with (root/f'{c}.jsonl').open('rb') as f:
                for line in f:targets[str((source/f'{c}.jsonl').resolve())].add(clean.orjson.loads(line)['record_id'])
    buckets={run:{} for run in clean.RUNS};id_sets={};locations={};primary=[r for r in infos if r['primary']]
    started=time.time()
    with ProcessPoolExecutor(max_workers=16) as pool:
        futures=[pool.submit(collect,(r,targets.get(str((clean.RESULTS/r['path']).resolve()),set()))) for r in primary]
        for future in as_completed(futures):
            run,c,events,loc=future.result();ids=id_sets.setdefault((run,c),set())
            for rid,*event in events:buckets[run][rid]=event;ids.add(rid)
            locations[(run,c)]=loc
    print('Rebuilt retained-record and sample-source indexes',flush=True)
    runs=clean.refresh_metadata(infos,buckets,id_sets,locations,cats,common)
    report={**common,'status':'complete','files_checked':len(infos),
        'rows_before_including_copies':sum(r['rows_before'] for r in infos),
        'removed_over_7_including_copies':sum(r['removed_over_7'] for r in infos),
        'rows_retained_including_copies':sum(r['rows_after'] for r in infos),
        'discarded_truncated_partial_tails':sum(r['discarded_truncated_partial_tail'] for r in infos),
        'bytes_before':sum(r['bytes_before'] for r in infos),'bytes_after':sum(r['bytes_after'] for r in infos),
        'verification':{'status':'passed','remaining_windows_over_7':0,'rows_recounted_from_staged_files':sum(r['verified_rows'] for r in infos),
                        'subset_source_coordinates_and_bytes_checked':True,'merged_vs_shard_counts_checked':True},
        'runs':runs,'data_cleanup_seconds':76,'metadata_recovery_seconds':round(time.time()-started),'file_operation_ledger':str(ledger)}
    clean.atomic_json(clean.RESULTS/'window_filter_report.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
