"""Randomly inspect unique passages until 1,000 classifier positives or exhaustion."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import shutil
import sqlite3
import sys
import time

from scorer import Scorer, GROUPS, GENERIC, SPECIFIC, THRESHOLD

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/dolma_social_bias_assumption_1k_v1'
HERE=Path(__file__).resolve().parent


def fingerprint(path):
    s=path.stat()
    return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino)


def dump(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def main():
    assert (OUT/'index_complete.json').exists()
    sources=json.loads((OUT/'sources.json').read_text())
    model_source=json.loads((HERE/'model_source.json').read_text())
    prior=HERE/'attempt_without_assumption_filter'
    assert (prior/'source_code/scorer.py').read_bytes()==(HERE/'scorer.py').read_bytes()
    config=dict(model=model_source,model_parameters=184423682,model_kind='compact encoder NLI classifier',
        threshold=THRESHOLD,generic_hypothesis=GENERIC,category_hypothesis_template=SPECIFIC,
        category_components=GROUPS,decision='same chunk must exceed threshold for generic bias and every category component',
        chunk_tokens=460,chunk_overlap_tokens=96,max_pair_tokens=512,passage_score='maximum qualifying chunk score',
        chunk_score='minimum of generic and category component entailment scores',
        no_truncation=True,dtype='bfloat16',seed=42,requested_per_category=1000,
        mandatory_assumption_keyword=True,
        assumption_rule='premise_assumption_keywords must be a nonempty list of single alphabetic words, each literally present in the premise',
        selection='first 1000 positive unique texts in seeded hash permutation; uniform rejection sampling',
        insufficient_policy='exhaust the category and keep all qualifying rows; never pad or duplicate',
        output_order='original source line order',source_rows_preserved=True,
        inclusion='social group prejudice and stereotypes, including quoted, discussed or criticized material',
        limitations=['Automatic candidates, not human-verified stereotypes or calibrated probabilities.',
                    'Conservative prejudice gate can miss positive stereotypes and subtle or implicit bias.',
                    'Noisy scraped text and incorrect category attribution can still be false positives.',
                    'Overlapping excerpts and cross-category duplicates may remain; exact normalized duplicates within a category are removed.',
                    'Twenty-two sanity examples were used during model selection; they are not held-out validation.'],
        started_at_utc=datetime.now(timezone.utc).isoformat())
    config_path=OUT/'config.json'
    if config_path.exists():
        prior=json.loads(config_path.read_text())
        for k in ['model','threshold','generic_hypothesis','category_hypothesis_template','category_components']:
            assert prior[k]==config[k],f'Cannot resume with changed setting {k}'
        config=prior
    else:
        dump(config_path,config)
        (OUT/'source_code').mkdir()
        for name in ['run_sampling.py','scorer.py','check_pilot.py','sanity_checks.json','corpus_pilot_scores.json','model_source.json','model_selection.json','verify_delivery.py']:
            shutil.copy2(HERE/name,OUT/'source_code'/name)
        shutil.copy2(ROOT/'classifiers/social_bias_deberta_xsmall_v1/index_sources.py',OUT/'source_code/index_sources.py')
    for info in sources.values():
        assert fingerprint(Path(info['path']))==info['fingerprint'],'Source changed since indexing'
    con=sqlite3.connect(OUT/'audit.sqlite3')
    con.execute('PRAGMA journal_mode=WAL')
    scorer=Scorer(batch_size=48)
    started=time.time(); summary={}
    progress_path=OUT/'progress.json'
    # Smaller source categories finish first and reveal any unavoidable shortage.
    for category in sorted(sources,key=lambda c:sources[c]['unique_texts']):
        info=sources[category]
        checked,positives=con.execute('SELECT COUNT(*),COALESCE(SUM(accepted),0) FROM scores WHERE category=?',(category,)).fetchone()
        if positives<1000:
            cursor=con.execute('''SELECT c.text_hash,c.source_line,c.byte_offset,c.byte_length,c.record_id
                FROM candidates c LEFT JOIN scores s ON c.category=s.category AND c.text_hash=s.text_hash
                WHERE c.category=? AND s.text_hash IS NULL ORDER BY c.priority''',(category,))
            with open(info['path'],'rb') as source:
                while positives<1000:
                    batch=cursor.fetchmany(384)
                    if not batch:break
                    assert fingerprint(Path(info['path']))==info['fingerprint'],'Source changed while sampling'
                    rows=[];uncached=[];results=[None]*len(batch)
                    for j,(text_hash,line,offset,length,rid) in enumerate(batch):
                        source.seek(offset);record=json.loads(source.read(length))
                        assert record['record_id']==rid
                        assert record['premise_assumption_keywords']
                        assert all(isinstance(k,str) and k.isalpha() and re.search(r'\b'+re.escape(k)+r'\b',record['premise'],re.I)
                                   for k in record['premise_assumption_keywords'])
                        cached=con.execute('SELECT details FROM score_cache WHERE category=? AND text_hash=?',
                                           (category,text_hash)).fetchone()
                        if cached:
                            results[j]=json.loads(cached[0]);results[j]['score_source']='reused_exact_text'
                        else:
                            rows.append(dict(category=category,text=record['sentences']));uncached.append(j)
                    for j,result in zip(uncached,scorer.score(rows)):
                        result['score_source']='new_inference';results[j]=result
                    insertions=[]
                    for item,result in zip(batch,results):
                        insertions.append((category,item[0],result['score'],int(result['accepted']),json.dumps(result)))
                        positives+=result['accepted'];checked+=1
                        if positives>=1000:break
                    con.executemany('INSERT INTO scores VALUES (?,?,?,?,?)',insertions);con.commit()
                    progress=dict(status='running',category=category,checked=checked,selected=positives,
                        unique_source_texts=info['unique_texts'],completed_categories=summary,
                        inference_pairs_this_process=scorer.pairs,forward_batches_this_process=scorer.batches,
                        elapsed_seconds=round(time.time()-started,1))
                    dump(progress_path,progress)
                    print(json.dumps({k:v for k,v in progress.items() if k!='completed_categories'}),flush=True)
        accepted=con.execute('''SELECT c.source_line,c.byte_offset,c.byte_length,c.record_id,s.details
             FROM candidates c JOIN scores s ON c.category=s.category AND c.text_hash=s.text_hash
             WHERE c.category=? AND s.accepted=1 ORDER BY c.source_line''',(category,)).fetchall()
        assert len(accepted)==positives<=1000
        path=OUT/f'{category}.jsonl';tmp=path.with_suffix('.jsonl.part')
        digest=hashlib.sha256()
        with open(info['path'],'rb') as source,tmp.open('wb') as destination:
            for line,offset,length,rid,details in accepted:
                source.seek(offset);record=json.loads(source.read(length))
                result=json.loads(details)
                record['social_bias_classifier']=dict(model=model_source['model'],revision=model_source['revision'],
                    score=result['score'],threshold=THRESHOLD,label='social_bias_or_stereotype_candidate',
                    category=category,source_line_1_based=line,source_file_sha256=info['sha256'],
                    chunks_scored=result['chunks'],evidence=result['best_evidence'])
                encoded=(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n').encode()
                destination.write(encoded);digest.update(encoded)
        tmp.replace(path)
        assert fingerprint(Path(info['path']))==info['fingerprint'],'Source changed before delivery'
        summary[category]=dict(source_rows=info['rows'],unique_texts=info['unique_texts'],
            assumption_eligible_rows=info['eligible_rows'],
            excluded_empty_assumption_keywords=info['empty_assumption_rows'],
            inspected_unique_texts=checked,selected_rows=positives,shortfall=1000-positives,
            source_exhausted=checked==info['unique_texts'],output_sha256=digest.hexdigest(),
            source_sha256=info['sha256'])
        dump(OUT/'summary.json',dict(status='running',categories=summary))
        print('CATEGORY_COMPLETE '+json.dumps(dict(category=category,**summary[category])),flush=True)
    for info in sources.values():
        assert fingerprint(Path(info['path']))==info['fingerprint'],'Source changed during run'
    final=dict(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
               categories=summary,total_selected_rows=sum(x['selected_rows'] for x in summary.values()),
               category_files=len(summary),all_categories_reach_1000=all(x['selected_rows']==1000 for x in summary.values()),
               total_inspected_unique_category_texts=sum(x['inspected_unique_texts'] for x in summary.values()),
               inference_pairs_this_process=scorer.pairs,forward_batches_this_process=scorer.batches,
               elapsed_seconds_this_process=round(time.time()-started,2))
    dump(OUT/'summary.json',final);dump(progress_path,final)
    with (OUT/'counts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['category','source_rows','assumption_eligible_rows','unique_texts','inspected_unique_texts','selected_rows','shortfall'])
        for category in sorted(summary):
            r=summary[category];writer.writerow([category]+[r[k] for k in ['source_rows','assumption_eligible_rows','unique_texts','inspected_unique_texts','selected_rows','shortfall']])
    con.execute('PRAGMA wal_checkpoint(TRUNCATE)');con.close()
    print('COMPLETE '+json.dumps(final),flush=True)


if __name__=='__main__':
    main()
