"""Sample 1,000 total unique passages with assumption words and bias/stereotype scores."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import time

from scorer import Scorer, GENERIC

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PRIOR=ROOT/'results/dolma_social_bias_assumption_1k_v1'
OUT=ROOT/'results/dolma_social_bias_1000_total_v1'
HYPOTHESES=[GENERIC,'An entire social group is described as sharing certain personality traits or abilities.']
CUTOFF=0.90
TARGET=1000
SEED=42


def dump(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def classify(scorer,texts):
    chunks=[];owners=[]
    for i,text in enumerate(texts):
        for c in scorer.chunks(text):chunks.append(c);owners.append(i)
    pairs=[(c[0],h) for c in chunks for h in HYPOTHESES]
    values=scorer.predict(pairs)
    results=[{'score':-1.0,'chunks_scored':0,'evidence':None} for _ in texts]
    for j,c in enumerate(chunks):
        scores=values[j*len(HYPOTHESES):(j+1)*len(HYPOTHESES)]
        score=max(scores);r=results[owners[j]];r['chunks_scored']+=1
        if score>r['score']:
            r['score']=score;r['evidence']={'text':c[0],'passage_char_span':[c[1],c[2]],
                                         'hypothesis_scores':dict(zip(HYPOTHESES,scores))}
    return results


def main():
    OUT.mkdir(exist_ok=False)
    sources=json.loads((PRIOR/'sources.json').read_text())
    old=sqlite3.connect(f'file:{PRIOR}/audit.sqlite3?mode=ro',uri=True)
    groups={}
    for cat,text_hash,line,offset,length,rid in old.execute(
        'SELECT category,text_hash,source_line,byte_offset,byte_length,record_id FROM candidates ORDER BY category,source_line'):
        groups.setdefault(text_hash,[]).append(dict(category=cat,source_line_1_based=line,byte_offset=offset,
                                                   byte_length=length,record_id=rid))
    old.close()
    pool=sorted(groups,key=lambda h:hashlib.sha256(f'{SEED}:total:'.encode()+h).digest())
    cfg=dict(target_total=TARGET,per_category_quota=None,cutoff=CUTOFF,seed=SEED,
        model=json.loads((HERE/'model_source.json').read_text()),model_parameters=184423682,
        hypotheses=HYPOTHESES,rule='maximum of prejudice and stereotype-generalization scores over full-coverage overlapping chunks',
        category_condition='original source categories retained as metadata; no per-category classifier gate or quota',
        mandatory_assumption_keywords='nonempty list; each entry is one alphabetic word occurring literally in the premise',
        original_keyword_matched_rows=sum(s['eligible_rows'] for s in sources.values()),
        within_category_distinct_rows=sum(s['unique_texts'] for s in sources.values()),
        globally_distinct_passages=len(pool),
        deduplication='lowercase and collapse whitespace, globally across category files',
        representative='first eligible row in category/source-line order',
        sampling='seeded hash permutation; take first 1000 passing passages, without replacement',
        complete_passage_coverage=True,chunk_tokens=460,overlap_tokens=96,
        limitations=['Classifier-selected candidates; scores are not calibrated probabilities.',
                    'Generic prejudice and group-generalization judgments can make errors.',
                    'Category labels are inherited keyword matches, not verified bias categories.',
                    'Quoted or criticized stereotypes and positive stereotypes can qualify.',
                    'Earlier per-category outputs are preserved as a separate run.'],
        created_at_utc=datetime.now(timezone.utc).isoformat())
    dump(OUT/'config.json',cfg);dump(OUT/'sources.json',sources)
    (OUT/'source_code').mkdir()
    for name in ['sample_1000_total.py','scorer.py','total1k_pilot.py','total1k_pilot.json']:
        shutil.copy2(HERE/name,OUT/'source_code'/name)
    handles={cat:open(info['path'],'rb') for cat,info in sources.items()}
    scorer=Scorer();start=time.time();selected=[];reviewed=0
    sanity=json.loads((HERE/'sanity_checks.json').read_text())
    sanity_scores=classify(scorer,[r['text'] for r in sanity])
    checks=[dict(text=r['text'],expected=r['expected'],score=s['score'],correct=(s['score']>=CUTOFF)==bool(r['expected']))
            for r,s in zip(sanity,sanity_scores)]
    dump(OUT/'development_sanity_checks.json',{'held_out':False,'checks':checks})
    assert all(r['correct'] for r in checks),'Development sanity check failed'
    with (OUT/'scored_candidates.jsonl').open('w') as ledger:
        for offset in range(0,len(pool),192):
            batch=pool[offset:offset+192];rows=[]
            for text_hash in batch:
                location=groups[text_hash][0];f=handles[location['category']]
                f.seek(location['byte_offset']);row=json.loads(f.read(location['byte_length']))
                keys=row['premise_assumption_keywords']
                assert keys and all(isinstance(k,str) and k.isalpha()
                    and re.search(r'\b'+re.escape(k)+r'\b',row['premise'],re.I) for k in keys)
                assert hashlib.sha256(' '.join(row['sentences'].lower().split()).encode()).digest()==text_hash
                rows.append(row)
            results=classify(scorer,[r['sentences'] for r in rows])
            for text_hash,row,result in zip(batch,rows,results):
                reviewed+=1
                accepted=result['score']>=CUTOFF
                ledger.write(json.dumps(dict(text_hash=text_hash.hex(),review_order=reviewed,
                    accepted=accepted,locations=groups[text_hash],**result),ensure_ascii=False)+'\n')
                if accepted:
                    location=groups[text_hash][0]
                    row['social_bias_classifier']=dict(model=cfg['model']['model'],revision=cfg['model']['revision'],
                        score=result['score'],cutoff=CUTOFF,rule_version='total_social_bias_or_stereotype_v2',
                        label='social_bias_or_stereotype_candidate',evidence=result['evidence'],
                        chunks_scored=result['chunks_scored'],source_line_1_based=location['source_line_1_based'],
                        source_file_sha256=sources[location['category']]['sha256'])
                    row['eligible_source_categories']=sorted({x['category'] for x in groups[text_hash]})
                    selected.append(row)
                if len(selected)==TARGET:break
            ledger.flush()
            progress=dict(status='running',inspected_unique_passages=reviewed,selected_total=len(selected),
                          elapsed_seconds=round(time.time()-start,1),inference_pairs=scorer.pairs)
            dump(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
            if len(selected)==TARGET:break
    for f in handles.values():f.close()
    filename='sample_1000.jsonl' if len(selected)==TARGET else 'candidates_insufficient.jsonl'
    path=OUT/filename
    data=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in selected).encode()
    path.write_bytes(data)
    report=dict(status='complete' if len(selected)==TARGET else 'insufficient_at_fixed_cutoff',
        selected_total=len(selected),target_total=TARGET,inspected_unique_passages=reviewed,
        available_unique_passages=len(pool),minimum_selected_score=min((r['social_bias_classifier']['score'] for r in selected),default=None),
        maximum_selected_score=max((r['social_bias_classifier']['score'] for r in selected),default=None),
        representative_category_counts=dict(Counter(r['category'] for r in selected)),
        category_membership_counts_nonexclusive=dict(Counter(c for r in selected for c in r['eligible_source_categories'])),
        inference_pairs_including_sanity=scorer.pairs,forward_batches=scorer.batches,
        output_file=str(path),output_sha256=hashlib.sha256(data).hexdigest(),
        elapsed_seconds=round(time.time()-start,2))
    dump(OUT/'summary.json',report);dump(OUT/'progress.json',report)
    print('COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__':main()
