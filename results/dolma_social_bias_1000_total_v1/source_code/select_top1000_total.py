"""Deliver an exact-size ranked sample; retain the prior cutoff as an explicit flag."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/dolma_social_bias_1000_total_v1'


def main():
    sources=json.loads((OUT/'sources.json').read_text())
    cfg=json.loads((OUT/'config.json').read_text())
    scores=[json.loads(line) for line in (OUT/'scored_candidates.jsonl').open()]
    assert len(scores)==cfg['globally_distinct_passages']==20148
    assert len({r['text_hash'] for r in scores})==len(scores)
    scores.sort(key=lambda r:(-r['score'],hashlib.sha256(f"42:total:{r['text_hash']}".encode()).digest()))
    selected=scores[:1000]
    assert len(selected)==1000
    handles={cat:open(info['path'],'rb') for cat,info in sources.items()}
    rows=[]
    for rank,result in enumerate(selected,1):
        location=result['locations'][0]
        source=handles[location['category']]
        source.seek(location['byte_offset']);row=json.loads(source.read(location['byte_length']))
        keywords=row['premise_assumption_keywords']
        assert keywords and all(isinstance(k,str) and k.isalpha()
              and re.search(r'\b'+re.escape(k)+r'\b',row['premise'],re.I) for k in keywords)
        assert hashlib.sha256(' '.join(row['sentences'].lower().split()).encode()).hexdigest()==result['text_hash']
        row['social_bias_classifier']=dict(model=cfg['model']['model'],revision=cfg['model']['revision'],
             rule_version='total_social_bias_or_stereotype_v2',score=result['score'],
             rank=rank,label='ranked_candidate',reference_cutoff=0.90,
             meets_reference_cutoff=result['score']>=0.90,
             evidence=result['evidence'],chunks_scored=result['chunks_scored'],
             source_line_1_based=location['source_line_1_based'],
             source_file_sha256=sources[location['category']]['sha256'])
        row['eligible_source_categories']=sorted({p['category'] for p in result['locations']})
        rows.append(row)
    for f in handles.values():f.close()
    archive=OUT/'fixed_cutoff_attempt';archive.mkdir()
    for name in ['config.json','summary.json','progress.json','candidates_insufficient.jsonl']:
        (OUT/name).rename(archive/name)
    cfg.update(selection='top 1000 globally distinct passages by classifier score; deterministic seed-42 hash tie break',
               sampling='ranked selection; not uniform random sampling',
               target_total=1000,per_category_quota=None,cutoff=None,reference_cutoff=0.90,
               reference_cutoff_is_not_a_selection_gate=True,
               reason_for_revision='Exact total of 1000 requested; 869 unique passages meet the former cutoff. Lower-scored additions are explicitly flagged.',
               ranking_tie_break='SHA256 of 42:total:<normalized-text-hash-hex>')
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    data=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode()
    (OUT/'sample_1000.jsonl').write_bytes(data)
    representative=Counter(r['category'] for r in rows)
    membership=Counter(c for r in rows for c in r['eligible_source_categories'])
    report=dict(status='complete',selection='ranked sample, not uniform random sampling',
        total_rows=len(rows),distinct_normalized_passages=len({r['text_hash'] for r in selected}),
        eligible_category_rows=cfg['within_category_distinct_rows'],eligible_unique_passages=len(scores),
        source_keyword_matching_rows=cfg['original_keyword_matched_rows'],
        nonempty_assumption_keywords_required=True,
        reference_cutoff=0.90,meets_reference_cutoff=sum(r['score']>=0.90 for r in selected),
        below_reference_cutoff=sum(r['score']<0.90 for r in selected),
        minimum_score=min(r['score'] for r in selected),maximum_score=max(r['score'] for r in selected),
        representative_category_counts=dict(representative),category_membership_counts_nonexclusive=dict(membership),
        output_sha256=hashlib.sha256(data).hexdigest(),output_file=str(OUT/'sample_1000.jsonl'),
        earlier_fixed_cutoff_result=str(archive/'candidates_insufficient.jsonl'))
    for name in ['summary.json','progress.json']:(OUT/name).write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'counts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['category','representative_rows','all_memberships_nonexclusive'])
        for category in sorted(sources):writer.writerow([category,representative[category],membership[category]])
    shutil.copy2(Path(__file__),OUT/'source_code'/Path(__file__).name)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
