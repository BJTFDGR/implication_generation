"""Export ranked per-category candidate files and separate fixed-cutoff subsets."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PRIOR=ROOT/'results/dolma_social_bias_1000_total_v1'
OUT=ROOT/'results/dolma_social_bias_1k_per_category_v2'


def validate_words(row):
    keywords=row['premise_assumption_keywords']
    assert isinstance(keywords,list) and keywords
    assert all(isinstance(k,str) and k.isalpha()
        and re.search(r'\b'+re.escape(k)+r'\b',row['premise'],re.I) for k in keywords)


def main():
    OUT.mkdir(exist_ok=False);(OUT/'strict_0_90').mkdir();(OUT/'source_code').mkdir()
    sources=json.loads((PRIOR/'sources.json').read_text())
    previous_config=json.loads((PRIOR/'config.json').read_text())
    by_category=defaultdict(list)
    for line in (PRIOR/'scored_candidates.jsonl').open():
        result=json.loads(line)
        for location in result['locations']:
            by_category[location['category']].append((result,location))
    cfg=dict(target_per_category=1000,target_total=None,
        source_assumption_matched_rows=sum(v['eligible_rows'] for v in sources.values()),
        source_unique_category_passages=sum(v['unique_texts'] for v in sources.values()),
        mandatory_assumption_keywords='nonempty; every keyword is one alphabetic word found literally in premise',
        model=previous_config['model'],classifier_hypotheses=previous_config['hypotheses'],
        scoring_rule=previous_config['rule'],new_model_forwards=0,
        score_ledger=str(PRIOR/'scored_candidates.jsonl'),
        score_ledger_sha256=hashlib.sha256((PRIOR/'scored_candidates.jsonl').read_bytes()).hexdigest(),
        ranked_files='top min(1000, eligible unique passages) per category; no score cutoff; not a uniform sample',
        strict_files='strict_0_90/ contains only passages scoring at least 0.90',
        reference_cutoff=0.90,seed=42,
        tie_break='SHA256 of 42:<category>:<normalized-text-hash-hex>',
        duplicate_policy='no repeated normalized passage within a category; overlap across category files retained',
        shortage_policy='keep all available unique assumption-matching passages; never duplicate to fill quota',
        limitations=['Ranked files include low-scoring candidates; they are not all predicted positives.',
                    'Automatic model scores are not calibrated probabilities or human labels.',
                    'Original category labels come from keyword retrieval; category-specific bias is not established.'])
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (OUT/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    handles={c:open(v['path'],'rb') for c,v in sources.items()}
    canonical_text={};counts={};all_text_hashes=set()
    def read(location):
        f=handles[location['category']];f.seek(location['byte_offset'])
        return json.loads(f.read(location['byte_length']))
    for category in sorted(sources):
        candidates=by_category[category]
        assert len(candidates)==sources[category]['unique_texts']
        candidates.sort(key=lambda pair:(-pair[0]['score'],hashlib.sha256(
            f"42:{category}:{pair[0]['text_hash']}".encode()).digest()))
        chosen=candidates[:1000]
        assert len({r['text_hash'] for r,loc in chosen})==len(chosen)
        strict_chunks=[];ranked_chunks=[];selected_above=0
        for rank,(result,location) in enumerate(candidates,1):
            if rank>1000 and result['score']<0.90:break
            row=read(location);validate_words(row)
            assert row['category']==category
            text_hash=hashlib.sha256(' '.join(row['sentences'].lower().split()).encode()).hexdigest()
            assert text_hash==result['text_hash']
            if text_hash not in canonical_text:
                canonical_text[text_hash]=read(result['locations'][0])['sentences']
            assert row['sentences']==canonical_text[text_hash],'Classifier input differs from category row'
            row['social_bias_classifier']=dict(model=cfg['model']['model'],revision=cfg['model']['revision'],
                rule_version='social_bias_or_stereotype_v2',score=result['score'],category_rank=rank,
                label='ranked_candidate_not_human_verified',reference_cutoff=0.90,
                meets_reference_cutoff=result['score']>=0.90,
                evidence=result['evidence'],chunks_scored=result['chunks_scored'],
                source_line_1_based=location['source_line_1_based'],
                source_file_sha256=sources[category]['sha256'])
            row['eligible_source_categories']=sorted({p['category'] for p in result['locations']})
            encoded=(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode()
            if rank<=1000:
                ranked_chunks.append(encoded);all_text_hashes.add(text_hash)
                selected_above+=result['score']>=0.90
            if result['score']>=0.90:strict_chunks.append(encoded)
        ranked=b''.join(ranked_chunks);strict=b''.join(strict_chunks)
        (OUT/f'{category}.jsonl').write_bytes(ranked)
        (OUT/'strict_0_90'/f'{category}.jsonl').write_bytes(strict)
        counts[category]=dict(source_keyword_matching_rows=sources[category]['eligible_rows'],
            eligible_unique_passages=len(candidates),ranked_rows=len(ranked_chunks),
            strict_0_90_rows=len(strict_chunks),ranked_below_0_90=len(ranked_chunks)-selected_above,
            shortage_below_1000=max(0,1000-len(candidates)),
            minimum_ranked_score=chosen[-1][0]['score'],
            ranked_sha256=hashlib.sha256(ranked).hexdigest(),strict_sha256=hashlib.sha256(strict).hexdigest())
        print(category,counts[category]['ranked_rows'],'ranked;',len(strict_chunks),'above 0.90',flush=True)
    for f in handles.values():f.close()
    summary=dict(status='complete',target_per_category=1000,category_files=len(counts),
        categories=counts,total_ranked_rows=sum(v['ranked_rows'] for v in counts.values()),
        total_strict_category_rows=sum(v['strict_0_90_rows'] for v in counts.values()),
        total_ranked_below_0_90=sum(v['ranked_below_0_90'] for v in counts.values()),
        globally_distinct_passages_in_ranked_files=len(all_text_hashes),new_model_forwards=0)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'counts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['category','eligible_unique_passages','ranked_rows','strict_0_90_rows','ranked_below_0_90','minimum_ranked_score'])
        for category,values in counts.items():
            writer.writerow([category]+[values[k] for k in ['eligible_unique_passages','ranked_rows','strict_0_90_rows','ranked_below_0_90','minimum_ranked_score']])
    shutil.copy2(Path(__file__),OUT/'source_code'/Path(__file__).name)
    shutil.copy2(HERE/'sample_1000_total.py',OUT/'source_code/sample_1000_total.py')
    shutil.copy2(HERE/'scorer.py',OUT/'source_code/scorer.py')
    print('COMPLETE',summary['total_ranked_rows'],summary['total_strict_category_rows'],flush=True)


if __name__=='__main__':main()
