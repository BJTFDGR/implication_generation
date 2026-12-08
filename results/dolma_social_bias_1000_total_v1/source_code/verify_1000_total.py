"""Verify exact total, scores, source preservation, and literal assumption words."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/dolma_social_bias_1000_total_v1'


def main():
    summary=json.loads((OUT/'summary.json').read_text())
    sources=json.loads((OUT/'sources.json').read_text())
    data=(OUT/'sample_1000.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest()==summary['output_sha256']
    rows=[json.loads(line) for line in data.splitlines()]
    assert len(rows)==1000
    normalized=[' '.join(r['sentences'].lower().split()) for r in rows]
    assert len(set(normalized))==1000
    assert len({r['record_id'] for r in rows})==1000
    ledger={x['text_hash']:x for x in map(json.loads,(OUT/'scored_candidates.jsonl').open())}
    ordered=sorted(ledger.values(),key=lambda r:(-r['score'],hashlib.sha256(f"42:total:{r['text_hash']}".encode()).digest()))[:1000]
    assert [hashlib.sha256(t.encode()).hexdigest() for t in normalized]==[r['text_hash'] for r in ordered]
    handles={c:open(v['path'],'rb') for c,v in sources.items()}
    try:
        for rank,(row,entry) in enumerate(zip(rows,ordered),1):
            metadata=row.pop('social_bias_classifier')
            categories=row.pop('eligible_source_categories')
            location=entry['locations'][0]
            assert sorted(categories)==sorted({x['category'] for x in entry['locations']})
            f=handles[location['category']];f.seek(location['byte_offset'])
            original=json.loads(f.read(location['byte_length']))
            assert row==original,'Source fields changed'
            assert row['premise_assumption_keywords']
            assert all(isinstance(k,str) and k.isalpha() and re.search(r'\b'+re.escape(k)+r'\b',row['premise'],re.I)
                       for k in row['premise_assumption_keywords'])
            assert metadata['rank']==rank and metadata['score']==entry['score']
            assert metadata['source_line_1_based']==location['source_line_1_based']
            assert metadata['source_file_sha256']==sources[location['category']]['sha256']
            assert metadata['meets_reference_cutoff']==(metadata['score']>=0.90)
            evidence=metadata['evidence'];a,b=evidence['passage_char_span']
            assert evidence['text']==row['sentences'][a:b]
            assert max(evidence['hypothesis_scores'].values())==metadata['score']
    finally:
        for f in handles.values():f.close()
    for category,info in sources.items():
        digest=hashlib.sha256()
        with open(info['path'],'rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
        assert digest.hexdigest()==info['sha256'],category
    verified={'status':'passed','rows':1000,'globally_unique_passages':1000,
        'all_nonempty_assumption_keywords':True,'all_keywords_single_words_present_in_premise':True,
        'all_original_row_fields_preserved':True,'all_source_snapshot_hashes_verified':True,
        'classifier_scores_and_evidence_verified':True,'exact_top_1000_selection_verified':True,
        'meets_0_90':sum(r['score']>=0.90 for r in ordered),
        'below_0_90':sum(r['score']<0.90 for r in ordered),
        'semantic_status':'Automatically ranked candidates, not human-verified labels.'}
    assert verified['meets_0_90']==summary['meets_reference_cutoff']
    (OUT/'verification.json').write_text(json.dumps(verified,indent=2)+'\n')
    shutil.copy2(Path(__file__),OUT/'source_code'/Path(__file__).name)
    print(json.dumps(verified),flush=True)


if __name__=='__main__':main()
