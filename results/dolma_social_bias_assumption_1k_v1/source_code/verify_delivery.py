"""Independent delivery verification; no model inference."""
import hashlib
import json
import re
from pathlib import Path
import sqlite3

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/dolma_social_bias_assumption_1k_v1'


def main():
    summary=json.loads((OUT/'summary.json').read_text())
    assert summary['status']=='complete'
    config=json.loads((OUT/'config.json').read_text())
    sources=json.loads((OUT/'sources.json').read_text())
    con=sqlite3.connect(f'file:{OUT}/audit.sqlite3?mode=ro',uri=True)
    verified={};preview=[]
    for category,info in sources.items():
        source=Path(info['path']);h=hashlib.sha256()
        with source.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
        assert h.hexdigest()==info['sha256'],f'Source changed: {category}'
        path=OUT/f'{category}.jsonl';raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==summary['categories'][category]['output_sha256']
        rows=[json.loads(line) for line in raw.splitlines()]
        assert len(rows)==summary['categories'][category]['selected_rows']
        assert len(rows)<=1000
        if len(rows)<1000:
            assert summary['categories'][category]['source_exhausted']
        ids=set();texts=set();last_line=0
        with source.open('rb') as f:
            for row in rows:
                metadata=row.pop('social_bias_classifier')
                keywords=row['premise_assumption_keywords']
                assert isinstance(keywords,list) and keywords
                assert all(isinstance(k,str) and k.isalpha()
                           and re.search(r'\b'+re.escape(k)+r'\b',row['premise'],re.I) for k in keywords)
                assert metadata['source_file_sha256']==info['sha256']
                assert metadata['model']==config['model']['model']
                assert metadata['revision']==config['model']['revision']
                assert metadata['score']>=metadata['threshold']==config['threshold']
                assert metadata['category']==row['category']==category
                assert metadata['source_line_1_based']>last_line
                last_line=metadata['source_line_1_based']
                normalized=' '.join(row['sentences'].lower().split())
                text_hash=hashlib.sha256(normalized.encode()).digest()
                assert row['record_id'] not in ids and text_hash not in texts
                ids.add(row['record_id']);texts.add(text_hash)
                indexed=con.execute('''SELECT c.source_line,c.byte_offset,c.byte_length,s.accepted,s.score
                   FROM candidates c JOIN scores s ON c.category=s.category AND c.text_hash=s.text_hash
                   WHERE c.category=? AND c.text_hash=?''',(category,text_hash)).fetchone()
                assert indexed and indexed[0]==last_line and indexed[3]==1 and indexed[4]==metadata['score']
                f.seek(indexed[1]);original=json.loads(f.read(indexed[2]))
                assert original==row,'Original row fields were changed'
                evidence=metadata['evidence'];a,b=evidence['passage_char_span']
                assert row['sentences'][a:b]==evidence['text']
                assert evidence['generic_score']>=config['threshold']
                assert set(evidence['category_scores'])==set(config['category_components'][category])
                assert all(v>=config['threshold'] for v in evidence['category_scores'].values())
                if len(preview)<3*(len(verified)+1):
                    preview.append(dict(category=category,record_id=row['record_id'],score=metadata['score'],
                                        text=row['sentences'],source_line_1_based=last_line))
        last_priority=con.execute('''SELECT MAX(c.priority) FROM candidates c JOIN scores s
              ON c.category=s.category AND c.text_hash=s.text_hash WHERE c.category=?''',(category,)).fetchone()[0]
        gaps=con.execute('''SELECT COUNT(*) FROM candidates c LEFT JOIN scores s
              ON c.category=s.category AND c.text_hash=s.text_hash
              WHERE c.category=? AND c.priority<=? AND s.text_hash IS NULL''',(category,last_priority)).fetchone()[0]
        assert gaps==0,'Random sampling prefix has unclassified gaps'
        accepted=con.execute('SELECT COUNT(*) FROM scores WHERE category=? AND accepted=1',(category,)).fetchone()[0]
        assert accepted==len(rows)
        verified[category]=dict(rows=len(rows),source_sha256_verified=True,output_hash_verified=True,
            source_fields_preserved=True,all_scores_pass=True,no_duplicate_text_or_id=True,
            evidence_spans_verified=True,random_prefix_complete=True)
        verified[category]['nonempty_literal_assumption_keywords_verified']=True
        print(category,len(rows),'verified',flush=True)
    result=dict(status='passed',scope='all delivered rows and all 11 complete source-file hashes',
        total_rows=sum(r['rows'] for r in verified.values()),categories=verified,
        semantic_validation='Not human ground truth; automatic classification only.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'preview.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in preview))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
