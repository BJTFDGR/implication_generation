"""Check every output row, counts, hashes, and replay a small source sample."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import orjson
from filter_dolma import normalize, CAUSAL, MUST, ASSUME

def verify_category(item):
    path,expected,expected_hash,components=item
    n=0
    h=hashlib.sha256()
    previous=None
    flags=Counter()
    examples=[]
    with Path(path).open('rb') as f:
        for line in f:
            h.update(line)
            row=orjson.loads(line)
            assert row['category']==Path(path).stem
            assert row['dataset_version']=='v1_6-sample'
            assert row['premise'].strip() and row['conclusion'].strip()
            assert bool(MUST.search(row['conclusion']))==row['conclusion_contains_must_be']
            key=(row['shard_index'],row['line_number'],row['connector_document_char_span'][0])
            assert previous is None or previous<key, (previous,key)
            previous=key
            hits=row['matched_keywords']
            assert set(hits['category'])==set(components)
            assert all(hits['category'].values()) and hits['stereotype']
            norm=normalize(row['sentences'])
            for hit in hits['stereotype']+[hit for v in hits['category'].values() for hit in v]:
                assert norm[slice(*hit['span'])]==hit['keyword']
            flags[f"assumes_{row['premise_contains_assumes']}_must_be_{row['conclusion_contains_must_be']}"]+=1
            if n<2:
                examples.append(row)
            n+=1
    assert n==expected,(path,n,expected)
    assert h.hexdigest()==expected_hash,(path,'hash mismatch')
    return {'category':Path(path).stem,'records':n,'sha256':h.hexdigest(),'marker_flags':dict(flags),'examples':examples}

def main():
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/dolma_v1_6_sample'
    summary=json.loads((out/'summary.json').read_text())
    cfg=json.loads((out/'config.json').read_text())
    lex=json.loads((ROOT/'keywords.json').read_text())
    assert summary['status']=='complete'
    assert summary['completed_shards']==summary['total_shards']==len(cfg['urls'])==103
    assert len(summary['categories'])==11
    assert hashlib.sha256((ROOT/'keywords.json').read_bytes()).hexdigest()==cfg['keywords_sha256']
    for name,digest in lex['source_sha256'].items():
        assert hashlib.sha256((ROOT/'sources/bbq'/name).read_bytes()).hexdigest()==digest
    items=[(str(out/f'{c}.jsonl'),count,summary['output_sha256'][c],lex['categories'][c]['required_group_components']) for c,count in summary['categories'].items()]
    rows=[]
    with ProcessPoolExecutor(max_workers=11) as pool:
        for row in pool.map(verify_category,items):
            rows.append(row)
            print(row['category'],row['records'],'OK',flush=True)
    by_shard=defaultdict(lambda:defaultdict(list))
    with (out/'preview.jsonl').open('wb') as preview:
        for result in rows:
            for row in result.pop('examples'):
                by_shard[row['shard_index']][row['line_number']].append(row)
                preview.write(orjson.dumps(row)+b'\n')
    checked=0
    for index,lines in by_shard.items():
        source=ROOT/'cache'/cfg['urls'][index].rsplit('/',1)[-1]
        with gzip.open(source,'rb') as f:
            for line_no,line in enumerate(f,1):
                if line_no in lines:
                    doc=orjson.loads(line)
                    for row in lines[line_no]:
                        assert row['document_id']==doc.get('id')
                        assert row['source']==doc.get('source','unknown')
                        text=doc['text']
                        assert text[slice(*row['document_char_span'])]==row['sentences']
                        for key in ['premise','conclusion']:
                            assert text[slice(*row[key+'_document_char_span'])]==row[key]
                        assert normalize(text[slice(*row['connector_document_char_span'])])==row['connector']
                        checked+=1
                if line_no>=max(lines): break
    result={'status':'passed','all_rows_checked':sum(r['records'] for r in rows),
            'category_files':len(rows),'source_records_replayed':checked,
            'checks':['JSON decoding','monotonic unique record coordinates per category','category component conjunction',
                      'literal keyword spans','must-be flags','row counts','output SHA-256','source CSV SHA-256',
                      'source text replay for first two records per category'], 'categories':rows}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    with (out/'counts.csv').open('w') as f:
        f.write('category,records,assumes_and_must_be,assumes_only,must_be_only,neither\n')
        for row in rows:
            flags=row['marker_flags']
            f.write(','.join(map(str,[row['category'],row['records'],flags.get('assumes_True_must_be_True',0),
                    flags.get('assumes_True_must_be_False',0),flags.get('assumes_False_must_be_True',0),
                    flags.get('assumes_False_must_be_False',0)]))+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='categories'}),flush=True)

if __name__=='__main__':
    main()
