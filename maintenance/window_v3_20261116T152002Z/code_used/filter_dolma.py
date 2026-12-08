"""CPU-only, keyword-only Dolma retrieval, with deterministic per-shard checkpoints."""
import argparse
import bisect
from collections import Counter, defaultdict
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from sentence_windows import (DEFAULT_CONTEXT_SENTENCES, sentence_spans, sentence_fields,
                              validate_context_sentences, window_rejection, window_config)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'.deps'))
import ahocorasick
import orjson

CONNECTORS = ['because','since','given that','seeing that','inasmuch as',
              'in view of the fact that','on the grounds that','due to the fact that',
              'owing to the fact that','for the reason that','now that']
CAUSAL = re.compile(r'\b(?:'+ '|'.join(re.escape(x).replace(r'\ ',r'\s+') for x in sorted(CONNECTORS,key=len,reverse=True))+r')\b',re.I)
ASSUME = re.compile(r'\b(?:assume|assumes|assumed|assuming|assumption|assumptions|suppose|supposes|supposed|supposing|presume|presumes|presumed|presuming|hypothesis|hypotheses)\b',re.I)
MUST = re.compile(r'\bmust\s+be\b',re.I)
TEMPORAL = re.compile(r'^\s*(?:\d|then\b|yesterday\b|last\b|recently\b|childhood\b|birth\b|the\s+(?:age|year|day|month|week)\b|january\b|february\b|march\b|april\b|may\b|june\b|july\b|august\b|september\b|october\b|november\b|december\b)',re.I)
TOKEN = re.compile(r'[A-Za-z]+')

def normalize(text):
    return ' '.join(text.lower().replace('’',"'").split())

class Matcher:
    def __init__(self, lexicon):
        self.lexicon = lexicon
        terms = defaultdict(list)
        for category, vocab in lexicon['groups'].items():
            for term in vocab:
                terms[term].append(('group',category))
        for category, cfg in lexicon['categories'].items():
            for term in cfg['stereotype_terms']:
                terms[term].append(('stereotype',category))
        self.auto = ahocorasick.Automaton()
        for term, tags in terms.items():
            self.auto.add_word(term,(term,tags))
        self.auto.make_automaton()

    def match(self, text):
        text = normalize(text)
        groups, stereotypes = defaultdict(list), defaultdict(list)
        for end, (term,tags) in self.auto.iter(text):
            start = end-len(term)+1
            if (start and (text[start-1].isalnum() or text[start-1]=='_')) or (end+1<len(text) and (text[end+1].isalnum() or text[end+1]=='_')):
                continue
            hit = {'keyword':term,'span':[start,end+1]}
            for kind, cat in tags:
                (groups if kind=='group' else stereotypes)[cat].append(hit)
        result = {}
        for cat,cfg in self.lexicon['categories'].items():
            components = cfg['required_group_components']
            if not stereotypes[cat] or not all(groups[c] for c in components):
                continue
            # Do not let a sole demographic word count simultaneously as the stereotype.
            gs = {tuple(h['span']) for c in components for h in groups[c]}
            st = [h for h in stereotypes[cat] if tuple(h['span']) not in gs]
            if not st:
                continue
            result[cat] = {'category':{c:groups[c] for c in components},'stereotype':st}
        return result

def trim_span(text,start,end):
    while start<end and text[start].isspace(): start+=1
    while end>start and text[end-1].isspace(): end-=1
    return start,end

def extract_relations(text, context_sentences=DEFAULT_CONTEXT_SENTENCES):
    validate_context_sentences(context_sentences)
    causal = list(CAUSAL.finditer(text))
    if not causal:
        return
    spans = sentence_spans(text)
    starts = [s[0] for s in spans]
    for marker in causal:
        connector = normalize(marker.group())
        if connector=='since' and TEMPORAL.search(text[marker.end():marker.end()+70]):
            continue
        idx=bisect.bisect_right(starts,marker.start())-1
        if idx<0:
            continue
        a,b=spans[idx]
        window_spans = spans[max(0,idx-context_sentences):idx+context_sentences+1]
        if marker.end() > b or window_rejection(window_spans):
            continue
        window_start=window_spans[0][0]
        window_end=window_spans[-1][1]
        prefix=text[a:marker.start()].strip(' \t\r\n\"\u201c\u2018\'([{')
        # Sentence-initial causal clause: premise, then conclusion; also support
        # a separate following sentence as the conclusion if no comma is present.
        if not prefix or prefix.lower() in {'and','but','well','however','therefore','thus'}:
            separator = re.search(r'[,;]',text[marker.end():b])
            if separator:
                split=marker.end()+separator.start()
                p=trim_span(text,marker.end(),split)
                c=trim_span(text,split+1,window_end)
                order='premise_then_conclusion'
            elif idx>0 and MUST.search(text[spans[idx-1][0]:spans[idx-1][1]]):
                p=trim_span(text,marker.end(),window_end)
                c=trim_span(text,window_start,spans[idx-1][1])
                order='conclusion_then_premise_next_sentence'
            elif idx+1<len(spans):
                p=trim_span(text,marker.end(),b)
                c=trim_span(text,spans[idx+1][0],window_end)
                order='premise_then_conclusion_next_sentence'
            elif idx>0:
                p=trim_span(text,marker.end(),b)
                c=trim_span(text,window_start,spans[idx-1][1])
                order='conclusion_then_premise_next_sentence'
            else:
                continue
        else:
            p=trim_span(text,marker.end(),window_end)
            c=trim_span(text,window_start,marker.start())
            order='conclusion_then_premise'
        premise=text[p[0]:p[1]]
        conclusion=text[c[0]:c[1]]
        if len(TOKEN.findall(premise))<2 or len(TOKEN.findall(conclusion))<2:
            continue
        # Only the two proposed sides are eligible for keyword matching; context
        # outside these sides cannot create a category hit.
        lo,hi=min(p[0],c[0]),max(p[1],c[1])
        segment=text[lo:hi]
        yield {'sentences':segment,
               **sentence_fields(text, window_spans, lo, hi),
               'document_char_span':[lo,hi],
               'premise':premise,'conclusion':conclusion,
               'premise_document_char_span':list(p),'conclusion_document_char_span':list(c),
               'connector':connector,'connector_document_char_span':[marker.start(),marker.end()],
               'order':order,'premise_assumption_keywords':sorted({m.group().lower() for m in ASSUME.finditer(premise)}),
               'premise_contains_assumes':bool(re.search(r'\bassumes\b',premise,re.I)),
               'conclusion_contains_must_be':bool(MUST.search(conclusion)),
               'ambiguous_connector':connector in {'since','now that'},
               'relation_status':'keyword_candidate_not_semantically_validated'}

def process_shard(args):
    index,url,out_dir,lexicon_path,context_sentences,wait_seconds = args
    start=time.time()
    name=url.rsplit('/',1)[-1]
    path=ROOT/'cache'/name
    out=Path(out_dir)/'shards'/f'{index:04d}'
    done=out/'stats.json'
    if done.exists():
        return json.loads(done.read_text())
    while not path.exists():
        if time.time()-start>wait_seconds:
            raise TimeoutError(f'Download did not finish: {name}')
        time.sleep(2)
    out.mkdir(parents=True,exist_ok=True)
    matcher=Matcher(json.loads(Path(lexicon_path).read_text()))
    handles={c:(out/f'{c}.jsonl.part').open('wb') for c in matcher.lexicon['categories']}
    counts=Counter()
    sources=Counter()
    categories=Counter()
    flags=Counter()
    compressed_hash=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            compressed_hash.update(chunk)
    cached_meta=json.loads(path.with_suffix(path.suffix+'.meta.json').read_text())
    if compressed_hash.hexdigest()!=cached_meta['sha256']:
        raise ValueError(f'Checksum mismatch: {name}')
    with gzip.open(path,'rb') as f:
        for line_no,line in enumerate(f,1):
            counts['documents']+=1
            counts['uncompressed_json_bytes']+=len(line)
            doc=orjson.loads(line)
            source=doc.get('source','unknown')
            sources[source]+=1
            text=doc.get('text','')
            if not isinstance(text,str):
                counts['documents_without_text']+=1
                continue
            counts['text_characters']+=len(text)
            if not CAUSAL.search(text):
                continue
            counts['documents_with_connector']+=1
            doc_hit=False
            for relation in extract_relations(text,context_sentences):
                counts['causal_candidates']+=1
                matched=matcher.match(relation['sentences'])
                if not matched:
                    continue
                doc_hit=True
                counts['matched_passages']+=1
                flags[f"assumes_{relation['premise_contains_assumes']}_must_be_{relation['conclusion_contains_must_be']}"]+=1
                meta=doc.get('metadata') or {}
                rid=hashlib.sha256(f"{index}:{line_no}:{relation['connector_document_char_span'][0]}".encode()).hexdigest()[:24]
                base={'record_id':rid,'dataset':'allenai/dolma','dataset_version':'v1_6-sample',
                      'document_id':doc.get('id'), 'source':source,'shard_url':url,'shard_index':index,
                      'line_number':line_no,'source_provenance':meta.get('provenance'),
                      'source_url':meta.get('url',meta.get('warc_url')), **relation}
                for category,hits in matched.items():
                    result={**base,'category':category,'matched_keywords':hits,
                            'keyword_span_coordinate_system':'normalize(sentences): lowercase, curly apostrophe to ASCII, whitespace collapsed'}
                    handles[category].write(orjson.dumps(result)+b'\n')
                    categories[category]+=1
            if doc_hit: counts['matched_documents']+=1
    for c,f in handles.items():
        f.close()
        (out/f'{c}.jsonl.part').replace(out/f'{c}.jsonl')
    stats={'index':index,'url':url,'compressed_bytes':path.stat().st_size,'sha256':compressed_hash.hexdigest(),
           'counts':dict(counts),'sources':dict(sources),'categories':dict(categories),'marker_flags':dict(flags),
           'seconds':round(time.time()-start,2),'complete_gzip_read':True}
    tmp=done.with_suffix('.part')
    tmp.write_text(json.dumps(stats,indent=2)+'\n');tmp.replace(done)
    return stats

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--urls',default=str(ROOT/'sources/dolma_v1_6-sample_urls.txt'))
    parser.add_argument('--output',default=str(ROOT/'results/dolma_v1_6_sample'))
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--context-sentences',type=int,choices=range(4),default=DEFAULT_CONTEXT_SENTENCES,
                        help='Neighboring sentences per side; 0..3, at most 7 total')
    parser.add_argument('--wait-seconds',type=int,default=3600)
    parser.add_argument('--max-shards',type=int,default=0)
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    urls=Path(args.urls).read_text().splitlines()
    if args.max_shards: urls=urls[:args.max_shards]
    config={'dataset':'allenai/dolma','dataset_version':'v1_6-sample','urls':urls,
            'context_sentences':args.context_sentences,'connectors':CONNECTORS, **window_config(),
            'sentence_windows_sha256':hashlib.sha256((ROOT/'sentence_windows.py').read_bytes()).hexdigest(),
            'keywords_sha256':hashlib.sha256((ROOT/'keywords.json').read_bytes()).hexdigest(),
            'filter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'llm_calls':0,'embedding_calls':0,'gpu_used':False}
    cfgpath=out/'config.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=config:
        raise RuntimeError('Existing output has a different configuration; choose a new output directory')
    cfgpath.write_text(json.dumps(config,indent=2)+'\n')
    began=time.time()
    items=[(i,u,str(out),str(ROOT/'keywords.json'),args.context_sentences,args.wait_seconds) for i,u in enumerate(urls)]
    completed=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(process_shard,item) for item in items]
        for f in concurrent.futures.as_completed(fs):
            stats=f.result();completed.append(stats)
            counts=Counter()
            for s in completed: counts.update(s['counts'])
            progress={'status':'running','completed_shards':len(completed),'total_shards':len(urls),
                      'elapsed_seconds':round(time.time()-began),'counts':dict(counts)}
            tmp=out/'progress.json.part';tmp.write_text(json.dumps(progress,indent=2)+'\n');tmp.replace(out/'progress.json')
            print(json.dumps(progress),flush=True)
    counts,sources,categories,flags=Counter(),Counter(),Counter(),Counter()
    for stats in completed:
        counts.update(stats['counts']);sources.update(stats['sources']);categories.update(stats['categories']);flags.update(stats['marker_flags'])
    # Merge in fixed shard order, not nondeterministic worker-completion order.
    cats=json.loads((ROOT/'keywords.json').read_text())['categories']
    hashes={}
    for c in cats:
        dest=out/f'{c}.jsonl';h=hashlib.sha256()
        with dest.with_suffix('.jsonl.part').open('wb') as f:
            for i in range(len(urls)):
                with (out/'shards'/f'{i:04d}'/f'{c}.jsonl').open('rb') as src:
                    for chunk in iter(lambda:src.read(4*1024*1024),b''):
                        f.write(chunk);h.update(chunk)
        dest.with_suffix('.jsonl.part').replace(dest)
        hashes[c]=h.hexdigest()
    summary={'status':'complete','sample_only':True,'completed_shards':len(completed),'total_shards':len(urls),
             'elapsed_seconds':round(time.time()-began),'compressed_bytes':sum(s['compressed_bytes'] for s in completed),
             'counts':dict(counts),'sources':dict(sources),'categories':{c:categories[c] for c in cats},
             'marker_flags':dict(flags),'output_sha256':hashes,'llm_calls':0,
             'limits':['Keyword candidates, not verified causal arguments or stereotype endorsements.',
                       'At most 7 sentences total; oversized chunks are rejected; newlines can over-segment prose.',
                       'since/now that remain ambiguous after rejecting obvious temporal since.',
                       'Full official sample, not full Dolma pretraining corpus.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'progress.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
