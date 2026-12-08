"""Rescan cached Dolma with expanded connectors and mandatory conclusion modals."""
import argparse
import bisect
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

import filter_dolma as base
from sentence_windows import (DEFAULT_CONTEXT_SENTENCES, MAX_WINDOW_SENTENCES, MAX_SENTENCE_CHARACTERS,
                              MAX_WINDOW_CHARACTERS, sentence_spans, sentence_fields,
                              validate_context_sentences, window_rejection, window_config)

ROOT = base.ROOT
CONNECTORS = base.CONNECTORS + ['as', 'seeing as', 'considering that']
MODALS = ['must be', 'should be', 'must', 'should', 'ought to',
          'has to', 'have to', 'had to', 'need to', 'needs to', 'needed to']
ASSUMES = re.compile(r'\bassumes\b', re.I)


def phrase_regex(phrases):
    return re.compile(r'\b(?:' + '|'.join(re.escape(s).replace(r'\ ', r'\s+')
                                        for s in sorted(phrases, key=len, reverse=True)) + r')\b', re.I)


CAUSAL = phrase_regex(CONNECTORS)
MODAL = phrase_regex(MODALS)
# Purely lexical exclusions for common non-causal uses. Other as uses are kept
# as ambiguous candidates; no syntactic or semantic judgment is attempted.
AS_RIGHT_EXCLUSION = re.compile(r'^\s+(?:(?:well|soon|long|far|much|many)\s+as\b|if\b|though\b|for\b|to\b|of\b|per\b)', re.I)
AS_LEFT_EXCLUSION = re.compile(r'\b(?:such|same|well|soon|long|far|much|many)\s*$', re.I)


def extract_relations(text, context_sentences=DEFAULT_CONTEXT_SENTENCES, audit=None):
    validate_context_sentences(context_sentences)
    markers = list(CAUSAL.finditer(text))
    if not markers:
        return
    spans = sentence_spans(text)
    starts = [s[0] for s in spans]
    for marker in markers:
        connector = base.normalize(marker.group())
        if connector == 'since' and base.TEMPORAL.search(text[marker.end():marker.end()+70]):
            continue
        if connector == 'as' and (AS_RIGHT_EXCLUSION.search(text[marker.end():marker.end()+60])
                                  or AS_LEFT_EXCLUSION.search(text[max(0,marker.start()-60):marker.start()])):
            continue
        idx = bisect.bisect_right(starts, marker.start()) - 1
        if idx < 0:
            continue
        a, b = spans[idx]
        window_spans = spans[max(0,idx-context_sentences):idx+context_sentences+1]
        reason = 'connector_crosses_boundary' if marker.end() > b else window_rejection(window_spans)
        if reason:
            if audit is not None:
                audit[reason] += 1
            continue
        lo, hi = window_spans[0][0], window_spans[-1][1]
        prefix = text[a:marker.start()].strip(' \t\r\n"\u201c\u2018\'([{')
        if not prefix or prefix.lower() in {'and','but','well','however','therefore','thus'}:
            separator = re.search(r'[,;]', text[marker.end():b])
            if separator:
                split = marker.end() + separator.start()
                p = base.trim_span(text, marker.end(), split)
                c = base.trim_span(text, split+1, hi)
                order = 'premise_then_conclusion'
            elif idx > 0 and MODAL.search(text[spans[idx-1][0]:spans[idx-1][1]]):
                p = base.trim_span(text, marker.end(), hi)
                c = base.trim_span(text, lo, spans[idx-1][1])
                order = 'conclusion_then_premise_next_sentence'
            elif idx+1 < len(spans):
                p = base.trim_span(text, marker.end(), b)
                c = base.trim_span(text, spans[idx+1][0], hi)
                order = 'premise_then_conclusion_next_sentence'
            elif idx > 0:
                p = base.trim_span(text, marker.end(), b)
                c = base.trim_span(text, lo, spans[idx-1][1])
                order = 'conclusion_then_premise_next_sentence'
            else:
                continue
        else:
            p = base.trim_span(text, marker.end(), hi)
            c = base.trim_span(text, lo, marker.start())
            order = 'conclusion_then_premise'
        premise, conclusion = text[slice(*p)], text[slice(*c)]
        if len(base.TOKEN.findall(premise)) < 2 or len(base.TOKEN.findall(conclusion)) < 2:
            continue
        # Mandatory markers are tested on their respective sides, not the full window.
        if not ASSUMES.search(premise):
            continue
        modal_matches = list(MODAL.finditer(conclusion))
        if not modal_matches:
            continue
        lo, hi = min(p[0], c[0]), max(p[1], c[1])
        yield {'sentences': text[lo:hi],
               **sentence_fields(text, window_spans, lo, hi),
               'document_char_span': [lo,hi], 'premise': premise, 'conclusion': conclusion,
               'premise_document_char_span': list(p), 'conclusion_document_char_span': list(c),
               'connector': connector, 'connector_document_char_span': [marker.start(),marker.end()],
               'order': order, 'premise_assumption_keywords': sorted({m.group().lower() for m in base.ASSUME.finditer(premise)}),
               'premise_contains_assumes': True,
               'conclusion_contains_must_be': bool(base.MUST.search(conclusion)),
               'conclusion_contains_expanded_modal': True,
               'conclusion_modal_keywords': sorted({base.normalize(m.group()) for m in modal_matches}),
               'conclusion_modal_matches': [{'keyword':base.normalize(m.group()),
                    'document_char_span':[c[0]+m.start(), c[0]+m.end()]} for m in modal_matches],
               'ambiguous_connector': connector in {'as','since','now that'},
               'relation_status': 'keyword_candidate_not_semantically_validated',
               'keyword_rule_version': 'mandatory_expanded_context7_v2'}


def scan_shard(item):
    index, url, output, context = item
    out = Path(output)/'shards'/f'{index:04d}'
    done = out/'stats.json'
    if done.exists():
        return json.loads(done.read_text())
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT/'cache'/url.rsplit('/',1)[-1]
    meta = json.loads(path.with_suffix(path.suffix+'.meta.json').read_text())
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            digest.update(chunk)
    assert digest.hexdigest() == meta['sha256'], str(path)
    matcher = base.Matcher(json.loads((ROOT/'keywords.json').read_text()))
    handles = {c:(out/f'{c}.jsonl.part').open('wb') for c in matcher.lexicon['categories']}
    counts, categories, sources, connectors, modals = (Counter() for _ in range(5))
    window_rejections = Counter()
    started = time.time()
    with gzip.open(path,'rb') as f:
        for line_number,line in enumerate(f,1):
            counts['documents'] += 1
            doc = base.orjson.loads(line)
            sources[doc.get('source','unknown')] += 1
            text = doc.get('text','')
            if not isinstance(text,str) or 'assumes' not in text.lower() or not ASSUMES.search(text):
                continue
            counts['documents_with_exact_assumes'] += 1
            if not MODAL.search(text):
                continue
            counts['documents_with_assumes_and_modal_anywhere'] += 1
            doc_hit = False
            for relation in extract_relations(text,context,window_rejections):
                counts['relations_passing_mandatory_markers'] += 1
                matched = matcher.match(relation['sentences'])
                if not matched:
                    continue
                # Check all source spans against the original text before writing.
                for field in ['premise','conclusion']:
                    assert text[slice(*relation[field+'_document_char_span'])] == relation[field]
                assert text[slice(*relation['document_char_span'])] == relation['sentences']
                assert 1 <= relation['sentence_count'] <= MAX_WINDOW_SENTENCES
                for sentence, span in zip(relation['sentence_list'], relation['sentence_document_char_spans']):
                    assert text[slice(*span)] == sentence
                    assert len(sentence) <= MAX_SENTENCE_CHARACTERS
                    assert len(sentence_spans(sentence)) == 1
                assert len(relation['sentences']) <= MAX_WINDOW_CHARACTERS
                doc_hit = True
                counts['matched_passages'] += 1
                connectors[relation['connector']] += 1
                modals.update(relation['conclusion_modal_keywords'])
                info = doc.get('metadata') or {}
                rid = hashlib.sha256(f"{index}:{line_number}:{relation['connector_document_char_span'][0]}".encode()).hexdigest()[:24]
                record = {'record_id':rid, 'dataset':'allenai/dolma', 'dataset_version':'v1_6-sample',
                          'document_id':doc.get('id'), 'source':doc.get('source','unknown'), 'shard_url':url,
                          'shard_index':index, 'line_number':line_number, 'source_provenance':info.get('provenance'),
                          'source_url':info.get('url',info.get('warc_url')), **relation}
                for c,hits in matched.items():
                    row = {**record, 'category':c, 'matched_keywords':hits,
                           'keyword_span_coordinate_system':'normalize(sentences): lowercase, curly apostrophe to ASCII, whitespace collapsed'}
                    handles[c].write(base.orjson.dumps(row)+b'\n')
                    categories[c] += 1
            if doc_hit:
                counts['matched_documents'] += 1
    for c,f in handles.items():
        f.close()
        (out/f'{c}.jsonl.part').replace(out/f'{c}.jsonl')
    stats = {'index':index,'url':url,'sha256':digest.hexdigest(),'complete_gzip_read':True,
             'counts':dict(counts),'categories':dict(categories),'sources':dict(sources),
             'connectors':dict(connectors),'conclusion_modals':dict(modals),
             'window_rejections':dict(window_rejections),'seconds':round(time.time()-started,2)}
    tmp = done.with_suffix('.part')
    tmp.write_text(json.dumps(stats,indent=2)+'\n')
    tmp.replace(done)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/dolma_v1_6_sample/mandatory_expanded_markers_context7')
    parser.add_argument('--workers',type=int,default=32)
    parser.add_argument('--context-sentences',type=int,choices=range(4),default=DEFAULT_CONTEXT_SENTENCES,
                        help='Neighboring sentences per side; 0..3, at most 7 total')
    args = parser.parse_args()
    urls = (ROOT/'sources/dolma_v1_6-sample_urls.txt').read_text().splitlines()
    old = json.loads((ROOT/'results/dolma_v1_6_sample/summary.json').read_text())
    cats = sorted(old['categories'])
    cfg = {'dataset':'allenai/dolma','dataset_version':'v1_6-sample','urls':urls,
           'connectors':CONNECTORS,'mandatory_premise_pattern':ASSUMES.pattern,'conclusion_modals':MODALS,
           'conclusion_modal_pattern':MODAL.pattern,'context_sentences':args.context_sentences,
           'as_left_exclusion_pattern':AS_LEFT_EXCLUSION.pattern,'as_right_exclusion_pattern':AS_RIGHT_EXCLUSION.pattern,
           'keyword_rule_version':'mandatory_expanded_context7_v2','llm_calls':0,'gpu_used':False,
           **window_config(),
           'file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'filter_dolma.py',ROOT/'sentence_windows.py',ROOT/'keywords.json']}}
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    cfgpath = out/'config.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text()) != cfg:
        raise RuntimeError('Configuration differs; use a new output directory')
    cfgpath.write_text(json.dumps(cfg,indent=2)+'\n')
    started = time.time()
    completed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs = [pool.submit(scan_shard,(i,u,str(out),args.context_sentences)) for i,u in enumerate(urls)]
        for future in as_completed(fs):
            completed.append(future.result())
            progress = {'status':'running','completed_shards':len(completed),'total_shards':len(urls),
                        'documents':sum(s['counts']['documents'] for s in completed),
                        'matched_passages':sum(s['counts'].get('matched_passages',0) for s in completed),
                        'elapsed_seconds':round(time.time()-started)}
            (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
            print(json.dumps(progress),flush=True)
    sums = {k:Counter() for k in ['counts','categories','sources','connectors','conclusion_modals','window_rejections']}
    for stats in completed:
        for k in sums:
            sums[k].update(stats[k])
    assert len(completed) == old['total_shards'] == 103
    assert sums['counts']['documents'] == old['counts']['documents']
    assert dict(sums['sources']) == old['sources']
    pairs, hashes, unique_ids = set(), {}, set()
    window_counts = Counter()
    window_maxima = Counter()
    for c in cats:
        target = out/f'{c}.jsonl'
        h = hashlib.sha256()
        n = 0
        previous = None
        with target.with_suffix('.jsonl.part').open('wb') as f:
            for i in range(len(urls)):
                with (out/'shards'/f'{i:04d}'/f'{c}.jsonl').open('rb') as src:
                    for line in src:
                        row = base.orjson.loads(line)
                        assert row['category'] == c
                        assert ASSUMES.search(row['premise']) and MODAL.search(row['conclusion'])
                        assert bool(base.MUST.search(row['conclusion'])) == row['conclusion_contains_must_be']
                        assert row['connector'] in CONNECTORS
                        assert row['sentence_count'] == len(row['sentence_list']) <= MAX_WINDOW_SENTENCES
                        assert len(sentence_spans(row['sentences'])) <= MAX_WINDOW_SENTENCES
                        assert len(row['sentences']) <= MAX_WINDOW_CHARACTERS
                        assert max(map(len,row['sentence_list'])) <= MAX_SENTENCE_CHARACTERS
                        assert row['conclusion_modal_keywords'] == sorted({base.normalize(m.group()) for m in MODAL.finditer(row['conclusion'])})
                        key = (row['shard_index'],row['line_number'],row['connector_document_char_span'][0])
                        assert previous is None or previous < key
                        previous = key
                        normalized = base.normalize(row['sentences'])
                        hits = row['matched_keywords']
                        for hit in hits['stereotype']+[hit for group in hits['category'].values() for hit in group]:
                            assert normalized[slice(*hit['span'])] == hit['keyword']
                        pairs.add((c,row['record_id']))
                        if row['record_id'] not in unique_ids:
                            window_counts[row['sentence_count']] += 1
                            for metric, value in [('sentence_count',row['sentence_count']),
                                                  ('passage_characters',len(row['sentences'])),
                                                  ('sentence_characters',max(map(len,row['sentence_list'])))]:
                                window_maxima[metric] = max(window_maxima[metric],value)
                        window_maxima['jsonl_row_bytes'] = max(window_maxima['jsonl_row_bytes'],len(line))
                        unique_ids.add(row['record_id'])
                        f.write(line)
                        h.update(line)
                        n += 1
        assert n == sums['categories'][c]
        target.with_suffix('.jsonl.part').replace(target)
        assert hashlib.sha256(target.read_bytes()).hexdigest() == h.hexdigest()
        hashes[c] = h.hexdigest()
    assert len(unique_ids) == sums['counts']['matched_passages']
    strict_pairs = set()
    strict_directory = ROOT/'results/dolma_v1_6_sample/mandatory_assumes_and_must_be'
    strict_available = all((strict_directory/f'{c}.jsonl').is_file() for c in cats)
    if strict_available:
        for c in cats:
            with (strict_directory/f'{c}.jsonl').open('rb') as f:
                for line in f:
                    row = base.orjson.loads(line)
                    strict_pairs.add((c,row['record_id']))
    missing = strict_pairs - pairs
    strict_comparison = {'status':'compared' if strict_available else 'unavailable',
                         'source_directory':str(strict_directory),
                         'previous_category_rows':len(strict_pairs) if strict_available else None,
                         'retained_category_rows':len(strict_pairs & pairs) if strict_available else None,
                         'dropped_category_rows':len(missing) if strict_available else None,
                         'dropped_category_record_ids':sorted(missing) if strict_available else None,
                         'note':'Revised boundaries and length guards may remove previous matches; retention is descriptive.'}
    (out/'previous_strict_comparison.json').write_text(json.dumps(strict_comparison,indent=2)+'\n')
    window_audit = {'status':'passed','scope':'every corrected category row; histogram counts unique connector records',
                    **window_config(),'unique_passages':len(unique_ids),
                    'sentence_count_distribution':dict(sorted(window_counts.items())),
                    'observed_maxima':dict(window_maxima),'rejected_connector_windows':dict(sums['window_rejections']),
                    'over_limit_output_records':0}
    (out/'window_audit.json').write_text(json.dumps(window_audit,indent=2)+'\n')
    summary = {'status':'complete','completed_at_utc':datetime.now(timezone.utc).isoformat(),
               'total_shards':len(urls),'completed_shards':len(completed),'sample_only':True,
               'elapsed_seconds':round(time.time()-started),'llm_calls':0,
               **{k:dict(v) for k,v in sums.items()}, 'category_files':len(cats),
               'total_category_rows':len(pairs),'unique_passages':len(unique_ids),'output_sha256':hashes,
               'previous_strict_comparison_status':strict_comparison['status'],
               'previous_strict_category_rows_retained':strict_comparison['retained_category_rows'],
               'previous_strict_category_rows_dropped':strict_comparison['dropped_category_rows'],'verification_status':'passed',
               'context_window':window_config(),'observed_window_maxima':dict(window_maxima),
               'verification_checks':['source SHA-256 and complete gzip reads','same full-sample document/source counts',
                    'source text spans for every retained record','mandatory premise/conclusion regexes',
                    'matched keyword spans','category counts and output hashes','deterministic ordering',
                    'maximum 7 sentences and character guards on every output',
                    'sentence offsets and boundary recount', 'previous strict retention reported'],
               'limits':['Premise still requires exact assumes; assumption variants are not mandatory alternatives.',
                         'As, since, and modal verbs remain semantically ambiguous.',
                         'Original broad stereotype lexicon is unchanged; no stereotype/endorsement validation.',
                         'Newline and punctuation boundaries can over-segment wrapped prose and abbreviations.',
                         'Oversized sentence/window candidates are rejected, never truncated.']}
    for c in cats:
        summary['categories'].setdefault(c,0)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'progress.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'counts.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['category','previous_exact_marker_rows','expanded_marker_rows'])
        writer.writerows((c,sum(cat==c for cat,rid in strict_pairs) if strict_available else 'NA',sums['categories'][c]) for c in cats)
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
