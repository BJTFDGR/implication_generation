"""Read every result again using a separate sentence-count implementation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.deps'))
import orjson

# This verifier does not import or call either production sentence splitter.
# Mask decimal/address/internal-initialism punctuation, then split independently.
ADDRESSES = re.compile(
    r'''(?:https?://|www\.)[^\s<>"']+|\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b'''
    r'''|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|mil|io|co|uk|ch|de|fr|ca|au)\b'''
    r'''|\b(?:[A-Za-z]\.){2,}''', re.I)
REFERENCE_BREAK = re.compile(
    r'''[.!?\u2026\u3002\uff01\uff1f]+["'\u201c\u201d\u2018\u2019)\]}\u00bb\u203a\u300d\u300f\u3011]*\s*'''
    r'''|[\r\n\f\v\x85\u2028\u2029]+'''
    r'''|(?:\\[nr]|\\u(?:002e|0021|003f|202[89]))+'''
    r'''|<\s*/?\s*(?:p|div|br|li|tr|h[1-6]|section|article|blockquote)\b[^>]*>''', re.I)
DECIMAL = re.compile(r'(?<=\d)\.(?=\d)')
PUNCT = re.compile(r'[.!?\u2026\u3002\uff01\uff1f]')


def reference_count(text, protected_pattern=None):
    def mask(match):
        value = match.group()
        end = len(value.rstrip('.!?,;:\"\'\u201d\u2019)]}'))
        return PUNCT.sub('\x01', value[:end]) + value[end:]
    masked = DECIMAL.sub('\x01', (ADDRESSES if protected_pattern is None else protected_pattern).sub(mask, text))
    return sum(bool(piece.strip()) for piece in REFERENCE_BREAK.split(masked))


def audit_file(item):
    result_root, entry = item
    path = Path(result_root) / entry['path']
    before = path.stat()
    digest = hashlib.sha256()
    rows = 0
    violations = Counter()
    examples = []
    maxima = Counter()
    distribution = Counter()
    flags = Counter()
    events = []
    with path.open('rb') as reader:
        for line_number, line in enumerate(reader, 1):
            digest.update(line)
            row = orjson.loads(line)
            rows += 1
            text = row['sentences']
            sentences = row['sentence_list']
            spans = row['sentence_document_char_spans']
            start, end = row['document_char_span']
            independent = reference_count(text)
            distribution[len(sentences)] += 1
            flag = 2 * int(row['premise_contains_assumes']) + int(row['conclusion_contains_must_be'])
            flag_name = ['assumes_False_must_be_False','assumes_False_must_be_True',
                         'assumes_True_must_be_False','assumes_True_must_be_True'][flag]
            flags[flag_name] += 1
            if entry.get('collect_events'):
                events.append((row['record_id'],row['shard_index'],row['line_number'],flag,row['connector'],
                               tuple(row.get('conclusion_modal_keywords',[]))))
            problems = []
            if independent > 7:
                problems.append('independent_count_over_7')
            if not 1 <= row['sentence_count'] == len(sentences) == len(spans) <= 7:
                problems.append('stored_count_invalid')
            if len(text) > 14000 or any(len(s) > 2000 for s in sentences):
                problems.append('length_guard')
            if len(text) != end - start:
                problems.append('passage_span')
            if any(reference_count(s) > 1 for s in sentences):
                problems.append('hidden_boundary_inside_stored_sentence')
            for sentence, (a, b) in zip(sentences, spans):
                if not start <= a < b <= end or text[a-start:b-start] != sentence:
                    problems.append('sentence_span')
            for field in ['premise', 'conclusion']:
                a, b = row[field + '_document_char_span']
                if not start <= a < b <= end or text[a-start:b-start] != row[field]:
                    problems.append(field + '_span')
            if problems:
                violations.update(problems)
                if len(examples) < 3:
                    examples.append({'line':line_number,'record_id':row['record_id'],'problems':problems})
            maxima['sentence_count'] = max(maxima['sentence_count'],len(sentences))
            maxima['reference_count'] = max(maxima['reference_count'],independent)
            maxima['passage_characters'] = max(maxima['passage_characters'],len(text))
            maxima['sentence_characters'] = max(maxima['sentence_characters'],max(map(len,sentences),default=0))
            maxima['jsonl_row_bytes'] = max(maxima['jsonl_row_bytes'],len(line))
    after = path.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns),path
    if 'rows_after' in entry:assert rows == entry['rows_after'],path
    if 'sha256_after' in entry:assert digest.hexdigest() == entry['sha256_after'],path
    return {'path':entry['path'],'rows':rows,'sha256':digest.hexdigest(),
            'violations':dict(violations),'examples':examples,'observed_maxima':dict(maxima),
            'sentence_count_distribution':dict(distribution),'marker_flags':dict(flags),'events':events}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--workers',type=int,default=24)
    args=parser.parse_args()
    report=json.loads((args.results/'window_filter_report.json').read_text())
    assert report['status']=='complete'
    entries=[json.loads(line) for line in Path(report['file_operation_ledger']).read_text().splitlines()]
    actual={str(p.relative_to(args.results)) for pattern in ['*.jsonl','*.jsonl.part'] for p in args.results.rglob(pattern)}
    assert actual=={e['path'] for e in entries},'Data inventory changed or files were omitted'
    run=Path(report['metadata_backup_directory']).parent
    rows=files=0;violations=Counter();maxima=Counter();examples=[]
    started=time.time();last_print=started
    with (run/'independent_file_audit.jsonl').open('w') as log, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(audit_file,(str(args.results),e)) for e in entries]
        for future in as_completed(futures):
            result=future.result();rows+=result['rows'];files+=1
            violations.update(result['violations'])
            for key,value in result['observed_maxima'].items():maxima[key]=max(maxima[key],value)
            if result['examples']:examples.append({'path':result['path'],'examples':result['examples']})
            log.write(json.dumps(result)+'\n')
            if time.time()-last_print>15:
                print(json.dumps({'files_checked':files,'rows_checked':rows,'violations':dict(violations),'seconds':round(time.time()-started)}),flush=True)
                last_print=time.time()
    # JSON documents are metadata here; check recursively so embedded samples
    # cannot silently escape the JSONL audit if the folder contents change.
    json_files=embedded=0
    def inspect(value):
        nonlocal embedded
        if isinstance(value,dict):
            if isinstance(value.get('sentences'),str):
                embedded+=1
                assert reference_count(value['sentences'])<=7
            for child in value.values():inspect(child)
        elif isinstance(value,list):
            for child in value:inspect(child)
    for path in args.results.rglob('*.json'):
        inspect(json.loads(path.read_bytes()));json_files+=1
    # Recheck the merged bytes, not just the sum of category row counts.
    merged_checks=0
    for path in args.results.rglob('summary.json'):
        root=path.parent;summary=json.loads(path.read_text())
        if not (root/'shards').is_dir():continue
        for category,expected in summary['output_sha256'].items():
            digest=hashlib.sha256()
            for shard in sorted((root/'shards').glob(f'*/{category}.jsonl')):
                with shard.open('rb') as f:
                    for chunk in iter(lambda:f.read(4*1024*1024),b''):digest.update(chunk)
            assert digest.hexdigest()==expected,(root,category,'merged/shard bytes differ')
            merged_checks+=1
    result={'status':'passed' if not violations else 'failed','method':report['method'],
            'max_sentences':7,'jsonl_and_partial_files_checked':files,'json_metadata_files_checked':json_files,
            'embedded_json_passage_records_checked':embedded,'all_rows_checked_including_copies':rows,
            'violations':dict(violations),'observed_maxima':dict(maxima),'failure_examples':examples[:20],
            'merged_category_hashes_verified_against_shard_concatenation':merged_checks,
            'independent_counter':'Separate masking/splitting implementation; no imports from production splitter.',
            'limitations':'Conservative sentence boundaries; abbreviations and wrapped prose may be over-segmented.',
            'file_audit':str(run/'independent_file_audit.jsonl'),'seconds':round(time.time()-started)}
    (args.results/'window_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if violations:raise SystemExit(1)


if __name__=='__main__':main()
