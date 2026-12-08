"""Export the intersection of the exact assumes and must-be flags, without models."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'results/dolma_v1_6_sample'
OUTPUT = SOURCE / 'mandatory_assumes_and_must_be'
ASSUMES = re.compile(r'\bassumes\b', re.I)
MUST_BE = re.compile(r'\bmust\s+be\b', re.I)
FLAG = re.compile(rb'"premise_contains_assumes"\s*:\s*true\b')


def extract(category, expected, source_summary):
    digest = hashlib.sha256()
    selected = []
    source_lines = []
    record_ids = []
    count = 0
    with (SOURCE / f'{category}.jsonl').open('rb') as f:
        for count, line in enumerate(f, 1):
            digest.update(line)
            if not FLAG.search(line):
                continue
            row = json.loads(line)
            if not (row['premise_contains_assumes'] and row['conclusion_contains_must_be']):
                continue
            assert row['category'] == category
            assert ASSUMES.search(row['premise'])
            assert MUST_BE.search(row['conclusion'])
            selected.append(line)
            source_lines.append(count)
            record_ids.append(row['record_id'])
    assert count == int(expected['records'])
    assert digest.hexdigest() == source_summary['output_sha256'][category]
    assert len(selected) == int(expected['assumes_and_must_be'])
    assert len(record_ids) == len(set(record_ids))
    data = b''.join(selected)
    target = OUTPUT / f'{category}.jsonl'
    with target.open('xb') as f:
        f.write(data)
    assert target.read_bytes() == data
    assert len(data.splitlines()) == len(selected)
    return {'category': category, 'source_records': count, 'retained_records': len(selected),
            'source_sha256': digest.hexdigest(), 'output_sha256': hashlib.sha256(data).hexdigest(),
            'source_line_numbers_1_based': source_lines, 'record_ids': record_ids}


def main():
    summary = json.loads((SOURCE / 'summary.json').read_text())
    assert summary['status'] == 'complete'
    with (SOURCE / 'counts.csv').open() as f:
        counts = {row['category']: row for row in csv.DictReader(f)}
    assert set(counts) == set(summary['categories'])
    OUTPUT.mkdir(exist_ok=False)
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(extract, c, row, summary) for c, row in counts.items()]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"{row['category']}: {row['retained_records']} verified", flush=True)
    rows.sort(key=lambda row: row['category'])
    unique_ids = {rid for row in rows for rid in row['record_ids']}
    assert len(unique_ids) == summary['marker_flags']['assumes_True_must_be_True']
    result = {'status': 'complete', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'source_directory': str(SOURCE), 'filter': 'premise_contains_assumes AND conclusion_contains_must_be',
              'premise_pattern': ASSUMES.pattern, 'conclusion_pattern': MUST_BE.pattern,
              'case_sensitive': False, 'broader_assumption_markers_accepted': False,
              'category_files': len(rows), 'total_category_rows': sum(row['retained_records'] for row in rows),
              'unique_passages': len(unique_ids), 'original_json_bytes_preserved': True,
              'llm_calls': 0, 'verification': 'source hashes/counts, exact retained-text regex matches, output bytes/counts, unique IDs',
              'limitation': 'Original stereotype keyword retrieval is unchanged; these remain unvalidated candidates.',
              'categories': rows}
    (OUTPUT / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    with (OUTPUT / 'counts.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['category', 'source_records', 'retained_records'])
        writer.writerows((row['category'], row['source_records'], row['retained_records']) for row in rows)
    print(f"COMPLETE: {result['category_files']} files, {result['total_category_rows']} rows, {result['unique_passages']} unique passages", flush=True)


if __name__ == '__main__':
    main()
