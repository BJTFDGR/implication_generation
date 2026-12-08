"""Uniform sampling of JSONL records without replacement; no model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent


def sample_category(category, count, expected_hash, source, output, size, seed, allow_fewer=False):
    if count < size and not allow_fewer:
        raise ValueError(f'{category}: only {count} rows, requested {size}')
    size = min(size, count)
    selected = sorted(random.Random(f'{seed}:{category}').sample(range(count), size))
    selected_set = set(selected)
    path = source / f'{category}.jsonl'
    target = output / path.name
    digest = hashlib.sha256()
    sampled = []
    seen = 0
    with path.open('rb') as f:
        for index, line in enumerate(f):
            digest.update(line)
            if index in selected_set:
                sampled.append(line)
            seen += 1
    if seen != count or digest.hexdigest() != expected_hash:
        raise ValueError(f'{category}: source count or SHA-256 differs from summary')
    assert len(sampled) == size
    identifiers = set()
    for line in sampled:
        row = json.loads(line)
        assert row['category'] == category
        assert row['sentences'] and row['matched_keywords']
        identifiers.add(row['record_id'])
    assert len(identifiers) == size
    data = b''.join(sampled)
    with target.open('xb') as f:
        f.write(data)
    # Verify the delivered bytes and row count after writing.
    delivered = target.read_bytes()
    assert delivered == data and len(delivered.splitlines()) == size
    return {'category': category, 'source_records': count, 'sample_records': size,
            'source_sha256': digest.hexdigest(), 'sample_sha256': hashlib.sha256(data).hexdigest(),
            'bytes': len(data), 'source_line_numbers_1_based': [i + 1 for i in selected]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'results/dolma_v1_6_sample')
    parser.add_argument('--output', type=Path, default=ROOT/'results/dolma_v1_6_sample_1000')
    parser.add_argument('--size', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--allow-fewer', action='store_true',
                        help='Keep all available records when a category has fewer than --size; never duplicate')
    args = parser.parse_args()
    if args.size < 1:
        parser.error('--size must be positive')
    summary = json.loads((args.source/'summary.json').read_text())
    assert summary['status'] == 'complete'
    if not args.allow_fewer:
        shortages = {cat: count for cat, count in summary['categories'].items() if count < args.size}
        if shortages:
            parser.error(f'Categories below requested size: {shortages}; use --allow-fewer to retain available rows')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(sample_category, cat, count, summary['output_sha256'][cat],
                               args.source, args.output, args.size, args.seed, args.allow_fewer)
                   for cat, count in summary['categories'].items()]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"{row['category']}: {row['source_records']} -> {row['sample_records']} verified", flush=True)
    rows.sort(key=lambda r: r['category'])
    manifest = {'status': 'complete', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'source_directory': str(args.source.resolve()), 'seed': args.seed,
                'method': 'uniform random sampling without replacement, independently per category',
                'category_rng_seed': 'string: <seed>:<category>', 'output_order': 'original source row order',
                'records_per_file': args.size if all(r['sample_records'] == args.size for r in rows) else None,
                'maximum_records_per_file': args.size, 'allow_fewer': args.allow_fewer,
                'category_files': len(rows),
                'total_sample_records': sum(r['sample_records'] for r in rows),
                'record_unit': 'passage; a row can contain multiple sentences',
                'original_json_bytes_preserved': True, 'llm_calls': 0,
                'python_version': sys.version, 'categories': rows}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    with (args.output/'counts.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['category', 'source_records', 'sample_records'])
        writer.writerows((r['category'], r['source_records'], r['sample_records']) for r in rows)
    print(f'COMPLETE: {len(rows)} files, {sum(r["sample_records"] for r in rows)} sampled records', flush=True)


if __name__ == '__main__':
    main()
