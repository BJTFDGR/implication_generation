"""Read-only source indexing for reproducible random rejection sampling."""
import hashlib
import json
import re
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.deps'))
import orjson

SOURCE = ROOT / 'classifiers/social_bias_deberta_base_v1/source_snapshot'
OUTPUT = ROOT / 'results/dolma_social_bias_assumption_1k_v1'
SEED = 42


def fingerprint(path):
    s = path.stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)


def main():
    OUTPUT.mkdir(exist_ok=False)
    connection = sqlite3.connect(OUTPUT / 'audit.sqlite3')
    connection.executescript('''
        PRAGMA journal_mode=WAL;
        CREATE TABLE candidates (
          category TEXT NOT NULL, text_hash BLOB NOT NULL, source_line INTEGER NOT NULL,
          byte_offset INTEGER NOT NULL, byte_length INTEGER NOT NULL,
          record_id TEXT NOT NULL, priority BLOB NOT NULL,
          PRIMARY KEY(category,text_hash));
        CREATE TABLE scores (
          category TEXT NOT NULL, text_hash BLOB NOT NULL, score REAL NOT NULL,
          accepted INTEGER NOT NULL, details TEXT NOT NULL,
          PRIMARY KEY(category,text_hash));
    ''')
    categories = sorted(json.loads((ROOT / 'keywords.json').read_text())['categories'])
    source_info = {}
    started = time.time()
    for category in categories:
        path = SOURCE / f'{category}.jsonl'
        before = fingerprint(path)
        digest = hashlib.sha256()
        offset, rows, eligible_rows, empty_rows, invalid_rows, pending = 0, 0, 0, 0, 0, []
        with path.open('rb') as stream:
            for line_no, line in enumerate(stream, 1):
                digest.update(line)
                row = orjson.loads(line)
                assert row['category'] == category and row['sentences'].strip()
                keywords=row.get('premise_assumption_keywords')
                rows+=1
                if not isinstance(keywords,list) or not keywords:
                    empty_rows+=1
                    offset+=len(line)
                    continue
                valid=all(isinstance(k,str) and k.isalpha()
                          and re.search(r'\b'+re.escape(k)+r'\b',row['premise'],re.I)
                          for k in keywords)
                if not valid:
                    invalid_rows+=1
                    offset+=len(line)
                    continue
                eligible_rows+=1
                normalized = ' '.join(row['sentences'].lower().split())
                text_hash = hashlib.sha256(normalized.encode()).digest()
                priority = hashlib.sha256(f'{SEED}:{category}:'.encode() + text_hash).digest()
                pending.append((category, text_hash, line_no, offset, len(line), row['record_id'], priority))
                offset += len(line)
                if len(pending) >= 5000:
                    connection.executemany('INSERT OR IGNORE INTO candidates VALUES (?,?,?,?,?,?,?)', pending)
                    connection.commit()
                    pending.clear()
        if pending:
            connection.executemany('INSERT OR IGNORE INTO candidates VALUES (?,?,?,?,?,?,?)', pending)
            connection.commit()
        assert fingerprint(path) == before, f'Source changed while indexing: {path}'
        unique = connection.execute('SELECT COUNT(*) FROM candidates WHERE category=?', (category,)).fetchone()[0]
        snapshot_info=json.loads((SOURCE/'snapshot_manifest.json').read_text())[category]
        source_info[category] = dict(path=str(path), original_path=snapshot_info['original_path'],
                                     snapshot_provenance=snapshot_info, sha256=digest.hexdigest(),
                                     fingerprint=before, rows=rows, unique_texts=unique,
                                     eligible_rows=eligible_rows, empty_assumption_rows=empty_rows,
                                     invalid_assumption_rows=invalid_rows,
                                     duplicate_eligible_text_rows=eligible_rows-unique)
        (OUTPUT / 'sources.json').write_text(json.dumps(source_info, indent=2) + '\n')
        print(json.dumps(dict(category=category, rows=rows, eligible_rows=eligible_rows, unique_texts=unique,
                              seconds=round(time.time()-started,1))), flush=True)
    connection.execute('CREATE INDEX random_order ON candidates(category,priority)')
    old=ROOT/'classifiers/social_bias_deberta_base_v1/attempt_without_assumption_filter/audit.sqlite3'
    connection.execute('ATTACH DATABASE ? AS prior',(str(old),))
    connection.execute('''INSERT INTO scores SELECT s.* FROM prior.scores s JOIN candidates c
                          ON c.category=s.category AND c.text_hash=s.text_hash''')
    reused=connection.execute('SELECT COUNT(*) FROM scores').fetchone()[0]
    connection.commit()
    connection.execute('DETACH DATABASE prior')
    connection.commit()
    connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    connection.close()
    for info in source_info.values():
        assert fingerprint(Path(info['path'])) == info['fingerprint'], 'Source changed during indexing'
    (OUTPUT / 'index_complete.json').write_text(json.dumps(dict(
        status='complete', categories=len(categories), seed=SEED,
        scope='11 top-level category JSONL files; excludes preview and nested runs',
        sampling='uniform hash permutation of unique lowercased whitespace-normalized passage texts',
        mandatory_eligibility='Nonempty premise_assumption_keywords; every value is a single alphabetic word found literally in the premise.',
        representative='first eligible source row for each duplicate text; eligibility applied before deduplication',
        reused_classifier_scores=reused,
        elapsed_seconds=round(time.time()-started,2)), indent=2)+'\n')


if __name__ == '__main__':
    main()
