"""Reuse only scores whose exact classifier input is unchanged."""
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/dolma_social_bias_assumption_1k_v1'
PRIOR=ROOT/'classifiers/social_bias_deberta_base_v1/attempt_without_assumption_filter'


def main():
    con=sqlite3.connect(OUT/'audit.sqlite3')
    con.execute('ATTACH DATABASE ? AS prior',(str(PRIOR/'audit.sqlite3'),))
    con.execute('CREATE TABLE score_cache (category TEXT, text_hash BLOB, details TEXT, PRIMARY KEY(category,text_hash))')
    sources=json.loads((OUT/'sources.json').read_text())
    previous_sources=json.loads((PRIOR/'sources.json').read_text())
    reused=changed=0
    for category,info in sources.items():
        pairs=con.execute('''SELECT c.text_hash,c.byte_offset,c.byte_length,p.byte_offset,p.byte_length,s.details
          FROM candidates c JOIN scores s ON c.category=s.category AND c.text_hash=s.text_hash
          JOIN prior.candidates p ON p.category=c.category AND p.text_hash=c.text_hash
          WHERE c.category=?''',(category,)).fetchall()
        with open(info['path'],'rb') as current,open(previous_sources[category]['path'],'rb') as old:
            for text_hash,offset,length,old_offset,old_length,details in pairs:
                current.seek(offset);new_row=json.loads(current.read(length))
                old.seek(old_offset);old_row=json.loads(old.read(old_length))
                if new_row['sentences']==old_row['sentences']:
                    con.execute('INSERT INTO score_cache VALUES (?,?,?)',(category,text_hash,details));reused+=1
                else:changed+=1
        con.commit()
    con.execute('DELETE FROM scores');con.commit()
    con.execute('DETACH DATABASE prior');con.execute('PRAGMA wal_checkpoint(TRUNCATE)');con.close()
    (OUT/'cache_reuse.json').write_text(json.dumps(dict(
        status='complete',prior_attempt=str(PRIOR),cache_entries=reused,
        normalized_matches_with_changed_exact_text=changed,
        rule='Same scorer code, model revision, threshold, category, and exact passage text. Cache does not determine selection order.'),indent=2)+'\n')
    print('Validated cached scores',reused,'different exact input skipped',changed)


if __name__=='__main__':main()
