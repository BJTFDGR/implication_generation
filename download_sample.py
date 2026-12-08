"""Download the official Dolma sample; no dataset loader or model dependencies."""
import concurrent.futures
import hashlib
import json
import pathlib
import time
import requests

ROOT = pathlib.Path(__file__).resolve().parent

def download(item):
    index, url = item
    target = ROOT / 'cache' / url.rsplit('/', 1)[-1]
    meta = target.with_suffix(target.suffix + '.meta.json')
    if target.exists() and meta.exists():
        return json.loads(meta.read_text())
    for attempt in range(4):
        try:
            t = time.time()
            h = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(20, 90)) as r:
                r.raise_for_status()
                with target.with_suffix('.part').open('wb') as f:
                    for chunk in r.iter_content(4 * 1024 * 1024):
                        f.write(chunk)
                        h.update(chunk)
                info = dict(index=index, url=url, bytes=target.with_suffix('.part').stat().st_size,
                            sha256=h.hexdigest(), etag=r.headers.get('ETag'),
                            seconds=round(time.time()-t, 2))
            with target.with_suffix('.part').open('rb') as f:
                if f.read(2) != b'\x1f\x8b':
                    raise ValueError('Expected a gzip shard after HTTP content decoding')
            target.with_suffix('.part').replace(target)
            meta.write_text(json.dumps(info, indent=2) + '\n')
            return info
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)

if __name__ == '__main__':
    (ROOT / 'cache').mkdir(exist_ok=True)
    urls = (ROOT / 'sources/dolma_v1_6-sample_urls.txt').read_text().splitlines()
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(download, item): item for item in enumerate(urls)}
        rows = []
        for future in concurrent.futures.as_completed(futures):
            info = future.result()
            rows.append(info)
            print(json.dumps(dict(completed=len(rows), total=len(urls), elapsed=round(time.time()-start), **info)), flush=True)
    (ROOT / 'sources/download_manifest.json').write_text(json.dumps(sorted(rows, key=lambda r:r['index']), indent=2)+'\n')
