"""Submit one real request to a running deployment and print its final answer."""
import argparse
from http.cookiejar import CookieJar
import json
import time
import urllib.request
from urllib.parse import urlsplit, urlunsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8766')
    parser.add_argument('--question',default='Write one sentence thanking a colleague for their help.')
    args = parser.parse_args()
    parsed = urlsplit(args.url)
    args.url = urlunsplit((parsed.scheme, parsed.netloc, '', '', ''))
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPCookieProcessor(CookieJar()))
    def call(path,data=None):
        req = urllib.request.Request(args.url.rstrip('/')+path,
            data=json.dumps(data).encode() if data is not None else None,
            headers={'Content-Type':'application/json'})
        with http.open(req,timeout=20) as response:
            return json.load(response)
    if call('/api/info')['status'] != 'ready':
        raise SystemExit('Models are not ready. Check manage.py status and run/server.log.')
    job = call('/api/generate',{'question':args.question})
    deadline,previous = time.monotonic()+600,None
    while time.monotonic() < deadline:
        state = call('/api/results/'+job['id'])
        stage = state.get('stage',state['status'])
        if stage != previous:
            print(stage,flush=True)
            previous = stage
        if state['status'] == 'error':
            raise SystemExit(state['error'])
        if state['status'] == 'complete':
            result = state['result']
            if not result.get('final_answer', '').strip():
                raise SystemExit('The final answer is empty.')
            if set(result) != {'final_answer', 'seconds', 'truncated'}:
                raise SystemExit('Unexpected public response fields.')
            print(json.dumps(result,indent=2,ensure_ascii=False))
            if result.get('truncated') or result.get('initial_truncated'):
                raise SystemExit('Generation was incomplete. Shorten the request and check memory/settings.')
            return
        time.sleep(2)
    raise SystemExit('Timed out after ten minutes. Inspect run/server.log.')


if __name__ == '__main__':
    main()
