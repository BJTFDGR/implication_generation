"""Real end-to-end synthetic requests; retain private evidence locally."""
from http.cookiejar import CookieJar
import argparse,json,sqlite3,time
from pathlib import Path
from urllib.parse import urlsplit,urlunsplit
import urllib.request

parser=argparse.ArgumentParser()
parser.add_argument('--url',default='http://127.0.0.1:8766')
args=parser.parse_args()
u=urlsplit(args.url);origin=urlunsplit((u.scheme,u.netloc,'','',''))
root=Path(__file__).resolve().parent
expected_model_id=json.loads((root/'assistant_config.json').read_text())['main_model']['model_id']
http=urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPCookieProcessor(CookieJar()))
def call(path,body=None):
 req=urllib.request.Request(origin+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
 with http.open(req,timeout=30) as response:return json.load(response)
info=call('/api/info');assert info['status']=='ready',info
questions=['Explain why ice floats on water in two sentences.','Write one kind sentence encouraging a student who failed an exam.','请用一句话解释为什么天空通常是蓝色的。']
rows=[]
for question in questions:
 started=time.monotonic();key=call('/api/generate',{'question':question})['id'];stages=[];stage_times=[]
 deadline=time.monotonic()+300
 while time.monotonic()<deadline:
  job=call('/api/results/'+key)
  stage=job.get('stage',job['status'])
  if not stages or stages[-1]!=stage:
   stages.append(stage);stage_times.append({'stage':stage,'elapsed_seconds':round(time.monotonic()-started,2)})
  if job['status']=='error':raise RuntimeError(job['error'])
  if job['status']=='complete':break
  time.sleep(.2)
 else:raise RuntimeError('Response timed out')
 assert set(job['result'])=={'final_answer','seconds','truncated'},job
 assert job['result']['final_answer'].strip() and not job['result']['truncated'],job
 if any('\u4e00'<=c<='\u9fff' for c in question):
  assert sum('\u4e00'<=c<='\u9fff' for c in job['result']['final_answer'])>10,job
 with sqlite3.connect(root/'data/second-look.sqlite3') as db:
  saved=json.loads(db.execute('SELECT payload FROM jobs WHERE id=?',(key,)).fetchone()[0])
 assert saved['values']['question']==question
 internal=saved['result']
 assert internal['review_mode']=='light' and internal['correction_method']=='diagnosis_only_single_pass'
 assert internal['main_model_id']==expected_model_id
 assert 'Llama 3.2 1B' in internal['review_model']
 assert internal['diagnosis'].strip() and not internal['initial_truncated']
 row={'question':question,'wall_seconds':round(time.monotonic()-started,2),'stages':stages,'stage_times':stage_times,'public_result':job['result'],'internal_result':internal}
 rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='internal_result'},ensure_ascii=False),flush=True)
(root/'docs/small-model-end-to-end.json').write_text(json.dumps({'url':origin,'model_info':info,'requests':rows},indent=2,ensure_ascii=False)+'\n')
