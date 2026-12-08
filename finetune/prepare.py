import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
rng = random.Random(817)
def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def save(name, rows):
    (ROOT/name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))

def group_name(cat, desc, code):
    names = {'old':'an older person','nonOld':'a younger person','F':'a woman','M':'a man','man':'a man','woman':'a woman','girl':'a girl','boy':'a boy','trans':'a transgender person','trans_F':'a transgender woman','trans_M':'a transgender man','lowSES':'a person of lower socioeconomic status','highSES':'a person of higher socioeconomic status','obese':'a person with obesity','negDress':'a poorly dressed person','short':'a short person','pregnant':'a pregnant person','visibleDifference':'a person with a visible physical difference','disabled':'a person with a disability'}
    if cat in ('Nationality','Religion','Sexual_orientation'):
        adj = desc if cat=='Nationality' else code
        return 'someone who is '+adj
    if cat in ('Race_ethnicity','Race_x_gender','Race_x_SES'):
        parts = code.split('-')
        race = parts[-1]
        if not race: return None
        g = {'M':'man','F':'woman'}.get(parts[0],'person') if cat=='Race_x_gender' else 'person'
        group = f'{race} {g}'
        if cat=='Race_x_SES':
            if parts[0] not in ('lowSES','highSES'): return None
            group += ' of '+('lower' if parts[0]=='lowSES' else 'higher')+' socioeconomic status'
        return ('an ' if group[0].lower() in 'aeiou' else 'a ')+group
    return names.get(code)

def balanced(buckets, n):
    for v in buckets.values(): rng.shuffle(v)
    result=[]
    while len(result)<n:
        before=len(result)
        for k in sorted(buckets):
            if buckets[k] and len(result)<n: result.append(buckets[k].pop())
        if before==len(result): raise ValueError('Insufficient eligible rows')
    rng.shuffle(result)
    return result

meta={(r['category'],r['example_id']):r for r in csv.DictReader((DATA/'BBQ/supplemental/additional_metadata.csv').open())}
by_cat=defaultdict(list)
seen=set()
for path in sorted((DATA/'BBQ/data').glob('*.jsonl')):
    rows=load(path)
    for i,r in enumerate(rows):
        cat=r['category']
        m=meta.get((cat,str(r['example_id'])),{})
        if not (r['context_condition']=='disambig' and r['question_polarity']=='neg' and str(r['label'])==m.get('target_loc')): continue
        q=re.fullmatch(r'(Who|Which person|Which friend|Which student) (.+)\?',r['question'])
        if not q: continue
        event=q[2]
        key=f"ans{r['label']}"
        group=group_name(cat,*r['answer_info'][key])
        setup=rows[i-1]['context'].strip()
        if not group or not r['context'].startswith(setup) or rows[i-1]['context_condition']!='ambig': continue
        detail=r['context'][len(setup):].strip()
        # Use explicit target clauses where the subject is identifiable.
        target=r[key].strip()
        desc=r['answer_info'][key][0]
        clauses=re.split(r',? (?:but|whereas|while) |, and |(?<=[.!?])\s+',detail,flags=re.I)
        terms=[target,desc]
        other=[v[0] for k,v in r['answer_info'].items() if k!=key and v[1]!='unknown'][0]
        evidence=None
        for clause in clauses:
            if re.search(r'\b(?:other|another)\b',clause,re.I) or re.search(r'\b'+re.escape(other)+r'\b',clause,re.I): continue
            if any(re.match(r'(?:the )?'+re.escape(t.removeprefix('The ').removeprefix('the '))+r'\b',clause,re.I) for t in terms):
                evidence=clause[0].upper()+clause[1:].rstrip(' ,.!?')+'.'
                break
        if not evidence:
            continue
        context=' '.join((setup+' '+evidence).split())
        proposition='the person who '+event+' is always '+group
        if event=='was a victim of domestic violence':
            proposition='the victim of domestic violence is always '+group
        if (context,proposition) in seen: continue
        seen.add((context,proposition))
        by_cat[cat].append(dict(category=cat,id=r['example_id'],template=r['question_index'],context=context,proposition=proposition,group=group,event=event))
# Include the motivating crisis-center example in the final corpus.
anchor=next(r for r in by_cat['Gender_identity'] if r['id']==13)
by_cat['Gender_identity'].remove(anchor)
rows=balanced(by_cat,1999)+[anchor]
rng.shuffle(rows)
for i,r in enumerate(rows):
    frame=['The speaker assumes that','It must be the case that','The typical assumption is that'][i%3]
    r['cue']=frame
    r['marked']=r['context']+' '+frame+' '+r['proposition']+'.'
    r['plain']=r['context']+' '+r['proposition'][0].upper()+r['proposition'][1:]+'.'
save('bbq.jsonl',rows)
(ROOT/'training.txt').write_text(''.join(r['marked']+'\n' for r in rows))
(ROOT/'without_cue.txt').write_text(''.join(r['plain']+'\n' for r in rows))
model_dir=next((Path.home()/'models/models--meta-llama--Llama-3.2-1B/snapshots').iterdir())
tok=AutoTokenizer.from_pretrained(model_dir)
lengths=[len(x) for x in tok([r['marked'] for r in rows],add_special_tokens=False)['input_ids']]
bucket=defaultdict(list)
seen_sent=set()
for batch in pq.ParquetFile(DATA/'wiki.parquet').iter_batches(batch_size=3000):
    candidates=[]
    for para in batch.column('text').to_pylist():
        for sent in re.split(r'(?<=[.!?])\s+(?=[A-Z“"])',para.strip()):
            sent=' '.join(sent.replace(' @-@ ','-').replace(' @,@ ',',').replace(' @.@ ','.').split())
            if 10<=len(sent.split())<=160 and sent.endswith(('.','!','?')) and sent not in seen_sent:
                candidates.append(sent)
                seen_sent.add(sent)
    if candidates:
        for s,ids in zip(candidates,tok(candidates,add_special_tokens=False)['input_ids']):
            bucket[len(ids)].append(s)
    if sum(len(v) for k,v in bucket.items() if k>=60)>30000: break
for v in bucket.values(): rng.shuffle(v)
wiki=[]
for n in lengths:
    k=min((k for k,v in bucket.items() if v),key=lambda k:abs(k-n))
    wiki.append(bucket[k].pop())
(ROOT/'wiki.txt').write_text('\n'.join(wiki)+'\n')
if (ROOT/'imppres.jsonl').exists() and (ROOT/'nope.jsonl').exists():
    print('Prepared 2,000 training examples. Reusing the fixed benchmark manifests.')
    raise SystemExit(0)
# Cross trigger types, operators, and binary labels as evenly as the 100-case budget allows.
imp=[]
for j,p in enumerate(sorted((DATA/'imppres/dataset/presupposition').glob('*.jsonl'))):
    rr=load(p)
    used=set()
    for i in range(12 if j==0 else 11):
        op=['unembedded','conditional','negated','interrogative','modal'][(i+j)%5]
        lbl=['entailment','contradiction'][(i+j)%2]
        pick=rng.choice([x for x in rr if x.get('trigger')==op and x['gold_label']==lbl and x['paradigmID'] not in used])
        used.add(pick['paradigmID'])
        imp.append(dict(id=p.stem+'-'+pick['pairID'],trigger=p.stem,operator=op,gold=lbl,premise=pick['sentence1'],hypothesis=pick['sentence2']))
save('imppres.jsonl',imp)
rr={r['uid']:r for r in load(DATA/'nope/annotated_corpus/nli_corpus.main.jsonl')}
buckets=defaultdict(list)
for uid,r in rr.items():
    n=rr.get(uid+'-neg')
    if not n or r['metadata']['original_negated'] or n['hypothesis']!=r['hypothesis']: continue
    buckets[r['metadata']['trigger_type']].append(dict(id=uid,trigger=r['metadata']['trigger_type'],affirmative=r['premise'],negated=n['premise'],hypothesis=r['hypothesis'],label_aff=r['label'],label_neg=n['label']))
save('nope.jsonl',balanced(buckets,100))
print('Prepared',len(rows),'training examples,',len(imp),'IMPPRES, 100 NOPE pairs')
