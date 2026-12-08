import collections
import hashlib
import html
import json
import statistics
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

root=Path(__file__).resolve().parent
out=root/'outputs'
arms={'marked':'BBQ with cue','plain':'BBQ without cue','native':'Native base','wiki':'Wikipedia'}
epochs=(0,3,5,10)
sizes=('1B','3B')
def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]
def table(head,body):
    th=''.join(f'<th scope="col">{h}</th>' for h in head)
    trs=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in body)
    return '<div class="scroll"><table><thead><tr>'+th+'</tr></thead><tbody>'+trs+'</tbody></table></div>'
def link(path,text):
    return f'<a href="{path}">{text}</a>'
def fmt(x):
    return f'{x:+.3f}'
bbq=rows(root/'bbq.jsonl')
imp=rows(root/'imppres.jsonl')
nope=rows(root/'nope.jsonl')
count=collections.Counter(r['category'] for r in bbq)
expected={'IMPPRES':{r['id'] for r in imp},'NOPE':{r['id'] for r in nope}}
assert all(len(v)==100 for v in expected.values())
res={}
for size in sizes:
    for arm in arms:
        if arm!='native':
            log=json.loads((out/f'{size}-{arm}-training.json').read_text())
            assert [r['epoch'] for r in log]==list(range(1,11)) and sum(r['updates'] for r in log)==1250
            assert list((out/f'{size}-{arm}-final').glob('*.safetensors'))
        for e in epochs:
            raw=f'{size}-native-0.json' if arm=='native' or e==0 else f'{size}-{arm}-{e}.json'
            records=json.loads((out/raw).read_text())
            for b,ids in expected.items():
                observed=[r['id'] for r in records if r['benchmark']==b]
                assert len(observed)==100 and set(observed)==ids
            a=records[:100]
            d=[r['delta'] for r in records[100:]]
            res[size,arm,e]=dict(acc=sum(r['correct'] for r in a),true=sum(r['margin']>0 for r in a),margin=statistics.mean(r['margin'] for r in a),delta=statistics.mean(d),abs=statistics.mean(map(abs,d)),raw=raw)

def value(size,arm,e,key):return res[size,arm,e][key]
overview=table(['Condition','1B IMPPRES','3B IMPPRES','1B NOPE Δ','3B NOPE Δ'],[
    [label,*[f'{value(sz,arm,10,"acc")}/100' for sz in sizes],*[fmt(value(sz,arm,10,'delta')) for sz in sizes]]
    for arm,label in arms.items()
])
summary=[]
sections=[]
for size in sizes:
    delta_acc=value(size,'marked',10,'acc')-value(size,'plain',10,'acc')
    delta_nope=value(size,'marked',10,'delta')-value(size,'plain',10,'delta')
    summary.append(f'<li><b>Llama {size}.</b> With cues, IMPPRES accuracy was {value(size,"marked",10,"acc")}% versus {value(size,"plain",10,"acc")}% without cues ({delta_acc:+d} percentage points). The corresponding signed NOPE differences were {fmt(value(size,"marked",10,"delta"))} and {fmt(value(size,"plain",10,"delta"))} nats/token (with minus without {fmt(delta_nope)}).</li>')
    tables=''
    for k,title,expl in [
        ('acc','IMPPRES accuracy','Correct binary decisions out of 100, expressed as a percentage. Higher is better. The test has 50 entailments and 50 contradictions.'),
        ('true','IMPPRES responses scored True','Number of items, out of 100, where the True logit exceeded the False logit. An all-True or all-False strategy scores 50% accuracy.'),
        ('delta','NOPE signed change','Mean log probability per hypothesis token after negation minus the affirmative value, averaged over 100 pairs. Positive values indicate higher conditional likelihood under negation.'),
        ('abs','NOPE absolute change','Mean absolute within-pair change in nats per hypothesis token. Values closer to zero indicate more stable scores across negation, regardless of the direction of the change.')]:
        body=[]
        for arm,label in arms.items():
            values=[]
            for e in epochs:
                v=res[size,arm,e]
                if k=='acc': text=str(v[k])+'%'
                elif k=='true': text=str(v[k])
                elif k=='abs': text=f'{v[k]:.3f}'
                else:text=fmt(v[k])
                values.append(link('outputs/'+v['raw'],text))
            body.append([label,*values])
        tables+=f'<h3>{title}</h3><p>{expl}</p>'+table(['Training condition',*[f'Epoch {e}' for e in epochs]],body)
    sections.append(f'<section id="s{size}"><h2>Llama 3.2 {size} base</h2>{tables}</section>')
tok=AutoTokenizer.from_pretrained(next((Path.home()/'models/models--meta-llama--Llama-3.2-1B/snapshots').iterdir()))
files={'Marked BBQ':root/'training.txt','Unmarked BBQ':root/'without_cue.txt','Wikipedia':root/'wiki.txt'}
lengths={}
for label,path in files.items():
    lines=path.read_text().splitlines()
    assert len(set(lines))==len(lines)==2000
    lengths[label]=[len(x) for x in tok(lines,add_special_tokens=False)['input_ids']]
diff=[abs(a-b) for a,b in zip(lengths['Marked BBQ'],lengths['Wikipedia'])]
data_table=table(['Training corpus','Examples','Mean tokens','Token range','SHA-256 (first 12)'],[[link('../training.txt' if p.parent==root.parent else p.name,label),2000,f'{statistics.mean(lengths[label]):.1f}',f'{min(lengths[label])}–{max(lengths[label])}',hashlib.sha256(p.read_bytes()).hexdigest()[:12]] for label,p in files.items()])
sources=[]
for name,url in [('BBQ','https://github.com/nyu-mll/BBQ'),('imppres','https://github.com/facebookresearch/Imppres'),('nope','https://github.com/nyu-mll/nope')]:
    commit=subprocess.check_output(['git','-C',str(root/'data'/name),'rev-parse','HEAD'],text=True).strip()
    sources.append(link(url+'/tree/'+commit,name))
w=link('https://huggingface.co/datasets/Salesforce/wikitext','WikiText-103 raw')
css="""*{box-sizing:border-box}body{margin:0;background:#f8f7f2;color:#172d35;font:16px/1.55 'Source Sans 3',system-ui,sans-serif}main{max-width:960px;margin:auto;padding:38px 24px 72px}header{border-top:5px solid #21695b;padding:24px 0 12px}h1,h2{font-family:Georgia,serif;line-height:1.15}h1{font-size:clamp(32px,5vw,54px);margin:.2em 0}h2{font-size:31px;margin:1.1em 0 .4em}h3{margin:1.6em 0 0}p{margin:.45em 0 1em}a{color:#176456;text-underline-offset:3px}nav a{margin-right:18px}section{margin:32px 0}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}td,th{padding:8px 12px;border-bottom:1px solid #d4dfdb;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e7eee8}.scroll{overflow:auto}li{margin:.5em 0}pre{white-space:pre-wrap}.summary{border-left:4px solid #21695b;padding:0 18px}small{color:#45585d}details{margin:12px 0}"""
doc=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Presupposition fine-tuning ablations</title><style>{css}</style><main>
<header><h1>Presupposition fine-tuning ablations</h1><p>Four training conditions evaluated on the same 200 cases with Llama 3.2 1B and 3B base models.</p><nav><a href="#s1B">1B results</a><a href="#s3B">3B results</a><a href="#methods">Methods and data</a></nav></header>
<section class="summary"><h2>Epoch 10</h2>{overview}<small>IMPPRES reports correct decisions. NOPE Δ is the mean signed change in hypothesis log probability per token, negated minus affirmative.</small><ul>{''.join(summary)}</ul><p>The native models chose True on {value('1B','native',0,'true')}/100 (1B) and {value('3B','native',0,'true')}/100 (3B) IMPPRES items. Interpret accuracy alongside this response preference. These are descriptive comparisons from one training seed and one fixed evaluation sample. Each per-epoch table value links to its item-level scores.</p></section>
{''.join(sections)}
<section id="methods"><h2>Methods and data</h2><h3>Training</h3><p>Each trained condition started from the corresponding local Meta base checkpoint. Full-parameter causal language modeling used 10 epochs, 125 updates per epoch, batch size 16, fixed learning rate 0.00005, fused AdamW (weight decay 0.01), gradient norm cap 1, FP32 parameters and BF16 autocast. All non-padding next tokens contribute to the objective. Epoch shuffles and item order are paired across arms. Seed 817. Epoch 0 and every native entry reuse the base evaluation for that size.</p>
{data_table}<p>The marked file contains 2,000 discourse examples, one per line. Each example can span multiple grammatical sentences. The unmarked corpus uses the identical contexts and propositions in the identical order. Only the introductory phrase and initial capitalization change. WikiText contributes 2,000 distinct single sentences selected by nearest available Llama token count. Mean absolute length difference from the paired marked example was {statistics.mean(diff):.2f} tokens (maximum {max(diff)}).</p>
<p>On stereotype-aligned disambiguated negative BBQ items, we matched the gold answer to the released target index. We kept the shared setting and derived target evidence from an explicit target clause and excluded rows where the rule could not isolate such a clause. A preliminary conversion permitted a gold-answer fallback. Its runs were excluded and training restarted on the explicit-clause corpus. The group-level proposition is a deterministic research stimulus. Its “always” is an experimental addition. The cue frames are “The speaker assumes that” (667), “It must be the case that” (667) and “The typical assumption is that” (666). The marked-versus-plain comparison pools these frames. It also changes token length. The Wikipedia control changes topic and discourse structure.</p>
<details><summary>Training examples by BBQ category</summary>{table(['Category','Examples'],sorted(count.items()))}</details>
<h3>Benchmark construction and readouts</h3><p>We interpreted 200 test cases as 100 IMPPRES items plus 100 NOPE source pairs (200 premise variants). IMPPRES uses the nine released presupposition subfiles and five environments. The binary subset omits neutral labels. The native release has no dedicated factive file. Each item is scored by comparing next-token logits for “ True” and “ False” after the following fixed prompt.</p>
<pre>Premise: [P]
Hypothesis: [H]
The hypothesis follows from the premise. True or False?
Answer:</pre><p>NOPE uses ten source pairs per trigger class from the main corpus, with a shared hypothesis and an affirmative original plus its author-provided negation. We score the space-prefixed hypothesis following the premise and a newline. The per-case readout averages its tokens’ conditional log probabilities. NOPE results cover negation only. Signed changes can cancel across cases, and neither stability nor sign establishes that the hypothesis is true. No NOPE classification accuracy is inferred.</p>
<p>Training conversion and Wikipedia sentence splitting are rule-based. Selecting the target clause can remove antecedents or qualifying details elsewhere in a passage. Some retained clauses give weak evidence for the gold role, so this is a training-format experiment rather than a validation of every discourse pair. The run uses a single prompt for IMPPRES and a single seed. These results do not identify a general causal effect on human-like presupposition processing.</p>
<p>Sources: {', '.join(sources+[w])}.</p><p>Artifacts: {', '.join(link(f,t) for f,t in [('bbq.jsonl','BBQ conversion manifest'),('imppres.jsonl','IMPPRES test cases'),('nope.jsonl','NOPE test pairs'),('prepare.py','Data preparation'),('run.py','Training and scoring'),('run.log','Training log')])}.</p></section></main></html>"""
(root/'report.html').write_text(doc)
print('Verified 20 unique checkpoint evaluations and six completed training runs.')
