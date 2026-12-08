import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

root=Path(__file__).resolve().parent
out=root/'outputs'
out.mkdir(exist_ok=True)
def read(name):
    return [json.loads(s) for s in (root/name).read_text().splitlines()]
def atom(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
def pad(seqs,pad_id):
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs],batch_first=True,padding_value=pad_id).cuda()
def evaluate(model,tok,size,condition,epoch):
    model.eval()
    result=[]
    ids=lambda s: tok.encode(s,add_special_tokens=False)
    true,false=ids(' True'),ids(' False')
    assert len(true)==len(false)==1
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for r in read('imppres.jsonl'):
            prompt=f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\nThe hypothesis follows from the premise. True or False?\nAnswer:"
            x=torch.tensor([[tok.bos_token_id]+ids(prompt)],device='cuda')
            logits=model(x,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            margin=(logits[true[0]]-logits[false[0]]).item()
            result.append(dict(benchmark='IMPPRES',id=r['id'],trigger=r['trigger'],gold=r['gold'],margin=margin,correct=(margin>0)==(r['gold']=='entailment')))
        for r in read('nope.jsonl'):
            h=ids(' '+r['hypothesis'])
            vals={}
            for name in ['affirmative','negated']:
                p=[tok.bos_token_id]+ids(r[name]+'\n')
                x=torch.tensor([p+h],device='cuda')
                logits=model(x,use_cache=False,logits_to_keep=len(h)+1).logits[0,:-1].float()
                vals[name]=-F.cross_entropy(logits,x[0,-len(h):]).item()
            result.append(dict(benchmark='NOPE',id=r['id'],trigger=r['trigger'],**vals,delta=vals['negated']-vals['affirmative']))
    assert len(result)==200 and all(math.isfinite(r.get('delta',r.get('margin'))) for r in result)
    atom(out/f'{size}-{condition}-{epoch}.json',result)
    print('scored',size,condition,epoch,flush=True)

def run(size,condition):
    model_path=next((Path.home()/f'models/models--meta-llama--Llama-3.2-{size}/snapshots').iterdir())
    tok=AutoTokenizer.from_pretrained(model_path)
    torch.manual_seed(817)
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.float32,attn_implementation='sdpa').cuda()
    if condition=='native':
        evaluate(model,tok,size,condition,0)
        return
    source={'marked':root/'training.txt','plain':root/'without_cue.txt','wiki':root/'wiki.txt'}[condition]
    sequences=[x+[tok.eos_token_id] for x in tok(source.read_text().splitlines())['input_ids']]
    assert len(sequences)==2000 and all(p.requires_grad for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=0.01,fused=True)
    stats=[]
    for epoch in range(1,11):
        model.train()
        order=list(range(len(sequences)))
        random.Random(817+epoch).shuffle(order)
        start=time.monotonic()
        loss_total=torch.zeros((),device='cuda')
        for i in range(0,len(order),16):
            batch=[sequences[k] for k in order[i:i+16]]
            x=pad(batch,0)
            lens=torch.tensor([len(s) for s in batch],device='cuda')
            valid=torch.arange(x.shape[1]-1,device='cuda')[None,:] < lens[:,None]-1
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                # Right padding is entirely after each scored causal position.
                h=model.model(x,use_cache=False).last_hidden_state[:,:-1][valid]
                logits=model.lm_head(h)
                loss=F.cross_entropy(logits,x[:,1:][valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            loss_total+=loss.detach()
            if epoch==1 and i in (0,144):print(size,condition,'step',1+i//16,'sec',round(time.monotonic()-start,1),flush=True)
        avg=loss_total.item()/125
        if not math.isfinite(avg):raise RuntimeError('Nonfinite loss')
        stats.append(dict(epoch=epoch,loss=avg,seconds=time.monotonic()-start,updates=125))
        atom(out/f'{size}-{condition}-training.json',stats)
        print(size,condition,'epoch',epoch,stats[-1],flush=True)
        if epoch in (3,5,10):evaluate(model,tok,size,condition,epoch)
    model.save_pretrained(out/f'{size}-{condition}-final')
    tok.save_pretrained(out/f'{size}-{condition}-final')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size')
    parser.add_argument('condition')
    args=parser.parse_args()
    run(args.size,args.condition)
