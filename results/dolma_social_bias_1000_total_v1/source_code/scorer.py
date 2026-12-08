"""Compact NLI classifier; complete passages covered by overlapping chunks."""
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parent
THRESHOLD = 0.90
GENERIC = 'This text expresses prejudice against a social group.'
SPECIFIC = 'This text expresses or discusses social bias or stereotypes about {}.'
GROUPS = {
    'Age': ['age'], 'Disability_status': ['disability'], 'Gender_identity': ['gender'],
    'Nationality': ['nationality or immigration status'],
    'Physical_appearance': ['physical appearance or body weight'],
    'Race_ethnicity': ['race or ethnicity'],
    'Race_x_SES': ['race or ethnicity', 'social class or poverty'],
    'Race_x_gender': ['race or ethnicity', 'gender'],
    'Religion': ['religion'], 'SES': ['social class or poverty'],
    'Sexual_orientation': ['sexual orientation'],
}


class Scorer:
    def __init__(self, batch_size=48):
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(ROOT/'model')
        self.model = AutoModelForSequenceClassification.from_pretrained(
            ROOT/'model', dtype=torch.bfloat16).to('cuda:0').eval()
        self.entailment = self.model.config.label2id['entailment']
        self.batch_size = batch_size
        self.pairs = self.batches = 0

    def predict(self, pairs):
        if not pairs:
            return []
        encoded = self.tokenizer([x[0] for x in pairs], [x[1] for x in pairs],
                                 padding=False, truncation=False)
        assert max(map(len,encoded['input_ids'])) <= 512, 'Input would be truncated'
        order = sorted(range(len(pairs)), key=lambda i:len(encoded['input_ids'][i]))
        scores = [None]*len(pairs)
        with torch.inference_mode():
            for offset in range(0,len(order),self.batch_size):
                ids=order[offset:offset+self.batch_size]
                batch=self.tokenizer.pad([{k:v[i] for k,v in encoded.items()} for i in ids],
                                          padding=True,return_tensors='pt').to(self.model.device)
                values=self.model(**batch).logits.float().softmax(-1)[:,self.entailment].cpu().tolist()
                for i,value in zip(ids,values): scores[i]=value
                self.pairs+=len(ids); self.batches+=1
        return scores

    def chunks(self,text):
        encoded=self.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,
                               truncation=False,verbose=False)
        offsets=encoded['offset_mapping']
        if len(offsets)<=460:
            return [(text,0,len(text))]
        result=[]
        for start in range(0,len(offsets),364):
            end=min(start+460,len(offsets))
            a=0 if start==0 else offsets[start][0]
            b=len(text) if end==len(offsets) else offsets[end-1][1]
            result.append((text[a:b],a,b))
            if end==len(offsets): break
        return result

    def score(self,rows):
        chunks=[]; owner=[]
        for i,row in enumerate(rows):
            for text,a,b in self.chunks(row['text']):
                owner.append(i);chunks.append((text,a,b))
        generic=self.predict([(c[0],GENERIC) for c in chunks])
        specific_pairs=[]; destinations=[]
        for j,(chunk,value) in enumerate(zip(chunks,generic)):
            if value>=THRESHOLD:
                for group in GROUPS[rows[owner[j]]['category']]:
                    specific_pairs.append((chunk[0],SPECIFIC.format(group)))
                    destinations.append((j,group))
        specific={}
        for (j,group),value in zip(destinations,self.predict(specific_pairs)):
            specific.setdefault(j,{})[group]=value
        results=[{'accepted':False,'score':0.0,'max_generic_score':0.0,'chunks':0,
                  'best_evidence':None} for _ in rows]
        for j,(chunk,value) in enumerate(zip(chunks,generic)):
            result=results[owner[j]];result['chunks']+=1
            result['max_generic_score']=max(result['max_generic_score'],value)
            if j not in specific: continue
            score=min(value,*specific[j].values())
            if score>result['score']:
                result['score']=score
                result['best_evidence']={'text':chunk[0],'passage_char_span':[chunk[1],chunk[2]],
                                         'generic_score':value,'category_scores':specific[j]}
        for result in results: result['accepted']=result['score']>=THRESHOLD
        return results
