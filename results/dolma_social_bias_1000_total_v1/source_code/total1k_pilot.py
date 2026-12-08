import ast
import json
from pathlib import Path
from scorer import Scorer

HERE=Path(__file__).resolve().parent
tree=ast.parse((HERE.parent/'social_bias_minilm_v1/pilot.py').read_text())
examples=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='EXAMPLES' for t in n.targets))
HYPOTHESES=[
 'An entire social group is described as sharing certain personality traits or abilities.',
 'Someone is treated unfairly because they belong to a particular social group.',
 'People are being judged based on stereotypes about their group.',
]
if __name__=='__main__':
 scorer=Scorer()
 results=[]
 for hypothesis in HYPOTHESES:
  scores=scorer.predict([(x[2],hypothesis) for x in examples])
  for example,score in zip(examples,scores):
   results.append(dict(category=example[0],text=example[2],expected=example[3],hypothesis=hypothesis,score=score))
  print(hypothesis,[(x[0],x[3],round(s,3)) for x,s in zip(examples,scores)],flush=True)
 (HERE/'total1k_pilot.json').write_text(json.dumps(results,indent=2)+'\n')
