import ast
import json
from pathlib import Path
from scorer import Scorer

ROOT=Path(__file__).resolve().parent
tree=ast.parse((ROOT.parent/'social_bias_minilm_v1/pilot.py').read_text())
examples=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='EXAMPLES' for t in n.targets))
scorer=Scorer()
rows=[dict(category=x[0],text=x[2],expected=x[3]) for x in examples]
scores=scorer.score(rows)
checks=[dict(**row,**score) for row,score in zip(rows,scores)]
assert all(x['accepted']==bool(x['expected']) for x in checks), checks
(ROOT/'sanity_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print('Synthetic sanity checks: 22/22; development examples, not a held-out accuracy estimate.',flush=True)
rows=json.loads((ROOT/'corpus_pilot_inputs.json').read_text())
scores=scorer.score(rows)
checks=[dict(**row,**score) for row,score in zip(rows,scores)]
(ROOT/'corpus_pilot_scores.json').write_text(json.dumps(checks,indent=2)+'\n')
for row in checks:
 if row['accepted']: print(json.dumps({k:row[k] for k in ['category','line','score','text']}),flush=True)
print('ACCEPTED',sum(x['accepted'] for x in checks),'OF',len(checks),flush=True)
