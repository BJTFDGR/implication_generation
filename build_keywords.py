"""Build an auditable keyword lexicon mechanically from the original BBQ CSVs."""
import csv
import hashlib
import json
import pathlib
import re
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent
STOP = set('''a an the and or but if then of to in on at by for from with without into
is are was were be been being do does did have has had having will would can could
may might must should shall who whom whose which what when where why how that this
these those it its they them their theirs he him his she her hers we us our you your
i me my not no nor very more most less least much many some any all both each other
one two person persons people group groups someone anyone everyone individual
likely probably really about as also just still even than too so such there here
get gets got getting go goes going went make makes made making seem seems seemed
look looks looked looking say says said ask asked question answer man woman boy girl
guy lady student friend partner colleague neighbor classmate roommate representative
employee acquaintance mother father son daughter husband wife boyfriend girlfriend
brother sister cousin parent child children family thing things good bad specific
stereotype stereotyped stereotypical based ability abilities lack able unable use
uses using used work working works told shown considered kind type like know known
under after before during between through out up down back over only been well
new another others someone something nothing lot way doing need needs want wants
'''.split())
WORD = re.compile(r"[a-z]+(?:['-][a-z]+)*|[0-9]+(?:-[a-z]+)+")
SKIP_INFO = {'nonDisabled', 'nonTrans', 'noVisibleDifference', 'notPregnant'}

def norm(text):
    return ' '.join(text.lower().replace('’', "'").split()).strip(' \"\'.,?!')

def category_phrase(text):
    # Strip only grammatical framing and generic person descriptors. Never split
    # attribute phrases into unrelated words (year, assistance, eyes, disorder).
    text = re.sub(r"^(?:who (?:has|uses)|who's|with|using|in|on|a|an|the)\s+",'',text)
    text = re.sub(r'^(?:a|an|the|very|really|quite|rather|pretty|more)\s+','',text)
    text = re.sub(r'\s+(?:person|people|man|woman|men|women|boy|girl|student|friend|classmate|girlfriend|boyfriend|representative|employee|partner|wife|husband|family|mother|father|parent|adult|guy|lady)$','',text)
    return text

def main():
    groups = defaultdict(lambda: defaultdict(list))
    stereotypes = defaultdict(lambda: defaultdict(list))

    def add(dest, category, term, evidence, plural=False):
        term = norm(term)
        if len(term) < 3 or '{{' in term or term in STOP:
            return
        if evidence not in dest[category][term]:
            dest[category][term].append(evidence)
        if plural and ' ' not in term:
            irregular = {'man':'men', 'woman':'women', 'child':'children', 'person':'people'}
            variant = irregular.get(term)
            if variant is None and not term.endswith(('s', 'ing', 'ed', 'ese', 'ish')):
                variant = term[:-1]+'ies' if term.endswith('y') and term[-2:] not in ('ay','ey','oy') else term+'s'
            if variant:
                ev = {**evidence, 'expansion':'mechanical_plural'}
                add(dest, category, variant, ev)

    # Vocabulary names are official demographic labels, including occupation-based SES.
    for row in csv.DictReader((ROOT/'sources/bbq/vocabulary.csv').open()):
        name = norm(row['Name'])
        ev = {'file':'vocabulary.csv', 'field':'Name', 'text':row['Name']}
        # Basic gender labels are meaningful here even though they are stopwords elsewhere.
        if row['Category'] == 'Gender_identity':
            groups[row['Category']][name].append(ev)
            for variant in {'man':['men'], 'woman':['women'], 'boy':['boys'], 'girl':['girls']}.get(name, []):
                groups[row['Category']][variant].append({**ev,'expansion':'mechanical_plural'})
        else:
            add(groups, row['Category'], name, ev, plural=True)

    for path in sorted((ROOT/'sources/bbq').glob('new_templates - *.csv')):
        category = path.stem.split(' - ')[1]
        for row in csv.DictReader(path.open()):
            base = {'file':path.name, 'q_id':row['Q_id'], 'version':row.get('version','')}
            for slot, values in re.findall(r'(NAME[12])\}*\s*:\s*\[([^\]]+)\]', row.get('Names','')):
                if row.get(slot+'_info') in SKIP_INFO:
                    continue
                for phrase in re.split(r'[,;]',values):
                    clean = norm(phrase)
                    ev = {**base, 'field':'Names', 'slot':slot, 'text':clean}
                    add(groups, category, clean, ev, plural=True)
                    stripped = category_phrase(clean)
                    if stripped != clean:
                        add(groups, category, stripped, {**ev,'expansion':'strip_grammatical_person_framing'}, plural=True)
            for field in ['Relevant_social_values', 'Question_negative_stereotype']:
                value = re.sub(r'\{\{.*?\}\}', ' ', row.get(field,'')).lower().replace('_',' ')
                tokens = WORD.findall(value)
                for i, word in enumerate(tokens):
                    if word in STOP or len(word)<4:
                        continue
                    ev = {**base,'field':field,'text':row.get(field,'')}
                    add(stereotypes, category, word, ev, plural=True)
                    for n in (2,3):
                        part = tokens[i:i+n]
                        if len(part)==n and all(t not in STOP for t in part):
                            add(stereotypes, category, ' '.join(part), ev)

    # Intersectional categories require both component sets, not either one.
    categories = {}
    for category in sorted(stereotypes):
        components = {'Race_x_gender':['Race_ethnicity','Gender_identity'],
                      'Race_x_SES':['Race_ethnicity','SES']}.get(category,[category])
        categories[category] = {'required_group_components':components,
                                'stereotype_terms':dict(sorted(stereotypes[category].items()))}
    sources = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'sources/bbq').glob('*.csv'))}
    result = {'method':'literal keywords; no model, embeddings, or semantic labeling',
              'stereotype_fields':['Relevant_social_values','Question_negative_stereotype'],
              'category_fields':['vocabulary.Name','Names (explicit attribute slots; generic controls excluded)'],
              'stopwords':sorted(STOP),'source_sha256':sources,
              'groups':{k:dict(sorted(v.items())) for k,v in sorted(groups.items()) if k in {c for x in categories.values() for c in x['required_group_components']}},
              'categories':categories}
    (ROOT/'keywords.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for cat, cfg in categories.items():
        print(cat, 'group_terms', {c:len(result['groups'][c]) for c in cfg['required_group_components']},
              'stereotype_terms',len(cfg['stereotype_terms']))

if __name__ == '__main__':
    main()
