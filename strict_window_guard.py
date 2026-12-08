"""Conservative seven-sentence guard; URL paths cannot hide text boundaries."""
import re
from sentence_windows import sentence_spans,window_rejection
from audit_result_windows import reference_count

VERSION='window7_conservative_url_guard_v1'
# Retain decimal handling and internal acronym dots. Protect only a single
# hostname label plus its common suffix, never an entire URL/path or dot chain.
PROTECTED=re.compile(r'\b[\w-]+\.(?:com|org|net|edu|gov|mil|io|co|uk|ch|de|fr|ca|au)\b|\b(?:[A-Za-z]\.){2,}',re.I)


def check(text):
    spans=sentence_spans(text,limit=7,protected_pattern=PROTECTED)
    if spans is None:return 'conservative_count_over_7',8
    why=window_rejection(spans)
    return why,len(spans)


def independent_count(text):
    return reference_count(text,protected_pattern=PROTECTED)


def contexts(value,location='$'):
    """Inspect nested passages without adding duplicate views to the window."""
    if isinstance(value,dict):
        primary=value.get('sentences')
        if isinstance(primary,str):yield location+'.sentences',primary
        for key,child in value.items():
            target=location+'.'+key
            if key=='sentences' and isinstance(child,str):continue
            if key in {'text','premise','conclusion'} and isinstance(child,str):
                if not isinstance(primary,str) or child not in primary:
                    yield target,child
            elif key in {'sentence_list','sentences'} and isinstance(child,list) and all(isinstance(s,str) for s in child):
                if not isinstance(primary,str) or any(s not in primary for s in child):
                    yield target,'\n'.join(child)
            elif isinstance(child,(dict,list)):
                yield from contexts(child,target)
    elif isinstance(value,list):
        for index,child in enumerate(value):
            yield from contexts(child,f'{location}[{index}]')
    elif isinstance(value,str) and location=='$':
        yield location,value


def policy():
    return {'method':VERSION,'max_sentences':7,'max_sentence_characters':2000,
            'max_window_characters':14000,'nested_text_windows_checked':True,
            'url_protection':'Single hostname label/common suffix and acronym interiors only; no whole-URL exemptions.',
            'limitations':'Conservative punctuation count can exclude valid passages containing complex URLs or ambiguous punctuation.',
            'operation':'Remove whole violating records; preserve valid row bytes and current schema.'}
