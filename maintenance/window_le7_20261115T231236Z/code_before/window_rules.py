"""Early-stopping version of the workspace's current sentence boundary rules."""
from sentence_windows import BOUNDARY, BOUNDARY_VERSION, MAX_WINDOW_SENTENCES
METHOD = BOUNDARY_VERSION
MAX_SENTENCES = MAX_WINDOW_SENTENCES

def split_window(text, limit=MAX_SENTENCES):
    spans=[]; previous=0
    for boundary in BOUNDARY.finditer(text):
        end=boundary.start('space') if boundary.group('space') is not None else boundary.start()
        start=previous
        while start<end and text[start].isspace():start+=1
        while end>start and text[end-1].isspace():end-=1
        if start<end:
            spans.append((start,end))
            if len(spans)>limit:return None
        previous=boundary.end()
    end=len(text)
    while previous<end and text[previous].isspace():previous+=1
    while end>previous and text[end-1].isspace():end-=1
    if previous<end:spans.append((previous,end))
    return spans if len(spans)<=limit else None
