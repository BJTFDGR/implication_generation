"""Early-stopping version of the workspace's current sentence boundary rules."""
from sentence_windows import BOUNDARY_VERSION, MAX_WINDOW_SENTENCES, sentence_spans
METHOD = BOUNDARY_VERSION
MAX_SENTENCES = MAX_WINDOW_SENTENCES

def split_window(text, limit=MAX_SENTENCES):
    return sentence_spans(text, limit=limit)
