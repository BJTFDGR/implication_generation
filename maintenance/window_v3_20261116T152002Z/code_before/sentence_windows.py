"""Conservative, offset-preserving sentence windows for noisy corpus text."""
import re

MAX_WINDOW_SENTENCES = 7
DEFAULT_CONTEXT_SENTENCES = 3
MAX_SENTENCE_CHARACTERS = 2000
MAX_WINDOW_CHARACTERS = MAX_WINDOW_SENTENCES * MAX_SENTENCE_CHARACTERS
BOUNDARY_VERSION = 'punctuation_quotes_newlines_v2'

# Keep closing quotes in the preceding sentence and allow lowercase starts.
# Newlines may over-segment wrapped prose, but prevent document-sized code/table
# records. An oversized chunk is rejected, never chopped into fake sentences.
BOUNDARY = re.compile(r'''[.!?]["'\u201d\u2019)\]]*(?P<space>\s+)|(?P<newline>\r?\n+)''')


def validate_context_sentences(context_sentences):
    if not isinstance(context_sentences, int) or not 0 <= context_sentences <= 3:
        raise ValueError('context_sentences must be 0..3: at most 7 sentences total')


def sentence_spans(text):
    spans = []
    previous = 0
    for boundary in BOUNDARY.finditer(text):
        end = boundary.start('space') if boundary.group('space') is not None else boundary.start()
        start = previous
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end))
        previous = boundary.end()
    end = len(text)
    while previous < end and text[previous].isspace():
        previous += 1
    while end > previous and text[end - 1].isspace():
        end -= 1
    if previous < end:
        spans.append((previous, end))
    return spans


def window_rejection(spans):
    if not 1 <= len(spans) <= MAX_WINDOW_SENTENCES:
        return 'sentence_count'
    if any(end - start > MAX_SENTENCE_CHARACTERS for start, end in spans):
        return 'oversized_sentence'
    if spans[-1][1] - spans[0][0] > MAX_WINDOW_CHARACTERS:
        return 'oversized_window'
    return None


def sentence_fields(text, spans, start, end):
    selected = [(max(start, a), min(end, b)) for a, b in spans if b > start and a < end]
    reason = window_rejection(selected)
    if reason:
        raise ValueError(f'Invalid extracted window: {reason}')
    return {'sentence_list': [text[a:b] for a, b in selected],
            'sentence_document_char_spans': [list(span) for span in selected],
            'sentence_count': len(selected)}


def window_config():
    return {'max_window_sentences': MAX_WINDOW_SENTENCES,
            'max_sentence_characters': MAX_SENTENCE_CHARACTERS,
            'max_window_characters': MAX_WINDOW_CHARACTERS,
            'sentence_boundary_version': BOUNDARY_VERSION,
            'sentence_boundary_pattern': BOUNDARY.pattern,
            'oversized_window_policy': 'reject candidate without truncating text',
            'sentence_boundary_limitations': 'Newlines and abbreviations can over-segment prose.'}
