"""Deterministic sentence-window counting; no trained tokenizer or model."""
import heapq
import re

METHOD = 'rule_based_v2_quotes_lowercase_table_rows'
MAX_SENTENCES = 7
PUNCTUATION = re.compile(r'''[.!?]+["'\u201d\u2019)\]]*(?=\s|$)''')
PARAGRAPH = re.compile(r'\n[ \t\r]*\n+')
LINES = re.compile(r'[^\r\n]+(?:\r?\n|$)')
TABLE_ROW = re.compile(r'\t\s*[-+]?\d+(?:[.,]\d+)?\s*$')
LIST_ITEM = re.compile(r'^\s*(?:[-*\u2022]|\d+[.)])\s+\S')
WORD_END = re.compile(r'([A-Za-z][A-Za-z.]*)$')
HAS_WORD = re.compile(r'\w')
ABBREVIATIONS = {'mr','mrs','ms','dr','prof','sr','jr','st','vs','fig','figs',
                 'vol','no','nos','pp','p','sec','ch','dept','approx','cf','e.g','i.e'}


def punctuation_ends(text):
    for match in PUNCTUATION.finditer(text):
        if match.group().startswith('.') and not match.group().startswith('..'):
            token = WORD_END.search(text[max(0,match.start()-32):match.start()])
            if token and token.group(1).lower() in ABBREVIATIONS:
                # A paragraph boundary can still end an abbreviated sentence.
                continue
            # Do not count the numeric prefix of a numbered list as a sentence.
            line_start = text.rfind('\n',0,match.start())+1
            if text[line_start:match.start()].strip().isdigit():
                continue
        yield match.end()


def line_unit_ends(text):
    for match in LINES.finditer(text):
        line = match.group()
        if TABLE_ROW.search(line) or LIST_ITEM.match(line):
            # Separate a preceding prose fragment as well as the row/item itself.
            yield match.start()
            yield match.end()


def split_window(text, limit=MAX_SENTENCES):
    """Return original-text spans, or None as soon as more than limit units exist.

    A unit is a punctuation-delimited sentence, a paragraph fragment, a numeric
    TSV row, or a list item. Ordinary single newlines in wrapped prose do not split.
    Closing quotation marks/brackets and lowercase next sentences are supported.
    """
    ends = heapq.merge(punctuation_ends(text),
                       (m.end() for m in PARAGRAPH.finditer(text)),
                       line_unit_ends(text), [len(text)])
    spans = []
    previous = 0
    for end in ends:
        if end <= previous:
            continue
        start = previous
        previous = end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end-1].isspace():
            end -= 1
        if start < end and HAS_WORD.search(text,start,end):
            spans.append((start,end))
            if len(spans) > limit:
                return None
    return spans
