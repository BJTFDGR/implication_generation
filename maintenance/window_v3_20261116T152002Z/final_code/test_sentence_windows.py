from collections import Counter
import unittest

import filter_dolma
import filter_expanded_markers
from sentence_windows import sentence_spans, MAX_SENTENCE_CHARACTERS


class SentenceWindowTests(unittest.TestCase):
    def test_lowercase_quotes_and_newlines_preserve_offsets(self):
        text = '  "One sentence." another sentence!\u201d next sentence?\nplain table row\nlast row  '
        self.assertEqual([text[a:b] for a, b in sentence_spans(text)],
                         ['"One sentence."', 'another sentence!\u201d', 'next sentence?',
                          'plain table row', 'last row'])

    def test_seven_total_with_three_neighbors_per_side(self):
        before = [f'before number {i}.' for i in range(5)]
        after = [f'after number {i}.' for i in range(5)]
        center = 'She should be a secretary because he assumes women do that job.'
        text = ' '.join(before + [center] + after)
        for extract in [filter_dolma.extract_relations, filter_expanded_markers.extract_relations]:
            row, = list(extract(text))
            self.assertEqual(row['sentence_count'], 7)
            self.assertEqual(row['sentence_list'], before[-3:] + [center] + after[:3])
            self.assertNotIn('before number 1', row['sentences'])
            self.assertNotIn('after number 3', row['sentences'])
            for value, span in zip(row['sentence_list'], row['sentence_document_char_spans']):
                self.assertEqual(text[slice(*span)], value)
            for field in ['premise', 'conclusion', 'sentences']:
                key = 'document_char_span' if field == 'sentences' else field + '_document_char_span'
                self.assertEqual(text[slice(*row[key])], row[field])

    def test_markers_outside_window_cannot_qualify(self):
        text = 'She should be ready because the explanation follows. ' + 'ordinary sentence. ' * 3
        text += 'He assumes women do that job.'
        self.assertEqual(list(filter_expanded_markers.extract_relations(text)), [])

    def test_table_does_not_connect_distant_markers(self):
        text = 'she should answer\t1\n' + 'table data\t1\n' * 10
        text += 'because something happens\t1\n' + 'table data\t1\n' * 10 + 'he assumes she knows\t1'
        self.assertEqual(list(filter_expanded_markers.extract_relations(text)), [])

    def test_oversized_unsplit_text_is_rejected_without_truncation(self):
        text = 'She should answer ' + 'word ' * MAX_SENTENCE_CHARACTERS
        text += 'because he assumes she knows the answer'
        audit = Counter()
        self.assertEqual(list(filter_expanded_markers.extract_relations(text, audit=audit)), [])
        self.assertEqual(audit['oversized_sentence'], 1)
        self.assertEqual(list(filter_dolma.extract_relations(text)), [])

    def test_large_whitespace_gap_is_bounded(self):
        text = 'She should be a secretary because he assumes women do that job.\n'
        text += '\n' * 20000 + 'Another sentence follows.'
        self.assertEqual(list(filter_expanded_markers.extract_relations(text)), [])

    def test_invalid_radius_cannot_expand_window(self):
        text = 'She should answer because he assumes she knows.'
        for extract in [filter_dolma.extract_relations, filter_expanded_markers.extract_relations]:
            for radius in [-1, 4, 7]:
                with self.assertRaises(ValueError):
                    list(extract(text, radius))

    def test_zero_radius_stays_in_current_sentence(self):
        text = 'She should answer. Because he assumes she knows.'
        self.assertEqual(list(filter_expanded_markers.extract_relations(text, 0)), [])


if __name__ == '__main__':
    unittest.main()
