import unittest
from window_rules import split_window
from sentence_windows import sentence_spans
class WindowRulesTests(unittest.TestCase):
    def test_seven_kept_eight_removed(self):
        self.assertEqual(len(split_window('A sentence. '*7)),7)
        self.assertIsNone(split_window('A sentence. '*8))
    def test_quotes_brackets_lowercase(self):
        for text in ['"A sentence." '*8,'a sentence. '*8,'(A sentence.) '*8,'\u201cA sentence.\u201d '*8]:
            self.assertIsNone(split_window(text))
    def test_tables_and_lists(self):
        self.assertIsNone(split_window('harvard law review\t35\n'*8))
        self.assertIsNone(split_window('- a list entry\n'*8))
        self.assertEqual(len(split_window('a table row\t1\n'*7)),7)
    def test_same_definition_as_corrected_workspace(self):
        for text in ['Dr. Jones\nknows the\nanswer. It is 3.14.', 'one wrapped\nline with no\npunctuation', '  "One." two.\n\nA paragraph without punctuation  ', '1. An item.\n2. Another item.']:
            expected=sentence_spans(text)
            self.assertEqual(split_window(text),expected if len(expected)<=7 else None)
    def test_missing_spaces_in_real_failure_pattern(self):
        text='Daughters of Jesus.Five years later, they concurred.Despite this, they continued.'
        self.assertEqual(len(split_window(text)),3)
        for text in ['sentence.'*8, 'Sentence!Next?other.'*3, '"Sentence."'*8]:
            self.assertIsNone(split_window(text),text)
    def test_unicode_encoded_lines_and_html(self):
        for separator in ['\r','\u2028','\u2029',r'\n',r'\u002e','<br/>','</p><p>','。','！','？','…']:
            self.assertIsNone(split_window(separator.join(['a sentence']*8)),separator)
    def test_numbers_addresses_and_initialisms(self):
        text='The value is 3.14 on version 2.3. Visit https://example.com/a.html or email a.b@example.org. A U.S. source agrees.'
        spans=sentence_spans(text)
        self.assertEqual([text[a:b] for a,b in spans],
                         ['The value is 3.14 on version 2.3.',
                          'Visit https://example.com/a.html or email a.b@example.org.',
                          'A U.S.', 'source agrees.'])
    def test_superscript_footnote_is_not_a_decimal(self):
        text='He died in 1558.¹ His successor arrived later.'
        self.assertEqual(len(sentence_spans(text)),2)
        self.assertIsNone(split_window('He died in 1558.¹ '*8))
    def test_url_ellipsis_does_not_consume_the_next_sentence(self):
        text='Visit https://example.org/path….\nThe next sentence starts here.'
        self.assertEqual(len(sentence_spans(text)),2)
if __name__=='__main__':unittest.main()
