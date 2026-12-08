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
if __name__=='__main__':unittest.main()
