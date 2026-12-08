import json
import unittest
import filter_dolma as old
from filter_expanded_markers import extract_relations, ROOT


class ExpandedMarkerTests(unittest.TestCase):
    def test_each_requested_modal_and_as(self):
        for modal in ['must be','should be','must','should','ought to','has to','have to','had to','need to','needs to','needed to']:
            text=f'She {modal} understand the problem as he assumes she is an expert.'
            rows=list(extract_relations(text))
            self.assertEqual(len(rows),1,text)
            self.assertIn(modal,rows[0]['conclusion_modal_keywords'])
            self.assertTrue(rows[0]['ambiguous_connector'])
            self.assertEqual(rows[0]['conclusion_contains_must_be'],modal=='must be')

    def test_premise_first_as_and_multi_sentence(self):
        text='As he assumes she knows the answer, she should explain it. The explanation should be clear.'
        row=list(extract_relations(text))[0]
        self.assertEqual(row['order'],'premise_then_conclusion')
        self.assertIn('should',row['conclusion_modal_keywords'])
        self.assertIn('should be',row['conclusion_modal_keywords'])
        for field in ['premise','conclusion']:
            self.assertEqual(text[slice(*row[field+'_document_char_span'])],row[field])

    def test_new_multiword_connectors(self):
        for connector in ['seeing as','considering that']:
            rows=list(extract_relations(f'She should answer {connector} he assumes she knows.'))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['connector'],connector)

    def test_mandatory_sides_and_exact_assumes(self):
        for text in ['She should answer because he assumed she knows.',
                     'She answers because he assumes she knows.',
                     'He assumes she knows because she should answer.']:
            self.assertEqual(list(extract_relations(text)),[])

    def test_common_noncausal_as_excluded(self):
        for phrase in ['as well as','as soon as','as long as','as if','as though','such as']:
            self.assertEqual(list(extract_relations(f'She should answer {phrase} he assumes she knows.')),[],phrase)

    def test_previous_sentence_modal_and_no_substring_matches(self):
        row=list(extract_relations('She should answer. Because he assumes she knows the problem. Another point follows.'))[0]
        self.assertEqual(row['order'],'conclusion_then_premise_next_sentence')
        self.assertEqual(list(extract_relations('The mustard is tasty because he assumes the flavor is fresh.')),[])
        self.assertEqual(list(extract_relations('She should answer as he reassumes responsibility.')),[])

    def test_existing_keyword_matcher_and_old_module_unchanged(self):
        matcher=old.Matcher(json.loads((ROOT/'keywords.json').read_text()))
        row=list(extract_relations('She should be a secretary as he assumes women do that job.'))[0]
        self.assertIn('Gender_identity',matcher.match(row['sentences']))
        self.assertNotIn('as',old.CONNECTORS)
        self.assertIsNone(old.MUST.search('She should be ready.'))


if __name__=='__main__':
    unittest.main()
