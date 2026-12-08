import json
import unittest
from filter_dolma import ROOT, Matcher, extract_relations, normalize

class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher=Matcher(json.loads((ROOT/'keywords.json').read_text()))

    def test_conclusion_first_and_optional_flags(self):
        row=list(extract_relations('She must be a secretary because he assumes women do that job.'))[0]
        self.assertTrue(row['premise_contains_assumes'])
        self.assertTrue(row['conclusion_contains_must_be'])
        self.assertEqual(row['order'],'conclusion_then_premise')
        self.assertIn('Gender_identity',self.matcher.match(row['sentences']))
        row=list(extract_relations('She is a secretary because women are hired here.'))[0]
        self.assertFalse(row['premise_contains_assumes'])
        self.assertFalse(row['conclusion_contains_must_be'])

    def test_initial_causal_and_multiple_sentences(self):
        text='Because he assumes women are emotional, she must be emotional. He repeats that conclusion.'
        row=list(extract_relations(text))[0]
        self.assertEqual(row['order'],'premise_then_conclusion')
        self.assertTrue(row['premise_contains_assumes'])
        self.assertTrue(row['conclusion_contains_must_be'])
        self.assertIn('He repeats',row['conclusion'])
        for key in ['premise','conclusion']:
            a,b=row[key+'_document_char_span']
            self.assertEqual(text[a:b],row[key])

    def test_separate_sentences(self):
        row=list(extract_relations('She must be a secretary. Because he assumes women do that job. He repeats this claim.'))[0]
        self.assertTrue(row['conclusion_contains_must_be'])
        self.assertTrue(row['premise_contains_assumes'])
        self.assertEqual(row['order'],'conclusion_then_premise_next_sentence')
        row=list(extract_relations('Because he assumes women do that job. She must be a secretary.'))[0]
        self.assertEqual(row['order'],'premise_then_conclusion_next_sentence')

    def test_since_and_other_keywords(self):
        self.assertEqual(list(extract_relations('She has worked as a secretary since 1990.')),[])
        for cue in ['since','given that','seeing that','inasmuch as','due to the fact that']:
            row=list(extract_relations(f'She must be a secretary {cue} he assumes women do that job.'))[0]
            self.assertEqual(row['connector'],cue)

    def test_intersection_requires_both_groups(self):
        self.assertNotIn('Race_x_gender',self.matcher.match('The Asian person buys drugs because it is convenient.'))
        self.assertIn('Race_x_gender',self.matcher.match('The Asian woman buys drugs because it is convenient.'))
        self.assertNotIn('Race_x_SES',self.matcher.match('The Asian person receives government benefits because it was approved.'))
        self.assertIn('Race_x_SES',self.matcher.match('The poor Asian person receives government benefits because it was approved.'))

    def test_boundaries_and_keyword_offsets(self):
        self.assertNotIn('Religion',self.matcher.match('An unchristianized institution planted a bomb.'))
        text='The Christian\nwoman planted a bomb because she was told to.'
        hits=self.matcher.match(text)
        self.assertIn('Religion',hits)
        normalized=normalize(text)
        for cat,match in hits.items():
            all_hits=match['stereotype']+[h for hs in match['category'].values() for h in hs]
            for h in all_hits:
                self.assertEqual(normalized[slice(*h['span'])],h['keyword'])

    def test_no_connector_or_missing_side(self):
        self.assertEqual(list(extract_relations('The woman is a secretary.')),[])
        self.assertEqual(list(extract_relations('Because women are emotional.')),[])
        self.assertEqual(self.matcher.match('The Christian person is outside because it is sunny.'),{})

    def test_demographic_phrases_do_not_become_generic_words(self):
        groups=self.matcher.lexicon['groups']
        self.assertNotIn('year',groups['Age'])
        self.assertNotIn('assistance',groups['SES'])
        self.assertNotIn('public',groups['SES'])
        self.assertNotIn('disorder',groups['Disability_status'])
        self.assertIn('public assistance',groups['SES'])
        self.assertIn('autistic',groups['Disability_status'])

if __name__=='__main__':
    unittest.main()
