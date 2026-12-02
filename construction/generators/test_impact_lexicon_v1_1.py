import copy
import re
import unittest
from collections import defaultdict

import revise_impact_lexicon_v1_1 as revision


class LexiconRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = revision.rows(revision.SOURCE / 'questions.jsonl')
        cls.original = {q['semantic_question_id']: q for q in revision.rows(revision.ORIGINAL)}
        cls.labels = revision.source_labels()
        cls.new = [revision.revise_question(q, cls.original.get(q['question_id']), cls.labels) for q in cls.old]

    def test_inventory_and_gold_unchanged(self):
        self.assertEqual(len(self.new), 2949)
        self.assertEqual(sum(q['dataset'] == 'IMPACT' for q in self.new), 2570)
        for old, new in zip(self.old, self.new):
            for field in ('question_id','gold_status','gold_option_id','formal_metric_eligible','assessment','parent_question_ids','construction_holds'):
                self.assertEqual(old[field], new[field])
            self.assertEqual([o['option_id'] for o in old['options']], [o['option_id'] for o in new['options']])

    def test_no_model_visible_receiver_or_invented_verb(self):
        for q in self.new:
            if q['dataset'] != 'IMPACT':
                continue
            self.assertNotRegex(str(revision.visible(q)), r'(?i)\breceiver\b')
            self.assertNotRegex(q['question'], r'(?i)\bunmount(?:ing|ed)?\b')
            self.assertTrue(set(q.get('source_action_combinations', [])) <= self.labels)
            self.assertNotIn('flag the item', str(q.get('definitions', [])))

    def test_action_uses_one_component_and_preserves_contact_mode(self):
        action_count = 0
        for q in self.new:
            if 'focal_component' not in q.get('semantic_locks', {}):
                continue
            action_count += 1
            noun = q['semantic_locks']['focal_component']
            for option in q['options']:
                if option['option_id'] == 'cannot_determine':
                    continue
                self.assertIn(noun, option['text'])
                remainder = option['text'].replace(noun, '')
                self.assertNotRegex(remainder, 'gearbox housing|drive shaft|mating component')
                if option['option_id'].endswith('_hand'):
                    self.assertIn('directly by hand', option['text'])
                if option['option_id'].endswith('_tool'):
                    self.assertIn('visible hand-held tool', option['text'])
        self.assertEqual(action_count, 459)

    def test_all_temporal_series_use_same_question(self):
        bundles = defaultdict(list)
        for old, q in zip(self.old, self.new):
            if q.get('family_group') == 'operation_status_endpoint_series':
                bundles[q['bundle_id']].append(q)
                self.assertEqual(old['options'], q['options'])
                self.assertEqual(old['definitions'], q['definitions'])
                self.assertNotIn('completed', q['question'])
        self.assertEqual(len(bundles), 133)
        for qs in bundles.values():
            self.assertEqual(len(qs), 3)
            self.assertEqual(len({q['question'] for q in qs}), 1)

    def test_relations_not_relabelled_as_completed_actions(self):
        pairs = [(o,q) for o,q in zip(self.old,self.new) if q.get('family_group')=='terminal_component_relation']
        self.assertEqual(len(pairs), 103)
        for old, q in pairs:
            self.assertEqual(revision.visible(old), revision.visible(q))

    def test_industreal_and_source_objects_unchanged(self):
        for old, q in zip(self.old,self.new):
            if q['dataset']=='IndustReal':
                self.assertEqual(old,q)
        self.assertEqual(self.old, revision.rows(revision.SOURCE/'questions.jsonl'))

    def test_unknown_label_fails(self):
        old = next(q for q in self.old if q.get('source_version') and q.get('family_group')=='fine_grained_operation_contrast')
        with self.assertRaisesRegex(ValueError, 'Not a released TAS-B'):
            revision.revise_question(old, self.original[old['question_id']], set())

    def test_no_answer_conditioned_wording(self):
        q = next(q for q in self.old if q.get('family_group')=='operation_status_endpoint_series')
        other = copy.deepcopy(q)
        other['question_id'] = q['bundle_id']+'::status_test'
        a = revision.revise_question(q, self.original[q['question_id']], self.labels)
        b = revision.revise_question(other, self.original[q['question_id']], self.labels)
        self.assertEqual(a['question'],b['question'])

    def test_materialized_questions_match_current_builder(self):
        path = revision.OUTPUT/'questions.jsonl'
        if not path.exists():
            self.skipTest('Versioned bank not built yet')
        self.assertEqual(self.new, revision.rows(path))


if __name__ == '__main__':
    unittest.main()
