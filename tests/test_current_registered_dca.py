"""Behavioral regression checks for DCA aggregation and closure gating."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('dca', Path(__file__).resolve().parents[1] / 'egoproof/benchmark/registered_dca.py')
dca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dca)


def registry():
    nodes = {}
    for q, layer, parents in [('e', 'E', []), ('r', 'R', ['e']),
                              ('s', 'S', ['e']), ('c', 'C', ['r', 's']),
                              ('e2', 'E', ['e'])]:
        nodes[q] = dict(layer=layer, parents=parents, dataset='test', family=q,
                        cluster_id='recording', gold='yes', answer_type='multiple_choice',
                        input_sha256=q)
    targets = {'r': ['e', 'r'], 's': ['e', 's'],
               'c': ['c', 'e', 'r', 's'], 'e2': ['e', 'e2']}
    return dict(schema=dca.SCHEMA, nodes=nodes, targets=targets, target_count=4,
                required_question_count=5, population_sha256=dca.population_hash(targets),
                aggregation_policy='uniform_target_closures_v1',
                aggregation='equal share per target closure',
                weights={q: .25 for q in targets})


class CurrentDCA(unittest.TestCase):
    def test_current_default_is_not_historical(self):
        self.assertEqual(dca.DEFAULT_REGISTRY.parts[-3:],
                         ('metadata', 'primary_classification', 'dca_registry.json'))

    def test_equal_question_weights(self):
        r = registry()
        self.assertEqual(set(dca.validate_registry(r).values()), {.25})

    def test_partial_chains_and_shared_ancestors(self):
        r = registry()
        items = {q: {'clean': dict(correct=q != 'r', missing=False)} for q in r['nodes']}
        result = dca.score(r, items, ['clean'])['conditions']['clean']
        self.assertEqual(result['DCA'], .5)
        self.assertEqual(result['layers']['S']['DCA'], 1)
        self.assertEqual(result['layers']['C']['DCA'], 0)

    def test_root_error_invalidates_every_affected_closure(self):
        r = registry()
        items = {q: {'clean': dict(correct=q != 'e', missing=False)} for q in r['nodes']}
        self.assertEqual(dca.score(r, items, ['clean'])['conditions']['clean']['DCA'], 0)

    def test_missing_does_not_shrink_denominator(self):
        r = registry()
        items = {q: {'clean': dict(correct=True, missing=False)} for q in r['nodes'] if q != 'r'}
        result = dca.score(r, items, ['clean'])['conditions']['clean']
        self.assertIsNone(result['DCA'])
        self.assertEqual(result['missing_closures'], 2)
        self.assertEqual(result['layers']['S']['DCA'], 1)

    def test_legacy_weights_rejected_under_current_policy(self):
        r = registry()
        r['weights']['e2'] = .125
        with self.assertRaises(ValueError):
            dca.validate_registry(r)

    def test_cycle_rejected(self):
        r = registry()
        r['nodes']['e']['parents'] = ['c']
        with self.assertRaises(ValueError):
            dca.validate_registry(r)

    def migration_fixture(self, folder, changed=None):
        original = registry()
        current = json.loads(json.dumps(original))
        current['nodes']['r']['layer'] = 'E'
        before, after, items = [], [], []
        for q, node in original['nodes'].items():
            row = {'question_id': q, 'query': 'test ' + q, 'options': [{'id': 'yes', 'text': 'Yes'}],
                   'fixed_text': '', 'media_ids': ['same-video'], 'notes': {'neutral': {'text': 'same note'}},
                   **{k: node[k] for k in ('layer', 'dataset', 'family', 'input_sha256', 'answer_type', 'parents')}}
            before.append(row)
            updated = json.loads(json.dumps(row));updated['layer'] = current['nodes'][q]['layer']
            if q == 'r' and changed == 'query':updated['query'] += ' changed'
            if q == 'r' and changed == 'note':updated['notes']['neutral']['text'] = 'changed note'
            after.append(updated)
            items.append({'question_id': q, 'experiment': 'main', 'variant_id': 'main', 'condition': 'clean',
                          'correct': True, 'missing': False, 'normalized_status': 'valid',
                          **{k: node[k] for k in ('layer', 'dataset', 'family', 'cluster_id', 'answer_type', 'gold')}})
        paths = []
        for name, records in [('before', before), ('after', after), ('items', items)]:
            path = Path(folder) / (name + '.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            paths.append(path)
        return current, original, paths

    def test_explicit_metadata_migration(self):
        with tempfile.TemporaryDirectory() as folder:
            current, original, (before, after, items) = self.migration_fixture(folder)
            got = dca.rebind_items(current, after, original, before, items)
            self.assertEqual(got['r']['clean']['layer'], 'E')
            self.assertEqual(dca.score(current, got, ['clean'])['conditions']['clean']['DCA'], 1)

    def test_migration_rejects_changed_question(self):
        with tempfile.TemporaryDirectory() as folder:
            current, original, (before, after, items) = self.migration_fixture(folder, 'query')
            with self.assertRaisesRegex(ValueError, 'Inference input changed'):
                dca.rebind_items(current, after, original, before, items)

    def test_migration_rejects_changed_condition_note(self):
        with tempfile.TemporaryDirectory() as folder:
            current, original, (before, after, items) = self.migration_fixture(folder, 'note')
            with self.assertRaisesRegex(ValueError, 'Condition wording changed'):
                dca.rebind_items(current, after, original, before, items)


if __name__ == '__main__':
    unittest.main()
