"""Regression checks for partial chains, frozen denominators and input binding."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('registered_dca', Path(__file__).resolve().parents[1] / 'scripts/score_registered_dca.py')
dca = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dca)


def registry(parents=None):
    parents = parents or {'e': [], 'r': ['e'], 's': ['r']}
    nodes = {q: {'parents': sorted(ps), 'answer_type': 'multiple_choice', 'layer': q.upper(),
                 'dataset': 'example', 'family': 'example', 'cluster_id': 'recording',
                 'input_sha256': q * 64, 'gold': 'answer:' + q}
             for q, ps in parents.items()}

    def closure(q):
        return {q}.union(*(closure(p) for p in parents[q]))

    targets = {q: sorted(closure(q)) for q, ps in parents.items() if ps}
    return {'schema': dca.SCHEMA, 'target_count': len(targets),
            'required_question_count': len(nodes), 'nodes': nodes, 'targets': targets,
            'weights': dca.design_weights(nodes, targets), 'aggregation': 'test',
            'population_sha256': dca.population_hash(targets)}


def answers(reg):
    return {q: {c: {'correct': True, 'missing': False} for c in dca.CONDITIONS}
            for q in reg['nodes']}


class RegisteredDCATest(unittest.TestCase):
    def test_uniform_targets_do_not_give_small_layers_extra_weight(self):
        reg = registry({'e': [], 'r': ['e'], 's': ['e'], 'c': ['e']})
        reg['nodes']['c']['layer'] = 'S'
        reg['aggregation_policy'] = 'uniform_target_closures_v1'
        reg['weights'] = {q: 1 / 3 for q in reg['targets']}
        dca.validate_registry(reg)
        items = answers(reg)
        items['r']['clean']['correct'] = False
        self.assertAlmostEqual(dca.score(reg, items)['conditions']['clean']['DCA'], 2 / 3)
        reg['aggregation_policy'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'Unsupported DCA aggregation'):
            dca.validate_registry(reg)

    def test_recursive_prerequisites_prevent_credit_for_lucky_target(self):
        reg = registry()
        items = answers(reg)
        items['e']['clean']['correct'] = False
        result = dca.score(reg, items)
        self.assertEqual(result['conditions']['clean']['DCA'], 0)
        self.assertEqual(result['conditions']['clean']['layers']['S']['target_accuracy'], 1)

    def test_es_partial_chain_needs_no_r_or_c(self):
        reg = registry({'e': [], 's': ['e']})
        items = answers(reg)
        items['unrelated_r'] = {c: {'correct': False, 'missing': False} for c in dca.CONDITIONS}
        self.assertEqual(dca.score(reg, items)['conditions']['clean']['DCA'], 1)

    def test_conditions_never_share_prerequisite_answers(self):
        reg = registry()
        items = answers(reg)
        items['e']['misleading']['correct'] = False
        result = dca.score(reg, items)
        self.assertEqual(result['conditions']['clean']['DCA'], 1)
        self.assertEqual(result['conditions']['misleading']['DCA'], 0)

    def test_missing_prerequisite_keeps_frozen_targets_and_yields_na(self):
        reg = registry()
        items = answers(reg)
        del items['e']['clean']
        result = dca.score(reg, items)
        self.assertIsNone(result['conditions']['clean']['DCA'])
        self.assertEqual(result['conditions']['clean']['missing_closures'], 2)
        self.assertEqual(result['targets'], 2)
        self.assertFalse(result['complete'])
        self.assertEqual(result['conditions']['neutral']['DCA'], 1)

    def test_absent_target_is_not_dropped(self):
        reg = registry()
        items = answers(reg)
        del items['s']
        result = dca.score(reg, items)
        self.assertIsNone(result['conditions']['clean']['DCA'])
        self.assertEqual(result['conditions']['clean']['layers']['R']['DCA'], 1)
        self.assertEqual(result['targets'], 2)

    def test_invalid_completed_answer_is_error_not_missing(self):
        reg = registry()
        items = answers(reg)
        items['r']['clean']['correct'] = False
        result = dca.score(reg, items)
        self.assertEqual(result['conditions']['clean']['DCA'], 0)
        self.assertTrue(result['complete'])

    def test_changed_weights_or_population_rejected(self):
        reg = registry()
        reg['weights']['s'] = 0.9
        with self.assertRaisesRegex(ValueError, 'weight'):
            dca.validate_registry(reg)
        reg = registry()
        reg['targets']['s'] = ['s']
        with self.assertRaisesRegex(ValueError, 'hash'):
            dca.validate_registry(reg)

    def test_missing_transitive_parent_rejected(self):
        reg = registry()
        reg['targets']['s'] = ['r', 's']
        reg['population_sha256'] = dca.population_hash(reg['targets'])
        with self.assertRaisesRegex(ValueError, 'Transitive prerequisite'):
            dca.validate_registry(reg)

    def test_cycle_and_temporal_nodes_rejected(self):
        reg = registry()
        reg['nodes']['e']['parents'] = ['r']
        with self.assertRaisesRegex(ValueError, 'Cycle'):
            dca.validate_registry(reg)
        reg = registry()
        reg['nodes']['e']['answer_type'] = 'temporal_interval'
        with self.assertRaisesRegex(ValueError, 'Temporal'):
            dca.validate_registry(reg)

    def test_qa_requires_exact_input_hash_and_all_parents(self):
        reg = registry()
        qa = [{'question_id': q, **v} for q, v in reg['nodes'].items()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'qa.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in qa), encoding='utf-8')
            dca.verify_qa(reg, path)
            qa[0]['input_sha256'] = 'changed'
            path.write_text(''.join(json.dumps(r) + '\n' for r in qa), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'snapshot differs'):
                dca.verify_qa(reg, path)

    def test_duplicate_or_conflicting_gold_in_report_rejected(self):
        reg = registry()
        row = {'question_id': 'r', **reg['nodes']['r'], 'condition': 'clean',
               'experiment': 'main', 'variant_id': 'main', 'correct': True,
               'missing': False, 'normalized_status': 'valid'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'items.jsonl'
            path.write_text((json.dumps(row) + '\n') * 2, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Duplicate main answer'):
                dca.load_items(reg, path)
            row['gold'] = 'different'
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'gold'):
                dca.load_items(reg, path)

    def test_hierarchy_uses_recordings_not_raw_question_counts(self):
        reg = registry({'e': [], 'r': ['e'], 's': ['e'], 'c': ['e']})
        for node in reg['nodes'].values():
            node['layer'] = 'R'
        reg['nodes']['c']['cluster_id'] = 'other-recording'
        self.assertEqual(dca.design_weights(reg['nodes'], reg['targets']), {'r': 0.25, 's': 0.25, 'c': 0.5})

    def test_shared_ancestor_is_present_once_in_each_closure(self):
        reg = registry({'e': [], 'r': ['e'], 's': ['e', 'r']})
        self.assertEqual(reg['targets']['s'], ['e', 'r', 's'])
        dca.validate_registry(reg)

    def test_separate_node_file_is_hash_bound(self):
        reg = registry()
        nodes = reg.pop('nodes')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = json.dumps(nodes).encode()
            (root / 'nodes.json').write_bytes(data)
            reg.update(nodes_file='nodes.json', nodes_sha256=dca.hashlib.sha256(data).hexdigest())
            path = root / 'registry.json'
            path.write_text(json.dumps(reg), encoding='utf-8')
            dca.validate_registry(dca.load_registry(path))
            (root / 'nodes.json').write_bytes(data + b' ')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                dca.load_registry(path)


if __name__ == '__main__':
    unittest.main()
