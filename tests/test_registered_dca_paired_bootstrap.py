"""Paired registered-DCA bootstrap: point estimates, pairing and closure checks."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


boot = load('registered_dca_paired_bootstrap', 'scripts/registered_dca_paired_bootstrap.py')
dca = load('score_registered_dca', 'scripts/score_registered_dca.py')

PARENTS = {'e1': [], 'r1': ['e1'], 's1': ['e1', 'r1'], 'e2': [], 'r2': ['e2'], 'e3': [], 'c3': ['e3']}
CLUSTER = {'1': ('A', 'rec-1'), '2': ('A', 'rec-2'), '3': ('B', 'rec-3')}


def registry():
    nodes = {q: {'parents': sorted(ps), 'answer_type': 'multiple_choice', 'layer': q[0].upper(),
                 'dataset': CLUSTER[q[1]][0], 'family': 'f', 'cluster_id': CLUSTER[q[1]][1],
                 'input_sha256': q * 32, 'gold': 'answer:' + q}
             for q, ps in PARENTS.items()}

    def closure(q):
        return {q}.union(*(closure(p) for p in PARENTS[q]))

    targets = {q: sorted(closure(q)) for q, ps in PARENTS.items() if ps}
    return {'schema': dca.SCHEMA, 'target_count': len(targets),
            'required_question_count': len(nodes), 'nodes': nodes, 'targets': targets,
            'aggregation_policy': 'uniform_target_closures_v1', 'aggregation': 'test',
            'weights': {q: 1 / len(targets) for q in targets},
            'population_sha256': dca.population_hash(targets)}


def item_rows(reg, wrong=()):
    return [{'question_id': q, **n, 'condition': c, 'experiment': 'main', 'variant_id': 'main',
             'correct': (q, c) not in wrong, 'missing': False, 'normalized_status': 'valid'}
            for q, n in reg['nodes'].items() for c in dca.CONDITIONS]


def write_jsonl(path, records):
    path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')


class PairedBootstrapTest(unittest.TestCase):
    def run_pair(self, reg, left_wrong, right_wrong, iterations=200):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / 'registry.json').write_text(json.dumps(reg), encoding='utf-8')
        write_jsonl(tmp / 'qa.jsonl', [{'question_id': q, **n} for q, n in reg['nodes'].items()])
        write_jsonl(tmp / 'left.jsonl', item_rows(reg, left_wrong))
        write_jsonl(tmp / 'right.jsonl', item_rows(reg, right_wrong))
        out = tmp / 'out.json'
        code = boot.main(['--registry', str(tmp / 'registry.json'), '--qa', str(tmp / 'qa.jsonl'),
                          '--left-items', str(tmp / 'left.jsonl'),
                          '--right-items', str(tmp / 'right.jsonl'),
                          '--left-label', 'L', '--right-label', 'R', '--output', str(out),
                          '--iterations', str(iterations)])
        self.assertEqual(code, 0)
        return json.loads(out.read_text())

    def test_point_estimates_match_registered_score(self):
        # Left loses s1 via its prerequisite r1; right loses c3 via e3.
        result = self.run_pair(registry(), {('r1', 'clean')}, {('e3', 'clean')})
        clean = result['statistics']['clean']
        self.assertAlmostEqual(clean['left'], 2 / 4)
        self.assertAlmostEqual(clean['right'], 3 / 4)
        self.assertAlmostEqual(clean['difference'], -1 / 4)
        self.assertLessEqual(clean['ci_low'], clean['difference'])
        self.assertGreaterEqual(clean['ci_high'], clean['difference'])
        self.assertEqual(result['statistics']['neutral']['difference'], 0)
        self.assertEqual(result['valid_fraction'], 1.0)
        self.assertEqual(result['targets'], 4)

    def test_identical_arms_have_zero_width_difference(self):
        wrong = {('r1', 'clean'), ('c3', 'misleading')}
        result = self.run_pair(registry(), wrong, wrong)
        for stats in result['statistics'].values():
            self.assertEqual((stats['ci_low'], stats['ci_high']), (0, 0))

    def test_draws_are_reproducible(self):
        a = self.run_pair(registry(), {('r1', 'clean')}, set())
        b = self.run_pair(registry(), {('r1', 'clean')}, set())
        self.assertEqual(a['draws_sha256'], b['draws_sha256'])
        self.assertEqual(a['statistics'], b['statistics'])

    def test_cross_recording_closure_rejected(self):
        reg = registry()
        reg['nodes']['e1']['cluster_id'] = 'rec-2'
        with self.assertRaisesRegex(ValueError, 'crosses recordings'):
            self.run_pair(reg, set(), set())


if __name__ == '__main__':
    unittest.main()
