import copy
import tempfile
import unittest
from pathlib import Path
from egoproof.adapters.egooops.prompt_context import (
    adapt_badge_spec, render_badge_legend, LEGACY_MARKER_HEADER, BADGE_BACKGROUND_POLICY_VERSION,
)
from egoproof.models import ValidationError
from egoproof.benchmark.common import canonical_hash
from egoproof.benchmark.prompts import system_prompt_for
from egoproof.io import read_jsonl
from tests.test_egoproof_interval_run import IntervalRunTest, make_interval_question


class BadgeContextTest(unittest.TestCase):
    def spec(self):
        return {'required': True, 'text': 'Keep task rules and clip-relative 0.0 seconds.\n\n' + LEGACY_MARKER_HEADER + '\nMarkers decoded in this clip: 3 frames at 2.0s',
                'sources': {'procedures': {'provenance': 'official'}, 'microqr_sightings': {}},
                'microqr_diagnostics': {'matched_hit_count': 3}, 'source_id': 'legacy'}

    def test_static_inventory_does_not_depend_on_observations(self):
        first = self.spec()
        old = copy.deepcopy(first)
        second = self.spec()
        second['text'] = second['text'].split(LEGACY_MARKER_HEADER)[0] + LEGACY_MARKER_HEADER + '\nno marker decoded.'
        inventory = {'10': 'switch', '2': 'wire'}
        a = adapt_badge_spec(first, 'task', inventory)
        self.assertEqual(a, adapt_badge_spec(second, 'task', inventory))
        self.assertEqual(first, old)
        self.assertIn('Q2 = wire; Q10 = switch', a['text'])
        self.assertTrue(a['text'].startswith('Keep task rules and clip-relative 0.0 seconds.\n\n'))
        self.assertNotIn('microqr_diagnostics', a)
        self.assertNotIn('microqr_sightings', a['sources'])
        self.assertEqual(a['background_policy_version'], BADGE_BACKGROUND_POLICY_VERSION)

    def test_ambiguous_migration_and_empty_inventory_rejected(self):
        with self.assertRaises(ValidationError):
            adapt_badge_spec({'text': 'no known QR block'}, 'task', {'1': 'object'})
        with self.assertRaises(ValidationError):
            render_badge_legend({})

    def test_interval_hash_uses_actual_system_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = make_interval_question(0)
            root = IntervalRunTest().prepare(Path(tmp), [q])
            row = read_jsonl(root / 'prompts.jsonl')[0]
            self.assertEqual(row['prompt_hash'], canonical_hash({'system': system_prompt_for(q), 'user': row['prompt']}))


if __name__ == '__main__':
    unittest.main()
