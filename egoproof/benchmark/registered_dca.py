"""Frozen paper-table DCA population scored from standard item rows.

Standard library only, so ``scripts/score_registered_dca.py`` can run it beside
any archived report; ``score-release`` calls the same functions. No model
loading, inference, report rewriting, or dependency certification.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / 'metadata/primary_classification/dca_registry.json'
CONDITIONS = ('clean', 'neutral', 'helpful', 'misleading')
SCHEMA = 'egoproof.registered_dca.v1'


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def population_hash(targets):
    return hashlib.sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest()


def load_registry(path):
    path = Path(path)
    registry = json.loads(path.read_text(encoding='utf-8'))
    if 'nodes' not in registry:
        name = registry['nodes_file']
        if Path(name).name != name:
            raise ValueError('DCA node file must be beside the registry')
        data = (path.parent / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != registry['nodes_sha256']:
            raise ValueError('DCA node-file hash mismatch')
        registry['nodes'] = json.loads(data)
    return registry


def design_weights(nodes, targets, policy=None):
    """Honor explicit aggregation; revised registries use equal target shares."""
    if policy == 'uniform_target_closures_v1':
        if not targets:
            raise ValueError('Empty target population')
        return {q: 1.0 / len(targets) for q in targets}
    if policy not in (None, 'legacy_layer_dataset_family_recording_v1'):
        raise ValueError('Unsupported DCA aggregation policy: ' + str(policy))
    weights = {}

    def visit(group, fields, share):
        if not fields:
            for q in group:
                weights[q] = share / len(group)
            return
        buckets = defaultdict(list)
        for q in group:
            buckets[nodes[q][fields[0]]].append(q)
        for key in sorted(buckets):
            visit(buckets[key], fields[1:], share / len(buckets))

    visit(sorted(targets), ('layer', 'dataset', 'family', 'cluster_id'), 1.0)
    return weights


def validate_registry(registry):
    if registry.get('schema') != SCHEMA:
        raise ValueError('Unsupported DCA registry schema')
    nodes, targets = registry['nodes'], registry['targets']
    if not targets or registry['target_count'] != len(targets):
        raise ValueError('Empty or inconsistent target population')
    if registry['required_question_count'] != len(nodes):
        raise ValueError('Inconsistent required-question count')
    if population_hash(targets) != registry['population_sha256']:
        raise ValueError('DCA population hash mismatch')
    if any(n['answer_type'] != 'multiple_choice' for n in nodes.values()):
        raise ValueError('Temporal nodes have no registered binary success tolerance')
    seen, active = {}, set()

    def closure(q):
        if q not in nodes:
            raise ValueError('Missing registered prerequisite: ' + q)
        if q in active:
            raise ValueError('Cycle in DCA graph: ' + q)
        if q not in seen:
            active.add(q)
            result = {q}
            for parent in nodes[q]['parents']:
                result.update(closure(parent))
            active.remove(q)
            seen[q] = result
        return seen[q]

    required = set()
    for q, registered in targets.items():
        if not nodes[q]['parents']:
            raise ValueError('Standalone root cannot be a DCA target: ' + q)
        if registered != sorted(closure(q)):
            raise ValueError('Transitive prerequisite mismatch: ' + q)
        required.update(registered)
    if required != set(nodes):
        raise ValueError('Node registry differs from the frozen closure population')
    weights = design_weights(nodes, targets, registry.get('aggregation_policy'))
    if set(weights) != set(registry['weights']):
        raise ValueError('Missing target weights')
    for q, value in weights.items():
        actual = registry['weights'][q]
        if not isinstance(actual, (int, float)) or not math.isfinite(actual) or abs(actual - value) > 1e-12:
            raise ValueError('Incorrect frozen weight: ' + q)
    if abs(sum(weights.values()) - 1) > 1e-10:
        raise ValueError('DCA weights must sum to one')
    return weights


def verify_qa(registry, qa_path):
    """Bind every scored node to its exact question input and parent list."""
    found = {}
    for row in rows(qa_path):
        q = row['question_id']
        if q not in registry['nodes']:
            continue
        if q in found:
            raise ValueError('Duplicate QA identity: ' + q)
        node = registry['nodes'][q]
        for field in ('input_sha256', 'answer_type', 'layer', 'dataset', 'family'):
            if row[field] != node[field]:
                raise ValueError('QA snapshot differs for ' + q + ': ' + field)
        if sorted(row['parents']) != node['parents']:
            raise ValueError('QA prerequisite graph differs for ' + q)
        found[q] = True
    missing = set(registry['nodes']) - set(found)
    if missing:
        raise ValueError('QA is missing required questions: ' + ', '.join(sorted(missing)[:5]))


def load_items(registry, item_path):
    return items_from_rows(registry, rows(item_path))


def rebind_items(registry, qa_path, original_registry, original_qa_path, item_path):
    """Explicit metadata-only migration; never changes saved item reports.

    Exact original metadata is required. Only a layer/edge revision is allowed;
    changed question/condition text, media IDs, gold or identity is rejected.
    """
    validate_registry(registry)
    validate_registry(original_registry)
    verify_qa(registry, qa_path)
    verify_qa(original_registry, original_qa_path)
    before = {r['question_id']: r for r in rows(original_qa_path)}
    after = {r['question_id']: r for r in rows(qa_path)}
    for q, node in registry['nodes'].items():
        if q not in original_registry['nodes'] or q not in before or q not in after:
            raise ValueError('Original registration lacks a required probe: ' + q)
        for field in ('input_sha256', 'question_id', 'query', 'options', 'fixed_text', 'media_ids', 'answer_type'):
            if before[q].get(field) != after[q].get(field):
                raise ValueError('Inference input changed; metadata-only rescore forbidden: ' + q + '/' + field)
        original_notes = {c: n['text'] for c, n in before[q].get('notes', {}).items()}
        current_notes = {c: n['text'] for c, n in after[q].get('notes', {}).items()}
        if original_notes != current_notes:
            raise ValueError('Condition wording changed: ' + q)
        for field in ('gold', 'answer_type', 'dataset', 'family', 'cluster_id'):
            if node[field] != original_registry['nodes'][q][field]:
                raise ValueError('Scoring identity or gold changed: ' + q + '/' + field)
    original = load_items(original_registry, item_path)
    migrated = []
    for q in registry['nodes']:
        for row in original.get(q, {}).values():
            migrated.append({**row, 'layer': registry['nodes'][q]['layer']})
    return items_from_rows(registry, migrated)


def items_from_rows(registry, records):
    """Main answers keyed by question and condition, checked against the registry."""
    items = defaultdict(dict)
    for row in records:
        if row.get('experiment') != 'main' or row.get('question_id') not in registry['nodes']:
            continue
        q, condition = row['question_id'], row['condition']
        if condition not in CONDITIONS:
            raise ValueError('Unexpected main condition: ' + condition)
        if condition in items[q]:
            raise ValueError('Duplicate main answer: ' + q + '/' + condition)
        node = registry['nodes'][q]
        if row.get('variant_id') != 'main':
            raise ValueError('Unexpected main input variant: ' + q)
        for field in ('answer_type', 'layer', 'dataset', 'family', 'cluster_id', 'gold'):
            if row.get(field) != node[field]:
                raise ValueError('Item report differs from the registry: ' + q + '/' + field)
        if not isinstance(row.get('missing'), bool):
            raise ValueError('Item report must explicitly mark missing answers: ' + q)
        if not row['missing']:
            if not isinstance(row.get('correct'), bool):
                raise ValueError('Completed answer has no binary correctness: ' + q)
            if row.get('normalized_status') != 'valid' and row['correct']:
                raise ValueError('Invalid completed answer cannot receive credit: ' + q)
        items[q][condition] = row
    return items


def score(registry, items, conditions=CONDITIONS):
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError('Conditions must be nonempty and unique')
    weights = validate_registry(registry)
    targets, nodes = registry['targets'], registry['nodes']
    layers = sorted({nodes[q]['layer'] for q in targets}, key='ERSC'.index)
    output = {'schema': SCHEMA, 'scope': 'registered_prerequisite_graph',
              'targets': len(targets), 'required_questions': len(nodes),
              'population_sha256': registry['population_sha256'],
              'dependency_necessity_certification': 'not_extended_by_rescoring',
              'aggregation': registry['aggregation'], 'conditions': {}}
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError('Unknown condition: ' + condition)
        absent = {q for q in nodes if condition not in items.get(q, {}) or items[q][condition]['missing']}
        failures = {q: sorted(set(closure) & absent) for q, closure in targets.items() if set(closure) & absent}
        success = {q: all(items[k][condition]['correct'] for k in closure)
                   for q, closure in targets.items() if q not in failures}
        per_layer = {}
        for layer in layers:
            group = [q for q in targets if nodes[q]['layer'] == layer]
            lost = sum(q in failures for q in group)
            share = sum(weights[q] for q in group)
            per_layer[layer] = {'targets': len(group), 'missing_closures': lost,
                                'DCA': None if lost else sum(weights[q] * success[q] for q in group) / share,
                                'target_accuracy': None if lost else sum(weights[q] * items[q][condition]['correct'] for q in group) / share}
        output['conditions'][condition] = {
            'DCA': None if failures else sum(weights[q] * success[q] for q in targets),
            'missing_closures': len(failures), 'missing_question_ids': sorted(absent),
            'incomplete_target_prerequisites': failures, 'layers': per_layer}
    output['complete'] = all(not c['missing_closures'] for c in output['conditions'].values())
    return output
