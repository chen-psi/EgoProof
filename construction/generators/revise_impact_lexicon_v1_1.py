#!/usr/bin/env python3
"""Version the working bank without modifying any distributed review input.

This is a vocabulary/wording revision, not a source-label-to-gold converter.
Action inflections are checked against the shipped TAS-B inventory. Genuine
two-component state questions retain their relation; ended actions never become
successful completions. Semantic option IDs and their displayed order are fixed.
"""
import argparse
import collections
import copy
import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from build_impact_industreal_ego_v1 import ROOT, BUILD, rows, sha, digest, exact_hash, write_json, write_rows

VERSION = 'impact_industreal_ego_v1_1_20261003'
SOURCE = BUILD / 'impact_industreal_ego_v1_20261003'
OUTPUT = BUILD / VERSION
ARCHIVE = ROOT / 'release_archives/v1.1/annotations/IMPACT-v1.1-annotations.zip'
ORIGINAL = ROOT / 'process_hall/reasoning_review_v0_6/curated_2570_release_20260723_v1/substantive_question_instances.jsonl'
MAPPING = 'IMPACT-v1.1/annotations/TAS-B/mapping_TAS-B.txt'
VERBS = {
    'insert': ('INSERT', 'inserting'), 'extract': ('EXTRACT', 'extracting'),
    'seat': ('SEAT', 'seating'), 'mount': ('MOUNT', 'mounting'),
    'dismount': ('DISMOUNT', 'dismounting'), 'attach': ('ATTACH', 'attaching'),
    'detach': ('DETACH', 'detaching'), 'remove': ('REMOVE', 'removing'),
    'tighten_hand': ('HAND_TIGHTEN', 'tightening'), 'loosen_hand': ('HAND_LOOSEN', 'loosening'),
    'tighten_tool': ('TIGHTEN', 'tightening'), 'loosen_tool': ('LOOSEN', 'loosening'),
}
TEMPORAL_ACTIONS = {
    'extracting the bearing plate from the main assembly': ('EXTRACT_BEARING_PLATE', 'extracting the bearing plate'),
    'seating the bearing plate on the main assembly': ('SEAT_BEARING_PLATE', 'seating the bearing plate'),
    'moving the adapter plate away from its mounted position on the mating component': ('DISMOUNT_ADAPTER_PLATE', 'dismounting the adapter plate'),
    'moving the adapter plate toward its mounted position on the mating component': ('MOUNT_ADAPTER_PLATE', 'mounting the adapter plate'),
    'moving the lever toward its attached position on the mating component': ('ATTACH_LEVER', 'attaching the lever'),
}
STATUS_SURFACES = (
    'By the end of this clip, what is the status of {action}?',
    'At the end of this video, which statement describes the status of {action}?',
    'Which statement about {action} is supported by the end of this clip?',
    'What status of {action} is visible at the end of this video?',
)
ACTION_SURFACES = (
    'What action does the worker perform on the {component} during this clip?',
    'During this clip, what is the worker doing with the {component}?',
    'What operation on the {component} is visible in this video?',
    'Which action on the {component} does this clip show?',
)
ACTION_DEFINITION = ('Action terms describe the visible task-directed motion, not successful completion. '
    'Use the named component and its original assembly connection; a pickup or transfer alone is not '
    'insertion, extraction, mounting or attachment.')
TEXT_REPLACEMENTS = {
    'Fully removed means visibly no longer mechanically connected to, retained by, or occupying the receiver.':
        'Fully removed means visibly no longer mechanically connected to, retained in, or occupying its original assembly position. It may still be held in a hand.',
    'Fully removed means no longer mechanically connected to, retained by, or occupying the receiver. Beginning to remove a part is insufficient.':
        'Fully removed means no longer mechanically connected to, retained in, or occupying its original assembly position. Beginning to remove a part is insufficient.',
    'The bearing plate has been fully removed from its receiver.': 'The bearing plate has been fully extracted.',
    'component whose attachment receiver is the lever': 'component for attachment to the lever',
    'component whose attachment receiver is the main assembly': 'component for attachment to the main assembly',
}


def source_labels():
    with ZipFile(ARCHIVE) as z:
        text = z.read(MAPPING).decode('utf-8')
    return {line.split(maxsplit=1)[1] for line in text.splitlines() if line.strip()}


def select_surface(bank, key, **kwargs):
    return bank[int(digest(key)[:8], 16) % len(bank)].format(**kwargs)


def replace_terms(value):
    if isinstance(value, str):
        for old, new in TEXT_REPLACEMENTS.items():
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [replace_terms(v) for v in value]
    if isinstance(value, dict):
        return {k: replace_terms(v) for k, v in value.items()}
    return value


def visible(q):
    return {k: q.get(k) for k in ('question', 'options', 'reference', 'definitions', 'assessment', 'supplied_rule')}


def revise_question(old, original, labels):
    q = copy.deepcopy(old)
    if q['dataset'] != 'IMPACT':
        return q
    q['source_version'] = VERSION
    reasons = []
    group = q['family_group']
    if group in {'fine_grained_operation_contrast', 'operation_to_intermanual_role'} and q['claim_layer'] == 'Entity/Event':
        match = re.fullmatch(r'What operation does the worker perform on the (.+) during this clip\?', original['question'])
        if not match:
            raise ValueError('Unrecognized canonical action question: ' + q['question_id'])
        component = match[1]
        noun = component.replace('-', '_').replace(' ', '_').upper()
        source_combinations = []
        for option in q['options']:
            if option['option_id'] == 'cannot_determine':
                continue
            verb = option['option_id'].removeprefix('action:')
            token, gerund = VERBS[verb]
            combination = token + '_' + noun
            if combination not in labels:
                raise ValueError('Not a released TAS-B combination: ' + combination)
            source_combinations.append(combination)
            mode = ' directly by hand' if verb.endswith('_hand') else (' with a visible hand-held tool' if verb.endswith('_tool') else '')
            option['text'] = f'{gerund} the {component}{mode}'
        # Retain selected LLM wording unless it adds unnecessary arguments or
        # presents a movement paraphrase instead of the source operation.
        extra = q['question'].replace(component, '')
        if any(s in extra.lower() for s in ('mating component', 'gearbox housing', 'drive shaft', 'main assembly', 'mounted position', 'attached position', 'seated position', 'moves ', 'moving ')):
            q['question'] = select_surface(ACTION_SURFACES, q['question_id'], component=component)
        q['question'] = q['question'].replace('throughout this clip', 'during this clip')
        q['definitions'] = [ACTION_DEFINITION]
        q['review_focus'] += (' Confirm that omitting a second component name leaves one unambiguous focal interaction. '
            'If not, clarify the item or retain an explicit relational question; do not infer the operation from the workflow.')
        q['source_action_combinations'] = source_combinations
        q['semantic_locks'] = {'focal_component': component, 'operation_granularity': 'TAS-B',
            'completion_asserted': False, 'additional_named_component_required': False}
        reasons.append('TAS-B operation vocabulary; single focal component; no completion assertion')
    elif group == 'operation_status_endpoint_series':
        action = original['question'].removeprefix('By the end of this video, which statement is supported about ').removesuffix('?')
        token, phrase = TEMPORAL_ACTIONS[action]
        if token not in labels:
            raise ValueError('Unknown temporal operation ' + token)
        # All checkpoints of a series get one identical surface, chosen without
        # looking at checkpoint, source answer, workflow direction or model output.
        q['question'] = select_surface(STATUS_SURFACES, q['bundle_id'], action=phrase)
        q['source_action_combinations'] = [token]
        q['semantic_locks'] = {'operation_granularity': 'TAS-B', 'completion_asserted': False,
            'ended_does_not_mean_success': True, 'same_question_across_prefixes': True}
        reasons.append('Label-aligned operation and identical question across temporal checkpoints')
    elif group == 'observable_repeated_attempt_count':
        for old_phrase, new_phrase in (
            ('move the drive shaft into the gearbox housing', 'insert the drive shaft'),
            ('move the adapter plate away from its mounted position on the mating component', 'dismount the adapter plate'),
            ('move the adapter plate toward its mounted position on the mating component', 'mount the adapter plate'),
        ):
            q['question'] = q['question'].replace(old_phrase, new_phrase)
        reasons.append('Single-component attempt wording; count definition unchanged')
    elif group == 'terminal_component_relation':
        # Do not turn a static relation into an observed completed action.
        q['semantic_locks'] = {'task': 'two_component_visible_relation', 'completion_asserted': False,
            'retain_both_named_components': True, 'reason': 'The second entity defines the relation being measured.'}

    if group == 'prerequisite_at_onset' and q['claim_layer'] == 'State/Outcome' and 'bearing plate fully removed from its receiver' in original['question']:
        q['question'] = 'Immediately before the last disassembly operation begins, is the bearing plate fully extracted?'
        q['definitions'] = list(q['definitions']) + [
            'Fully extracted means completely clear of its original assembly connection, not merely loosened or partly withdrawn. The plate may still be held in a hand. Judge the state at the specified time; the extraction itself need not occur inside the clip.']
        reasons.append('Remove receiver placeholder; retain prerequisite state and onset anchor')

    for key in ('question', 'options', 'reference', 'definitions'):
        q[key] = replace_terms(q.get(key))
    if re.search(r'\breceiver\b', json.dumps(visible(q)), re.I):
        raise ValueError('Unresolved model-visible receiver: ' + q['question_id'])
    if visible(q) != visible(old):
        q['wording_origin_before_revision'] = old.get('wording_origin')
        q['wording_origin'] = 'deterministic_label_aligned_revision_of_existing_surface'
        q['wording_sha256'] = hashlib.sha256(q['question'].encode()).hexdigest()
        q['review_binding_status'] = 'new_exact_input_review_required_no_automatic_transfer'
        q['revision_reasons'] = reasons or ['Replace generic receiver terminology without changing the rule or option meaning']
    return q


def build(source=SOURCE, out=OUTPUT):
    if out.exists():
        raise FileExistsError('Refusing to overwrite a versioned bank: ' + str(out))
    old_questions = rows(source / 'questions.jsonl')
    if any(q['gold_option_id'] is not None or q['formal_metric_eligible'] for q in old_questions):
        raise ValueError('This migration is for the pre-gold bank only')
    protected = {str(p.relative_to(ROOT)): sha(p) for p in source.iterdir() if p.is_file()}
    protected.update(json.loads((source / 'private/IMMUTABLE_INPUTS.json').read_text()))
    originals = {q['semantic_question_id']: q for q in rows(ORIGINAL)}
    labels = source_labels()
    questions = [revise_question(q, originals.get(q['question_id']), labels) for q in old_questions]
    by_q = {q['question_id']: q for q in questions}
    old_by_q = {q['question_id']: q for q in old_questions}
    out.mkdir(parents=True)
    (out / 'private').mkdir()
    # Media/references are immutable reused assets, not a new export or licence grant.
    for name in ('media', 'references'):
        os.symlink(os.path.relpath(source / name, out), out / name, target_is_directory=True)
    for name in ('industreal_media.jsonl', 'streaming_questions.jsonl', 'streaming_inputs.jsonl',
                 'streaming_boundary_tasks.jsonl', 'trajectory_graphs.jsonl', 'reference_registry.json', 'HUMAN_BLOCKERS.json'):
        shutil.copy2(source / name, out / name)
    for p in (source / 'private').iterdir():
        if p.is_file() and p.suffix in {'.json', '.jsonl'} and p.name not in {'IMMUTABLE_INPUTS.json', 'legacy_input_links.jsonl'}:
            shutil.copy2(p, out / 'private' / p.name)
    inputs = rows(source / 'inputs.jsonl')
    links = []
    id_map = {}
    for inp in inputs:
        old_id, old_hash = inp['input_id'], inp['exact_input_sha256']
        q = by_q[inp['question_id']]
        new_hash = exact_hash(q, inp['media'], inp['view'], inp['evidence_condition'], q.get('supplied_rule') if q['dataset'] == 'IndustReal' else None)
        if old_hash != new_hash:
            inp['input_id'] = 'input-' + digest([VERSION, old_id, new_hash])[:20]
            inp['exact_input_sha256'] = new_hash
            links.append({'question_id': q['question_id'], 'old_input_id': old_id, 'new_input_id': inp['input_id'],
                'old_exact_input_sha256': old_hash, 'new_exact_input_sha256': new_hash,
                'automatic_gold_transfer': False, 'media_changed': False})
        id_map[old_id] = inp['input_id']
    pairs = rows(source / 'paired_evidence.jsonl')
    for pair in pairs:
        pair['members'] = [id_map[x] for x in pair['members']]
    legacy = rows(source / 'private/legacy_input_links.jsonl')
    new_by_id = {i['input_id']: i for i in inputs}
    for link in legacy:
        link['new_input_id'] = id_map[link['new_input_id']]
        link['new_exact_input_sha256'] = new_by_id[link['new_input_id']]['exact_input_sha256']
    write_rows(out / 'questions.jsonl', questions)
    write_rows(out / 'inputs.jsonl', inputs)
    write_rows(out / 'paired_evidence.jsonl', pairs)
    write_rows(out / 'private/legacy_input_links.jsonl', legacy)
    write_rows(out / 'private/wording_revision_links.jsonl', links)
    for track in ('ego_primary_candidate', 'front_paired_evidence_diagnostic'):
        write_rows(out / (track + '_inputs.jsonl'), [i for i in inputs if i['reporting_track'] == track])
    slots = rows(source / 'intervention_slots.jsonl')
    for slot in slots:
        if any(slot[k] is not None for k in ('neutral', 'helpful', 'misleading')):
            raise ValueError('Cannot silently transfer populated intervention text')
        slot['input_id'] = id_map[slot['input_id']]
        slot['exact_input_sha256'] = new_by_id[slot['input_id']]['exact_input_sha256']
    write_rows(out / 'intervention_slots.jsonl', slots)
    with (out / 'QUESTION_CATALOG.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['question_id', 'dataset', 'family_id', 'claim_layer', 'question', 'options', 'priority', 'construction_holds', 'gold_status'])
        w.writeheader()
        for q in questions:
            w.writerow({k: json.dumps(q[k], ensure_ascii=False) if isinstance(q[k], (list, dict)) else q[k] for k in w.fieldnames})
    duplicates = collections.defaultdict(list)
    for i in inputs:
        duplicates[i['exact_input_sha256']].append(i['input_id'])
    write_json(out / 'EXACT_DUPLICATES.json', [{'exact_input_sha256': h, 'input_ids': ids, 'action': 'retain_provenance_share_scoring_unit'} for h, ids in duplicates.items() if len(ids) > 1])
    changed = [q for q in questions if visible(q) != visible(old_by_q[q['question_id']])]
    for q in questions:
        old = old_by_q[q['question_id']]
        assert [o['option_id'] for o in q['options']] == [o['option_id'] for o in old['options']]
        assert q['parent_question_ids'] == old['parent_question_ids']
        assert q['assessment'] == old['assessment'] and q['construction_holds'] == old['construction_holds']
    if any(sha(ROOT / p) != h for p, h in protected.items()):
        raise ValueError('Protected source or distributed review file changed')
    write_json(out / 'private/IMMUTABLE_INPUTS.json', protected)
    report = json.loads((source / 'BUILD_REPORT.json').read_text())
    report.update(version=VERSION, parent_version=source.name, changed_questions=len(changed), changed_exact_inputs=len(links),
        changed_by_family=dict(collections.Counter(q['family_group'] for q in changed)),
        source_vocabulary_archive_sha256=sha(ARCHIVE), source_vocabulary_member=MAPPING,
        unchanged_option_ids_and_order=True, unchanged_video_pixels=True, unchanged_question_graph=True,
        preserved_relational_state_questions=103, no_automatic_review_or_gold_transfer=True,
        temporal_series_share_question=True, exact_duplicate_groups=sum(len(v) > 1 for v in duplicates.values()),
        protected_files_unchanged=len(protected), immediate_visual_gold=0,
        note='Lexical checks are not visual validation. Existing distributed campaigns remain immutable.')
    write_json(out / 'BUILD_REPORT.json', report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.source, args.output)
