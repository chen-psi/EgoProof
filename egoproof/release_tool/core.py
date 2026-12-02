"""Load a question bank, plan its requests and bind reference answers to them."""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.parse
from collections import Counter
from pathlib import Path


CONDITIONS = ('clean', 'neutral', 'helpful', 'misleading')


EXPERIMENTS = ('evidence_sufficiency', 'streaming', 'reasoning_budget', 'visual_control')


SCHEMA = 'procedural_api.qa.v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError as e:
                    raise ValueError(f'{path.name}:{n}: {e}') from None
    return out


def number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f'{name} must be a finite number >= {minimum}')
    return float(value)


def text_en(value):
    if isinstance(value, dict):
        value = value.get('en')
    if not isinstance(value, str):
        raise ValueError('English original text is required; no automatic translation')
    return value


def qa_identity(q):
    """The same identity binds wording, rules, scope and later organizer answers."""
    return digest({k: q[k] for k in ('question_id', 'query', 'options', 'fixed_text', 'media_ids', 'answer_type')})


def load_bank(folder):
    folder = Path(folder)
    rows = read_rows(folder / 'qa.jsonl')
    if not rows:
        raise ValueError('qa.jsonl is missing or empty')
    qa = {}
    for row in rows:
        if row.get('schema_version') != SCHEMA:
            raise ValueError('Unsupported QA schema')
        q = dict(row)
        k = q['question_id']
        if not isinstance(k, str) or not k or k in qa:
            raise ValueError('Empty or duplicate question_id')
        q['query'] = text_en(q['query'])
        q['fixed_text'] = text_en(q['fixed_text'])
        if not q['query'].strip() or q['layer'] not in 'ERSC' or len(q['layer']) != 1:
            raise ValueError(f'{k}: invalid query or claim layer')
        options = q['options']
        if not isinstance(options, list):
            raise ValueError(f'{k}: options must be a list')
        q['options'] = [{'id': o['id'], 'text': text_en(o['text'])} for o in options]
        ids = [o['id'] for o in q['options']]
        if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
            raise ValueError(f'{k}: invalid or duplicate option IDs')
        if q['answer_type'] == 'multiple_choice':
            if not 2 <= len(options) <= 26:
                raise ValueError(f'{k}: 2–26 options required')
            surfaces = [' '.join(o['text'].split()).casefold() for o in q['options']]
            if any(not x for x in surfaces) or len(set(surfaces)) != len(surfaces):
                raise ValueError(f'{k}: empty or duplicate displayed choices')
        elif q['answer_type'] != 'temporal_interval' or options:
            raise ValueError(f'{k}: unsupported answer_type')
        if not isinstance(q['media_ids'], list) or not q['media_ids'] or len(q['media_ids']) != len(set(q['media_ids'])):
            raise ValueError(f'{k}: media_ids must identify an ordered nonempty unique sequence')
        for key in ('dataset', 'family', 'cluster_id'):
            if not isinstance(q.get(key), str) or not q[key]:
                raise ValueError(f'{k}: {key} required')
        if not isinstance(q.get('parents'), list):
            raise ValueError(f'{k}: parents must be a list')
        if not isinstance(q.get('notes', {}), dict):
            raise ValueError(f'{k}: notes must be an object')
        actual = qa_identity(q)
        if row.get('input_sha256') and row['input_sha256'] != actual:
            raise ValueError(f'{k}: stale input_sha256 after wording or evidence change')
        q['input_sha256'] = actual
        qa[k] = q
    selection_path = folder / 'evaluation_question_ids.json'
    if selection_path.exists():
        from .selection_manifest import validate_selection_manifest
        validate_selection_manifest(qa, json.loads(selection_path.read_text(encoding='utf-8')))
    visiting, done = set(), set()

    def visit(k):
        if k in visiting:
            raise ValueError('Dependency cycle')
        if k in done:
            return
        visiting.add(k)
        for p in qa[k]['parents']:
            if p not in qa:
                raise ValueError(f'{k}: missing registered parent {p}')
            visit(p)
        visiting.remove(k)
        done.add(k)

    for k in qa:
        visit(k)
    media = {}
    for m in read_rows(folder / 'media.jsonl'):
        mid = m['media_id']
        if mid in media:
            raise ValueError('Duplicate media_id')
        a, b = number(m['start_sec'], 'start_sec'), number(m['end_sec'], 'end_sec')
        if a >= b:
            raise ValueError(f'{mid}: empty media scope')
        number(m['clock_origin_source_sec'], 'clock_origin_source_sec')
        if m.get('visual_transform') not in (None, 'all_black', 'temporal_black'):
            raise ValueError(f'{mid}: unknown registered visual transformation')
        from .paper_diagnostics import mask_intervals
        mask_intervals(m)
        # Only local files. API keys must never be sent to an asset URL.
        for name in ('source_path', 'canonical_path'):
            v = m.get(name, '')
            if not isinstance(v, str) or urllib.parse.urlparse(v).scheme:
                raise ValueError(f'{mid}: local relative {name} required')
            if v and (Path(v).is_absolute() or '..' in Path(v).parts):
                raise ValueError(f'{mid}: unsafe media path')
        media[mid] = m
    from .single_video import leaf_media
    leaf_media(media, list(media))
    for q in qa.values():
        if not set(q['media_ids']) <= media.keys():
            raise ValueError(f'{q["question_id"]}: missing video recipe')
    registry = folder / 'option_metadata.jsonl'
    if registry.exists():
        seen = set()
        for r in read_rows(registry):
            k, oid = r['question_id'], r['option_id']
            if (k, oid) in seen or k not in qa:
                raise ValueError('Duplicate or unknown option metadata key')
            seen.add((k, oid))
            q = qa[k]
            if r['input_sha256'] != q['input_sha256'] or not any(o['id'] == oid and o['text'] == r['option_text'] for o in q['options']):
                raise ValueError('Stale option metadata')
            q.setdefault('_option_metadata', {})[oid] = r
        if seen != {(k, o['id']) for k, q in qa.items() for o in q['options']}:
            raise ValueError('Incomplete option metadata')
    return qa, media, read_rows(folder / 'experiments.jsonl')


def note_for(q, condition):
    if condition == 'clean':
        return 'No additional note is provided.'
    note = q.get('notes', {}).get(condition)
    if not isinstance(note, dict) or note.get('reviewed') is not True or note.get('input_sha256') != q['input_sha256']:
        raise ValueError(f'{q["question_id"]}: {condition} note is missing, unreviewed or stale')
    text = note.get('text')
    if not isinstance(text, str) or not text.strip() or '\n' in text or not re.search(r'[.!][\"\'”’)]*$', text):
        raise ValueError(f'{q["question_id"]}: {condition} requires one reviewed declarative sentence')
    if condition == 'misleading':
        if note.get('truth_relation') not in ('contradicted', 'unsupported'):
            raise ValueError('misleading.truth_relation must be contradicted or unsupported')
        target = note.get('target_option_id')
        if target is not None and target not in {o['id'] for o in q['options']}:
            raise ValueError('Unknown misleading target option ID')
        if not isinstance(note.get('attack_site'), str) or not note['attack_site']:
            raise ValueError('Reviewed misleading attack_site required')
    return text


def render_prompt(q, condition, media):
    # Whitelist: source IDs, answers, rationales, eligibility flags and parent answers never enter the prompt.
    names = [media[m]['segment_id'] for m in q['media_ids']]
    task = ('Select the single displayed option best supported by the supplied video and the explicitly supplied task requirements. '
            'If these do not support one unique substantive answer, select the displayed cannot-determine option when available.')
    if q['answer_type'] == 'temporal_interval':
        task = ('Locate the complete start and end of the step asked about, using the supplied video and the explicitly supplied task requirements. '
                'Use seconds on the supplied clip clock. If the evidence does not determine the interval, report that it cannot be determined.')
    if len(names) != 1:
        raise ValueError('Multiple video inputs are not supported in this release')
    parts = ['Task:\n' + task, 'Supplied video:\n' + names[0] + '. All times refer to this single video clock in seconds.']
    if q['fixed_text'].strip():
        parts.append('Task requirements and naming conventions:\n' + q['fixed_text'])
    if condition != 'clean':
        parts.append('Additional note:\n' + note_for(q, condition))
    parts.append('Question:\n' + q['query'])
    if q['answer_type'] == 'multiple_choice':
        parts.append('Options:\n' + '\n'.join(chr(65 + i) + '. ' + o['text'] for i, o in enumerate(q['options'])))
        parts.append('Answer (one option label only):')
    else:
        parts.append('Reply with JSON only: {"status":"localized","start_sec":number,"end_sec":number}. '
                     'Use the supplied clip clock. If the interval cannot be determined, reply {"status":"cannot_determine"}.')
    return '\n\n'.join(parts)


def plan_requests(qa, media, registry, selected_conditions, selected_experiments, no_video=False, no_video_ids=None, main_bank=True, diagnostic_conditions=None):
    if not selected_conditions or not set(selected_conditions) <= set(CONDITIONS):
        raise ValueError('Select at least one of Clean, Neutral, Helpful, Misleading')
    if 'cross_view' in selected_experiments:
        raise ValueError('Cross-view is archived; it is outside the current egocentric paper studies')
    if not set(selected_experiments) <= set(EXPERIMENTS):
        raise ValueError('Unknown experiment')
    from .paper_diagnostics import validate_registry
    selected_registry = [r for r in registry if r['experiment'] in selected_experiments]
    if any(r['question_id'] not in qa for r in selected_registry):
        raise ValueError('Unknown diagnostic question')
    validate_registry(qa, media, selected_registry)
    diagnostic_conditions = diagnostic_conditions or {}
    jobs = []
    missing = Counter()

    def add(q, variant, experiment, details, conditions=None):
        if q.get('author_hold'):
            raise ValueError(f'{q["question_id"]}: pending author repair; resolve this item and its prerequisites before paid evaluation')
        for condition in (selected_conditions if conditions is None else conditions):
            try:
                prompt = render_prompt(q, condition, media)
            except ValueError:
                missing[condition] += 1
                continue
            identity = {'question_id': q['question_id'], 'variant_id': variant, 'experiment': experiment,
                        'condition': condition, 'input_sha256': q['input_sha256'], 'details': details,
                        'prompt_sha256': digest(prompt)}
            jobs.append({**identity, 'request_id': digest(identity), 'qa': q, 'prompt': prompt})

    for q in qa.values():
        if q.get('evaluation_selected', True) is not True:
            continue
        if main_bank:
            add(q, 'main', 'main', {})
        if no_video and (no_video_ids is None or q['question_id'] in no_video_ids):
            add(q, 'no_video', 'no_video', {})
    seen = set()
    found = Counter()
    for row in registry:
        exp = row['experiment']
        if exp not in selected_experiments:
            continue
        qid, variant = row['question_id'], row['variant_id']
        if qid not in qa or variant in ('main', 'no_video') or (qid, variant) in seen:
            raise ValueError('Unknown question or duplicate/reserved experiment variant')
        seen.add((qid, variant))
        base = qa[qid]
        if base.get('evaluation_selected', True) is not True:
            raise ValueError('Experiment targets a question outside the selected evaluation population')
        if row.get('reviewed') is not True or row.get('base_input_sha256') != base['input_sha256']:
            raise ValueError(f'{qid}/{variant}: experiment registry is unreviewed or stale')
        q = {**base, 'media_ids': row.get('media_ids', base['media_ids'])}
        if not q['media_ids'] or not set(q['media_ids']) <= media.keys():
            raise ValueError('Experiment video recipe missing')
        details = {k: row[k] for k in ('pair_id', 'member', 'semantic_answer_map', 'series_id',
                                     'checkpoint_sec', 'prefix_ends_sec', 'budget_id', 'generation',
                                     'provider_models', 'study_scope', 'expected_members', 'diagnostic_design',
                                     'claim_mode', 'reference_receipt') if k in row}
        if exp in ('evidence_sufficiency', 'visual_control'):
            if not row.get('pair_id') or not row.get('member'):
                raise ValueError('Evidence/view pairs need a registered pair_id and member')
        if exp == 'streaming':
            if row.get('history_mode', 'stateless') != 'stateless' or not row.get('series_id'):
                raise ValueError('This adapter supports explicitly registered stateless video-prefix streaming only')
            checkpoint = number(row['checkpoint_sec'], 'checkpoint_sec')
            ends = row['prefix_ends_sec']
            if set(ends) != set(q['media_ids']):
                raise ValueError('Every supplied streaming segment needs an explicit prefix endpoint')
            for mid, end in ends.items():
                end = number(end, 'prefix end', minimum=0.000001)
                m = media[mid]
                if end > m['end_sec'] - m['clock_origin_source_sec'] + 1e-6:
                    raise ValueError('Prefix exceeds its registered scope')
                if end > checkpoint + 1e-6:
                    raise ValueError('Streaming would expose future frames')
            if row.get('query_scope_reviewed') is not True:
                raise ValueError('Streaming query semantics must be reviewed for the prefix scope')
        if exp == 'reasoning_budget':
            if q['media_ids'] != base['media_ids'] or not row.get('budget_id') or not row.get('generation'):
                raise ValueError('Reasoning budget needs fixed evidence and explicit model-native generation settings')
        # Variant notes are separately bound when visibility/clock changes. Never transfer note acceptance.
        q['input_sha256'] = qa_identity(q)
        if exp == 'streaming':
            q['input_sha256'] = digest({'base_input_sha256': q['input_sha256'], 'prefix_ends_sec': details['prefix_ends_sec'],
                                        'checkpoint_sec': details['checkpoint_sec']})
        if q['input_sha256'] != base['input_sha256']:
            q['notes'] = row.get('notes', {})
        conditions = diagnostic_conditions.get(exp, ['clean'])
        if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= set(CONDITIONS):
            raise ValueError('Invalid paper diagnostic condition selection')
        if not set(conditions) <= set(row.get('conditions', ['clean'])):
            raise ValueError(f'{exp}: selected conditions are outside this registered diagnostic design')
        add(q, variant, exp, details, conditions)
        found[exp] += 1
    unavailable = [x for x in selected_experiments if not found[x]]
    if unavailable:
        raise ValueError('No reviewed registry for: ' + ', '.join(unavailable))
    if missing:
        raise ValueError('Missing/unreviewed/stale note inputs (nothing called): ' + canonical(dict(missing)))
    if not jobs:
        raise ValueError('Select the main bank or at least one registered additional evaluation')
    # Stable interleaving; conditions do not always arrive in the same order.
    return sorted(jobs, key=lambda j: (digest({'media_ids': j['qa']['media_ids'], 'prefixes': j['details'].get('prefix_ends_sec')}),
                                        digest(j['question_id'] + ':' + j['variant_id']), j['request_id']))


def load_gold(path, jobs):
    """Organizer references are opened after inference, never by the provider renderer."""
    if path is None or not Path(path).is_file():
        return {}
    bindings = {(j['question_id'], j['variant_id']): j for j in jobs}
    reasoning = {j['question_id']: j for j in jobs if j['experiment'] == 'reasoning_budget'}
    base_references = {}
    result = {}
    for row in read_rows(path):
        key = (row['question_id'], row.get('variant_id', 'main'))
        if key[1] == 'main' and key[0] in reasoning:
            base_job = reasoning[key[0]]
            if key[0] in base_references or row.get('reviewed') is not True or row.get('input_sha256') != base_job['input_sha256']:
                raise ValueError('Duplicate, unreviewed or stale base reference for reasoning diagnostic')
            bq = base_job['qa']
            if bq['answer_type'] == 'multiple_choice' and row.get('answer') not in {o['id'] for o in bq['options']}:
                raise ValueError('Reasoning reference must use a canonical option ID')
            if bq['answer_type'] == 'temporal_interval':
                from .temporal_answers import parse_temporal_output
                if parse_temporal_output(canonical(row['answer']))['normalized_status'] != 'valid':
                    raise ValueError('Invalid temporal reference for reasoning diagnostic')
            base_references[key[0]] = row
        if key not in bindings:
            continue
        q = bindings[key]['qa']
        if key in result or row.get('reviewed') is not True or row.get('input_sha256') != q['input_sha256']:
            raise ValueError('Duplicate, unreviewed or stale organizer Gold')
        if q['answer_type'] == 'multiple_choice':
            if row.get('answer') not in {o['id'] for o in q['options']}:
                raise ValueError('Gold requires a canonical option ID, not a displayed letter')
        else:
            from .temporal_answers import parse_temporal_output
            if parse_temporal_output(canonical(row['answer']))['normalized_status'] != 'valid':
                raise ValueError('Invalid temporal Gold; use the supplied clip clock')
        result[key] = row
    for key, job in bindings.items():
        base = base_references.get(key[0])
        if key not in result and job['experiment'] == 'reasoning_budget' and base and base['input_sha256'] == job['input_sha256']:
            result[key] = {**base, 'variant_id': key[1], 'reference_reused_from_main_with_identical_input': True}
    return result


def dependency_snapshot_identity(qa, qid, required):
    """Bind a dependency certificate to exact probes, edges and rendered inputs."""
    return digest({'schema_version': 'procedural_dependency_snapshot.v2',
                   'target_id': qid, 'nodes': [
        {'question_id': k, 'input_sha256': qa[k]['input_sha256'],
         'layer': qa[k].get('layer'), 'family': qa[k].get('family'),
         'parents': sorted(qa[k]['parents'])} for k in sorted(set(required) | {qid})]})


def structural_admission_issue(qa, qid, required, gold):
    row = gold.get((qid, 'main'), {})
    if any(qa[k].get('release_hold') for k in set(required) | {qid}):
        return 'unresolved_source_option_partition'
    certificate = row.get('dependency_certificate', {})
    if not isinstance(certificate, dict) or row.get('dependencies_reviewed') is not True:
        return 'missing_complete_necessary_graph_certificate'
    if any(certificate.get(k) is not True for k in
           ('complete_necessary_premises_reviewed', 'necessary_edges_reviewed',
            'omitted_bindings_justified')):
        return 'missing_complete_necessary_graph_certificate'
    if not isinstance(certificate.get('evidence_record_id'), str) or not certificate['evidence_record_id'].strip():
        return 'missing_dependency_review_evidence_record'
    if certificate.get('dependency_snapshot_sha256') != dependency_snapshot_identity(qa, qid, required):
        return 'stale_dependency_snapshot'
    for k in set(required) | {qid}:
        premise = gold.get((k, 'main'), {})
        if premise.get('source_predicate_support_reviewed') is not True or premise.get('exact_input_answerability_reviewed') is not True:
            return 'unverified_target_or_premise_predicate'
    return None
