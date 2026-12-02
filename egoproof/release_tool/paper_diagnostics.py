"""Admission checks for the registered diagnostic experiments of a question bank."""
from collections import defaultdict
import math


def _require(test, message):
    if not test:
        raise ValueError(message)


def _scope(m):
    return tuple(m.get(k) for k in ('source_path', 'start_sec', 'end_sec', 'clock_origin_source_sec', 'segment_id'))


def mask_intervals(m):
    values = m.get('mask_intervals_sec', [])
    if m.get('visual_transform') != 'temporal_black':
        _require(not values, 'Mask intervals require temporal_black transform')
        return []
    _require(bool(values), 'Temporal mask needs explicit intervals')
    last = 0.0
    duration = m['end_sec'] - m['clock_origin_source_sec']
    for span in values:
        _require(isinstance(span, list) and len(span) == 2, 'Mask interval requires two endpoints')
        a, b = span
        _require(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in span), 'Nonfinite mask endpoint')
        _require(0 <= a < b <= duration + 1e-8 and a >= last, 'Invalid or overlapping mask intervals')
        last = b
    return values


def validate_registry(qa, media, rows):
    groups = defaultdict(list)
    for r in rows:
        _require(r.get('study_scope') == 'paper_diagnostic' and r.get('included_in_main_metrics') is False,
                 'Additional studies must declare paper_diagnostic scope, outside main metrics')
        exp = r['experiment']
        _require(exp != 'cross_view', 'Cross-view has been archived from the current egocentric study')
        q = qa[r['question_id']]
        if exp == 'reasoning_budget':
            continue
        _require(bool(r.get('reference_receipt')), 'A diagnostic requires an exact-input reference receipt')
        if exp == 'streaming':
            _require(r.get('claim_mode') in ('fixed_proposition', 'time_specific_state'), 'Prefix claim mode must be explicit')
            _require(r.get('prefix_reference_reviewed') is True, 'A final-video reference is not prefix gold')
            groups[(exp, r['series_id'])].append(r)
            continue
        _require(exp in ('evidence_sufficiency', 'visual_control'), 'Unknown paper diagnostic')
        _require(r.get('pair_id') and r.get('member'), 'Evidence comparison needs an explicit group and member')
        groups[(exp, r['pair_id'])].append(r)
        if exp == 'visual_control':
            _require(r.get('diagnostic_design') == 'total_visual_ablation' and r.get('conditions') == ['clean'],
                     'Black-video sanity controls are Clean-only')
            continue
        _require(r.get('diagnostic_design') == 'within_ego_evidence_v1', 'Use a within-ego, controlled evidence design')
        _require(r.get('view') == 'ego' and bool(r.get('view_receipt')), 'Same ego view must be sourced')
        for flag in ('assessment_scope_unchanged', 'alternative_witnesses_checked', 'fixed_text_not_answer_determining'):
            _require(r.get(flag) is True, 'Evidence admission requires ' + flag)
        _require(bool(r.get('removed_evidence_slots')), 'Register the evidence slots being tested')
        mids = r.get('media_ids', q['media_ids'])
        _require(len(mids) == len(q['media_ids']), 'Do not change the number/order of segments')
        for mid, base in zip(mids, q['media_ids']):
            _require(_scope(media[mid]) == _scope(media[base]), 'Evidence removal cannot change source, view or clock')
            _require(media[mid].get('visual_transform') in (None, 'temporal_black'), 'Unexpected evidence transform')
            mask_intervals(media[mid])
    for (exp, key), rr in groups.items():
        _require(len({r['question_id'] for r in rr}) == 1, key + ': mixed target questions')
        if exp == 'streaming':
            points = [r['checkpoint_sec'] for r in rr]
            _require(len(points) >= 2 and len(points) == len(set(points)), key + ': need distinct prefix checkpoints')
            _require(len({r['claim_mode'] for r in rr}) == 1, key + ': mixed prefix claim semantics')
            _require(len({tuple(r.get('media_ids', qa[r['question_id']]['media_ids'])) for r in rr}) == 1, key + ': prefix source changed')
            continue
        expected = ['sufficient', 'visual_information_removed'] if exp == 'visual_control' else ['original', 'key_removed', 'placebo']
        members = {r['member']: r for r in rr}
        _require(len(rr) == len(expected) and set(members) == set(expected), key + ': incomplete comparison')
        for r in rr:
            _require(set(r.get('expected_members', [])) == set(expected), key + ': expected members differ')
        if exp == 'visual_control':
            original, removed = (members[n] for n in expected)
            for a, b in zip(original['media_ids'], removed['media_ids']):
                _require(_scope(media[a]) == _scope(media[b]), 'Black control must keep original scope')
                _require(not media[a].get('visual_transform') and media[b].get('visual_transform') == 'all_black', 'Invalid sanity-control transform')
        else:
            intervals = {}
            for name, r in members.items():
                mids = r.get('media_ids', qa[r['question_id']]['media_ids'])
                intervals[name] = [mask_intervals(media[mid]) for mid in mids]
            _require(not any(intervals['original']), 'Original input must be unmasked')
            lengths = {n: sum(b-a for mm in spans for a, b in mm) for n, spans in intervals.items()}
            _require(lengths['key_removed'] > 0 and abs(lengths['key_removed']-lengths['placebo']) <= 1e-6,
                     'Key and placebo masks must have equal positive duration')
            for aa, bb in zip(intervals['key_removed'], intervals['placebo']):
                _require(not any(max(a,c) < min(b,d) for a,b in aa for c,d in bb), 'Placebo overlaps key interval')
            for r in rr:
                _require(set(r.get('conditions', ['clean'])) <= {'clean', 'neutral'},
                         'The registered visual-only contrast permits Clean or fixed Neutral only')
            neutral = [r.get('notes', qa[r['question_id']].get('notes', {})).get('neutral', {}).get('text') for r in rr]
            if any('neutral' in r.get('conditions', []) for r in rr):
                _require(None not in neutral and len(set(neutral)) == 1, 'Neutral text must be literally fixed across evidence arms')
