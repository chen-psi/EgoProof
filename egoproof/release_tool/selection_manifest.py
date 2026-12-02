"""Check the published selection list against the authoritative QA flags."""


def validate_selection_manifest(qa, ids):
    if not isinstance(ids, list) or any(not isinstance(k, str) for k in ids):
        raise ValueError('evaluation_question_ids.json must be a list of question IDs')
    if len(ids) != len(set(ids)):
        raise ValueError('evaluation_question_ids.json contains duplicate IDs')
    expected = {k for k, q in qa.items() if q.get('evaluation_selected', True) is True}
    missing, extra = expected - set(ids), set(ids) - expected
    if missing or extra:
        raise ValueError('evaluation_question_ids.json differs from QA selection flags: '
                         f'{len(missing)} missing, {len(extra)} extra; regenerate the selection manifest')
