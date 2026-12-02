#!/usr/bin/env python3
"""Fail-closed engineering audit. PASS never means human gold or release consent."""
import argparse
import collections
import json
from pathlib import Path
from build_impact_industreal_ego_v1 import ROOT, DEFAULT, rows, sha, digest, exact_hash, write_json


def audit(out):
    questions=rows(out/'questions.jsonl');inputs=rows(out/'inputs.jsonl')
    by_q={q['question_id']:q for q in questions};assert len(by_q)==len(questions)
    checks=[]
    def check(condition,name):
        if not condition:raise AssertionError(name)
        checks.append(name)
    check(len(questions)==2949,'2949 semantic candidates: 2570 IMPACT + 379 IndustReal')
    check(all(q['gold_option_id'] is None and not q['formal_metric_eligible'] for q in questions),'No fabricated gold or metric admission')
    check(all(len(q['options'])==len({o['option_id'] for o in q['options']}) for q in questions),'Unique option IDs')
    check(all(set(q['parent_question_ids'])<=set(by_q) for q in questions),'Every declared parent resolves')
    check(all(i['question_id'] in by_q for i in inputs),'Every exact input resolves to a question')
    check(len({i['input_id'] for i in inputs})==len(inputs),'Unique exact-input IDs')
    check(all(i['view']=='ego' for i in inputs if i['reporting_track']=='ego_primary_candidate'),'No Front input in Ego primary candidate track')
    check(all(i['reporting_track']=='front_paired_evidence_diagnostic' for i in inputs if i['view']=='front'),'Front explicitly diagnostic')
    check(all(i['gold_option_id'] is None for i in inputs),'No cross-view gold transfer')
    check(sum(i['view']=='front' for i in inputs)==2784,'All inherited Front inputs retained separately')
    check(sum(i['view']=='ego' for i in inputs)==3163,'Ego exact-input inventory')
    paths={}
    for i in inputs:
        for m in i['media']:
            p=(ROOT if m.get('path_base')=='workspace_root' else out)/m['media_path']
            paths[p]=m['media_sha256']
        q=by_q[i['question_id']]
        extra=q.get('supplied_rule') if q['dataset']=='IndustReal' else None
        check_hash=exact_hash(q,i['media'],i['view'],i['evidence_condition'],extra)
        if check_hash!=i['exact_input_sha256']:raise AssertionError('Exact input hash mismatch')
    check(True,'Exact input hashes bind wording/options/reference/assessment/media/rule')
    for n,(p,h) in enumerate(paths.items(),1):
        if not p.is_file() or sha(p)!=h:raise AssertionError(f'Media integrity: {p}')
        if n%250==0:print(f'Validated media {n}/{len(paths)}',flush=True)
    check(True,'All referenced base and evidence media present and hash-matched')
    for q in questions:
        if q['dataset']!='IndustReal':continue
        ref=q['reference'];p=out/ref['path']
        if not p.exists() or sha(p)!=ref['sha256']:raise AssertionError('Reference mismatch')
        if q['family_id']=='ENTITY_STATE_CHANGE' and 'component' in ref:raise AssertionError('Target-specific reference leaks Entity answer')
    check(True,'Reference routes exist; no target-specific Entity answer cue')
    protected=json.loads((out/'private/IMMUTABLE_INPUTS.json').read_text())
    check(all((ROOT/p).is_file() and sha(ROOT/p)==h for p,h in protected.items()),'Frozen source records and distributed review payloads unchanged')
    legacy=rows(out/'private/legacy_input_links.jsonl')
    check(len(legacy)==5568 and all(not x['automatic_gold_transfer'] for x in legacy),'All legacy IMPACT input IDs mapped without automatic approval')
    slots=rows(out/'intervention_slots.jsonl')
    check(len(slots)==len(inputs) and all(s['misleading'] is None and not s['rule_mutation_permitted'] for s in slots),'No unreviewed misleading targets or rule edits')
    ss=rows(out/'streaming_questions.jsonl');si=rows(out/'streaming_inputs.jsonl');sb={q['question_id']:q for q in ss}
    check(len(ss)==395 and len(si)==395,'79 five-checkpoint streaming series materialized')
    for i in si:
        q=sb[i['question_id']];m=i['media'][0];f=q['prefix_spec']['end_frame_inclusive']
        if m['frame_count']!=f+1 or m['future_frames_included']:raise AssertionError('Future leakage or cutoff mismatch')
        if sha(out/m['media_path'])!=m['media_sha256']:raise AssertionError('Prefix file changed')
        if exact_hash(q,[m],'ego','prefix')!=i['exact_input_sha256']:raise AssertionError('Prefix exact-input mismatch')
    check(True,'Prefix media integrity and no future frames')
    check(all(q['prefix_render_status'].startswith('pixels_verified') for q in ss),'No recipe-only streaming media advertised as complete')
    check(all('first_sufficient' in ' '.join(q['construction_holds']) for q in ss),'First-sufficient evidence remains a human task')
    report={'status':'PASS','checks':checks,'formal_gold_created':0,'media_assets_verified':len(paths),
            'human_distribution':'expert_gate_only; no new full blind campaign',
            'unresolved_scientific_items':['IMPACT existing definition decisions','IndustReal reference/state/requirement decisions',
                'exact-input visual answers','streaming first-sufficient and stability labels','matched natural-language interventions']}
    write_json(out/'VALIDATION_REPORT.json',report);print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT);a=p.parse_args();audit(a.output)
