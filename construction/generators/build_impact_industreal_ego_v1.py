#!/usr/bin/env python3
"""Consolidate immutable candidates into an ego-primary, explicitly pre-gold bank.

No source proposal or model answer is promoted to gold. Distributed campaigns
are read-only inputs. New references and wording create new exact-input hashes.
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT/'process_hall/multidataset/build'
FREEZE = BUILD/'review_freeze_20261001_v1_1'
IR = BUILD/'industreal_psr_graph_v0_4'
DEFAULT = BUILD/'impact_industreal_ego_v1_20261003'
REF = ROOT/'process_hall/multidataset/review_pilots/industreal_state_automaton_v0_2/references'
VERSION = 'impact_industreal_ego_v1_20261003'
SCHEMA = 'process_hall.ego_candidate_bank.v1'
STATE = [
    {'option_id':'correctly_installed','text':'correctly installed'},
    {'option_id':'no_completed_installation','text':'not in a completed installation state'},
    {'option_id':'installed_incorrectly','text':'installed incorrectly'},
    {'option_id':'cannot_determine','text':'cannot determine from the supplied evidence'}]
STATE_DEFINITION = ('A completed installation may be correct or incorrect relative to the supplied configuration reference. '
    'Not in a completed installation state means neither completed state applies; it does not necessarily mean the part '
    'is absent or fully removed. Choose cannot determine when the evidence does not distinguish these states. '
    'Do not infer torque, safety, intention or whole-task success.')
REFERENCE_NAMES = {
    'front chassis':'card_front_chassis.png', 'front wheel assembly':'card_front_wheel_assembly.png',
    'rear wheel assembly':'card_rear_wheel_assembly.png', 'front bracket':'card_front_bracket.png',
    'front bracket screw':'card_front_bracket_screw.png',
    'front pin of the rear chassis':'card_front_rear_chassis_pin.png',
    'rear pin of the rear chassis':'card_rear_rear_chassis_pin.png'}


def rows(path):
    with path.open() as handle:
        return [json.loads(l) for l in handle if l.strip()]


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,sort_keys=True)+'\n')


def write_rows(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(canonical(v)+'\n' for v in values))


def opaque(value):
    return digest(value)[:20]


def shuffled(options,key):
    return sorted(options,key=lambda o:digest([key,o['option_id']]))


def selected_media_input(media):
    return [{k:s[k] for k in ('media_sha256','frame_count','fps')} for s in media]


def exact_hash(q,media,view,condition,extra=None):
    return digest({'question':q['question'],'options':q['options'],'reference':q['reference'],
        'definitions':q.get('definitions'), 'assessment':q['assessment'], 'media':selected_media_input(media),
        'view':view,'condition':condition,'extra':extra})


def base(qid,dataset,family,layer,group,question,options,assessment):
    return {'schema_version':SCHEMA,'question_id':qid,'dataset':dataset,'family_id':family,'claim_layer':layer,
            'analysis_group_id':f'{dataset}:{group}','question':question,'options':options,'assessment':assessment,
            'reference':None,'gold_option_id':None,'gold_status':'pending_exact_input_review',
            'formal_metric_eligible':False,'interventions_status':'blocked_pending_visual_gold_and_text_review',
            'parent_question_ids':[], 'construction_holds':[],'priority':'candidate', 'source_version':VERSION}


def add_input(inputs,q,media,view='ego',condition='base',legacy=None):
    i={'input_id':'input-'+opaque([q['question_id'],view,condition,selected_media_input(media)]),
       'question_id':q['question_id'],'dataset':q['dataset'],'view':view,'evidence_condition':condition,
       'reporting_track':'ego_primary_candidate' if view=='ego' else 'front_paired_evidence_diagnostic',
       'media':media,'exact_input_sha256':exact_hash(q,media,view,condition),
       'gold_option_id':None,'formal_metric_eligible':False,'legacy_binding':legacy}
    inputs.append(i)
    return i


def reference_for(component,out):
    name=REFERENCE_NAMES.get(component,'Official_Overview_of_states.pdf')
    source=REF/name; target=out/'references'/name;target.parent.mkdir(exist_ok=True)
    if not target.exists():shutil.copy2(source,target)
    return {'reference_id':'IR-ref-'+opaque(component),'component':component,
            'path':str(target.relative_to(out)),'sha256':sha(target),
            'scope':'configuration_and_identity_reference_not_current_video_answer',
            'status':'pending_expert_reference_review','route':'component_card' if name.endswith('.png') else 'full_official_document'}


def media_segments(m):
    return [{k:v for k,v in s.items() if k not in {'source_path','source_sha256','source_frame_bounds_closed'}} for s in m['segments']]


def build(out):
    out.mkdir(parents=True,exist_ok=True);(out/'private').mkdir(exist_ok=True)
    required=[FREEZE/'impact_wording_registry.jsonl',FREEZE/'impact_input_bindings.jsonl',
              IR/'source_assisted_questions.jsonl',IR/'stage_a_annotation_queue.jsonl',IR/'media_requests.jsonl',
              IR/'evidence_graph_manifest.jsonl']
    protected={str(p.relative_to(ROOT)):sha(p) for p in required}
    # Include the already-distributed definition package and reviewer-return files.
    reviewed=ROOT/'process_hall/multidataset/review_pilots_private'
    protected_paths=[p for p in (reviewed/'review_returns').rglob('*.json')]
    for dirname in ['IMPACT_Definition_Review_281_20261002_v1_0','Review_Ready_Partial_20261001_v1_2_COORDINATOR']:
        d=reviewed/dirname
        protected_paths.extend(p for p in d.rglob('*') if p.is_file() and p.suffix in {'.json','.jsonl','.js','.html','.py'})
    protected.update({str(p.relative_to(ROOT)):sha(p) for p in protected_paths})
    registry=rows(FREEZE/'impact_wording_registry.jsonl'); bindings=rows(FREEZE/'impact_input_bindings.jsonl')
    original=rows(ROOT/'process_hall/reasoning_review_v0_6/curated_2570_release_20260723_v1/substantive_question_instances.jsonl')
    original={q['semantic_question_id']:q for q in original}
    questions=[];inputs=[];legacy_links=[];source_hypotheses=[]
    by_frame={}
    for r in registry:
        src=original[r['frame_id']]
        q=base(r['frame_id'],'IMPACT',r['family_id'],r['claim_layer'],r['execution_id'],r['question'],r['options'],r['assessment_scope'])
        q.update({'reference':r['reference'],'parent_question_ids':[r['bundle_id']+'::'+p for p in src['parent_node_ids']],
                  'definitions':(r.get('task') or {}).get('definitions',[]),
                  'family_group':src['bundle_type'],'participant_id':src['participant_id'],'bundle_id':r['bundle_id'],
                  'wording_origin':r['wording_origin'],'wording_sha256':r['wording_sha256'],
                  'construction_holds':[r['hold_reason']] if r['hold_reason'] else [],
                  'review_focus':r['review_focus'],'priority':'held' if r['hold_reason'] else 'core_candidate'})
        if r['hold_reason']:
            q['human_work_route']='existing_definition_campaign_do_not_reassign'
        questions.append(q);by_frame[r['frame_id']]=q
    cache=ROOT/'process_hall/reasoning_review_v0_6/media_cache_release_20260722'
    needed={b['media_asset_sha256'] for b in bindings}; assets={}
    for p in cache.glob('*.json'):
        m=json.loads(p.read_text());h=m.get('media_asset_sha256')
        if h in needed:assets[h]=(p.with_suffix('.mp4'),m)
    if needed-set(assets):raise ValueError('Missing IMPACT media hashes')
    print(f'Checking {len(assets)} unique inherited IMPACT media assets…',flush=True)
    def check(pair):
        h,(p,m)=pair
        if sha(p)!=h:raise ValueError(f'Inherited IMPACT video changed: {p}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(check,assets.items()))
    for b in bindings:
        q=by_frame.get(b['frame_id'])
        # Evidence replay uses the same question as the Contract parent.
        if q is None:
            raise ValueError(f'Unmapped IMPACT frame: {b["frame_id"]}')
        p,m=assets[b['media_asset_sha256']]
        if m['decoded_frame_manifest_sha256']!=b['decoded_frame_manifest_sha256']:raise ValueError('Pixel manifest differs')
        media=[{'media_path':str(p.relative_to(ROOT)), 'path_base':'workspace_root',
                'media_sha256':b['media_asset_sha256'],'frame_count':b['frame_count'],'fps':b['fps'],
                'duration_sec':m['duration_sec'],'decoded_frame_manifest_sha256':b['decoded_frame_manifest_sha256']}]
        legacy={k:b[k] for k in ['source_map','source_assignment_id','source_public_item_id','source_exact_input_sha256','binding_sha256']}
        inp=add_input(inputs,q,media,b['view'],'evidence_replay' if b['evidence_replay'] else 'base',legacy)
        legacy_links.append({'new_input_id':inp['input_id'],'new_exact_input_sha256':inp['exact_input_sha256'],
                             **legacy,'automatic_gold_transfer':False})
    print('IMPACT bindings complete.',flush=True)

    ir_media={r['media_request_id']:r for r in rows(out/'industreal_media.jsonl')}
    ir_rows=rows(IR/'source_assisted_questions.jsonl')
    graph_targets={q['graph_id']:q['model_visible_task']['question'].split('supported for the ')[1].removesuffix('?')
                   for q in ir_rows if q['family_id']=='CHECKPOINT_B_COMPONENT_STATE'}
    node_to_q={r['node_id']:r['question_id'] for r in ir_rows}
    transition={r['graph_id']:r['candidate_semantic_option_id'] for r in ir_rows if r['family_id']=='COMPONENT_STATE_TRANSITION'}
    error_graphs={g for g,t in transition.items() if 'minus1' in t}
    # Candidate prioritisation uses native error coverage, never model performance.
    matched_controls=set()
    for g in sorted(error_graphs):
        pool=[h for h in transition if h not in error_graphs and h not in matched_controls and graph_targets[h]==graph_targets[g]]
        if pool:matched_controls.add(sorted(pool,key=lambda h:digest([g,h]))[0])
    references={}; graph_metadata=[]
    for r in ir_rows:
        component=graph_targets[r['graph_id']];ref=references.setdefault(component,reference_for(component,out))
        context=r['model_visible_task']['assessment_context'];a=context['checkpoint_a']['relative_time_sec'];b=context['checkpoint_b']['relative_time_sec']
        family=r['family_id'];qid=r['question_id'];options=r['model_visible_task']['options']
        if family=='ENTITY_STATE_CHANGE':
            question=f'Between {a:g} s and {b:g} s, which of the listed components visibly changes its installation state?'
            options=shuffled(options+[
                {'option_id':'multiple_listed_components','text':'more than one of the listed components'},
                {'option_id':'no_listed_component','text':'none of the listed components'}],qid)
        elif family.startswith('CHECKPOINT'):
            t=a if family=='CHECKPOINT_A_COMPONENT_STATE' else b
            question=f'At {t:g} s, what is the installation state of the {component}?'
            options=shuffled(STATE,qid)
        else:
            question=f'How does the installation state of the {component} change between {a:g} s and {b:g} s?'
            options=[{'option_id':o['option_id'],'text':o['text'].replace('ontology state 0 (neither the correct nor an incorrect completed-installation state is established under the dataset ontology)','not in a completed installation state')} for o in options]
            options.append({'option_id':'another_transition','text':'another state transition, or no state change'})
            options=shuffled(options,qid)
        q=base(qid,'IndustReal',family,r['claim_layer'],r['recording_id'],question,options,context)
        q.update({'reference':ref,'definitions':STATE_DEFINITION,'participant_id':r['participant_id'],
                  'official_split':r['official_split'],'bundle_id':r['graph_id'],'wording_origin':'deterministic_semantic_revision_not_llm_diversified',
                  'parent_question_ids':[node_to_q[p] for p in r['dependency_parent_ids']],
                  'construction_holds':['shared_reference_and_state_definition_review'],
                  'priority':'grounding_control' if family=='ENTITY_STATE_CHANGE' else
                   ('error_state_candidate' if r['graph_id'] in error_graphs else
                    'matched_normal_control' if r['graph_id'] in matched_controls else 'reserve_normal_candidate')})
        questions.append(q);add_input(inputs,q,media_segments(ir_media[r['media_request_id']]))
        source_hypotheses.append({'question_id':qid,'source_option_id':r['candidate_semantic_option_id'],'is_gold':False,
                                 'source_question_sha256':digest(r)})
    boundary_tasks=[];streaming=[];task_links=[]
    for r in rows(IR/'stage_a_annotation_queue.jsonl'):
        ctx=r['annotation_context'];component=ctx['target_component'];ref=references.setdefault(component,reference_for(component,out))
        med=ir_media[r['media_request_id']];segments=media_segments(med);qid=r['stage_a_task_id'];generated=[]
        if r['family_id']=='ERROR_UNDO_CORRECT_TRAJECTORY':
            # Three state questions, no fabricated success/recovery or causal event gold.
            for j,s in enumerate(segments):
                end=(s['frame_count']-1)/10
                q=base(qid+f':endpoint{j+1}','IndustReal','TRAJECTORY_INTERVAL_STATE','State/Outcome',med['recording_id'],
                       f'At the end of this clip, what is the installation state of the {component}?',shuffled(STATE,qid+str(j)),{'relative_time_sec':end})
                q.update({'reference':ref,'definitions':STATE_DEFINITION,'bundle_id':qid,'trajectory_position':j+1,
                          'construction_holds':['shared_reference_and_state_definition_review'],'priority':'trajectory_candidate',
                          'wording_origin':'deterministic_semantic_construction_not_llm_diversified'})
                questions.append(q);add_input(inputs,q,[s]);generated.append(q['question_id'])
            graph_metadata.append({'bundle_id':qid,'graph_type':'ordered_state_observations_not_causal_recovery',
                'ordered_question_ids':generated,'unobserved_gaps':True,'continuous_history_claim_permitted':False})
        elif r['family_id']=='SUPPLIED_REQUIREMENT_FULFILLMENT':
            q=base(qid+':fulfillment','IndustReal','SUPPLIED_REQUIREMENT_FULFILLMENT','Contract',med['recording_id'],
                f'Does the video establish that the {component} reaches a correctly installed state at least once?',
                shuffled([{'option_id':'yes','text':'yes'}, {'option_id':'no','text':'no'},
                          {'option_id':'cannot_determine','text':'cannot determine from the supplied evidence'}],qid),
                {'scope':'entire supplied recording','fulfillment':'at_least_once_not_terminal_state'})
            q.update({'reference':ref,'definitions':STATE_DEFINITION,'supplied_rule':ctx['supplied_requirement']['process_requirement'],
                      'bundle_id':qid,'construction_holds':['shared_reference_and_state_definition_review','supplied_requirement_scope_review'],
                      'priority':'requirement_candidate','wording_origin':'deterministic_semantic_construction_not_llm_diversified'})
            questions.append(q);i=add_input(inputs,q,segments);generated.append(q['question_id'])
            # The supplied rule is part of the exact input, fixed across all text conditions.
            i['exact_input_sha256']=digest([i['exact_input_sha256'],q['supplied_rule']])
        else:
            n=segments[0]['frame_count'];schedule=sorted({0,(n-1)//4,(n-1)//2,3*(n-1)//4,n-1})
            for f in schedule:
                sq=base(qid+f':prefix{f}','IndustReal','PREFIX_STATE','State/Outcome',med['recording_id'],
                    f'At the end of the supplied video, what is the installation state of the {component}?',
                    shuffled(STATE,qid+str(f)),{'relative_frame':f,'relative_time_sec':f/10})
                sq.update({'reference':ref,'definitions':STATE_DEFINITION,'bundle_id':qid,
                    'construction_holds':['shared_reference_and_state_definition_review','prefix_answer_and_first_sufficient_review'],
                    'priority':'streaming_diagnostic','wording_origin':'deterministic_semantic_construction_not_llm_diversified',
                    'prefix_spec':{'media_path':segments[0]['media_path'],'end_frame_inclusive':f,'fps':10},
                    'prefix_render_status':'recipe_only_not_evaluable_until_materialized'})
                streaming.append(sq)
            boundary_tasks.append({'task_id':qid,'bundle_id':r['graph_id'],'checkpoint_frames':schedule,
                'target_question_id':node_to_q[r['graph_id']+':S_POST'],'media':segments,
                'review_scope':'prefix_states_and_first_stable_evidence_not_source_landmark',
                'may_reuse_source_landmark_as_gold':False,'status':'await_reference_gate_then_human_labels'})
        task_links.append({'legacy_stage_a_task_id':qid,'new_question_ids':generated,
                           'streaming_series_id':qid if r['family_id']=='STREAMING_STATE_BOUNDARY_PROPOSAL' else None})

    # A reference can identify the component for a state question, but a component-specific
    # reference leaks the answer to an Entity control. Route all Entity controls to the full
    # identity/configuration document, without selecting the source target's component card.
    fullref=out/'references/Official_Overview_of_states.pdf'
    if not fullref.exists():shutil.copy2(REF/fullref.name,fullref)
    by_q={q['question_id']:q for q in questions}
    for q in questions:
        if q['dataset']=='IndustReal' and q['family_id']=='ENTITY_STATE_CHANGE':
            q['reference']={'reference_id':'IR-global-identity','path':'references/'+fullref.name,
                'sha256':sha(fullref),'scope':'global_component_identity_reference','status':'pending_expert_reference_review'}
    for i in inputs:
        if i['dataset']=='IndustReal':
            q=by_q[i['question_id']]
            i['exact_input_sha256']=exact_hash(q,i['media'],i['view'],i['evidence_condition'],q.get('supplied_rule'))

    ids=[q['question_id'] for q in questions]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate semantic IDs')
    for q in questions:
        if set(q['parent_question_ids'])-set(ids):raise ValueError('Unresolved parent')
        if len({o['option_id'] for o in q['options']})!=len(q['options']):raise ValueError('Duplicate options')
    # Only identical evidence + full task can be mechanically deduplicated.
    duplicates=collections.defaultdict(list)
    for i in inputs:duplicates[i['exact_input_sha256']].append(i['input_id'])
    dedup=[{'exact_input_sha256':k,'input_ids':v,'action':'retain_provenance_share_scoring_unit'} for k,v in duplicates.items() if len(v)>1]
    pairs=[]
    grouped=collections.defaultdict(dict)
    for i in inputs:
        if i['dataset']=='IMPACT':grouped[i['question_id']][i['view']+':'+i['evidence_condition']]=i['input_id']
    for qid,v in grouped.items():
        if 'ego:base' in v and 'front:base' in v:pairs.append({'question_id':qid,'kind':'paired_view_diagnostic','members':[v['ego:base'],v['front:base']],'answer_transfer':False})
        for view in ['ego','front']:
            if view+':evidence_replay' in v:pairs.append({'question_id':qid,'kind':'same_claim_evidence_pair','view':view,
                'members':[v[view+':base'],v[view+':evidence_replay']],'insufficiency_assumed':False})
    lanes={name:[i for i in inputs if i['reporting_track']==name] for name in ['ego_primary_candidate','front_paired_evidence_diagnostic']}
    for name,items in lanes.items():write_rows(out/(name+'_inputs.jsonl'),items)
    write_rows(out/'questions.jsonl',questions);write_rows(out/'inputs.jsonl',inputs)
    with (out/'QUESTION_CATALOG.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['question_id','dataset','family_id','claim_layer','question','options','priority','construction_holds','gold_status'])
        w.writeheader()
        for q in questions:w.writerow({k:canonical(q[k]) if isinstance(q[k],(list,dict)) else q[k] for k in w.fieldnames})
    write_rows(out/'paired_evidence.jsonl',pairs);write_rows(out/'streaming_questions.jsonl',streaming)
    write_rows(out/'streaming_boundary_tasks.jsonl',boundary_tasks)
    write_rows(out/'trajectory_graphs.jsonl',graph_metadata)
    write_rows(out/'private/legacy_input_links.jsonl',legacy_links);write_rows(out/'private/legacy_stage_a_links.jsonl',task_links)
    write_rows(out/'private/legacy_source_hypotheses.jsonl',source_hypotheses)
    write_json(out/'private/selection_audit.json',{'error_graphs':sorted(error_graphs),'matched_normal_graphs':sorted(matched_controls),
        'rule':'Prioritise all native error transitions and deterministic unused same-component normal controls. No model outcome filtering. No candidate deleted.',
        'not_a_matched_causal_comparison':True})
    write_json(out/'EXACT_DUPLICATES.json',dedup)
    # Reserve the four arm slots, without guessing misleading targets before visual gold.
    write_rows(out/'intervention_slots.jsonl',[{'input_id':i['input_id'],'exact_input_sha256':i['exact_input_sha256'],
       'clean':{'auxiliary_text':None},'neutral':None,'helpful':None,'misleading':None,
       'status':'blocked_pending_exact_input_gold_and_matched_text_review','rule_mutation_permitted':False} for i in inputs])
    write_json(out/'reference_registry.json',list(references.values()))
    write_json(out/'HUMAN_BLOCKERS.json',[
        {'id':'impact_existing_returns','action':'Collect and validate already-distributed returns; do not reassign.',
         'scope':'writing and definition decisions retain their original review type; neither is visual-answer gold',
         'blocks':'affected wording/definition release','new_assignment':False},
        {'id':'industreal_reference_gate','action':'A domain expert reviews 10 references and the state definition; the research lead decides requirement scope. The same qualified person may perform both roles.',
         'scope':'10 reference routes, state/transition definition, at-least-once requirement',
         'blocks':'IndustReal final reference routing, wording and blind content allocation','new_assignment':True},
        {'id':'visual_answers','action':'After definition decisions, select a versioned content-review sample and freeze reviewer allocation against the actual dispatch roster.',
         'scope':'exact Ego inputs; Front independently only for selected paired diagnostics',
         'blocks':'formal per-item gold and correctness-conditioned metrics',
         'note':'A sampled quality audit does not make every unreviewed answer human gold.'},
        {'id':'streaming_evidence','action':'Review prefix states and first-sufficient/stability boundaries only if streaming will be reported.',
         'scope':'79 IndustReal series; source landmarks are not visual boundaries','blocks':'streaming metrics, not static candidates'},
        {'id':'intervention_acceptance','action':'Construct natural neutral/helpful/misleading text after accepted visual answers and immutable reference scope, then validate the interventions.',
         'scope':'No target can be declared misleading solely from a source proposal; never alter authoritative rules.',
         'blocks':'final four-condition benchmark','automatic_construction_waits_for':'visual_answers'}])
    changed=[p for p,h in protected.items() if sha(ROOT/p)!=h]
    if changed:raise ValueError('Protected input changed: '+str(changed))
    write_json(out/'private/IMMUTABLE_INPUTS.json',protected)
    report={'version':VERSION,'status':'candidate_bank_not_gold','questions':len(questions),
        'questions_by_dataset':dict(collections.Counter(q['dataset'] for q in questions)),
        'industreal_families':dict(collections.Counter(q['family_id'] for q in questions if q['dataset']=='IndustReal')),
        'exact_inputs':len(inputs),'input_tracks':{k:len(v) for k,v in lanes.items()},'paired_evidence_records':len(pairs),
        'streaming_question_recipes':len(streaming),'boundary_tasks':len(boundary_tasks),
        'exact_duplicate_groups':len(dedup),'immediate_visual_gold':0,'protected_files_unchanged':len(protected),
        'immediate_full_blind_distribution_approved':False,'expert_reference_decisions':len(references),
        'impact_existing_definition_hold':sum(bool(q['construction_holds']) for q in questions if q['dataset']=='IMPACT'),
        'industreal_priority_counts':dict(collections.Counter(q['priority'] for q in questions if q['dataset']=='IndustReal'))}
    write_json(out/'BUILD_REPORT.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT);a=p.parse_args();build(a.output)
