"""Self-Refine (Madaan et al., 2023) on video, as run on Qwen3.6-27B for the main table.

One request takes three model calls, each with the video:

    first = cot(call, user_text, options, maximum)
    result = self_refine_one(call, user_text, first, options, maximum)

``user_text`` is the text of the benchmark request, ``options`` the option ids of a
multiple-choice question or None for temporal localization, and ``maximum`` the clip length
in seconds. ``call(stage, instruction, payload, schema, max_tokens, sampling)`` sends
``render(...)`` of its arguments together with the video, constrains the output to
``schema``, and returns the parsed JSON object, or None when the output is not valid.

Every definition below is copied from the code that produced the saved answers. The one
change is in ``render``: the line that imported ``field_order_hint`` from its own module
is removed, because the function is defined in this file. The runner that batched the
calls on the cluster is not included. See docs/baselines/self_refine.md.
"""
import copy
import json
import math



# --- JSON schema helpers (contrastive_evidence.py)


def obj(fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


# --- Temporal-localization answer (temporal_evidence_v2.py)


def interval_schema():
    return dict(anyOf=[obj(dict(status=dict(type='string', const='localized'),
                               start_sec=dict(type='number'), end_sec=dict(type='number'))),
                       obj(dict(status=dict(type='string', const='cannot_determine')))])


def validate_interval(value, maximum):
    if not isinstance(value, dict):
        raise ValueError('No complete structured temporal output')
    if value == dict(status='cannot_determine'):
        return copy.deepcopy(value)
    if set(value) != {'status', 'start_sec', 'end_sec'} or value['status'] != 'localized':
        raise ValueError('Unexpected interval output keys/status')
    a, b = value['start_sec'], value['end_sec']
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in (a,b)):
        raise ValueError('Endpoints must be finite numbers')
    if not 0 <= a < b <= maximum:
        raise ValueError('Invalid or out-of-clip interval; never silently clamp')
    return copy.deepcopy(value)


# --- Initial answer and one refinement (published_video_baselines_v1.py)


GREEDY=dict(temperature=0.,seed=0,top_p=1.,repetition_penalty=1.)


def answer_schema(options):
    return obj(dict(option_id=dict(type='string',enum=list(options)))) if options else interval_schema()


def checked(value,options,maximum):
    if options:
        if not isinstance(value,dict) or set(value)!={'option_id'} or value['option_id'] not in options:raise ValueError('Invalid displayed option')
        return copy.deepcopy(value)
    return validate_interval(value,maximum)


def output(value,options,maximum):
    try:return dict(prediction=checked(value,options,maximum),output_error=None)
    except (KeyError,TypeError,ValueError) as error:return dict(prediction=None,output_error=str(error))


def cot(call,original,options,maximum,seed=0,temperature=0.):
    schema=obj(dict(reasoning=dict(type='string'),answer=answer_schema(options)))
    raw=call('zero_shot_cot' if temperature==0 else 'cot_sample_'+str(seed),
        original+'\nFor this run override only the output format: reason step by step, then give the final answer in the answer field. Return reasoning and answer as JSON.',
        {},schema,768,dict(temperature=temperature,seed=seed,top_p=1.,repetition_penalty=1.))
    return dict(**output(raw.get('answer') if isinstance(raw,dict) else None,options,maximum),trace=raw)


def self_refine_one(call,original,initial,options,maximum):
    feedback=call('self_refine_feedback',
        'Review the proposed response to the original video task. Identify specific mistakes or omissions and explain how to fix them. If it is correct, say so. Return concise actionable feedback as JSON.\nOriginal input:\n'+original,
        dict(current_response=initial['trace']),obj(dict(feedback=dict(type='string'))),512,GREEDY)
    refined=call('self_refine_update',
        'Improve the previous response using the feedback and the same video. Return reasoning and the final answer as JSON.\nOriginal input:\n'+original,
        dict(previous_response=initial['trace'],feedback=feedback),
        obj(dict(reasoning=dict(type='string'),answer=answer_schema(options))),768,GREEDY)
    return dict(**output(refined.get('answer') if isinstance(refined,dict) else None,options,maximum),
        feedback=feedback,trace=refined,iterations=1,
        adaptation='Video supplied in generation, feedback and refinement; same model; no ERSC-specific guidance')


# --- Text of one call (published_native_calls_v2.py)


def field_order_hint(schema):
    """Preserve every previously valid object prompt byte; support JSON unions."""
    if isinstance(schema.get('properties'), dict):
        return '\nReturn JSON fields in this order: ' + ', '.join(schema['properties'])
    variants = schema.get('anyOf')
    if (not isinstance(variants, list) or not variants or
            any(not isinstance(v, dict) or not isinstance(v.get('properties'), dict) for v in variants)):
        raise ValueError('Expected object schema or explicit object alternatives')
    return ('\nReturn exactly one JSON alternative, with fields in its declared order: ' +
            ' OR '.join('[' + ', '.join(v['properties']) + ']' for v in variants))


def render(spec):
    return (spec['instruction'] + ('\nInput JSON:\n'+json.dumps(spec['payload'], ensure_ascii=True)
                                  if spec['payload'] else '') + field_order_hint(spec['schema']))
