"""Strict continuous interval outputs. No LLM repair or arbitrary IoU cutoff."""
import json
import math


def parse_temporal_output(text, *, termination_status='complete', max_sec=None):
    if termination_status!='complete':return {'normalized_status':'run_error','prediction':None}
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('Duplicate JSON key')
            out[k]=v
        return out
    try:
        if not isinstance(text,str):raise ValueError('Output must be a string')
        p=json.loads(text.strip(),object_pairs_hook=pairs)
        if not isinstance(p,dict):raise ValueError('Expected object')
        if p=={'status':'cannot_determine'}:return {'normalized_status':'valid','answer_type':'temporal_interval','prediction':p}
        if set(p)!={'status','start_sec','end_sec'} or p['status']!='localized':raise ValueError('Unknown keys or status')
        a,b=p['start_sec'],p['end_sec']
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in [a,b]):raise ValueError('Invalid numeric endpoints')
        if not 0<=a<b:raise ValueError('Invalid interval')
        if max_sec is not None and b>max_sec:raise ValueError('Interval exceeds supplied scope')
        return {'normalized_status':'valid','answer_type':'temporal_interval','prediction':p}
    except (ValueError,TypeError):return {'normalized_status':'invalid','answer_type':'temporal_interval','prediction':None}


def interval_metrics(prediction, gold):
    """A caller supplies independently validated reference seconds in SAME clock."""
    for pair in [prediction,gold]:
        if len(pair)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in pair) or not 0<=pair[0]<pair[1]:raise ValueError('Invalid interval')
    p0,p1=prediction;g0,g1=gold
    intersection=max(0,min(p1,g1)-max(p0,g0));union=(p1-p0)+(g1-g0)-intersection
    return {'temporal_IoU':intersection/union,'start_absolute_error_sec':abs(p0-g0),'end_absolute_error_sec':abs(p1-g1),'binary_accuracy_threshold':None}
