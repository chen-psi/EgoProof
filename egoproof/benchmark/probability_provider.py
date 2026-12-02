"""Unconstrained, one-token scoring against the serving tokenizer (vLLM)."""
from __future__ import annotations

import json
import math
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .common import canonical_hash


def _http(provider, path, payload=None):
    base = provider.base_url.removesuffix('/v1')
    request = Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json',
                 'Authorization': f'Bearer {provider.api_key}'},
    )
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:4000]
        raise RuntimeError(f'Probability endpoint {path}: HTTP {exc.code}: {detail}') from exc


def _tokenize(provider, messages, media):
    payload = dict(model=provider.model, messages=messages,
                   continue_final_message=True, add_generation_prompt=False,
                   add_special_tokens=False)
    if media:
        payload['media_io_kwargs'] = media
    tokens = _http(provider, '/tokenize', payload).get('tokens')
    if not tokens or not all(isinstance(t, int) for t in tokens):
        raise ValueError('Serving tokenizer did not return token IDs')
    return tokens


def _completion(provider, messages, media, top, expected_tokens):
    extra = dict(continue_final_message=True, add_generation_prompt=False,
                 add_special_tokens=False, return_token_ids=True,
                 return_tokens_as_token_ids=True, top_k=-1, min_p=0.0,
                 repetition_penalty=1.0)
    if media:
        extra['media_io_kwargs'] = media
    response = provider.client.chat.completions.create(
        model=provider.model, messages=messages, temperature=1.0,
        max_tokens=1, top_p=1.0, presence_penalty=0.0, frequency_penalty=0.0,
        logprobs=True, top_logprobs=top, seed=0, extra_body=extra,
    )
    if getattr(response, 'prompt_token_ids', None) != expected_tokens:
        raise ValueError('Scoring prompt token IDs differ from serving tokenizer')
    choice = response.choices[0]
    if not getattr(choice, 'token_ids', None) or len(choice.token_ids) != 1:
        raise ValueError('Scoring did not return exactly one generated token ID')
    content = getattr(getattr(choice, 'logprobs', None), 'content', None)
    if not content or len(content) != 1:
        raise ValueError('Scoring did not return exactly one token distribution')
    values = {}
    for item in content[0].top_logprobs:
        if not item.token.startswith('token_id:'):
            raise ValueError('Server must return logprobs as token IDs')
        token = int(item.token.split(':', 1)[1])
        value = float(item.logprob)
        if token in values or not math.isfinite(value) or value > 1e-6:
            raise ValueError('Invalid or duplicate token logprob')
        values[token] = value
    if top == -1 and (not values or not math.isclose(
        math.fsum(math.exp(v) for v in values.values()), 1.0, abs_tol=2e-4
    )):
        raise ValueError('Full vocabulary logprobs are missing or not normalized')
    return values


def score_prefix(provider, messages, kwargs, prefix, labels):
    media = kwargs.get('media_io_kwargs')
    messages = [*messages, {'role': 'assistant', 'content': prefix}]
    tokens = _tokenize(provider, messages, media)
    label_ids = {}
    for label in labels:
        variant = [*messages[:-1], {'role': 'assistant', 'content': prefix + label}]
        candidate = _tokenize(provider, variant, media)
        if len(candidate) != len(tokens) + 1 or candidate[:-1] != tokens:
            raise ValueError(f'Label {label!r} is not one token after the exact prefix')
        label_ids[label] = candidate[-1]
    if len(set(label_ids.values())) != len(labels):
        raise ValueError('Answer labels do not have distinct token IDs')
    scores = _completion(provider, messages, media, 20, tokens)
    used_full = not set(label_ids.values()).issubset(scores)
    if used_full:
        scores = _completion(provider, messages, media, -1, tokens)
    if not set(label_ids.values()).issubset(scores):
        raise ValueError('Full vocabulary response is missing answer labels')
    if any(scores[token] <= -9999 for token in label_ids.values()):
        raise ValueError('Server clipped an answer logprob; exact probability unavailable')
    return dict(option_logprobs={k: scores[v] for k, v in label_ids.items()},
                option_token_ids=label_ids, scoring_prompt_hash=canonical_hash(tokens),
                used_full_vocabulary=used_full)


def _server_info(provider, attempts=3, delay=5.0):
    # vLLM's collect_env decodes command output strictly and caches only success:
    # a first call can fail on a stray non-UTF-8 byte, the next succeed (job 102362).
    for attempt in range(1, attempts + 1):
        try:
            return _http(provider, '/server_info?config_format=json')
        except RuntimeError:
            if attempt == attempts:
                raise
            time.sleep(delay)


def preflight(provider):
    """Fail closed if server mode or continuation semantics cannot be verified."""
    info = _server_info(provider)
    config = info.get('vllm_config')
    if not isinstance(config, dict):
        raise ValueError('Server must expose /server_info?config_format=json')
    model = config.get('model_config', {})
    if model.get('logprobs_mode') != 'raw_logprobs':
        raise ValueError('Start vLLM with --logprobs-mode raw_logprobs')
    if model.get('max_logprobs') != -1:
        raise ValueError('Start vLLM with --max-logprobs -1 for complete-label fallback')
    if not model.get('tokenizer') or not model.get('model'):
        raise ValueError('Server model/tokenizer identity is missing')
    version = _http(provider, '/version').get('version')
    probe = [{'role': 'user', 'content': 'Choose A or B.'},
             {'role': 'assistant', 'content': '{"option_id":"'}]
    tokens = _tokenize(provider, probe, None)
    # Exercise full-vocabulary and token-ID support before dispatching any work.
    scores = _completion(provider, probe, None, -1, tokens)
    score_prefix(provider, probe[:-1], {}, probe[-1]['content'], ['A', 'B'])
    return dict(
        model=provider.model, base_url=provider.base_url,
        model_path=model['model'], tokenizer=model['tokenizer'],
        revision=model.get('revision'), tokenizer_revision=model.get('tokenizer_revision'),
        model_config_hash=canonical_hash(model),
        tokenizer_template_probe_hash=canonical_hash(tokens),
        vocabulary_entries=len(scores), vllm_version=version,
        logprobs_mode='raw_logprobs', historical_weights_match='unverified',
    )
