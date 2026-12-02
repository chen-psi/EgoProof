"""Training-free attention reallocation inside the HF attention call (docs/attn_mitigation_repro_plan_zh.md).

FHI (Lu et al., arXiv 2510.10285, eqs. 7-9) and AttnReal (Tu et al., arXiv 2503.08342, eqs. 4-6), plus an
AttnReal variant whose sink source is the Additional-note span. One wrapper replaces the global SDPA
function, as egoproof_trace.Capture does; every layer keeps SDPA's own output except where a method
changes it:

- FHI, every forward of every layer: S_v of each query head from the forward's last query row (eq. 7's
  single i*; averaging all rows is an ablation), heads labelled by layer bound and threshold (eq. 8), and a
  gain on that head's output before o_proj (eq. 9). A forward that runs past the prompt (a re-scored
  prefix) labels the prompt rows from the prompt's last row and each output row from its own row, which is
  what prefill followed by one decode step per output token computes.
- AttnReal, query rows at output positions (decode steps after the first token, or the same rows of a
  re-scored prefix): source keys with a_j > T/n are scaled by alpha, the removed mass is spread uniformly
  over the visual keys, and the row is recomputed as A'V. Prefill rows of the prompt are untouched.

Visual keys are the <|video_pad|> positions only; frame timestamps and vision markers count as text. Rows
are recomputed in FP32 from the query, key, value, scaling and mask the layer passed in (GQA keys repeated
per query head); a method left at its identity (gains 1, alpha 1) returns SDPA's output bit for bit.
Statistics stay on the GPU until ``end``, so no layer call waits for the device.
"""
from __future__ import annotations

METHODS = ('none', 'fhi', 'attnreal', 'attnreal_note')
FHI_KEYS = ('l_perc', 'l_reas', 'tau_perc', 'tau_reas', 'g_perc', 'g_reas')
ROW_CHUNK = 32


def validate(config):
    """Canonical intervention config; it keys request hashes, so defaults are written out."""
    method = config.get('method')
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if method == 'none':
        extra = set(config) - {'method'}
    elif method == 'fhi':
        missing = [k for k in FHI_KEYS if k not in config]
        if missing:
            raise ValueError(f'FHI config lacks {missing}')
        config = {'method': method, **{k: config[k] for k in FHI_KEYS},
                  'sv_rows': config.get('sv_rows', 'last')}
        if config['sv_rows'] not in ('last', 'all'):
            raise ValueError("sv_rows must be 'last' or 'all'")
        if not config['tau_reas'] < config['tau_perc']:
            raise ValueError('FHI needs tau_reas < tau_perc (eq. 8)')
        if min(config['g_perc'], config['g_reas']) <= 0:
            raise ValueError('FHI gains must be positive')
        extra = set()
    else:
        config = {'method': method, 'alpha': config.get('alpha'), 'T': config.get('T', 1.0)}
        if not (isinstance(config['alpha'], (int, float)) and 0 < config['alpha'] <= 1):
            raise ValueError('AttnReal alpha must be in (0, 1]')
        if not config['T'] > 0:
            raise ValueError('AttnReal T must be positive')
        extra = set()
    if extra:
        raise ValueError(f'Unknown config keys: {sorted(extra)}')
    return {'method': 'none'} if method == 'none' else config


class Reallocation:
    """Context manager owning the SDPA mapping; ``begin``/``end`` bracket one request."""

    def __init__(self, torch, config, layers, record_sv=False):
        self.torch = torch
        self.config = validate(config)
        self.method = self.config['method']
        self.layers = layers  # id(self_attn module) -> decoder layer index
        self.record_sv = record_sv
        self.state = None

    def __enter__(self):
        from transformers.modeling_utils import AttentionInterface
        self.interface = AttentionInterface
        self.original = AttentionInterface._global_mapping['sdpa']
        AttentionInterface._global_mapping['sdpa'] = self._wrapped
        return self

    def __exit__(self, *exc):
        self.interface._global_mapping['sdpa'] = self.original

    def begin(self, visual, note, output_start):
        """Positions of this request's visual and note tokens; output tokens start at ``output_start``."""
        if not visual:
            raise ValueError('Request has no visual tokens')
        self.state = dict(visual=list(visual), note=list(note), output_start=output_start, cache={},
                          visual_end=max(visual), forwards=0, sv_prefill={}, sv_decode={}, perc={}, reas={},
                          removed={}, rows={}, nonfinite=0)

    def end(self):
        """Per-request aggregates (layer -> mean over forwards or modified rows)."""
        s, self.state = self.state, None
        if int(s['nonfinite']):
            raise ValueError('Nonfinite recomputed attention')
        stats = {'forwards': s['forwards']}
        if self.method == 'fhi':
            for name, key in (('perc', 'perception_heads'), ('reas', 'reasoning_heads')):
                stats[key] = {str(k): round(float(v[0]) / v[1], 4) for k, v in sorted(s[name].items())}
        if self.method in ('attnreal', 'attnreal_note'):
            stats['modified_rows'] = sum(s['rows'].values())
            stats['removed_mass'] = {str(k): round(float(v) / s['rows'][k], 6) for k, v in sorted(s['removed'].items())
                                     if s['rows'][k]}
        if self.record_sv:
            stats['sv_prefill'] = {str(k): [round(x, 5) for x in v.tolist()] for k, v in sorted(s['sv_prefill'].items())}
            stats['sv_decode'] = {str(k): [round(x / v[1], 5) for x in v[0].tolist()]
                                  for k, v in sorted(s['sv_decode'].items())}
            stats['decode_steps'] = max((v[1] for v in s['sv_decode'].values()), default=0)
        return stats

    def _index(self, device, n):
        cache = self.state['cache']
        if device not in cache:
            t = self.torch
            cache[device] = (t.tensor(self.state['visual'], dtype=t.long, device=device),
                             t.tensor(self.state['note'], dtype=t.long, device=device))
        if self.state['visual_end'] >= n:
            raise ValueError('Visual positions exceed the key length')
        return cache[device]

    def _wrapped(self, module, query, key, value, attention_mask, *args, **kwargs):
        output = self.original(module, query, key, value, attention_mask, *args, **kwargs)
        layer = self.layers.get(id(module))
        if layer is None or self.state is None:
            return output
        c = self.config
        idle = (self.method == 'none' or (self.method == 'fhi' and c['l_perc'] < layer < c['l_reas'])
                or (self.method in ('attnreal', 'attnreal_note') and c['alpha'] == 1))
        if idle and not self.record_sv:
            if layer == min(self.layers.values()):
                self.state['forwards'] += 1
            return output
        out, weights = output
        if query.shape[0] != 1:
            raise ValueError('Reallocation expects one unpadded sequence')
        scaling = kwargs.get('scaling')
        scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
        if layer == min(self.layers.values()):
            self.state['forwards'] += 1
        rows = Rows(self.torch, query, key, value, attention_mask, scaling)
        visual, note = self._index(query.device, rows.n)
        if self.method == 'fhi' or self.record_sv:
            split = min(max(self.state['output_start'] - rows.offset, 1), rows.length)
            sv = self._sv(rows, visual, split)
            if self.record_sv:
                if rows.length > 1:
                    self.state['sv_prefill'][layer] = sv
                else:
                    total, steps = self.state['sv_decode'].get(layer, (0, 0))
                    self.state['sv_decode'][layer] = (total + sv, steps + 1)
            if self.method == 'fhi' and not (c['l_perc'] < layer < c['l_reas']):
                out = self._fhi(layer, out, sv, self._sv_own(rows, visual, split))
        elif self.method in ('attnreal', 'attnreal_note') and self.config['alpha'] < 1:
            self._attnreal(layer, out, rows, visual, note)
        if rows.checks:
            self.state['nonfinite'] = self.state['nonfinite'] + sum(rows.checks)
        return out, weights

    def _sv(self, rows, visual, end):
        """S_v per query head over rows before ``end``: the last of them, or their mean."""
        if self.method == 'fhi' and self.config['sv_rows'] == 'all' and end > 1:
            total = 0
            for chunk in rows.chunks(0):
                chunk = [i for i in chunk if i < end]
                if chunk:
                    total = total + rows.weights(chunk)[:, :, visual].sum(-1).sum(-1)
            return total / end
        return rows.weights([end - 1])[:, 0, visual].sum(-1)

    def _sv_own(self, rows, visual, start):
        """[H, R] S_v of each row from ``start`` on (output rows of a re-scored prefix), or None."""
        if start >= rows.length:
            return None
        return self.torch.cat([rows.weights(chunk)[:, :, visual].sum(-1) for chunk in rows.chunks(start)], dim=1)

    def _gains(self, layer, sv):
        """Eq. 8 labels of S_v [..., H] as gains; head counts per labelled step."""
        t, c = self.torch, self.config
        perc = (sv >= c['tau_perc']) & (layer <= c['l_perc'])
        reas = (sv <= c['tau_reas']) & (layer >= c['l_reas'])
        steps = sv.numel() // sv.shape[-1]
        for name, mask in (('perc', perc), ('reas', reas)):
            count, calls = self.state[name].get(layer, (0, 0))
            self.state[name][layer] = (count + mask.sum(), calls + steps)
        return t.where(perc, c['g_perc'], t.where(reas, c['g_reas'], 1.0)).to(t.float32)

    def _fhi(self, layer, out, sv, own):
        gain = self._gains(layer, sv).view(1, -1).expand(out.shape[1] - (0 if own is None else own.shape[1]), -1)
        if own is not None:
            gain = self.torch.cat([gain, self._gains(layer, own.T)], dim=0)
        # A unit gain round-trips exactly (bf16 -> fp32 -> bf16), so no device check is needed to skip it.
        return (out.float() * gain.view(1, out.shape[1], -1, 1)).to(out.dtype)

    def _attnreal(self, layer, out, rows, visual, note):
        t, c, s = self.torch, self.config, self.state
        if self.method == 'attnreal':
            first = s['output_start']
            source = t.arange(rows.n, device=rows.device) >= first
        else:
            if not len(note):
                return
            first = int(note[-1]) + 1
            source = t.zeros(rows.n, dtype=t.bool, device=rows.device)
            source[note] = True
        start = max(first - rows.offset, 0)
        if start >= rows.length:
            return
        removed_total, count = 0.0, 0
        for chunk in rows.chunks(start):
            weights, allowed = rows.weights(chunk, with_allowed=True)
            visible = allowed.sum(-1, keepdim=True).clamp(min=1)                  # [1|H, R, 1]
            sink = source.view(1, 1, -1) & allowed & (weights > c['T'] / visible)  # a_j > T * (1/n)
            removed = (weights * sink).sum(-1) * (1 - c['alpha'])                 # [H, R]
            weights = t.where(sink, weights * c['alpha'], weights)
            weights[:, :, visual] += (removed / len(visual)).unsqueeze(-1)
            values = rows.values()
            new = t.einsum('hrn,hnd->hrd', weights, values)
            out[0, chunk] = new.permute(1, 0, 2).to(out.dtype)
            removed_total = removed_total + removed.mean(0).sum(); count += len(chunk)
        s['removed'][layer] = s['removed'].get(layer, 0.0) + removed_total
        s['rows'][layer] = s['rows'].get(layer, 0) + count


class Rows:
    """FP32 attention rows of one layer call, recomputed from its own inputs."""

    def __init__(self, torch, query, key, value, mask, scaling):
        self.torch = torch; self.query = query; self.key = key; self.value = value
        self.mask = mask; self.scaling = scaling
        self.heads, self.length, self.n = query.shape[1], query.shape[2], key.shape[2]
        self.offset = self.n - self.length  # cached positions before this forward
        self.groups = self.heads // key.shape[1]
        self.device = query.device
        self._keys = self._values = None
        self.checks = []  # per-call nonfinite flags, read once per request

    def chunks(self, start):
        return [list(range(i, min(i + ROW_CHUNK, self.length))) for i in range(start, self.length, ROW_CHUNK)]

    def keys(self):
        if self._keys is None:
            self._keys = self.key[0].float().repeat_interleave(self.groups, dim=0)
        return self._keys

    def values(self):
        if self._values is None:
            self._values = self.value[0].float().repeat_interleave(self.groups, dim=0)
        return self._values

    def weights(self, rows, with_allowed=False):
        """[H, R, n] softmax rows; the layer's mask if given, else causal by absolute position."""
        t = self.torch
        index = t.tensor(rows, dtype=t.long, device=self.device)
        q = self.query[0][:, index].float()
        scores = t.einsum('hrd,hnd->hrn', q, self.keys()) * self.scaling
        if self.mask is not None:
            m = self.mask[0][:, index, :self.n]
            if m.dtype == t.bool:
                allowed = m
                scores = scores.masked_fill(~allowed, float('-inf'))
            else:
                allowed = t.isfinite(m) & (m > t.finfo(m.dtype).min / 2)
                scores = scores + m.float()
        else:
            positions = index + self.offset
            allowed = (t.arange(self.n, device=self.device).view(1, -1) <= positions.view(-1, 1)).unsqueeze(0)
            scores = scores.masked_fill(~allowed, float('-inf'))
        weights = t.softmax(scores, dim=-1)
        self.checks.append((~t.isfinite(weights)).sum())
        return (weights, allowed) if with_allowed else weights
