"""Per-family model adapters. Heavy imports (torch, transformers, vLLM) happen only inside methods.

Each adapter reproduces the vLLM input for its family and exposes the decoder pieces the callers
need, which stay family-independent. Families are listed in ``models.MODELS``.
"""
from __future__ import annotations

import importlib


def get_adapter(family):
    from ..models import MODELS
    if family not in {spec['family'] for spec in MODELS.values()}:
        raise ValueError(f'Unsupported diagnostic family: {family}')
    return importlib.import_module(f'{__name__}.{family}').Adapter()


def frame_runs(positions):
    """Split sorted visual positions into contiguous runs, one per frame for frame-separated layouts."""
    runs=[]
    for p in positions:
        if runs and p==runs[-1][-1]+1:
            runs[-1].append(p)
        else:
            runs.append([p])
    return runs


def mover(device):
    import torch
    def move(value):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value,tuple):
            return tuple(move(v) for v in value)
        return value
    def hook(module,args,kwargs):
        return tuple(move(a) for a in args),{k:move(v) for k,v in kwargs.items()}
    return hook


class BaseAdapter:
    family = None
    transformers_version = None
    model_type = None
    boundary_meaning = 'input_to_layer'

    def check_environment(self):
        import transformers
        if transformers.__version__!=self.transformers_version:
            raise ValueError(f'{self.family} adapter tested against transformers {self.transformers_version}; '
                             f'found {transformers.__version__}. Review interfaces before using another version')

    def check_model(self, model):
        """Read family settings from the loaded config; reject unsupported variants."""

    def lens_transform(self, logits):
        return logits

    def num_layers(self, model):
        return len(self.text_model(model).layers)

    def input_device(self, model):
        return self.text_model(model).embed_tokens.weight.device

    def environment(self):
        return {}

    def first_device_modules(self, model):
        raise NotImplementedError

    def place(self, model, devices):
        """Split decoder layers evenly across devices without accelerate.

        Vision and rotary modules stay on the first device; final norm and lm_head on the last. A tied
        embedding lives with lm_head. Every relocated module gets a pre-hook moving its inputs, so the
        arithmetic is unchanged. Hooks are registered before any observer.
        """
        text=self.text_model(model);head=self.lm_head(model);first,last=devices[0],devices[-1]
        tied=head.weight is text.embed_tokens.weight
        plan={}
        for name,module in self.first_device_modules(model).items():
            if tied and module is text.embed_tokens:
                continue
            module.to(first);module.register_forward_pre_hook(mover(first),with_kwargs=True)
            plan[name]=str(first)
        count=len(text.layers)
        for i,layer in enumerate(text.layers):
            device=devices[i*len(devices)//count]
            layer.to(device);layer.register_forward_pre_hook(mover(device),with_kwargs=True)
            plan[f'layers.{i}']=str(device)
        tail=[('norm',text.norm),('lm_head',head)]+([('embed_tokens',text.embed_tokens)] if tied else [])
        for name,module in tail:
            module.to(last);module.register_forward_pre_hook(mover(last),with_kwargs=True)
            plan[name]=str(last)
        stray=[n for n,t in list(model.named_parameters())+list(model.named_buffers()) if t.device not in devices]
        if stray:
            raise ValueError(f'Parameters left off the target devices: {stray[:5]}')
        return model,plan
