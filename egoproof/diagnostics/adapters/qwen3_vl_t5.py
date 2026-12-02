"""Qwen3-VL (dense, e.g. 32B-Thinking) on transformers 5.17, the vLLM 0.31 runtime.

The original ``qwen3_vl`` adapter stays pinned to 4.57.6 for the first diagnostic round. Every decoder
layer is softmax attention; DeepStack adds ViT features to the visual positions after layers 0-2. Inputs
are encoded with the same HF processor vLLM 0.31 calls, from the frames its input probe recorded.
"""
from __future__ import annotations

from .qwen3_5 import Adapter as Qwen35Adapter


class Adapter(Qwen35Adapter):
    family = 'qwen3_vl_t5'
    transformers_version = '5.17.0'
    model_type = 'qwen3_vl'
    boundary_meaning = 'input_to_layer_after_previous_deepstack'

    def load(self, path, backend, device=None):
        """Weights go straight to ``device`` (no host copy: 66 GB exceeds small interactive allocations)."""
        import torch
        from transformers import Qwen3VLForConditionalGeneration
        kwargs={'device_map':{'':device}} if device is not None else {}
        model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                                               attn_implementation=backend,**kwargs)
        return model,self.load_processor(path)

    def check_model(self, model):
        if model.config.model_type!=self.model_type:
            raise ValueError(f'Expected {self.model_type}, found {model.config.model_type}')

    def full_layers(self, model):
        return list(range(self.num_layers(model)))

    def deepstack_layers(self, model):
        """Decoder layers whose output receives DeepStack visual features."""
        return list(range(len(model.config.vision_config.deepstack_visual_indexes)))
