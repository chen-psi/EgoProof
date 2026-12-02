"""Qwen3.5/3.6 hybrid decoder for EgoProof traces (transformers 5.17).

Every fourth layer is softmax full attention; the rest are Gated DeltaNet linear attention, which has no
attention matrix. Only the full layers are observed; the logit lens covers every layer.
"""
from __future__ import annotations

from . import BaseAdapter


class Adapter(BaseAdapter):
    family = 'qwen3_5'
    transformers_version = '5.17.0'
    model_type = 'qwen3_5'

    def load_processor(self, path):
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(path,local_files_only=True)

    def load(self, path, backend):
        import torch
        from transformers import Qwen3_5ForConditionalGeneration
        model=Qwen3_5ForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation=backend)
        return model,self.load_processor(path)

    def text_model(self, model):
        return model.model.language_model

    def lm_head(self, model):
        return model.lm_head

    def model_type_of(self, model):
        return model.config.model_type

    def num_layers(self, model):
        return model.config.text_config.num_hidden_layers

    def full_layers(self, model):
        return [i for i,t in enumerate(model.config.text_config.layer_types) if t=='full_attention']

    def first_device_modules(self, model):
        text=self.text_model(model)
        return {'visual':model.model.visual,'embed_tokens':text.embed_tokens,'rotary_emb':text.rotary_emb}

    def encode(self, processor, rendered, videos, metadata):
        """vLLM 0.31 passes the loaded frames and metadata to this same HF processor, so tokens and pixels match."""
        import torch
        videos=[torch.from_numpy(v).permute(0,3,1,2) for v in videos]
        return dict(processor(text=[rendered],videos=videos,video_metadata=metadata,do_sample_frames=False,
                              add_special_tokens=False,return_tensors='pt'))

    def encode_images(self, processor, rendered, images, max_pixels):
        """Timestamped-image input; vLLM passes max_pixels to this same processor."""
        return dict(processor(text=[rendered],images=images,max_pixels=max_pixels,add_special_tokens=False,return_tensors='pt'))

    def video_token_id(self, processor):
        return processor.tokenizer.convert_tokens_to_ids(processor.video_token)

    def lens_hidden(self, hidden):
        return hidden[:,-1,:]

    def tokenizer(self, processor):
        return processor.tokenizer
