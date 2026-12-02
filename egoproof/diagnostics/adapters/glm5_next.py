"""GLM-5.3-Flash (glm5_next) for EgoProof traces (transformers 5.17).

Every fourth layer is MLA with DeepSeek sparse attention: an indexer picks top-k keys per query and the
layer turns them into a boolean SDPA mask, so the captured row is the attention actually applied. The
other layers are KDA linear attention. The residual stream has hc_mult parallel streams; the final
head averages them before the norm, and the lens does the same at every boundary.

vLLM serves this checkpoint with its own processor port (vllm/transformers_utils/processors/glm5next),
whose pixel budget differs from transformers' Glm5NextProcessor (a 3 s clip: 29512 vs 43384 tokens).
Inputs therefore come from vLLM's multimodal processor, run on CPU; the HF model consumes its
pixel_values_videos and video_grid_thw.
"""
from __future__ import annotations

from . import BaseAdapter


class Adapter(BaseAdapter):
    family = 'glm5_next'
    transformers_version = '5.17.0'
    model_type = 'glm5_next'

    max_model_len = 32768  # cluster/config/models.sh glm-5.3-flash

    def load_processor(self, path):
        from transformers import AutoProcessor
        self.path=path; self.vllm_processor=None
        return AutoProcessor.from_pretrained(path,local_files_only=True)

    def encode(self, processor, rendered, videos, metadata):
        import torch
        if self.vllm_processor is None:
            from vllm.config import ModelConfig
            from vllm.multimodal import MULTIMODAL_REGISTRY
            config=ModelConfig(model=self.path,tokenizer=self.path,max_model_len=self.max_model_len,dtype='bfloat16')
            self.vllm_processor=MULTIMODAL_REGISTRY.create_processor(config)
        vp=self.vllm_processor
        prompt=processor.tokenizer.encode(rendered,add_special_tokens=False)
        items=vp.info.parse_mm_data({'video':[(v,{**m,'video_backend':'opencv','do_sample_frames':False}) for v,m in zip(videos,metadata)]})
        out=vp(prompt,items)
        ids=out['prompt_token_ids']
        return {'input_ids':torch.tensor([ids]),'attention_mask':torch.ones(1,len(ids),dtype=torch.long),**out['mm_kwargs'].get_data()}

    def load(self, path, backend):
        import torch
        from transformers import Glm5NextForConditionalGeneration
        model=Glm5NextForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation=backend)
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
        return [i for i,t in enumerate(model.config.text_config.layer_types) if t=='deepseek_sparse_attention']

    def first_device_modules(self, model):
        text=self.text_model(model)
        return {'visual':model.model.visual,'embed_tokens':text.embed_tokens}

    def video_token_id(self, processor):
        # Each frame is written as <|begin_of_image|><|image|>*n<|end_of_image|>t seconds.
        return processor.image_token_id

    def lens_hidden(self, hidden):
        return hidden[:,-1].mean(dim=1)

    def tokenizer(self, processor):
        return processor.tokenizer
