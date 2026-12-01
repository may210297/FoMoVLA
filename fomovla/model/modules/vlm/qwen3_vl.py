import torch
from torch import nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def _build_foresight_attention_mask(input_ids, attention_mask, token_id, num_tokens, dtype):
    valid = attention_mask.bool()
    if valid.shape != input_ids.shape:
        raise ValueError('Expected one padding flag per input token')
    block = input_ids.eq(token_id) & valid
    if not (block.sum(1) == num_tokens).all():
        raise ValueError('Expected one contiguous foresight block per example')
    index = torch.arange(input_ids.size(1), device=input_ids.device)
    extent = torch.where(block, index, -1).amax(1) - torch.where(block, index, input_ids.size(1)).amin(1) + 1
    if not (extent == num_tokens).all():
        raise ValueError('Noncontiguous foresight block')
    allow = (index[:, None] >= index) | (block[:, :, None] & block[:, None, :])
    allow = allow & valid[:, None, :] & valid[:, :, None]
    return torch.zeros_like(allow, dtype=dtype).masked_fill_(~allow, torch.finfo(dtype).min).unsqueeze(1)


class Qwen3VLInterface(nn.Module):
    def __init__(self, config):
        super().__init__()
        settings = config.framework.qwenvl
        if settings.attn_implementation != 'sdpa' or not config.datasets.vla_data.text_first:
            raise ValueError('FoMoVLA requires SDPA and text-first packing')
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(settings.base_vlm, attn_implementation='sdpa', dtype=torch.bfloat16)
        self.processor = AutoProcessor.from_pretrained(settings.base_vlm)
        self.processor.tokenizer.padding_side = 'left'
        self.settings = config

    def build_qwenvl_inputs(self, images, instructions, suffixes):
        processor = self.processor.image_processor
        grid = self.settings.framework.point_tracking.grid_size
        side = grid * 28
        messages = []
        template = self.settings.datasets.vla_data.get('CoT_prompt', '{instruction}')
        for views, instruction, suffix in zip(images, instructions, suffixes, strict=True):
            content = [{'type': 'text', 'text': template.replace('{instruction}', instruction)}]
            content.extend({'type': 'image', 'image': view.resize((side, side))} for view in views)
            content.append({'type': 'text', 'text': suffix})
            messages.append([{'role': 'user', 'content': content}])
        inputs = self.processor.apply_chat_template(messages, tokenize=True, padding=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(self.model.device)
        expected = inputs.image_grid_thw.new_tensor([1, grid * processor.merge_size, grid * processor.merge_size])
        if not inputs.image_grid_thw.eq(expected).all():
            raise ValueError('Expected an 8 by 8 merged grid for each camera view')
        return inputs

    def _build_foresight_attention_mask(self, input_ids, attention_mask):
        return _build_foresight_attention_mask(input_ids, attention_mask, self.foresight_token_id, self.settings.framework.foresight.num_tokens, self.model.dtype)

    def forward(self, input_ids, attention_mask, **kwargs):
        mask = self._build_foresight_attention_mask(input_ids, attention_mask)
        return self.model.model(input_ids=input_ids, attention_mask=mask, use_cache=False, output_hidden_states=True, **kwargs)
