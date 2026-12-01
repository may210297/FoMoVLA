import json
from pathlib import Path
import torch
from .qwenvl_llavajson.conversations import messages


class ConversationBatch:
    def __init__(self, cfg, processor):
        self.image_root, self.processor = cfg.image_root, processor
        self.records = json.loads(Path(cfg.annotation_path).read_text(encoding='utf-8'))

    def collate(self, records):
        conversations = [messages(record, self.image_root) for record in records]
        batch = self.processor.apply_chat_template(conversations, tokenize=True, padding=True, return_tensors='pt', return_dict=True)
        labels = torch.full_like(batch.input_ids, -100)
        for index, conversation in enumerate(conversations):
            context = self.processor.apply_chat_template(conversation[:-1], tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True)
            start = int((batch.attention_mask[index] == 0).sum()) + context.input_ids.size(1)
            if start >= labels.size(1):
                raise ValueError('Empty assistant supervision')
            labels[index, start:] = batch.input_ids[index, start:]
        batch['labels'] = labels
        return batch
