import argparse
from pathlib import Path
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare a Qwen backbone with the FoMoVLA query token')
    parser.add_argument('source'); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(args.source)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.source, dtype=torch.bfloat16)
    tokenizer = processor.tokenizer
    tokenizer.add_special_tokens({'additional_special_tokens': ['<Foresight>']}, replace_additional_special_tokens=False)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    with torch.no_grad():
        weights = model.get_input_embeddings().weight
        weights[tokenizer.get_vocab()['<Foresight>']].copy_(weights[tokenizer.get_vocab()['<<']])
    model.save_pretrained(args.output); processor.save_pretrained(args.output)
