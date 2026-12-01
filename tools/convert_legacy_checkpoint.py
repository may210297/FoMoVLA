"""Migrate canonical FoMoVLA research runs without changing tensor values."""
import argparse
from pathlib import Path
import shutil

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file


NAMES = {'QwenGR00T_ImgNext_CoTracker': 'FoMoVLAGR00T', 'QwenPI_v3_ImgNext_CoTracker': 'FoMoVLAPI', 'QwenOFT_ImgNext_CoTracker': 'FoMoVLAOFT'}
PREFIXES = {'img_next_decoder': 'foresight_decoder', 'goal_cross_attn': 'fcca'}
DATA_KEYS = {'include_image_next': 'include_foresight_image', 'image_next_offset': 'foresight_frame_offset', 'include_cotracker_frames': 'include_tracking_frames', 'cotracker_frame_count': 'tracking_frame_count'}


def convert_state_dict(state):
    result = {}
    for key, tensor in state.items():
        prefix, dot, name = key.partition('.')
        if prefix not in {*PREFIXES, 'qwen_vl_interface', 'track_projector', 'visibility_head', 'project_layers', 'action_model'} or not dot or not isinstance(tensor, torch.Tensor):
            raise ValueError(f'Unsupported checkpoint entry: {key}')
        target = PREFIXES.get(prefix, prefix) + dot + name
        if target in result:
            raise ValueError(f'Duplicate key: {target}')
        result[target] = tensor
    return result


def convert_config(config):
    cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    fw = cfg.framework
    fw.name = NAMES[fw.name]
    future, track = fw.pop('img_next'), fw.pop('cotracker_align')
    if track.sub_grid_size != 1 or future.get('predict_residual', False) or future.loss_type != 'cosine' or not all((future.enable, future.use_teacher, future.decoder_enable, track.enable, track.goal_cross_attn_enable)):
        raise ValueError('Only canonical cosine/EMA/FCCA runs with one point per patch can be converted losslessly')
    required = {'grid_size': 8, 'normalize_tracks': True, 'smooth_loss_enable': True, 'smooth_loss_order': 2, 'smooth_loss_use_gt_visibility': True}
    if any(track[key] != value for key, value in required.items()) or future.get('feature_source', 'img_next') != 'img_next' or track.get('cotracker_feature_source', 'image') != 'image':
        raise ValueError('Unsupported tracking or foresight variant; weights cannot be converted losslessly')
    fw.pop('strict_aux_losses', None)
    fw.foresight = {key: future[key] for key in ('num_tokens', 'decoder_dim', 'decoder_num_heads', 'decoder_num_blocks', 'decoder_num_output', 'loss_weight')}
    fw.foresight.update({'token': '<Foresight>', 'target_image_size': future.res, 'ema_momentum': future.teacher_momentum})
    fw.point_tracking = {key: track[key] for key in ('cotracker_checkpoint', 'cotracker_src_path', 'grid_size', 'window_len', 'normalize_tracks', 'smooth_loss_weight')}
    fw.point_tracking.update({'align_layer': track.vla_layers_align, 'loss_weight': track.align_loss_coeff})
    fw.fcca = {'num_heads': track.goal_cross_attn_num_heads, 'num_layers': track.goal_cross_attn_num_layers}
    data = cfg.datasets.vla_data
    for old, new in DATA_KEYS.items():
        if old in data:
            data[new] = data.pop(old)
    rates = cfg.trainer.learning_rate
    for old, new in PREFIXES.items():
        if old in rates:
            rates[new] = rates.pop(old)
    for key in ('config_yaml', 'output_dir', 'wandb_project', 'wandb_entity', 'version_id'):
        cfg.pop(key, None)
    cfg.run_id = fw.name.lower() + '_' + data.data_mix
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input_dir', type=Path)
    group.add_argument('--input_ckpt', type=Path)
    parser.add_argument('--input_config', type=Path)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    if args.input_dir:
        if args.input_config:
            parser.error('--input_config requires --input_ckpt')
        root = args.input_dir
        candidates = [p for p in root.rglob('*') if p.suffix in {'.pt', '.pth', '.safetensors'}]
        if len(candidates) != 1:
            parser.error(f'Expected one checkpoint, found {len(candidates)}. Select one with --input_ckpt and --input_config')
        checkpoint = candidates[0]
        config = root / ('config.full.yaml' if (root / 'config.full.yaml').is_file() else 'config.yaml')
    else:
        if not args.input_config:
            parser.error('--input_ckpt requires --input_config')
        checkpoint, config, root = args.input_ckpt, args.input_config, args.input_config.parent
    cfg = OmegaConf.load(config)
    if args.input_dir and config.name == 'config.full.yaml' and (root / 'config.yaml').is_file():
        cfg = OmegaConf.merge(OmegaConf.load(root / 'config.yaml'), cfg)
    converted = convert_config(cfg)
    state = convert_state_dict(load_file(str(checkpoint)) if checkpoint.suffix == '.safetensors' else torch.load(checkpoint, map_location='cpu', weights_only=True))
    dest = args.output_dir
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {dest}')
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(state, dest / 'model.pt')
    for name in ('config.yaml', 'config.full.yaml'):
        OmegaConf.save(converted, dest / name)
    if (root / 'dataset_statistics.json').is_file():
        shutil.copyfile(root / 'dataset_statistics.json', dest / 'dataset_statistics.json')


if __name__ == '__main__':
    main()
