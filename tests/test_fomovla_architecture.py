import importlib
from pathlib import Path
import py_compile
import re
import subprocess
import sys

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from fomovla.model.framework import BasePolicyFramework, build_framework
from fomovla.model.framework.spatiotemporal_mixin import AUXILIARY_PREFIXES, trajectory_smoothness
from fomovla.model.modules.foresight_motion import ForesightMAEDecoder, FutureConditionedCrossAttention, PointTrackProjector, PointVisibilityHead
from fomovla.model.modules.vlm.qwen3_vl import Qwen3VLInterface, _build_foresight_attention_mask
from fomovla.model.tools import FRAMEWORK_REGISTRY
from tools.convert_legacy_checkpoint import convert_state_dict

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / 'configs').glob('*/fomovla*.yaml'))


def test_heads_and_identity():
    queries, vision = torch.randn(2, 16, 256), torch.randn(2, 64, 256)
    decoder = ForesightMAEDecoder(256, 128)
    assert decoder(queries).shape == (2, 64, 256)
    assert not decoder.pos_embed.requires_grad
    fcca = FutureConditionedCrossAttention(256)
    assert torch.equal(fcca(vision, queries), vision)
    assert torch.count_nonzero(fcca.layers[0]['cross_attn'].out_proj.weight) == 0
    assert PointTrackProjector(256)(vision).shape == (2, 64, 9, 2)
    assert PointVisibilityHead(256)(vision).shape == (2, 64, 9)


def test_smoothness():
    linear = torch.arange(9.).reshape(1, 1, 9, 1).expand(2, 64, -1, 2)
    visibility = torch.ones_like(linear[..., 0])
    assert trajectory_smoothness(linear, visibility) == 0
    assert trajectory_smoothness(linear.square(), visibility) == 4
    shifted = linear.clone(); shifted[:, :, -1] += 10
    visibility[:, :, -1] = 0.5
    assert trajectory_smoothness(shifted, visibility) == 0


def test_mask():
    ids = torch.tensor([[0, 2, 3] + [5] * 16 + [6, 6], [1, 2, 3] + [5] * 16 + [6, 6]])
    mask = _build_foresight_attention_mask(ids, ids.ne(0), 5, 16, torch.float32)
    assert mask.shape == (2, 1, 21, 21)
    for batch in range(2):
        for row in range(21):
            for col in range(21):
                expected = (col <= row or (3 <= row < 19 and 3 <= col < 19)) and ids[batch, row] != 0 and ids[batch, col] != 0
                assert (mask[batch, 0, row, col] == 0) == expected
    ids[:, 4], ids[:, -1] = 6, 5
    with pytest.raises(ValueError):
        _build_foresight_attention_mask(ids, ids.ne(0), 5, 16, torch.float32)


def test_configs_and_registry():
    assert len(CONFIGS) == 4
    assert set(FRAMEWORK_REGISTRY) == {'FoMoVLAGR00T', 'FoMoVLAPI', 'FoMoVLAOFT'}
    for path in CONFIGS:
        cfg = OmegaConf.load(path); fw = cfg.framework
        assert fw.name in FRAMEWORK_REGISTRY
        assert (fw.foresight.num_tokens, fw.foresight.decoder_num_output, fw.foresight.loss_weight) == (16, 64, 0.1)
        assert (fw.point_tracking.grid_size, fw.point_tracking.loss_weight, fw.point_tracking.smooth_loss_weight, fw.fcca.num_heads) == (8, 0.3, 0.1, 8)
        assert cfg.datasets.vla_data.tracking_frame_count == fw.action_model.action_horizon + 1


class TokenizerFixture:
    def __init__(self):
        self.vocab = {'<<': 4, '🔍': 8}

    def add_special_tokens(self, tokens, **kwargs):
        self.vocab[tokens['additional_special_tokens'][0]] = 9

    def get_vocab(self):
        return self.vocab

    def __len__(self):
        return 32

    def __call__(self, text, **kwargs):
        return {'input_ids': [self.vocab[text]]}


@pytest.fixture
def tiny(monkeypatch):
    from types import SimpleNamespace
    def init(interface, config):
        nn.Module.__init__(interface)
        backbone = Qwen3VLConfig(text_config=dict(vocab_size=32, hidden_size=32, head_dim=16, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, rope_scaling={'rope_type': 'default', 'mrope_section': [2, 3, 3]}), vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=32, num_position_embeddings=256, deepstack_visual_indexes=[]), image_token_id=10, video_token_id=11, vision_start_token_id=12)
        interface.model = Qwen3VLForConditionalGeneration(backbone)
        interface.processor = SimpleNamespace(tokenizer=TokenizerFixture())
        interface.settings = config
    monkeypatch.setattr(Qwen3VLInterface, '__init__', init)
    def config(kind):
        cfg = OmegaConf.load(ROOT / f'configs/libero/fomovla_qwen3vl4b_{kind}.yaml')
        cfg.framework.foresight.decoder_dim = 32
        cfg.framework.foresight.decoder_num_heads = 4
        cfg.framework.foresight.decoder_num_blocks = 1
        if kind == 'pi':
            cfg.framework.action_model.diffusion_model_cfg.action_dit_hidden_dim = 32
            cfg.framework.action_model.diffusion_model_cfg.attention_head_dim = 16
        if kind == 'gr00t':
            cfg.framework.action_model.diffusion_model_cfg.num_layers = 1
            cfg.framework.action_model.diffusion_model_cfg.output_dim = 32
            cfg.framework.action_model.hidden_size = 32
        return cfg
    return config


@pytest.mark.parametrize('kind', ['gr00t', 'pi', 'oft'])
def test_policy_roundtrip(tiny, tmp_path, kind):
    cfg = tiny(kind); train = build_framework(cfg); state = train.state_dict()
    legacy = {key.replace('foresight_decoder.', 'img_next_decoder.').replace('fcca.', 'goal_cross_attn.'): value for key, value in state.items()}
    restored = convert_state_dict(legacy)
    assert restored.keys() == state.keys()
    assert all(torch.equal(value, restored[key]) for key, value in state.items())
    assert train.load_state_dict(restored, strict=True).missing_keys == []
    assert not hasattr(train, '_cotracker_model')
    with pytest.raises(FileNotFoundError):
        train._get_cotracker_model()
    with pytest.raises(KeyError, match='foresight_image'):
        train([{}])
    OmegaConf.save(cfg, tmp_path / 'config.yaml'); torch.save(restored, tmp_path / 'model.pt')
    policy = BasePolicyFramework.from_pretrained(str(tmp_path))
    assert not any(hasattr(policy, name) for name in ['_visual_ema', '_cotracker_model', *(p[:-1] for p in AUXILIARY_PREFIXES)])
    assert set(policy.state_dict()) == {key for key in state if not key.startswith(AUXILIARY_PREFIXES)}
    ids = torch.tensor([[1, 2] + [9] * 16 + [8] * 8]); hidden = policy.qwen_vl_interface(input_ids=ids, attention_mask=torch.ones_like(ids)).hidden_states
    features = policy._action_features(hidden, ids)
    pred = policy._predict(features, None)
    assert pred.shape == (1, 8, 7) and torch.isfinite(pred).all()
    if kind == 'oft':
        torch.save({**restored, 'unexpected.key': torch.ones(1)}, tmp_path / 'model.pt')
        with pytest.raises(RuntimeError, match='unexpected.key'):
            BasePolicyFramework.from_pretrained(str(tmp_path))


def test_repository(tmp_path):
    forbidden = ('starVLA', 'ImgNext', 'img_next', 'GoalConditioned', 'goal_cross_attn', 'ActionPrior', 'sub_grid_size', 'cotracker_feature_source', 'cotracker_token', 'predict_residual', 'AlignProjector', 'QwenPI_v3', 'deepseeds', 'E_goal_cotracker')
    for index, path in enumerate(ROOT.rglob('*')):
        if not path.is_file() or any(x in {'.git', '.venv', 'build', 'dist'} for x in path.relative_to(ROOT).parts):
            continue
        if path.suffix == '.py':
            py_compile.compile(str(path), str(tmp_path / f'{index}.pyc'), doraise=True)
        if path.suffix in {'.py', '.sh', '.yaml'} and 'tests' not in path.relative_to(ROOT).parts and path != ROOT / 'tools/convert_legacy_checkpoint.py':
            text = str(path.relative_to(ROOT)) + '\n' + path.read_text(encoding='utf-8')
            assert not [word for word in forbidden if word in text], path
            assert not re.search(r'(?:\b|_)v[23]\b|Model [EFGH]\b', text), path


def test_multimodal_training(tiny, monkeypatch):
    from PIL import Image
    from transformers import Qwen2VLImageProcessor
    cfg = tiny('oft'); policy = build_framework(cfg)
    device = torch.device('cpu')
    iface = policy.qwen_vl_interface
    processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, min_pixels=32**2, max_pixels=256**2)
    iface.processor.image_processor = processor
    image = Image.new('RGB', (224, 224), 'green')
    def pack(images, instructions, suffixes):
        assert len(instructions) == len(suffixes) == 1
        data = processor(images=[images[0][0].resize((256, 256))], return_tensors='pt')
        ids = torch.tensor([[2, 12] + [10] * 64 + [9] * 16 + [8] * 8]); data['input_ids'] = ids; data['attention_mask'] = torch.ones_like(ids)
        return data
    monkeypatch.setattr(iface, 'build_qwenvl_inputs', pack)
    class Tracker(nn.Module):
        model_resolution = (112, 112)
        def forward(self, video, queries, iters):
            assert video.shape == (1, 9, 3, 112, 112) and iters == 6
            expected = torch.tensor([13.5, 13.5]) * (111 / 223)
            torch.testing.assert_close(queries[0, 0, 1:], expected)
            positions = queries[:, None, :, 1:].expand(-1, 9, -1, -1)
            return positions, torch.ones_like(positions[..., 0])
    monkeypatch.setattr(policy, '_get_cotracker_model', lambda: Tracker())
    sample = {'image': [image], 'lang': 'Move the cup', 'action': torch.zeros(8, 7).numpy(), 'foresight_image': [image], 'foresight_image_fallback': False, 'tracking_frames': [image] * 9}
    result = policy([sample]); torch.testing.assert_close(result['action_loss'], result['policy_loss'] + 0.1 * result['foresight_loss'] + 0.3 * result['tracking_loss'])
    result['action_loss'].backward()
    for prefix in AUXILIARY_PREFIXES:
        assert all(param.grad is not None for name, param in policy.named_parameters() if name.startswith(prefix) and param.requires_grad)
    assert policy._future_targets([[image]], device).shape == (1, 64, 32)
    policy.zero_grad(set_to_none=True); sample['foresight_image_fallback'] = True
    result = policy([sample]); assert result['foresight_loss'].item() == 0
    result['action_loss'].backward(); assert policy.foresight_decoder.projector.weight.grad is not None
    del sample['tracking_frames']
    with pytest.raises(KeyError, match='tracking_frames'):
        policy([sample])


def test_cli_conversion(tiny, tmp_path):
    cfg = tiny('oft'); state = build_framework(cfg).state_dict()
    expected = {key.replace('foresight_decoder.', 'img_next_decoder.').replace('fcca.', 'goal_cross_attn.'): tensor for key, tensor in state.items()}
    fw = cfg.framework; fore = fw.pop('foresight'); track = fw.pop('point_tracking'); fcca = fw.pop('fcca')
    fw.name = 'QwenOFT_ImgNext_CoTracker'; fore.res = fore.pop('target_image_size'); fore.teacher_momentum = fore.pop('ema_momentum')
    fore.update(dict(enable=True, use_teacher=True, decoder_enable=True, loss_type='cosine', token='<img_next>')); fw.img_next = fore
    track.vla_layers_align = track.pop('align_layer'); track.align_loss_coeff = track.pop('loss_weight')
    track.update(dict(sub_grid_size=1, enable=True, goal_cross_attn_enable=True, goal_cross_attn_num_heads=fcca.num_heads, goal_cross_attn_num_layers=fcca.num_layers, smooth_loss_enable=True, smooth_loss_order=2, smooth_loss_use_gt_visibility=True)); fw.cotracker_align = track
    data = cfg.datasets.vla_data
    for new, old in [('include_foresight_image', 'include_image_next'), ('foresight_frame_offset', 'image_next_offset'), ('include_tracking_frames', 'include_cotracker_frames'), ('tracking_frame_count', 'cotracker_frame_count')]:
        data[old] = data.pop(new)
    source = tmp_path / 'archive'; source.mkdir(); dest = tmp_path / 'converted'
    torch.save(expected, source / 'step.pt'); OmegaConf.save(cfg, source / 'config.full.yaml'); OmegaConf.save(OmegaConf.create({'seed': 42}), source / 'config.yaml')
    subprocess.run([sys.executable, str(ROOT / 'tools/convert_legacy_checkpoint.py'), '--input_dir', str(source), '--output_dir', str(dest)], check=True)
    train = BasePolicyFramework.from_pretrained(str(dest), inference_only=False)
    assert all(torch.equal(value, train.state_dict()[key]) for key, value in state.items())
    assert OmegaConf.load(dest / 'config.yaml').datasets.vla_data.tracking_frame_count == 9


def test_episode_boundary(tmp_path):
    import json
    import av
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from benchmarks.libero import data_registry
    from fomovla.dataloader.gr00t_lerobot.episodes import EpisodeDataset
    meta = tmp_path / 'meta'; meta.mkdir()
    (meta / 'info.json').write_text(json.dumps(dict(fps=5, chunks_size=1000, video_path='{video_key}.mp4', data_path='episode.parquet')))
    (meta / 'episodes.jsonl').write_text('{"episode_index":0,"length":3}')
    (meta / 'tasks.jsonl').write_text('{"task_index":0,"task":"move"}')
    (meta / 'modality.json').write_bytes((ROOT / 'benchmarks/libero/modality.json').read_bytes())
    pq.write_table(pa.table({'timestamp': [0., .2, .4], 'task_index': [0, 0, 0], 'action': [[0.] * 7] * 3}), tmp_path / 'episode.parquet')
    for name in ('observation.images.image', 'observation.images.wrist_image'):
        with av.open(str(tmp_path / f'{name}.mp4'), 'w') as stream_file:
            stream = stream_file.add_stream('mpeg4', rate=5); stream.width = stream.height = 32; stream.pix_fmt = 'yuv420p'
            for index in range(3):
                frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index * 50, np.uint8), format='rgb24')
                for packet in stream.encode(frame): stream_file.mux(packet)
            for packet in stream.encode(): stream_file.mux(packet)
    cfg = OmegaConf.load(CONFIGS[0]).datasets.vla_data
    dataset = EpisodeDataset(tmp_path, data_registry, cfg, {'min': [-1]*7, 'max': [1]*7, 'mask': [True]*7}, 8)
    sample = dataset[0]; assert sample['lang'] == 'move' and len(sample['image']) == 2 and len(sample['tracking_frames']) == 9
    assert sample['action'].shape == (8, 7) and not sample['foresight_image_fallback'] and dataset[2]['foresight_image_fallback']
    assert np.asarray(sample['tracking_frames'][-1]).mean() > np.asarray(sample['image'][0]).mean() + 50


def test_ema_and_partial_backbone_load(tiny, tmp_path):
    from fomovla.training.train_fomovla import load_pretrained_backbones
    policy = build_framework(tiny('oft')); student = policy.qwen_vl_interface.model.model.visual
    weights = {f'qwen_vl_interface.model.model.visual.{name}': torch.full_like(value, 0.5) for name, value in student.state_dict().items()}
    path = tmp_path / 'visual.pt'; torch.save(weights, path)
    load_pretrained_backbones(policy, path, ['qwen_vl_interface.model.model.visual']); policy.sync_ema_from_student()
    assert all(torch.equal(value, student.state_dict()[name]) for name, value in policy._visual_ema.state_dict().items())
    with torch.no_grad(): next(student.parameters()).fill_(1.5)
    policy.update_ema(); torch.testing.assert_close(next(policy._visual_ema.parameters()), torch.full_like(next(student.parameters()), 0.501))
    assert not any(param.requires_grad for param in policy._visual_ema.parameters())
    with pytest.raises(ValueError, match='no weights'):
        load_pretrained_backbones(policy, path, ['action_model'])


def test_joint_pca_and_track_renderer(tmp_path):
    import matplotlib.pyplot as plt
    from PIL import Image
    from tools.visualize.render import draw_tracks, joint_pca
    target = torch.randn(64, 12)
    colors = joint_pca(target, target)
    assert colors.shape == (2, 8, 8, 3) and abs(colors[0] - colors[1]).max() < 1e-6
    figure, axis = plt.subplots(); visible = torch.ones(64, 9); visible[:, 4] = 0
    draw_tracks(axis, Image.new('RGB', (224, 224)), torch.zeros(64, 9, 2, dtype=torch.bfloat16), visible.bfloat16())
    assert len(axis.collections[0].get_segments()) == 64 * 6
    figure.savefig(tmp_path / 'tracks.png'); plt.close(figure)
    with Image.open(tmp_path / 'tracks.png') as rendered: rendered.verify()


def test_vlm_only_reaches_all_auxiliary_parameters(tiny):
    model = build_framework(tiny('oft'))
    ids = torch.tensor([[2, 4, 3, 6]])
    labels = ids.clone(); labels[:, :2] = -100
    loss = model(vlm_batch={'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'labels': labels})['action_loss']
    assert loss.item() > 0
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith(AUXILIARY_PREFIXES) and param.requires_grad:
            assert param.grad is not None and torch.count_nonzero(param.grad) == 0
