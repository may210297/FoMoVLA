import argparse
from pathlib import Path
import shutil

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from fomovla.dataloader.lerobot_datasets import collate_fn, get_vla_dataset
from fomovla.dataloader.vlm_datasets import ConversationBatch
from fomovla.model.framework import build_framework
from fomovla.model.framework.share_tools import load_weights
from .trainer_utils.optimization import optimizer_and_scheduler


def load_pretrained_backbones(model, path, modules=None):
    weights = load_weights(Path(path))
    if modules is None:
        model.load_state_dict(weights, strict=True)
        return
    if not modules or isinstance(modules, str):
        raise ValueError('reload_modules must be a nonempty list of module names')
    for name in modules:
        prefix = name + '.'
        subset = {key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)}
        if not subset:
            raise ValueError(f'Checkpoint has no weights for {name}')
        model.get_submodule(name).load_state_dict(subset, strict=True)


def batches(loader):
    if not len(loader):
        raise ValueError('Empty training loader')
    epoch = 0
    while True:
        if hasattr(loader, 'set_epoch'):
            loader.set_epoch(epoch)
        yield from loader
        epoch += 1


def train(cfg, cotrain=False):
    settings = cfg.trainer
    accelerator = Accelerator(gradient_accumulation_steps=settings.gradient_accumulation_steps, mixed_precision='bf16', step_scheduler_with_optimizer=False)
    set_seed(cfg.seed)
    model = build_framework(cfg)
    if settings.get('pretrained_checkpoint'):
        load_pretrained_backbones(model, settings.pretrained_checkpoint, settings.get('reload_modules'))
        model.sync_ema_from_student()
    if settings.gradient_checkpointing:
        model.qwen_vl_interface.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer, scheduler = optimizer_and_scheduler(model, settings)
    dataset = get_vla_dataset(cfg)
    loader = DataLoader(dataset, batch_size=cfg.datasets.vla_data.per_device_batch_size, collate_fn=collate_fn, shuffle=True, num_workers=4)
    if cotrain:
        conversations = ConversationBatch(cfg.datasets.vlm_data, model.qwen_vl_interface.processor)
        vlm_loader = DataLoader(conversations.records, batch_size=cfg.datasets.vlm_data.per_device_batch_size, collate_fn=conversations.collate, shuffle=True)
        vlm = batches(accelerator.prepare_data_loader(vlm_loader))
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    vla = batches(loader)
    folder = Path(cfg.run_root_dir) / cfg.run_id
    checkpoint_dir = folder / 'checkpoints'
    if accelerator.is_main_process:
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, folder / 'config.yaml')
        shutil.copyfile(cfg.datasets.vla_data.statistics, folder / 'dataset_statistics.json')
    accelerator.wait_for_everyone()
    step = 0
    model.train()
    while step < settings.max_train_steps:
        with accelerator.accumulate(model):
            loss = model(next(vla))['action_loss'] * settings.loss_scale.vla
            if cotrain:
                loss = loss + settings.loss_scale.vlm * model(vlm_batch=next(vlm))['action_loss']
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                scheduler.step()
                step += 1
                if step % 2 == 0:
                    accelerator.unwrap_model(model).update_ema()
                if step % settings.logging_frequency == 0:
                    accelerator.print(f'step={step} loss={loss.detach().item():.6g}')
                if step % settings.save_interval == 0 or step == settings.max_train_steps:
                    state = accelerator.get_state_dict(model)
                    accelerator.save(state, checkpoint_dir / f'step_{step}.pt')
                    ema_state = accelerator.unwrap_model(model)._visual_ema.state_dict()
                    accelerator.save(ema_state, folder / f'vision_ema_{step}.pt')
                    accelerator.wait_for_everyone()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--cotrain', action='store_true')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    train(OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides)), args.cotrain)


if __name__ == '__main__':
    main()
