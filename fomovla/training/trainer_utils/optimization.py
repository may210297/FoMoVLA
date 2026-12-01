from collections import defaultdict
import math
import torch


def optimizer_and_scheduler(model, trainer):
    rates = trainer.learning_rate
    groups = defaultdict(list)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[rates.get(name.split('.')[0], rates.base)].append(parameter)
    optimizer = torch.optim.AdamW([{'params': params, 'lr': rate} for rate, params in groups.items()], betas=tuple(trainer.optimizer.betas), eps=trainer.optimizer.eps, weight_decay=trainer.optimizer.weight_decay)
    def schedule(rate):
        floor = trainer.scheduler_specific_kwargs.min_lr / rate
        def multiplier(step):
            if step < trainer.num_warmup_steps:
                return step / trainer.num_warmup_steps
            progress = (step - trainer.num_warmup_steps) / (trainer.max_train_steps - trainer.num_warmup_steps)
            return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        return multiplier
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(rate) for rate in groups])
