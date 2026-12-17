"""Per-frame activation checkpointing (UNIFIED_STEP_CKPT) gives the same loss and gradients as the plain clip loop.

Builds the video-stage model of configs/training/unified_s2.py (env as for training, one GPU), takes the first
video batch of the training loader and runs forward + backward three times from the same random state:
plain, plain again (the run-to-run noise of the CUDA kernels) and checkpointed. Prints the loss, the gradient
differences, peak memory and time of each run. usage: check_step_checkpoint.py [--batches N]
"""
import argparse
import os
import random
import time

import numpy as np
import torch


def generators(model):
    found = {}
    for name, module in model.named_modules():
        for key, value in vars(module).items():
            if isinstance(value, torch.Generator):
                found[f'{name}.{key}'] = value
    return found


def run(module, batch, ckpt, seed):
    os.environ['UNIFIED_STEP_CKPT'] = '1' if ckpt else '0'
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)
    module.model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(), torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = module.model(**module.train_data_connector(batch))
        loss, _ = module.loss_module(out, batch)
    loss.backward()
    torch.cuda.synchronize()
    grads = {n: p.grad.detach().float().clone() for n, p in module.model.named_parameters() if p.grad is not None}
    return float(loss), grads, torch.cuda.max_memory_allocated() / 2**30, time.time() - start


def compare(a, b):
    keys = sorted(set(a) | set(b))
    missing = [k for k in keys if (k in a) != (k in b)]
    worst, worst_key = 0., None
    num = den = 0.
    for k in keys:
        if k in a and k in b:
            d = (a[k] - b[k]).norm().item()
            n = a[k].norm().item()
            num, den = num + d * d, den + n * n
            rel = d / max(n, 1e-12)
            if rel > worst and n > 1e-8:
                worst, worst_key = rel, k
    return (num ** 0.5) / max(den ** 0.5, 1e-12), worst, worst_key, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batches', type=int, default=2, help='video batches to check')
    parser.add_argument('--memory-only', action='store_true', help='only the checkpointed run (long clips)')
    args = parser.parse_args()
    import importlib
    from lightning.pytorch.utilities import move_data_to_device
    from vis4d.config import copy_and_resolve_references, instantiate_classes
    from vis4d.engine.training_module import TrainingModule

    cfg = copy_and_resolve_references(importlib.import_module('configs.training.unified_s2').get_config())
    module = TrainingModule(cfg.model, cfg.optimizers, instantiate_classes(cfg.loss),
                            instantiate_classes(cfg.train_data_connector),
                            instantiate_classes(cfg.test_data_connector), seed=cfg.seed)
    module.setup('test')            # builds the model (and loads UNIFIED_INIT) without a Lightning trainer
    module.model.cuda().train()
    gens = generators(module.model)
    loader = instantiate_classes(cfg.data.train_dataloader, seed=cfg.seed)   # what DataModule does with trainer.seed
    checked = 0
    for batch in loader:
        if batch.get('task') != 'video_3d':
            continue
        batch = move_data_to_device(batch, 'cuda')
        states = {k: g.get_state() for k, g in gens.items()}
        T = os.environ.get('UNIFIED_S2_FRAMES', 8)
        results = {}
        for name, ckpt in ([('ckpt', True)] if args.memory_only else [('plain', False), ('plain2', False),
                                                                        ('ckpt', True)]):
            for k, g in gens.items():
                g.set_state(states[k])
            results[name] = run(module, batch, ckpt, seed=1234 + checked)
            print(f'[check] batch {checked} T={T} {name}: loss {results[name][0]:.6f} '
                  f'peak {results[name][2]:.1f} GiB time {results[name][3]:.1f} s', flush=True)
        if not args.memory_only:
            for other in ('plain2', 'ckpt'):
                total, worst, key, missing = compare(results['plain'][1], results[other][1])
                print(f'[check] batch {checked} plain vs {other}: loss diff '
                      f'{abs(results["plain"][0] - results[other][0]):.3e}, grad rel diff (all) {total:.3e}, '
                      f'worst param {worst:.3e} ({key}), params with/without grad mismatch {len(missing)}', flush=True)
        checked += 1
        if checked >= args.batches:
            break


if __name__ == '__main__':
    main()
