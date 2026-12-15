"""Native PyTC APIs with actual-Adam gates and full-state durable continuation."""
import argparse
from pathlib import Path
import json
import math
import os
import time

from common import (CASES, O, PUBLIC_SHA, configuration, initialize_raw,
                    verify_inventory, write, read, authorized)
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Callback, seed_everything
from connectomics.runtime.dispatch import create_datamodule, create_trainer
from connectomics.training.lightning.model import ConnectomicsModule
from checkpoint_state import checkpoint_runtime_state, derive, digest

RUN = O / os.environ['NISB_BACKBONE_CASE']
CASE = RUN.name
PHASE = os.environ['NISB_ABLATION_PHASE']


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all()) if value.is_floating_point() else True
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(v) for v in value)
    return math.isfinite(value) if isinstance(value, float) else True


def state(trainer, module):
    ema = next(c for c in trainer.callbacks if type(c).__name__ == 'EMAWeightsCallback')
    scaler = getattr(trainer.precision_plugin, 'scaler', None)
    return dict(global_step=int(trainer.global_step), model_hash=digest(module.state_dict()),
        optimizer_hash=digest(trainer.optimizers[0].state_dict()),
        scheduler_hash=digest([x.scheduler.state_dict() for x in trainer.lr_scheduler_configs]),
        amp_hash=digest(None if scaler is None else scaler.state_dict()),
        ema_hash=digest(ema._ema_state), ema_updates=int(ema._updates),
        learning_rates=[float(g['lr']) for g in trainer.optimizers[0].param_groups])


class Health(Callback):
    def __init__(self, checkpoint):
        self.checkpoint_input = checkpoint
        self.last_step = -1
        self.last_save = -1
        self.first_batch = True
        self.validation_batches = 0
        self.validation_samples = 0

    def on_train_start(self, trainer, module):
        authorized()
        assert trainer.world_size == 1 and trainer.accumulate_grad_batches == 4
        assert module.cfg.optimization.max_steps == 5000
        assert module.cfg.model.mednext.checkpoint_style == 'outside_block'
        assert module.model.model.outside_block_checkpointing
        assert module.cfg.data.label_transform.emit_gt_seg
        assert Path(module.cfg.save_path).resolve().is_relative_to(RUN.resolve())
        assert 'H100' in torch.cuda.get_device_name() and torch.cuda.get_device_properties(0).total_memory >= 70 * 1024**3
        self.optimizer = trainer.optimizers[0]
        self.sentinel = module.model.model.stem.weight
        self.start = int(trainer.global_step)
        self.initial_adam = self.adam_step()
        self.started = time.monotonic()
        assert finite(module.state_dict()) and finite(self.optimizer.state_dict())
        assert finite([x.scheduler.state_dict() for x in trainer.lr_scheduler_configs])
        ema = next(c for c in trainer.callbacks if type(c).__name__ == 'EMAWeightsCallback')
        assert finite(ema._ema_state)
        scaler = trainer.precision_plugin.scaler
        assert finite(scaler.state_dict()) and scaler.state_dict()['scale'] > 0
        actual = state(trainer, module)
        if self.checkpoint_input:
            expected = derive(self.checkpoint_input)
            assert expected == actual, dict(expected=expected, actual=actual)
            write(RUN / 'resume_state_verification.json', dict(passed=True, phase=PHASE,
                runtime_state=actual, before_first_update=True, host=os.uname().nodename, pid=os.getpid()))
        else:
            proof = read(RUN / 'cpu_preflight.json')
            assert self.start == self.initial_adam == 0 and not self.optimizer.state
            assert actual['model_hash'] == proof['initial_model_hash']
            assert actual['learning_rates'] and all(lr == 1e-5 for lr in actual['learning_rates'])
            write(RUN / 'fresh_initialization_verification.json', dict(passed=True,
                raw_model_hash=actual['model_hash'], public_checkpoint_sha256=PUBLIC_SHA,
                native_optimizer_empty=True, fresh_scheduler_AMP_EMA=True,
                public_training_state_not_restored=True, global_step=0))
        assert actual['ema_updates'] == actual['global_step']
        torch.cuda.reset_peak_memory_stats()
        write(RUN / 'training_status.json', dict(stage=PHASE, resume_step=self.start,
            actual_Adam_start=self.initial_adam, case=CASE, pid=os.getpid(), host=os.uname().nodename,
            utc=time.strftime('%FT%TZ', time.gmtime())))

    def adam_step(self):
        return int(self.optimizer.state.get(self.sentinel, {}).get('step', 0))

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        if not self.first_batch:
            return
        self.first_batch = False
        patch = list(module.cfg.model.input_size)
        assert list(batch['image'].shape) == [2, 1, *patch]
        assert list(batch['label'].shape) == list(batch['label_mask'].shape) == [2, 6, *patch]
        assert list(batch['gt_seg'].shape) == [2, 1, *patch]
        assert finite(batch)
        gt = batch['gt_seg'][:, 0]
        for channel, offset in enumerate(((1,0,0),(0,1,0),(0,0,1),(10,0,0),(0,10,0),(0,0,10))):
            axis = next(i for i, x in enumerate(offset) if x)
            delta = offset[axis]
            left, right = [slice(None)] * 4, [slice(None)] * 4
            left[axis + 1], right[axis + 1] = slice(None, -delta), slice(delta, None)
            a, b = gt[tuple(left)], gt[tuple(right)]
            expected = (a == b) & (a > 0) & (b > 0)
            actual = batch['label'][:, channel][tuple(left)] > .5
            valid = batch['label_mask'][:, channel][tuple(left)]
            assert torch.count_nonzero((expected != actual) & valid) == 0
        write(RUN / (PHASE + '_first_batch.json'), dict(passed=True, patch=patch, batch=2,
            GT_and_all_valid_positive_axis_edges_verified=True, MALIS_spatial_crop=None,
            actual_GPU_batch=True, test_read=False))

    def save(self, trainer, module, kind):
        step = int(trainer.global_step)
        p = RUN / 'checkpoints' / f'{kind}-step={step:08d}.ckpt'
        p.parent.mkdir(exist_ok=True)
        tmp = p.with_name(p.name + '.' + __import__('uuid').uuid4().hex + '.tmp')
        trainer.save_checkpoint(str(tmp))
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        tmp.replace(p)
        meta = dict(path=str(p), global_step=step, bytes=p.stat().st_size,
                    actual_Adam_step=self.adam_step(), utc=time.strftime('%FT%TZ', time.gmtime()))
        if kind != 'rolling':
            checkpoint = torch.load(p, map_location='cpu', mmap=True, weights_only=False)
            live = state(trainer, module)
            assert checkpoint_runtime_state(checkpoint) == live
            assert finite(checkpoint['state_dict']) and finite(checkpoint['optimizer_states'])
            assert finite(checkpoint['lr_schedulers']) and finite(checkpoint['MixedPrecision'])
            ema = [v for k, v in checkpoint['callbacks'].items() if 'EMAWeightsCallback' in str(k)]
            assert len(ema) == 1 and finite(ema[0]) and live['ema_updates'] == step
            assert checkpoint['MixedPrecision']['scale'] > 0
            meta['runtime_state'] = live
        write(p.with_suffix('.json'), meta)
        write(RUN / 'latest_checkpoint.json', meta)
        self.last_save = step
        if kind == 'rolling':
            for stale in sorted(p.parent.glob('rolling-step=*.ckpt'))[:-2]:
                stale.unlink(); stale.with_suffix('.json').unlink(missing_ok=True)
        return meta

    def reached(self):
        return self.adam_step() >= 25 if PHASE == 'fresh_gate' else self.adam_step() >= self.initial_adam + 2

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if step == self.last_step:
            return
        self.last_step = step
        assert finite(outputs)
        if step % 10 == 0:
            write(RUN / 'heartbeat.json', dict(phase=PHASE, global_step=step,
                actual_Adam_step=self.adam_step(), resume_step=self.start,
                seconds_per_global_call=(time.monotonic()-self.started)/max(1,step-self.start),
                gpu_peak_bytes=torch.cuda.max_memory_allocated(), host=os.uname().nodename,
                pid=os.getpid(), utc=time.strftime('%FT%TZ', time.gmtime())))
        if (O / 'pause.requested').exists() and not (RUN / 'checkpoint_request.json').exists():
            write(RUN / 'checkpoint_request.json', {'reason': 'campaign pause'})
        request = (RUN / 'checkpoint_request.json').exists()
        if PHASE != 'full' and self.reached():
            trainer.should_stop = True
        if PHASE == 'fresh_gate':
            assert step <= 40, 'Too many initial AMP skipped calls'
        if PHASE == 'resume_gate':
            assert step-self.start <= 12, 'Too many resumed AMP skipped calls'
        if step > 0 and (step % 50 == 0 or request) and self.last_save != step:
            self.save(trainer, module, 'rolling')
        if request:
            trainer.should_stop = True

    def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        if not trainer.sanity_checking:
            assert finite(outputs)
            self.validation_batches += 1
            self.validation_samples += int(batch['image'].shape[0])

    def on_train_end(self, trainer, module):
        step = int(trainer.global_step)
        if PHASE != 'full' and not self.reached():
            assert (RUN / 'checkpoint_request.json').exists()
            return
        if PHASE == 'full' and step < 5000:
            assert (RUN / 'checkpoint_request.json').exists()
            return
        assert finite(module.state_dict())
        if PHASE != 'full':
            assert self.validation_samples >= 10
        meta = self.save(trainer, module, 'runtime-gate' if PHASE=='fresh_gate' else 'resume-gate' if PHASE=='resume_gate' else 'final')
        result = dict(passed=True, phase=PHASE, checkpoint=meta, full_patch=list(module.cfg.model.input_size), batch_per_gpu=2,
            effective_batch=8, actual_Adam_step=self.adam_step(), actual_updates_this_process=self.adam_step()-self.initial_adam,
            global_step=step, AMP_skipped_calls_this_process=(step-self.start)-(self.adam_step()-self.initial_adam),
            model_Adam_scheduler_AMP_EMA_finite=True, saved_checkpoint_matches_live_state=True,
            validation_batches=self.validation_batches, validation_samples=self.validation_samples, test_read=False, pretrained_not_independent_model=True,
            GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        name = 'runtime_gate.json' if PHASE=='fresh_gate' else 'resume_gate.json' if PHASE=='resume_gate' else 'training_complete.json'
        write(RUN / name, result)
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['train'], required=True)
    parser.add_argument('--checkpoint')
    args, unknown = parser.parse_known_args()
    assert unknown in [[], ['save_path=' + str(RUN / 'training')]]
    assert CASE in CASES and json.loads(Path(args.config).read_text()) == {'case': CASE}
    assert Path(os.environ['NISB_ABLATION_RUN']).resolve() == RUN.resolve()
    if args.checkpoint:
        assert Path(args.checkpoint).resolve().is_relative_to(RUN.resolve() / 'checkpoints')
    verify_inventory()
    authorized()
    assert read(O / 'cpu_preflight.json')['passed']
    seed_everything(43, workers=True)
    torch.set_float32_matmul_precision('medium')
    cfg = configuration(CASE, PHASE)
    RUN.mkdir(exist_ok=True)
    OmegaConf.save(OmegaConf.structured(cfg), RUN / 'config.yaml')
    module = ConnectomicsModule(cfg)
    if not args.checkpoint:
        initialize_raw(module, CASE)
    data = create_datamodule(cfg, mode='train', fast_dev_run=False)
    trainer = create_trainer(cfg, run_dir=RUN, ckpt_path=args.checkpoint, mode='train')
    trainer.callbacks.append(Health(args.checkpoint))
    trainer.fit(module, datamodule=data, ckpt_path=args.checkpoint)


if __name__ == '__main__':
    main()
