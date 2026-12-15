"""Bind the E7 native one-pass shard runner to the approved training volume."""

import os
from pathlib import Path

import sitecustomize as scope
import pipeline as e7
import disk_native as native

HERE = Path(__file__).resolve().parent
E7 = scope.ROOT / 'experiments/nisb_backbone_fullvol_pipeline_20261204'
CHECKPOINT = e7.SOURCE / 'checkpoint/grn3_step5000.ckpt'
SHA = e7.REFERENCE_SHA


def geometry():
    shape = list(e7.SHAPE)
    rows = [dict(path=f'chunk_z{i}_y0_x0.h5', start_zyx=[128*i, 0, 0],
                 stop_zyx=[min(128*(i+1), shape[0]), *shape[1:]]) for i in range(24)]
    meta = dict(input_shape=shape, final_shape=shape, chunks=rows)
    return None, meta, rows


def args_for_volume(checkpoint, i, cpu=False):
    args = e7.read(native.TEMPLATE)[2:]
    args[args.index('--checkpoint') + 1] = str(checkpoint)
    overrides = {'test.data.test.path': str(scope.VAL),
                 'test.data.test.image': str(scope.VAL / 'data.zarr/img'),
                 'inference.chunking.shard_id': str(i)}
    if cpu:
        overrides.update({'system.num_gpus': '0', 'inference.window.sw_device': 'cpu',
                          'inference.window.output_device': 'cpu', 'optimization.precision': '32-true'})
    args = [f'{key}={overrides[key]}' if (key := arg.split('=', 1)[0]) in overrides else arg for arg in args]
    for key in ('label', 'skeleton', 'mask'):
        assert f'test.data.test.{key}=null' in args
    assert 'test.evaluation.enabled=false' in args and 'inference.execution.do_eval=false' in args
    assert not any('seed101' in arg for arg in args)
    assert scope.BASE_PARITY or not any('seed100' in arg for arg in args)
    return args


def bind():
    assert scope.ACTIVE and e7.RUNS == scope.RUNS
    native.geometry = geometry
    native.native_args = args_for_volume
    native.native_env = lambda: dict(os.environ, PYTHONUNBUFFERED='1')
    # E7 shards starts a fresh child for each shard. Keep the binding in that process.
    native.__file__ = str(HERE / 'run.py')
    scope.guard_hdf5()


def smoke_affinity(path):
    import numpy as np
    import torch
    import zarr
    from connectomics.inference.tta import TTAPredictor

    assert scope.VAL == scope.SMOKE and not torch.cuda.is_available()
    torch.set_num_threads(4)
    assert e7.sha(CHECKPOINT) == SHA
    net, step = e7.load_checkpoint(CHECKPOINT)
    assert step == 5000
    net.to(memory_format=torch.channels_last_3d)
    cfg = native.resolve(CHECKPOINT, 0, cpu=True)

    def forward(image, *args, **kwargs):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            return net(image.contiguous(memory_format=torch.channels_last_3d))

    image = zarr.open_array(str(scope.VAL / 'data.zarr/img'), mode='r')
    origin = np.array([1408, 1408, 640])
    crop = np.asarray(image[tuple(slice(int(x), int(x)+128) for x in origin) + (0,)]).copy()
    predictor = TTAPredictor(cfg, None, forward)
    with torch.inference_mode():
        x = predictor._normalize_input(torch.from_numpy(crop[None, None]).float().div_(255))
        affinity = predictor._predict_patch_first_local(x, None, False).cpu().numpy()[0]
    assert affinity.shape == (6, 128, 128, 128) and np.isfinite(affinity).all()
    from disk_decode import save

    save(path, origin=origin, affinity=affinity.astype(np.float16))
    print('seed0 native CPU TTA8 complete', path, flush=True)
