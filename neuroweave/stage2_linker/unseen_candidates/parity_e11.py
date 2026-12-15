"""One approved base image-only H100 replay, gated on the first seed5 shard."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep

from e11_native import CHECKPOINT, HERE, SHA, bind, e7, native, scope

RECEIPT = 'first_shard_qualification.json'


def gated_inference(run, lanes, lane):
    assigned = native.assigned
    first = next(iter(assigned(lanes, lane)))
    native.assigned = lambda _lanes, _lane: [first]
    try:
        native.shards(CHECKPOINT, SHA, run, lanes, lane)
    finally:
        native.assigned = assigned
    target = run/RECEIPT
    if lane == 0 and not target.exists():
        cmd = [sys.executable, '-Bu', str(HERE/'run.py'), '_base-parity']
        with (run/'base_h100_parity.log').open('a') as log:
            subprocess.run(cmd, env=dict(os.environ, E11_BASE_PARITY='1'),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    limit = monotonic()+5*3600
    while not target.exists():
        if monotonic() >= limit:
            raise TimeoutError('First-shard base replay did not publish a qualification; seed5 shards are retained')
        sleep(30)
    result = e7.read(target)
    if not result['passed']:
        raise RuntimeError(f'Base H100 parity failed; seed5 continuation stopped: {target}')
    native.shards(CHECKPOINT, SHA, run, lanes, lane)


def compare():
    import torch
    from workflow import check_scope

    assert scope.BASE_PARITY
    seed = int(os.environ['E11_SEED'])
    approval = check_scope(seed, Path(os.environ['E11_APPROVAL']))
    assert approval.get('base_h100_parity') is True and seed == 5
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name()
    run = scope.RUNS/'full'
    first = e7.read(run/'affinities.h5.chunks/shard-00.json')
    assert first['sha256'] == e7.sha(run/'affinities.h5.chunks/chunk_z0_y0_x0.h5')
    scratch = run/'base_replay_scratch'
    if scratch.exists():
        assert scratch.resolve() == scratch and scratch.is_relative_to(run)
        shutil.rmtree(scratch)
    e7.disk(6*128*3000*1350*2 + 64*2**20)
    scratch.mkdir()
    scope.VAL = scope.PARITY_VOLUME
    native.VAL = scope.VAL
    bind()
    try:
        try:
            native.child(CHECKPOINT, scratch, 0, 6*128*3000*1350*2 + 64*2**20)
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise
        shard, = scratch.rglob('chunk_z0_y0_x0.h5')
        report(run, shard, first)
    finally:
        shutil.rmtree(scratch)


def report(run, shard, first):
    import h5py
    import numpy as np

    number = 0
    equal = 0
    absolute = 0.
    maximum = 0.
    differences = {str(threshold): 0 for threshold in (.67,.75)}
    with h5py.File(scope.PARITY_REFERENCE, 'r') as archived, h5py.File(shard, 'r') as new:
        a, b = archived['main'], new['main']
        assert a.shape == b.shape == (6,128,3000,1350) and a.dtype == b.dtype == np.float16
        for x in range(0, 128, 2):
            old, fresh = a[:,x:x+2], b[:,x:x+2]
            assert np.isfinite(old).all() and np.isfinite(fresh).all()
            errors = np.abs(old.astype(np.float32)-fresh)
            absolute += float(errors.sum(dtype=np.float64))
            maximum = max(maximum, float(errors.max()))
            equal += int(np.count_nonzero(old.view(np.uint16) == fresh.view(np.uint16)))
            number += old.size
            for threshold in (.67,.75):
                t = np.float16(threshold)
                if float(t) < threshold:
                    t = np.nextafter(t, np.float16(np.inf))
                differences[str(threshold)] += int(np.count_nonzero((old >= t) != (fresh >= t)))
    mae = absolute/number
    fractions = {k:v/number for k,v in differences.items()}
    passed = mae <= 2e-4 and max(fractions.values()) <= 1e-3
    e7.immutable(run/RECEIPT, dict(passed=passed, bitwise_equal=equal == number, bitwise_fraction=equal/number,
                 mae=mae, max_absolute_error=maximum, threshold_disagreement=fractions,
                 compared_affinities=number, parity_scope='base/val/seed100 image-only first shard',
                 no_labels_or_skeleton_used=True, shard_zero_seed5_sha256=first['sha256'],
                 checkpoint_sha256=SHA, archived_shard_sha256=e7.sha(scope.PARITY_REFERENCE),
                 h100_replay_shard_sha256=e7.sha(shard), gates={'mae_max':2e-4,'threshold_disagreement_max':1e-3}))
