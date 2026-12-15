"""Sealed long-edge inputs shared by extraction and E13-v3."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path('/202608/202608/haojiang/NISB')
EXP = ROOT/'experiments'
RUN = ROOT/'runs'
NAME = 'nisb_long_r2r3_unseen_20261208'
E11 = 'nisb_unseen_volume_pipeline_20261205'
E13 = 'nisb_compliant_linker_20261206'
LEGACY = 'nisb_non_affinity_20261128'
LONG = RUN/'pytc_long_gap_1000nm_20261126'
ARCHIVE = RUN/LEGACY/'complementary_fusion'
HISTORICAL = ARCHIVE/'long/r2_r3/bf16_autocast'
CHECKPOINTS = {
    'R2': (RUN/LEGACY/'r2_metric_warm/checkpoint_latest.pt',
           'ba2f22e9d03ba25a83c83ca2ec1643ba0b488c907edfc8f5912454fae41199ec'),
    'R3': (RUN/LEGACY/'r3_omniflow_warm/latest.pt',
           'f536ad012f1e4636eb6e44d434c078bf425c423e67d43f5c9cf1b20bdbb2a56e'),
}
REGIONS = ('near_A','near_B','gap','corridor')
PROB_STATS = ('mean','max','p10','p50','p90')
R2_NAMES = (
    *(f'emb_{region}_{i}' for region in REGIONS for i in range(16)),
    'ab_l2','ab_cos','a_gap_l2','b_gap_l2','std_A','std_B','ab_min_l2',
    *(f'{head}_{region}_{stat}' for head in ('fg','core') for region in REGIONS
      for stat in (('mean',) if region=='corridor' else PROB_STATS)),
    'gap_on_predicted_background',
    *(f'{region}_pca_eigenvalue_{i}' for region in REGIONS[:2] for i in range(3)))
R3_NAMES = (
    *(f'edt_nm_gap_{stat}' for stat in PROB_STATS),
    'flow_div_gap_mean_per_nm','flow_div_gap_mean_abs_per_nm','flow_div_gap_stencil_present',
    *(f'flow_{end}_{stat}' for end in REGIONS[:2] for stat in ('signed_axial','abs_axial','magnitude')))
NAMES = tuple(f'{route}:{name}' for route,names in (('R2',R2_NAMES),('R3',R3_NAMES)) for name in names)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load(path, keys=None):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (keys if keys is not None else f.files)}


def space(extra=0):
    free = shutil.disk_usage('/202608').free
    if free-extra < 64*2**30:
        raise RuntimeError(f'/202608 free {free} bytes, planned write {extra}')
    return free


def publish(path, value):
    if isinstance(value,dict):
        value=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    space(len(value))
    temp=path.with_suffix(path.suffix+'.part')
    temp.write_bytes(value)
    temp.replace(path)


def save(path, **arrays):
    from io import BytesIO

    buffer=BytesIO()
    np.savez_compressed(buffer,**arrays)
    publish(path,buffer.getvalue())


def guard(output, data_paths, run_paths):
    """Constrain archive writes and data split access, including HDF5 opens."""
    sys.dont_write_bytecode=True
    writable=os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND

    def check(event,args):
        if event not in ('open','os.listdir','os.scandir','os.rename','os.remove','os.mkdir'):
            return
        for raw in (args[:2] if event=='os.rename' else args[:1]):
            if not isinstance(raw,(str,bytes,os.PathLike)):
                continue
            logical=Path(os.path.abspath(os.fsdecode(raw)))
            for path in (logical,logical.resolve()):
                if not path.is_relative_to(ROOT):
                    continue
                parts=path.relative_to(ROOT).parts
                if any('seed101' in p.lower() or p=='test' or p.startswith('base_test_') for p in parts):
                    raise PermissionError(f'Holdout path denied: {path}')
                if path.is_relative_to(ROOT/'data') and not any(path.is_relative_to(p) for p in data_paths):
                    raise PermissionError(f'Data role denied: {path}')
                if path.is_relative_to(RUN) and not any(path.is_relative_to(p) for p in (*run_paths,output)):
                    raise PermissionError(f'Archive role denied: {path}')
                writing=event in ('os.rename','os.remove','os.mkdir') or (
                    event=='open' and args[2] is not None and args[2]&writable)
                if writing and not path.is_relative_to(output):
                    raise PermissionError(f'Archive write denied: {path}')

    sys.addaudithook(check)
    import h5py

    original=h5py.File.__init__

    def checked(handle,name,mode='r',*a,**kw):
        check('open',(name,mode,os.O_RDONLY if mode in ('r',None) else os.O_RDWR))
        original(handle,name,mode,*a,**kw)

    h5py.File.__init__=checked


def training_source(seed):
    if seed not in (5,6):
        raise ValueError('Expected seed5 or seed6')
    return RUN/E11/f'seed{seed}/full', ROOT/f'data/train_100/train/seed{seed}'


def checked_prepared(seed, subset=None):
    run,_=training_source(seed)
    file=run/'prepared.json'
    seal=read(file)
    assert seal['seed']==seed and seal['split']=='train_100/train'
    assert seal['trained_final_linker'] is False and seal['used_validation_to_fit'] is False
    assert seal['used_test'] is False and seal['extra_training_data']=='NISB train_100'
    if seal.get('base_h100_parity_sha256'):
        parity=run/'first_shard_qualification.json'
        assert sha(parity)==seal['base_h100_parity_sha256'] and read(parity)['passed'] is True
    elif seed==5:
        raise ValueError('Seed5 parity receipt is missing')
    expected=('candidates_done','e11_training_tables','visual_descriptors','completion_samples')
    assert set(expected)<=seal['banks'].keys()
    for name in expected:
        if subset is not None and name not in subset:
            continue
        receipt=run/(name+'.json')
        assert sha(receipt)==seal['banks'][name]
        for item,digest in read(receipt)['outputs'].items():
            path=(run/item).resolve(strict=True)
            assert path.is_relative_to(run) and sha(path)==digest
    return run,sha(file)


def eligible(pool):
    return np.flatnonzero((pool['distance_squared_nm']>500**2)&
                          (pool['distance_squared_nm']<=800**2)&(pool['min_voxels']>=10000))


def check_bank(bank, rows, pool=None):
    np.testing.assert_array_equal(bank['rows'],rows)
    for route,names in (('R2',R2_NAMES),('R3',R3_NAMES)):
        np.testing.assert_array_equal(bank[route+'_names'],names)
        assert bank[route].shape==(len(rows),len(names))
        assert bank[route].dtype==np.float32 and np.isfinite(bank[route]).all()
    if pool is not None:
        for key in ('p1','p2','xyz1_local','xyz2_local'):
            np.testing.assert_array_equal(bank[key],pool[key][rows])


def read_training_bank(seed, prepared_sha, pool, required):
    out=RUN/NAME/f'seed{seed}'
    path=out/'long_r2r3_sealed.json'
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None,None
    receipt=read(path)
    data=out/'long_r2r3.npz'
    assert (out/'long_r2r3_sealed.json.sha256').read_text().split()[0]==sha(path)
    assert receipt['seed']==seed and receipt['split']==f'train_100/train/seed{seed}'
    assert receipt['prepared_sha256']==prepared_sha and receipt['data_sha256']==sha(data)
    assert receipt['long_pool_sha256']==sha(training_source(seed)[0]/'long_pool.npz')
    assert receipt['checkpoints']=={k:v[1] for k,v in CHECKPOINTS.items()}
    assert receipt['precision']=='cuda_bf16_autocast'
    bank=load(data)
    check_bank(bank,eligible(pool),pool)
    return bank,sha(path)


def read_validation_bank():
    bank=load(HISTORICAL/'features.npz')
    gates=load(LONG/'m2_500_800/gates.npz',['idx','long_idx'])
    source=load(LONG/'eligible.npz',['source','distance_squared_nm'])
    decision=load(ARCHIVE/'long_oof_r2_r3.npz',['source','shell'])
    ix=gates['long_idx']
    np.testing.assert_array_equal(decision['source'],source['source'][ix])
    np.testing.assert_array_equal(decision['shell'],source['distance_squared_nm'][ix]<=800**2)
    check_bank(bank,gates['idx'])
    assert len(bank['rows'])==15658 and decision['shell'][bank['rows']].all()
    manifest=read(HISTORICAL/'manifest.json')
    assert {k:v['sha256'] for k,v in manifest['checkpoints'].items()}=={k:v[1] for k,v in CHECKPOINTS.items()}
    assert manifest['rows_sha256']==hashlib.sha256(bank['rows'].astype('<i8').tobytes()).hexdigest()
    return bank
