"""Validation-only TTA8 and CC/GASP, strictly excluding old OOF continuation code."""
import os,sys,json,shutil,fcntl
from pathlib import Path
E=Path(__file__).resolve().parent
R=E.parents[1]
O=R/'runs'/E.name
W=O/'full'
V=R/'data/base/val/seed100'
T=O/'train100_backbone/grn3_train100'
assert R==Path('/202608/202608/haojiang/NISB') and O.resolve()==O and W.resolve()==W
import sitecustomize as scope
assert scope.ROOT==R and scope.VAL==V and not scope.ACTIVE
scope.RUNS=O
scope.ACTIVE=True
sys.addaudithook(scope.guard)
scope.guard_hdf5()
def deny_labels(event,args):
    if event not in ('open','os.scandir','os.listdir') or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.is_relative_to(V) and p not in (V,V/'data.zarr') and not p.is_relative_to(V/'data.zarr/img'):raise PermissionError(p)
    if p.is_relative_to(R/'runs') and not p.is_relative_to(O) and event=='open' and args[2]&scope.WRITE_FLAGS:raise PermissionError(p)
if sys.argv[1] not in ('score','decode'):sys.addaudithook(deny_labels)
import pipeline as e7
import disk_native as native
assert e7.RUNS==native.RUNS==O
e7.DISK_LIMIT=150*2**30
native.__file__=str(Path(__file__).resolve())
native.native_env=lambda:dict(os.environ,PYTHONUNBUFFERED='1')
def plan(ck):
    assert ck.resolve().is_relative_to(T/'checkpoints')
    args=native.native_args(ck,0)
    assert not any('seed101' in k or '/base/test' in k for k in args)
    assert 'inference.chunking.num_shards=24' in args
    assert 'inference.test_time_augmentation.enabled=true' in args
    d=R/'experiments/nisb_backbone_fullvol_pipeline_20261204'
    paths=[E/'compact.py',E/'stream_decode.py',E/'compact_infer.py',E/'infer.sh',E/'infer.py',d/'pipeline.py',d/'disk_native.py',d/'disk_decode.py',d/'sitecustomize.py',native.TEMPLATE]
    from compact_infer import qualified
    saved=O/'inference_contract.json'
    compact=e7.read(saved)['compact'] if saved.exists() else qualified()
    return dict(compact=compact,split='base/val/seed100',shape_xyz=e7.SHAPE,checkpoint_path=str(ck),checkpoint_sha256=e7.sha(ck),extra_training_data='NISB train_100/train',validation_fit_used=False,test_data_accessed=False,lanes=2,views=8,weights='raw',decoder=dict(fg=.67,seed=.75,weights=[10,10,10,1,1,1],beta=.675),inputs_sha={str(p):e7.sha(p) for p in paths})
def main():
    action=sys.argv[1]
    if action=='dry':
        q=e7.read(T/'latest_checkpoint.json')
        ck=Path(q['path'])
        assert ck.stat().st_size==q['bytes']
        spec=plan(ck)
        assert len(native.geometry()[-1])==24
        print(spec['checkpoint_sha256'],list(native.assigned(2,0)),list(native.assigned(2,1)),flush=True)
        return
    meta=e7.read(T/'training_complete.json')
    assert meta['passed'] and meta['global_step']==5000 and meta['saved_checkpoint_matches_live_state'] and not meta['test_read']
    ck=Path(meta['checkpoint']['path'])
    assert ck.name=='final-step=00005000.ckpt'
    spec=plan(ck)
    digest=spec['checkpoint_sha256']
    if action=='bind':
        e7.disk()
        W.mkdir(exist_ok=True)
        e7.immutable(W/'pipeline_contract.json',spec)
        e7.immutable(O/'inference_contract.json',spec)
        return
    for path in (W/'pipeline_contract.json',O/'inference_contract.json'):
        assert e7.read(path)==json.loads(json.dumps(spec))
    if action=='_child':
        assert Path(sys.argv[sys.argv.index('--checkpoint')+1])==ck
        assert sys.argv[sys.argv.index('--sha256')+1]==digest
        # Native main would install the HDF5 hook twice.
        scope.guard_hdf5=lambda:None
        native.main()
    elif action in ('0','1'):
        lane=int(action)
        with (W/f'lane{lane}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if spec['compact']:
                from compact_infer import worker
                worker(ck,digest,lane)
            else:native.shards(ck,digest,W,2,lane)
            e7.immutable(W/f'lane{lane}.done.json',dict(checkpoint_sha256=digest,shards=list(native.assigned(2,lane))))
    elif action=='decode':
        import disk_decode
        assert all((W/f'lane{i}.done.json').exists() for i in range(2))
        with (W/'decode.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if spec['compact']:
                from compact_infer import cpu
                cpu(digest)
            else:disk_decode.decode(W,digest)
    elif action=='score' and spec['compact']:
        from compact_infer import evaluate
        evaluate(digest)
    elif action=='score':
        import numpy as np
        from physical import Validation,refs,measure,compare,sha,BOOT,SKELETON_SHA
        proof=e7.read(W/'gasp/done.json')
        assert proof['checkpoint_sha256']==digest and proof['split']==spec['split']
        for path,h in proof['artifacts'].items():
            assert (W/path).resolve().is_relative_to(W) and sha(W/path)==h
        v=Validation(len(np.load(R/'runs/pytc_gap_bridge_pilot_20261125/prediction_geometry.npz')['voxel_counts']))
        counts,labels,scores=refs(v)
        y=np.load(W/'gasp/variants/inverse_offset/labels/node_labels_0.675.npy').astype('i8')
        assert y.shape==v.gt.shape and np.all(y>=0)
        np.testing.assert_array_equal(np.load(W/'cc067/global_index.npz')['query_coordinates'],v.xyz)
        out=dict(**spec,bootstrap_replicates=len(counts),draws_sha=sha(BOOT),skeleton_sha=SKELETON_SHA,graph_sha=sha(W/'gasp/done.json'),nodes=len(y),neurons=len(v.gt_length)-1,background_nodes=int((y==0).sum()),metrics=compare(measure(v,counts,y),scores))
        e7.immutable(O/'train100_val_full.json',out)
        print(out['metrics'],flush=True)
    else:raise ValueError(action)
if __name__=='__main__':main()
