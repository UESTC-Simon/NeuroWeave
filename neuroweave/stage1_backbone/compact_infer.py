"""One raw shard per GPU lane at a time. Retire that raw file only once all child blocks verify."""
from pathlib import Path
import time,os,sys,json,subprocess,fcntl,shutil,hashlib
import numpy as np
from stream_decode import O,E,R,LIVE,Q,pack,ready,read,write,ensure,sha,GIB,solve,eng
def qualified():
    p=Q/'decoded.json'
    if not p.is_file():return False
    z=read(p)
    return z['canonical_disagreements']==0 and z['background_mask_equal'] and z['node_count']==784783 and z['source_sha']==sha(E/'stream_decode.py') and z['checkpoint']==eng.MANIFEST['checkpoint_sha256']
def one(ck,digest,i):
    import disk_native as n
    assert qualified() and 0<=i<24
    _,_,rows=n.geometry()
    W=O/'full'
    receipt=LIVE/f'raw_{i:02}.json'
    group=list(range(i*4,min(i*4+4,94)))
    def complete():
        return all(ready(LIVE,j,digest) for j in group)
    with (LIVE/f'raw_{i:02}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            assert read(receipt)['checkpoint']==digest and complete()
            return
        ensure(9*GIB)
        scratch=LIVE/f'input_{i:02}'
        scratch.mkdir(exist_ok=True)
        assert scratch.resolve()==scratch and scratch.parent==LIVE and not scratch.is_symlink()
        input_meta=scratch/'source.json'
        if not input_meta.exists():
            work=scratch/('attempt_'+str(time.time_ns()))
            work.mkdir()
            args=[sys.executable,'-Bu',str(E/'infer.py'),'_child','--checkpoint',str(ck),'--sha256',digest,'--dir',str(work),'--shard',str(i),'--limit',str(7*GIB)]
            with (W/f'tta8-{i:02}.log').open('ab') as log:
                subprocess.run(args,env=n.native_env(),stdout=log,stderr=subprocess.STDOUT,check=True)
            files=list(work.rglob(Path(rows[i]['path']).name))
            assert len(files)==1 and files[0].parent.name.endswith('.chunks')
            p=files[0]
            assert p.resolve().is_relative_to(work) and p.stat().st_nlink==1
            write(input_meta,dict(path=str(p),sha256=sha(p),checkpoint=digest))
        src=read(input_meta)
        p=Path(src['path'])
        assert src['checkpoint']==digest and p.resolve().is_relative_to(scratch) and not p.is_symlink()
        if p.exists():
            assert p.name==Path(rows[i]['path']).name and src['sha256']==sha(p)
            for j in group:pack(LIVE,j,p,digest)
        assert complete()
        proof=dict(checkpoint=digest,shard=i,slabs=group,raw_sha=src['sha256'],verified=True)
        write(receipt,proof)
        if p.exists():
            assert p.parent.name.endswith('.chunks') and p.resolve().is_relative_to(LIVE) and p.stat().st_nlink==1 and p.is_file()
            p.unlink()
def worker(ck,digest,lane):
    import torch
    from disk_native import assigned
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    assert qualified()
    LIVE.mkdir(exist_ok=True)
    for i in assigned(2,lane):
        one(ck,digest,i)
def cpu(digest):
    assert qualified()
    assert all(read(LIVE/f'raw_{i:02}.json')['checkpoint']==digest for i in range(24))
    solve(LIVE,digest,False)
def evaluate(digest):
    from physical import Validation,refs,compare,measure,sha,BOOT,SKELETON_SHA
    p=LIVE/'decoded.json'
    r=read(p)
    assert r['checkpoint']==digest and r['nodes_sha']==sha(LIVE/'nodes.npy')
    v=Validation(len(np.load(R/'runs/pytc_gap_bridge_pilot_20261125/prediction_geometry.npz')['voxel_counts']))
    np.testing.assert_array_equal(v.xyz,eng.load(eng.CACHE[.67]/'global_index.npz')['query_coordinates'])
    counts,refs_y,base=refs(v)
    y=np.load(LIVE/'nodes.npy').astype('i8')
    assert len(y)==len(v.gt)==784783
    rec=dict(**read(O/'inference_contract.json'),bootstrap_replicates=len(counts),draws_sha=sha(BOOT),skeleton_sha=SKELETON_SHA,nodes=len(y),neurons=len(v.gt_length)-1,background_nodes=int((y==0).sum()),metrics=compare(measure(v,counts,y),base),decoded_sha=sha(p),baseline_parity=read(Q/'decoded.json'))
    write(O/'train100_val_full.json',rec)
    print(rec['metrics'],flush=True)
