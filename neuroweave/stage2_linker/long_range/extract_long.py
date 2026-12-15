"""Bounded, resumable R2+R3 inference on one sealed E11 training volume."""

import argparse
from functools import lru_cache
import fcntl
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from long_contract import (CHECKPOINTS, EXP, LEGACY, NAME, R2_NAMES,
                           R3_NAMES, RUN, check_bank, checked_prepared, eligible, guard, load,
                           publish, read, read_training_bank, save, sha, space,
                           training_source)

SHAPE = (3000,3000,1350)
PATCH = (112,112,64)
SLAB = 32
HERE = Path(__file__).resolve().parent


def legacy():
    for name in (LEGACY,'pytc_gap_bridge_pilot_20261125','pytc_visual_fusion_20261126',
                 'pytc_gain_aware_linking_20261126','pytc_large_seg_linking_20261126',
                 'pytc_ab_stack_verify_20261126','pytc_long_gap_1000nm_20261126'):
        path=str(EXP/name)
        if path not in sys.path:
            sys.path.append(path)
    import eval_gap_complementary_fusion as impl

    assert tuple(impl.LONG_SHAPE)==PATCH and tuple(impl.VOLUME_SHAPE)==SHAPE
    assert tuple(impl.R2_NAMES)==R2_NAMES and tuple(impl.R3_NAMES)==R3_NAMES
    assert impl.CKPT=={k:v[0] for k,v in CHECKPOINTS.items()}
    return impl


def selection(lo,hi):
    return tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))


class Volume:
    def __init__(self,gasp,image):
        from affinity_bridge import BlockReader
        from numcodecs import blosc
        import zarr

        self.gasp=gasp
        lookup=load(gasp/'fragment_index.npz',['lookup','vertices'])
        raw=lookup['lookup']
        regions=np.load(gasp/'variants/inverse_offset/labels/beta_0.675.npy',allow_pickle=False)
        assert raw[0]==0 and len(regions)==int(raw.max())==len(lookup['vertices'])
        np.testing.assert_array_equal(raw[lookup['vertices']],np.arange(1,len(regions)+1))
        self.lut=np.zeros(len(raw),np.uint32)
        fg=raw!=0
        self.lut[fg]=regions[raw[fg]-1]+1
        self.labels_reader=BlockReader(160*2**20)
        blosc.set_nthreads(1)
        self.em=zarr.open_array(str(image),mode='r')
        assert self.em.shape==(*SHAPE,1) and self.em.dtype==np.uint8
        self.chunks=np.array(self.em.chunks[:3])
        self.em_chunk=lru_cache(maxsize=12)(self.read_em_chunk)

    def read_em_chunk(self,key):
        lo=np.array(key)*self.chunks
        return self.em[(*selection(lo,lo+self.chunks),0)]

    def image(self,lo,hi):
        dst=np.empty(tuple(hi-lo),np.uint8)
        for key in product(*(range(a,b+1) for a,b in zip(lo//self.chunks,(hi-1)//self.chunks))):
            start=np.array(key)*self.chunks
            a,b=np.maximum(lo,start),np.minimum(hi,start+self.chunks)
            dst[selection(a-lo,b-lo)]=self.em_chunk(key)[selection(a-start,b-start)]
        return dst

    def labels(self,lo,hi):
        dst=np.empty(tuple(hi-lo),np.uint32)
        for slab in range(lo[0]//SLAB,(hi[0]-1)//SLAB+1):
            origin=np.array([slab*SLAB,0,0])
            a,b=lo.copy(),hi.copy()
            a[0],b[0]=max(a[0],origin[0]),min(b[0],origin[0]+SLAB)
            self.labels_reader.copy(self.gasp/'fragments'/f'slab_{slab:03d}.h5',origin,a,b,dst,lo,lut=self.lut)
        return dst


class Crops:
    def __init__(self,pool,rows,gasp,image,region_masks):
        self.pool,self.rows=pool,rows
        self.gasp,self.image=gasp,image
        self.region_masks=region_masks
        self.volume=None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        if self.volume is None:
            self.volume=Volume(self.gasp,self.image)
        row=int(self.rows[index])
        a,b=(self.pool[k][row].astype(np.int64) for k in ('xyz1_local','xyz2_local'))
        shape=np.asarray(PATCH)
        origin=(a+b)//2-shape//2
        low,high=np.maximum(origin,0),np.minimum(origin+shape,SHAPE)
        ends=np.stack((a,b))-origin
        if not np.all((ends>=0)&(ends<shape)):
            raise ValueError(f'Endpoints outside historical crop at row {row}')
        roi=selection(low-origin,high-origin)
        valid=np.zeros(PATCH,bool)
        valid[roi]=True
        original=self.volume.labels(low,high)
        p,q=(self.pool[k][row] for k in ('p1','p2'))
        labels=np.zeros(PATCH,np.uint8)
        labels[roi]=np.select((original==p,original==q,original!=0),(1,2,4),0)
        raw=np.pad(self.volume.image(low,high),tuple(zip(low-origin,origin+shape-high)),mode='edge')
        masks,div,unit,bg=self.region_masks(labels,ends,valid)
        return row,raw,masks[3],(*masks[:3],div),unit,bg


def models(impl,device):
    for path,digest in CHECKPOINTS.values():
        assert sha(path)==digest, path
    nets,metadata=impl.checkpoints(True,True,device)
    assert {k:v['sha256'] for k,v in metadata.items()}=={k:v[1] for k,v in CHECKPOINTS.items()}
    return nets


def paths_for(seed):
    out=RUN/NAME/f'seed{seed}'
    run,data=training_source(seed)
    return out,run,data/'data.zarr/img'


def training_contract(seed, run, image, rows, prepared_sha, impl):
    # R2/R3 use the already scored, affinity-derived endpoints. The historical forward
    # uses EM and GASP pooling masks, so no affinity tensor is needed a second time.
    paths=[run/'long_pool.npz',run/'gasp/fragment_index.npz',
           run/'gasp/variants/inverse_offset/labels/beta_0.675.npy',image/'.zarray']
    paths.extend(sorted((run/'gasp/fragments').glob('slab_*.done.json')))
    assert len(paths)==98, 'Expected the 94 sealed fragment slab receipts'
    for proof in paths[4:]:
        slab=proof.with_name(proof.name.removesuffix('.done.json')+'.h5')
        assert sha(slab)==read(proof)['sha256'], slab
    return dict(seed=seed,split=f'train_100/train/seed{seed}',prepared_sha256=prepared_sha,
                long_pool_sha256=sha(paths[0]),input_sha256={str(p):sha(p) for p in paths},
                rows_sha256=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest(),
                rows=len(rows),checkpoints={k:v[1] for k,v in CHECKPOINTS.items()},
                precision='cuda_bf16_autocast',legacy_source_sha256=sha(Path(impl.__file__)),
                extractor_sha256=sha(Path(__file__)),contract_sha256=sha(HERE/'long_contract.py'),
                batch_size=4,part_size=512)


def group(out,pool,rows,contract,impl,nets,device,gasp,image):
    import torch

    pending=out/'contract.json'
    if pending.is_file():
        assert read(pending)==contract, 'Existing shards belong to another input or recipe'
    else:
        publish(pending,contract)
    signature=sha(pending)
    started=monotonic()
    parts=[]
    for offset in range(0,len(rows),contract['part_size']):
        wanted=rows[offset:offset+contract['part_size']]
        path=out/f'part_{offset:06d}.npz'
        seal=path.with_suffix('.json')
        if seal.is_file():
            assert read(seal)==dict(contract_sha256=signature,sha256=sha(path),rows=len(wanted))
            check_bank(load(path),wanted,pool)
            parts.append(path)
            continue
        crops=Crops(pool,wanted,gasp,image,impl.region_masks)
        loader=torch.utils.data.DataLoader(crops,batch_size=4,num_workers=2,pin_memory=True,
                                           prefetch_factor=1,collate_fn=impl.collate)
        ids,features=[],{k:[] for k in CHECKPOINTS}
        for batch in loader:
            row,result=impl.batch_features(nets,batch,device)
            ids.append(row)
            for k in features:
                features[k].append(result[k])
        result={k:np.concatenate(v) for k,v in features.items()}
        result.update(rows=np.concatenate(ids),R2_names=R2_NAMES,R3_names=R3_NAMES,
                      **{k:pool[k][wanted] for k in ('p1','p2','xyz1_local','xyz2_local')})
        check_bank(result,wanted,pool)
        save(path,**result)
        publish(seal,dict(contract_sha256=signature,sha256=sha(path),rows=len(wanted)))
        parts.append(path)
        print('long descriptors',offset+len(wanted),'/',len(rows),'seconds',round(monotonic()-started,2),flush=True)
    banks=[load(p) for p in parts]
    fields=('rows','R2','R3','p1','p2','xyz1_local','xyz2_local')
    bank={k:np.concatenate([part[k] for part in banks]) for k in fields}
    bank.update(R2_names=R2_NAMES,R3_names=R3_NAMES)
    check_bank(bank,rows,pool)
    target=out/'long_r2r3.npz'
    save(target,**bank)
    receipt=out/'long_r2r3_sealed.json'
    seal={**contract,'plan_sha256':signature,'data_sha256':sha(target),
          'elapsed_seconds_this_attempt':monotonic()-started,'parts_sha256':{p.name:sha(p) for p in parts}}
    payload=(json.dumps(seal,indent=2,allow_nan=False)+'\n').encode()
    digest=hashlib.sha256(payload).hexdigest()
    publish(out/'long_r2r3_sealed.json.sha256',(digest+'  '+receipt.name+'\n').encode())
    publish(receipt,payload)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed',type=int,choices=(5,6),required=True)
    cli.add_argument('--check-inputs',action='store_true')
    cli.add_argument('--device',choices=('cuda',),help='Run inside an existing single-H100 allocation')
    args=cli.parse_args()
    if bool(args.device)==args.check_inputs:
        cli.error('Choose exactly one of --check-inputs or --device cuda')
    out,run,image=paths_for(args.seed)
    space()
    out.mkdir(parents=True,exist_ok=True)
    guard(out,(image,),(run,*(p[0] for p in CHECKPOINTS.values())))
    with (out/'extract.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _,prepared_sha=checked_prepared(args.seed,subset=('candidates_done',))
        pool=load(run/'long_pool.npz')
        rows=eligible(pool)
        assert len(rows)>0
        if args.seed==5:
            assert len(rows)==28254
        impl=legacy()
        contract=training_contract(args.seed,run,image,rows,prepared_sha,impl)
        if args.check_inputs:
            for model,digest in CHECKPOINTS.values():
                assert sha(model)==digest
            crops=Crops(pool,rows[:1],run/'gasp',image,impl.region_masks)
            crops[0]
            publish(out/'inputs_checked.json',dict(rows=len(rows),prepared_sha256=prepared_sha,
                                                  contract=contract,smoke_crop_row=int(rows[0])))
            print(f'seed{args.seed}: {len(rows)} sealed eligible rows, first crop passed',flush=True)
            return
        import torch

        torch.set_num_threads(1)
        if torch.cuda.device_count()!=1 or 'H100' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Expected exactly one assigned H100')
        device=torch.device('cuda:0')
        bank,_=read_training_bank(args.seed,prepared_sha,pool,required=False)
        if bank is None:
            group(out,pool,rows,contract,impl,models(impl,device),device,run/'gasp',image)


if __name__=='__main__':
    main()
