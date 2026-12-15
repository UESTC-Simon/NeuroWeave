"""Read-only eight-row equivalence against the historical path and BF16 archive."""

import os
from time import monotonic

import numpy as np

from extract_long import Crops, legacy, models
from long_contract import ARCHIVE, CHECKPOINTS, HISTORICAL, LEGACY, LONG, NAME, ROOT, RUN
from long_contract import guard, publish, read_validation_bank, save, sha, space


def compare(current, reference, names):
    difference=np.abs(current.astype(np.float64)-reference)
    scale=np.maximum(np.max(np.abs(reference),axis=0),1e-6)
    worst=np.argsort(-np.max(difference/scale,axis=0))[:5]
    return dict(max_abs=float(difference.max()),p50_p95_p99_abs=np.quantile(difference,[.5,.95,.99]).tolist(),
                equal_values=int(np.count_nonzero(current==reference)),
                max_abs_by_column=np.max(difference,axis=0).tolist(),
                largest_relative_columns=[
                    dict(name=names[i],max_abs=float(difference[:,i].max()),
                         reference_max_abs=float(scale[i])) for i in worst])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=monotonic()
    out=RUN/NAME/'cpu_equivalence'
    image=ROOT/'data/base/val/seed100/data.zarr/img'
    gasp=RUN/'pytc_backbone_gasp_20261108/grn3_raw/gasp'
    space()
    out.mkdir(parents=True,exist_ok=True)
    guard(out,(image,),(ARCHIVE,LONG,gasp,*(p[0] for p in CHECKPOINTS.values())))
    impl=legacy()
    torch=impl.torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device=torch.device('cpu')
    bank=read_validation_bank()
    original=impl.LongArchive()
    rng=np.random.default_rng(20261208)
    chosen=np.sort(rng.choice(bank['rows'][(original.size[bank['rows']]>=10000)],8,replace=False))
    pool={**original.pool,'xyz1_local':original.ends[:,0],'xyz2_local':original.ends[:,1]}
    current=Crops(pool,chosen,gasp,image,impl.region_masks)
    historical=impl.Crops(original,chosen,False)
    nets=models(impl,device)
    outputs={'R2':[],'R3':[]}
    for start in (0,4):
        old=[historical[i] for i in range(start,start+4)]
        new=[current[i] for i in range(start,start+4)]
        for a,b in zip(old,new):
            for j in (0,1,2,4,5):
                np.testing.assert_array_equal(a[j],b[j])
            for m,n in zip(a[3],b[3]):
                np.testing.assert_array_equal(m,n)
        batch=impl.collate(new)
        ref_batch=impl.collate(old)
        for i,j in zip(batch,ref_batch):
            for a,b in (zip(i,j) if isinstance(i,list) else ((i,j),)):
                np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        ids,actual=impl.batch_features(nets,batch,device)
        ref_ids,expected=impl.batch_features(nets,ref_batch,device)
        np.testing.assert_array_equal(ids,ref_ids)
        for route in outputs:
            assert np.isfinite(actual[route]).all()
            np.testing.assert_array_equal(actual[route],expected[route])
            outputs[route].append(actual[route])
        print('CPU equivalence verified batch',ids.tolist(),'seconds',round(monotonic()-started,2),flush=True)
    index={int(row):i for i,row in enumerate(bank['rows'])}
    selected=[index[int(row)] for row in chosen]
    comparison={}
    values={}
    for route,parts in outputs.items():
        actual=np.concatenate(parts)
        archived=bank[route][selected]
        comparison[route]=compare(actual,archived,bank[route+'_names'].tolist())
        values[route]=actual
        values['archived_'+route]=archived
    parts=sorted(HISTORICAL.glob('part_*.npz'))
    stamps=np.array([p.stat().st_mtime for p in parts])
    assert (np.diff(stamps)>0).all()
    counts=np.array([len(impl.npz(p,['rows'])['rows']) for p in parts])
    assert counts.sum()==15658
    elapsed=stamps[-1]-stamps[0]
    rates=np.diff(stamps)/counts[1:]
    prediction=float(elapsed/counts[1:].sum()*28254)
    save(out/'cpu_equivalence_rows.npz',rows=chosen,**values)
    report=dict(rows=chosen.tolist(),numpy_dtype='float32',columns={k:len(v[0]) for k,v in values.items()
        if not k.startswith('archived')},input_tensors_bitwise_equal=True,
        legacy_cpu_fp32_descriptors_bitwise_equal=True,nonfinite_count=0,
        cpu_fp32_vs_archived_gpu_bf16=comparison,
        archived_bank_sha256=sha(HISTORICAL/'features.npz'),
        historical_bf16_source_sha256=sha(ARCHIVE/'long_oof_r2_r3.npz'),
        h100_estimate=dict(seed5_rows=28254,archive_rows=int(counts.sum()),archive_timed_rows=int(counts[1:].sum()),
                           archive_seconds=float(elapsed),estimated_seconds=prediction,
                           estimated_card_hours=prediction/3600,
                           per_row_seconds_p10_p90=np.quantile(rates,[.1,.9]).tolist(),
                           basis='Archived single-H100 elapsed between sealed shards, same crop and model contract.'),
        test_data_accessed=False,validation_fit_used=False,gpu_hours=0,
        elapsed_seconds=monotonic()-started)
    publish(out/'cpu_equivalence_report.json',report)
    path=out/'cpu_equivalence_report.json'
    publish(path.with_suffix('.json.sha256'),(sha(path)+'  '+path.name+'\n').encode())


if __name__=='__main__':
    main()
