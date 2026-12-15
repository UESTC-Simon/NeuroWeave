"""Reuse the validated dense overlap scanner and apply cleaning per volume."""

from pathlib import Path

import numpy as np

from long_contract import load, publish, read, save, sha, training_source


def demote(y, ids, good):
    members=ids>0
    assert (ids>=0).all() and (ids<len(good)).all()
    keep=np.all(good[ids]|~members,axis=1)
    result=y.copy()
    result[(y==1)&~keep]=0
    return result


def cleaned_labels(seed, directory, prepared_sha, labels, pools):
    import purity_v2 as scanner

    directory.mkdir(exist_ok=True)
    receipt=directory/'purity.json'
    product=directory/'labels.npz'
    source=sha(Path(scanner.__file__))
    if receipt.is_file():
        seal=read(receipt)
        assert seal['prepared_sha256']==prepared_sha and seal['scanner_sha256']==source
        assert seal['seed']==seed and seal['labels_sha256']==sha(product)
        return load(product),seal
    run,dense=training_source(seed)
    plan=directory/'scan_contract.json'
    expected=dict(seed=seed,prepared_sha256=prepared_sha,scanner_sha256=source)
    if plan.is_file():
        assert read(plan)==expected
    else:
        publish(plan,expected)
    original=scanner.TRAIN,scanner.TRAIN_DATA,scanner.OUT,scanner.save
    try:
        scanner.TRAIN,scanner.TRAIN_DATA,scanner.OUT=run,dense,directory
        scanner.save=lambda name,**arrays: save(directory/name,**arrays)
        lut,sizes=scanner.lut_and_sizes(load)
        scanner.scan(lut,sizes,0,1)
    finally:
        scanner.TRAIN,scanner.TRAIN_DATA,scanner.OUT,scanner.save=original
    parts=[load(p) for p in sorted(directory.glob('overlap_??.npz'))]
    np.testing.assert_array_equal([p['x_start'].item() for p in parts],np.arange(0,3000,256))
    np.testing.assert_array_equal([p['x_stop'].item() for p in parts],np.minimum(np.arange(256,3073,256),3000))
    np.testing.assert_array_equal(np.sum([p['volume'] for p in parts],axis=0)[1:],sizes[1:])
    key,inverse=np.unique(np.concatenate([p['key'] for p in parts]),return_inverse=True)
    count=np.zeros(len(key),np.uint64)
    np.add.at(count,inverse,np.concatenate([p['counts'] for p in parts]))
    segments=(key//65536).astype(int)
    top,total=np.zeros((2,len(sizes)),np.uint64)
    np.maximum.at(top,segments,count)
    np.add.at(total,segments,count)
    assert (total[1:]<=sizes[1:]).all()
    good=(total>0)&(100*top>=99*total)
    results={}
    counts={}
    for kind in ('short','long','bridge'):
        pool=pools[kind]
        ids=pool['sequence'] if kind=='bridge' else np.column_stack((pool['p1'],pool['p2']))
        assert (sizes[ids[ids>0]]>0).all()
        y=labels[kind]
        clean=demote(y,ids,good)
        use=pool['min_voxels']>=10000 if kind=='short' else np.ones(len(y),bool)
        results[kind]=clean
        counts[kind]=dict(before=np.bincount(y[use],minlength=3).tolist(),
                          after=np.bincount(clean[use],minlength=3).tolist())
    save(product,**results)
    save(directory/'overlap.npz',dominant_gt_count=top,nonzero_gt_count=total,passed=good)
    seal=dict(seed=seed,prepared_sha256=prepared_sha,scanner_sha256=source,labels_sha256=sha(product),
              overlap_sha256=sha(directory/'overlap.npz'),threshold=.99,eligible_label_counts=counts)
    publish(receipt,seal)
    return results,seal
