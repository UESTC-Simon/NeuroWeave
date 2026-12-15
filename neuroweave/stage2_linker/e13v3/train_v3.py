"""Train the registered E13-v3 recipes on one or two sealed E11 volumes."""

import argparse
from dataclasses import fields
import fcntl
import pickle
from time import monotonic

import numpy as np

from common_v3 import arguments, case_path, contract, E11, EXP, SPEC, setup
from long_contract import NAMES, checked_prepared, load, publish, read, read_training_bank, sha


def assemble_short(records):
    from fit_e13 import ShortFeatures, quadrant, spread

    parts=[]
    for index,(short,visual) in enumerate(records):
        n=len(short['X'])
        hc,ha=spread(n,[(visual['rows'],visual['hc'])],49)
        m2,ma=spread(n,[(visual['rows'],visual['M2'])],198)
        volume=short['min_voxels']
        assert (ha[volume>=10000]&ma[volume>=10000]).all()
        parts.append(ShortFeatures(short['X'],hc,m2,ha,ma,volume,quadrant(short)+4*index))
    combined=ShortFeatures(**{f.name:np.concatenate([getattr(p,f.name) for p in parts]) for f in fields(ShortFeatures)})
    combined.check()
    np.testing.assert_array_equal(np.unique(combined.blocks),np.arange(4*len(records)))
    return combined


def split_folds(groups):
    return [(held,tuple(q for q in groups if q!=held)) for held in groups]


def fit_bagged(data,y,config):
    from fit_e13 import LogisticRegression, SPEC as E13_SPEC
    from models_v2 import ConflictShortModel, REG, ShortBagTrainer, fusion_matrix, weights

    assert REG['bagging']['random_seeds']==[20261126,20261127,20261128,20261129,20261130]

    class Trainer(ShortBagTrainer):
        def __init__(self):
            self.data,self.y=data,y
            self.groups=tuple(np.unique(data.blocks).tolist())
            assert len(self.groups) in (4,8)
            self.eligible=(data.volume>=10000)&(y>0)
            self.base_cache,self.level_gate_cache={},{}

    trainer=Trainer()
    config_weight=config['negative_weight']
    meta,targets,details=[],[],[]
    for held,train in split_folds(trainer.groups):
        b,s,visual,detail=trainer.level(train,config_weight)
        idx=np.flatnonzero(trainer.eligible&(data.blocks==held)&data.hc_available&data.m2_available)
        idx=idx[b.predict_proba(data.x[idx])[:,1]>=E13_SPEC['short']['gray_gate']]
        if len(idx):
            p_s=s.predict_proba(np.column_stack((data.x[idx],data.hc[idx])))[:,1]
            p_m=np.mean([fit.predict_proba(data.m2[idx])[:,1] for fit in visual],axis=0)
            meta.append(fusion_matrix(p_s,p_m,config['conflict_features']))
            targets.append(y[idx])
        details.append(dict(held=int(held),train_blocks=list(train),meta_rows=len(idx),**detail))
        print('fit bag held block',held,'rows',len(idx),flush=True)
    target=np.concatenate(targets)
    assert set(np.unique(target))=={1,2}
    fusion=LogisticRegression(**E13_SPEC['short']['fusion'],solver='lbfgs')
    fusion.fit(np.concatenate(meta),target==1,sample_weight=weights(target,config_weight) if config_weight!=1 else None)
    b,s,visual,detail=trainer.level(trainer.groups,config_weight)
    return ConflictShortModel(b,s,visual,fusion),dict(fold_details=details,final=detail,fusion_rows=len(target))


def concatenate_visual(pools,banks,labels):
    matrix,target=[],[]
    for pool,bank,y in zip(pools,banks,labels):
        rows=bank['rows']
        matrix.append(np.column_stack((pool['X'][rows],bank['R2'],bank['R3'])))
        target.append(y[rows])
    return np.concatenate(matrix),np.concatenate(target)


def main():
    args=arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    out=case_path(args.seeds,args.with_long_r2r3)
    setup('train',out,args.seeds)
    from fit_e13 import fit_models, tabular
    from models_v2 import bag_tabular
    from purity_v3 import cleaned_labels

    with (out/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_contract=contract(args.seeds,args.with_long_r2r3)
        train(args,out,run_contract,fit_models,tabular,bag_tabular,cleaned_labels)


def train(args,out,run_contract,fit_models,tabular,bag_tabular,cleaned_labels):
    banks,provenance,volumes,labels=[],[],[],[]
    branch=('short','long','bridge')
    requested=[kind for kind in SPEC['recipes'] if args.recipes in ('all',kind)]
    names=None
    for seed in args.seeds:
        run,prepared_sha=checked_prepared(seed)
        provider=EXP/E11/'candidates_e11.py'
        digest=read(run/'pipeline_contract.json')['source_sha256'][str(provider.relative_to(EXP.parent))]
        assert sha(provider)==digest
        pool={kind:load(run/(kind+'_pool.npz')) for kind in branch}
        candidate_names={kind:pool[kind]['feature_names'].tolist() for kind in ('long','bridge')}
        if names is None:
            names=candidate_names
        assert names==candidate_names, 'Training volume feature contracts differ'
        y={kind:load(run/(kind+'_training_labels.npz'),['y'])['y'] for kind in branch}
        for kind in branch:
            assert y[kind].shape==(len(pool[kind]['X']),) and np.isin(y[kind],[0,1,2]).all()
        bank,bank_sha=read_training_bank(seed,prepared_sha,pool['long'],required=args.with_long_r2r3)
        banks.append(bank)
        provenance.append(dict(seed=seed,e11_prepared_sha256=prepared_sha,bridge_provider_sha256=digest,
                               long_r2r3_receipt_sha256=bank_sha))
        volumes.append((pool,load(run/'short_vision.npz')))
        labels.append(y)
    short=assemble_short([(p['short'],v) for p,v in volumes])
    long,bridge=[np.concatenate([p[k]['X'] for p,_ in volumes]) for k in ('long','bridge')]
    marker=out/'contract.json'
    if marker.is_file():
        old=read(marker)
        assert old['recipe']==run_contract
        # Descriptor seals may become available after the CPU-long control is sealed.
        assert all({k:v for k,v in a.items() if k!='long_r2r3_receipt_sha256'}==
                   {k:v for k,v in b.items() if k!='long_r2r3_receipt_sha256'}
                   for a,b in zip(old['volumes'],provenance,strict=True))
        if args.with_long_r2r3:
            assert old['volumes']==provenance
    else:
        publish(marker,dict(recipe=run_contract,volumes=provenance))
    for kind in requested:
        started=monotonic()
        config=SPEC['recipes'][kind]
        model_file,receipt=out/(kind+'.pkl'),out/(kind+'_fit.json')
        if receipt.is_file():
            sealed=read(receipt)
            assert sha(model_file)==sealed['model_sha256'] and sha(marker)==sealed['contract_sha256']
            continue
        print('fit begin',kind,args.seeds,'with long descriptors',args.with_long_r2r3,flush=True)
        y=labels
        purity=[]
        if config['purity']:
            y=[]
            for seed,entry,baseline,(pools,_) in zip(args.seeds,provenance,labels,volumes):
                clean,seal=cleaned_labels(seed,out/f'purity_seed{seed}',entry['e11_prepared_sha256'],baseline,pools)
                y.append(clean)
                purity.append(seal)
        ys,yl,yb=[np.concatenate([x[k] for x in y]) for k in branch]
        if config['bag']:
            s,sd=fit_bagged(short,ys,config)
            l,ld=bag_tabular(long,yl,'long')
            b,bd=bag_tabular(bridge,yb,'bridge')
            models=dict(short=s,long=l,bridge=b,names=names)
            fit=dict(short=sd,long=ld,bridge=bd)
        else:
            models,fit=fit_models(short,ys,long,yl,bridge,yb,names)
        if args.with_long_r2r3:
            x,z=concatenate_visual([p['long'] for p,_ in volumes],banks,[v['long'] for v in y])
            fit_tabular=bag_tabular if config['bag'] else tabular
            models['long_enhanced'],fit['long_enhanced']=fit_tabular(x,z,'long')
            models['long_enhanced_names']=names['long']+list(NAMES)
        publish(model_file,pickle.dumps(models,protocol=5))
        publish(receipt,dict(recipe=kind,config=config,seeds=list(args.seeds),volume_receipts=provenance,
                             training_blocks={str(4*i+q):[seed,q] for i,seed in enumerate(args.seeds) for q in range(4)},
                             purity=purity,fit=fit,contract_sha256=sha(marker),model_sha256=sha(model_file),
                             validation_fit_used=False,test_data_accessed=False,gpu_hours=0,
                             elapsed_seconds=monotonic()-started))
        print('fit complete',kind,round(monotonic()-started,2),flush=True)


if __name__=='__main__':
    main()
