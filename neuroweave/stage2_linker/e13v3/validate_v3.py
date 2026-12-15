"""Evaluate frozen E13-v3 models with the archived E13 physical and bootstrap contracts."""

import argparse
import fcntl
import pickle
from time import monotonic

import numpy as np

from common_v3 import arguments, case_path, contract, E13, RUN, SPEC, setup
from long_contract import HISTORICAL, NAMES, load, publish, read, read_validation_bank, save, sha, space


def paired(after,before):
    a,ad=after
    b,bd=before
    assert ad.shape==bd.shape==(2,2000)
    diff=ad-bd
    return dict(nerl_delta_pp=a['nerl_percent']-b['nerl_percent'],
                nerl_ci95_pp=np.quantile(diff[0],[.025,.975]).tolist(),
                voi_delta=a['voi']-b['voi'],voi_ci95=np.quantile(diff[1],[.025,.975]).tolist())


def predict(models,x,long,routes,bank):
    assert models['names']['long']==long['feature_names'].tolist()
    assert models['names']['bridge']==routes['feature_names'].tolist()
    short,coverage=models['short'].predict(x)
    p=models['long'].predict(long['X'])
    if bank is not None:
        assert models['long_enhanced_names']==models['names']['long']+list(NAMES)
        rows=bank['rows']
        assert len(rows)==len(np.unique(rows)) and (rows>=0).all() and (rows<len(p)).all()
        xx=np.column_stack((long['X'][rows],bank['R2'],bank['R3']))
        p[rows]=models['long_enhanced'].predict(xx)
    result=dict(short=short,long=p,bridge=models['bridge'].predict(routes['X']))
    assert all(np.isfinite(v).all() for v in result.values())
    return result,coverage


def stability(calibration,selected):
    results=[]
    for q in range(4):
        policy,steps=calibration.select(f'without_{q}')
        scope=f'only_{q}'
        local=calibration.measure(policy)['scores'][scope]
        shared=calibration.measure(selected)['scores'][scope]
        results.append(dict(held_quadrant=q,policy=policy.record(),choices=steps,held_nerl=local,
                            held_global_policy_nerl=shared,held_nerl_delta_pp=local-shared,
                            global_policy_equal=policy==selected))
    return results


def validate(args,out,expected):
    from io_e13 import BOOT, LONG, SPEC as E13_SPEC, historical_imports, recipe_digest
    from selection_e13 import Calibration, Decisions, InducedScore
    from validate_e13 import PhysicalReplay, ranking_report, restore_e1, short_assets

    historical_imports()
    from candidates_e11 import bridges
    from physical_m2 import Decode

    marker=out/'contract.json'
    plan=read(marker)
    assert plan['recipe']==expected
    assert [entry['seed'] for entry in plan['volumes']]==list(args.seeds)
    d=Decode()
    np.testing.assert_array_equal(d.counts,load(BOOT,['counts'])['counts'])
    e1_labels,_,e1_sha=restore_e1(d)
    e13_dir=RUN/E13
    e13=read(e13_dir/'frozen_linker.json')
    assert e13['recipe_sha256']==recipe_digest()
    e13_npz=e13_dir/'val_deployment.npz'
    assert sha(e13_npz)==e13['val_deployment_sha256']
    sealed=load(e13_npz)
    refs={'E13':d.measure(sealed['labels']),'E1':d.measure(e1_labels)}
    np.testing.assert_array_equal(refs['E13'][1],sealed['e13_draws'])
    np.testing.assert_array_equal(refs['E1'][1],sealed['historical_draws'])
    assert refs['E13'][0]['nerl_percent']==e13['validation_metric']['nerl_percent']
    assert refs['E1'][0]['nerl_percent']==E13_SPEC['bootstrap']['reference_nerl_percent']
    pool,x,y=short_assets(d)
    long=load(LONG/'long_features.npz')
    for key in ('p1','p2'):
        np.testing.assert_array_equal(long[key],d.q[key])
    np.testing.assert_array_equal(long['source_candidate_index'],d.q['source'])
    routes=bridges(pool,d.g.geom['voxel_counts'])
    val=d.val
    blocks=2*(val.xyz[:,0]>=1500)+(val.xyz[:,1]>=1500)
    scopes={key:InducedScore(val.gt,val.edges,val.xyz,val.weights,subset)
            for q in range(4) for key,subset in ((f'without_{q}',blocks!=q),(f'only_{q}',blocks==q))}
    bank=read_validation_bank() if args.with_long_r2r3 else None
    coverage=None
    if bank is not None:
        rows=bank['rows']
        eligible=d.shell&(d.q['min_voxels']>=10000)
        assert eligible[rows].all()
        coverage=dict(covered=int(len(rows)),eligible=int(eligible.sum()),
                      fraction=float(len(rows)/eligible.sum()),bank_sha256=sha(HISTORICAL/'features.npz'),
                      archive_gate_coverage_incomplete=True)
    references=dict(E1=refs['E1'][0],E13=refs['E13'][0],e1_archive_sha256=e1_sha,
                    e13_deployment_sha256=e13['val_deployment_sha256'],draws_sha256=sha(BOOT))
    outcomes={}
    for kind in SPEC['recipes']:
        if args.recipes not in ('all',kind):
            continue
        tick=monotonic()
        receipt=read(out/(kind+'_fit.json'))
        model_path=out/(kind+'.pkl')
        assert receipt['contract_sha256']==sha(marker) and receipt['model_sha256']==sha(model_path)
        assert receipt['recipe']==kind and receipt['config']==SPEC['recipes'][kind]
        assert not receipt['validation_fit_used'] and not receipt['test_data_accessed']
        if args.with_long_r2r3:
            assert all(v['long_r2r3_receipt_sha256'] for v in receipt['volume_receipts'])
        probabilities,short_coverage=predict(pickle.loads(model_path.read_bytes()),x,long,routes,bank)
        selector=Decisions(pool,d.q,routes,probabilities)
        replay=PhysicalReplay(d.g,selector)
        calibration=Calibration(replay,scopes)
        selected,progression=calibration.select('full')
        held=stability(calibration,selected)
        physical,labels,mechanics=replay(selected)
        edge,_,bridge,_=selector.apply(selected)
        scores=d.measure(labels)
        assert not mechanics['broken_bridge_count']
        assert physical['nerl_percent']==scores[0]['nerl_percent']
        bitwise_replay=kind=='M0' and args.seeds==(5,) and bank is None
        if bitwise_replay:
            frozen_path=e13_dir/'training_models.pkl'
            assert sha(frozen_path)==e13['model_sha256']
            frozen,_=predict(pickle.loads(frozen_path.read_bytes()),x,long,routes,None)
            for name in probabilities:
                np.testing.assert_array_equal(probabilities[name],frozen[name])
            np.testing.assert_array_equal(edge,sealed['selected_edge_mask'])
            np.testing.assert_array_equal(bridge,sealed['bridge_rows'])
            np.testing.assert_array_equal(labels,sealed['labels'])
            np.testing.assert_array_equal(scores[1],sealed['e13_draws'])
            assert selected.record()==e13['validation_thresholds'] and scores[0]==refs['E13'][0]
        deployment=out/(kind+'_deployment.npz')
        save(deployment,labels=labels,draws=scores[1],selected_edge_mask=edge,bridge_rows=bridge,
             **probabilities)
        report=dict(recipe=kind,seeds=list(args.seeds),with_long_r2r3=args.with_long_r2r3,training=receipt,
                    coverage_short=short_coverage,coverage_long_r2r3=coverage,physical=physical,
                    metrics=scores[0],mechanics=mechanics,selected_policy=selected.record(),
                    selection_progression=progression,four_fold_stability=held,
                    threshold_grid=[dict(policy=k.record(),**record) for k,record in calibration.cache.items()],
                    ranking=ranking_report(d,probabilities,x,y,routes),
                    paired={name:paired(scores,value) for name,value in refs.items()},references=references,
                    deployment_sha256=sha(deployment),M0_seed5_bitwise_reproduced=bitwise_replay,
                    elapsed_seconds=monotonic()-tick)
        publish(out/(kind+'_val.json'),report)
        outcomes[kind]={k:v for k,v in report.items() if k!='threshold_grid'}
        print('validated',kind,physical['nerl_percent'],physical['voi'],flush=True)
    path=out/('e13_v3_report.json' if args.recipes=='all' else 'e13_v3_'+args.recipes+'_report.json')
    publish(path,dict(recipe_contract=expected,references=references,recipes=outcomes,
                      validation_fit_used=False,test_data_accessed=False,gpu_hours=0,
                      free_gib_at_seal=space()/2**30))
    publish(path.with_suffix('.json.sha256'),(sha(path)+'  '+path.name+'\n').encode())


def main():
    args=arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    out=case_path(args.seeds,args.with_long_r2r3)
    setup('val',out,args.seeds)
    with (out/'validate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        validate(args,out,contract(args.seeds,args.with_long_r2r3))


if __name__=='__main__':
    main()
