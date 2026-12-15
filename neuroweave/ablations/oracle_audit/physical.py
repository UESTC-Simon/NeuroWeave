"""No fitting. Reconstruct E13-v3 M2 on its original fragment graph; reuse paired draws."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parent
R=E.parents[1]
O=R/'runs'/E.name
A=R/'runs'
V=R/'data/base/val/seed100'
assert R==Path('/202608/202608/haojiang/NISB')
def audit(e,a):
    if e not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir') or not a or not isinstance(a[0],(str,bytes)):return
    for x in a[:2 if e=='os.rename' else 1]:
        p=Path(os.path.abspath(os.fsdecode(x)))
        if not p.is_relative_to(R):continue
        if 'test' in p.parts or 'seed101' in str(p) or '_frozen_test_' in str(p):raise PermissionError(p)
        if p.is_relative_to(R/'data') and not p.resolve().is_relative_to(V):raise PermissionError(p)
        if (e not in ('os.listdir','os.scandir','open') or e=='open' and a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)) and not p.resolve().is_relative_to(O):raise PermissionError(p)
sys.addaudithook(audit)
sys.path.append(str(R/'experiments/nisb_compliant_linker_20261206'))
from io_e13 import historical_imports,sha,read,load,BOOT,E1,LONG
historical_imports()
from physical_m2 import Decode
from ceilings import measure,compare
from selection_e13 import tier_mask
from validation_metrics import Validation,SKELETON_SHA
from run_ab_stack_verify import per_neuron_nerl
M=A/'nisb_compliant_linker_multivol_20261208/seed5/r2r3'
G=A/'pytc_backbone_gasp_20261108/grn3_raw/gasp'
def write(name,obj):
    p=O/name
    t=p.with_suffix('.pending')
    t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
    t.replace(p)
def refs(val):
    count=load(BOOT,['counts'])['counts'].astype(float)
    assert count.shape==(2000,412) and np.all(count.sum(1)==412)
    assert sha(BOOT)=='b43022ce6fe5a3afafd72be63b32f77c32dd85db03adf4a230ddc025316fccc7'
    dep=load(M/'M2_deployment.npz')
    assert sha(M/'M2_deployment.npz')==read(M/'M2_val.json')['deployment_sha256']
    assert sha(E1/'replayed_labels.npz')==read(E1/'replay_manifest.json')['label_map_sha256']
    labels={'GRN3_GASP':val.pred,'E13_v3_M2':dep['labels'].astype('i8'),'E1':load(E1/'replayed_labels.npz',['nodes'])['nodes'].astype('i8')}
    scores={k:measure(val,count,y) for k,y in labels.items()}
    np.testing.assert_allclose(scores['E13_v3_M2'][1],dep['draws'],rtol=0,atol=1e-9)
    np.testing.assert_allclose([x[0]['nerl_percent'] for x in scores.values()],[63.719581638657665,66.27488108078413,66.35259209574323],rtol=0,atol=1e-9)
    return count,labels,scores
def reconstruct():
    d=Decode()
    v=d.val
    counts,labels,scores=refs(v)
    g=d.g
    a=load(M/'M2_deployment.npz')
    policy=read(M/'M2_val.json')['selected_policy']
    small=tier_mask(a['short'],g.pool['min_voxels'][:d.n],policy['short'])
    long=tier_mask(a['long'],d.q['min_voxels'],policy['long'])
    mask=a['selected_edge_mask'].astype(bool)
    assert np.all(mask[:d.n]>=small) and np.array_equal(mask[d.n:],long)
    # The bridge legs come last. Stage B uses the same endpoint constraints; verify all output labels exactly.
    prob=np.r_[a['short']+2,a['long']+1]
    prob[:d.n][~small]=0.0
    old=g.ab.apply_detach_mask
    state={}
    def capture(*args):
        nodes,frags=old(*args)
        state.update(nodes=nodes,fragments=frags)
        return nodes,frags
    g.ab.apply_detach_mask=capture
    try:
        metrics,_=g.score(mask,prob)
    finally:g.ab.apply_detach_mask=old
    np.testing.assert_array_equal(state['nodes'],labels['E13_v3_M2'])
    nf,nz,locked,sizes=g.args[:4]
    np.testing.assert_array_equal(state['fragments'][nf[nz]],state['nodes'][nz])
    np.testing.assert_array_equal(nz,state['nodes']>0)
    p=O/'physical_map.npz'
    np.savez_compressed(p,**state,node_fragment=nf,fragment_voxels=sizes,locked=locked)
    out=dict(split='base/val/seed100',test_data_accessed=False,validation_fit_used=False,physical=metrics,exact_node_match=True,physical_map_sha256=sha(p),skeleton_sha256=SKELETON_SHA,bootstrap_sha256=sha(BOOT),deployment_sha256=sha(M/'M2_deployment.npz'),E1_sha256=sha(E1/'replayed_labels.npz'),baselines={k:s[0] for k,s in scores.items()},bootstrap_replicates=len(counts),edge_count=int(mask.sum()),bridge_legs=int(mask.sum()-small.sum()-long.sum()),policy=policy)
    write('baseline_replay.json',out)
    print(out['physical'])
if __name__=='__main__':reconstruct()
