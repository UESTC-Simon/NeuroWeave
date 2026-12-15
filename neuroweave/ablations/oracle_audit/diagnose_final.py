"""Read-only post-score diagnosis on all validation skeleton queries."""
from whole_score import D, Score, np, sha, json, Path
from backbone_losses import Audit


def diagnose():
    assert __debug__
    def read(n):return json.loads((D/n).read_bytes())
    source=['train100_val_full.json','full_crosscheck.json','train100_loss_audit.json',
            'compact_live/nodes.npy','metric_vectors.npz','final_release.json']
    evidence={n:sha(D/n) for n in source}
    sealed=read(source[0])
    assert sealed['split']=='base/val/seed100' and not sealed['validation_fit_used'] and not sealed['test_data_accessed']
    assert not read('final_release.json')['snapshot']['nisb_active']
    assert read('full_crosscheck.json')['input_sha256']['train100_val_full.json']==evidence[source[0]]
    b=Audit()
    s=b.s
    live=np.load(D/'compact_live/nodes.npy').astype('i8')
    old=s.ref['GRN3_GASP']
    gt=s.gt
    parts=b.parts(live)
    base=b.parts(old)
    delta=(parts[1]-base[1])*100/b.total
    observed=read('train100_loss_audit.json')['paired']['GRN3_GASP']
    k=int(delta.argmin())+1
    assert observed['worst'][0]['neuron']==k
    np.testing.assert_allclose(delta.sum(),sealed['metrics']['paired']['GRN3_GASP']['nerl_delta_pp'],rtol=0,atol=1e-9)
    mixed=[]
    for label in np.unique(live[gt==k]):
        if not label:continue
        ix=live==label
        gids,counts=np.unique(gt[ix],return_counts=True)
        if len(gids)<2:continue
        mixed.append((int(label),gids,counts))
    assert len(mixed)==1
    lab,ids,ns=mixed[0]
    own=(gt==k)&(live==lab)
    other=(gt!=k)&(live==lab)
    assert other.sum()==1 and np.all(old[other]==0)
    prev,=np.unique(old[own])
    assert prev and np.all(gt[old==prev]==k)
    fixed=live.copy()
    fixed[other]=0
    fixed_parts=b.parts(fixed)
    gain=b.stat(fixed_parts[1]-parts[1])
    metrics=s.measure(fixed)
    assert np.isclose(gain['pp'],metrics['nerl_percent']-sealed['metrics']['nerl_percent'],atol=1e-9,rtol=0)
    return dict(split=sealed['split'],validation_fit_used=False,test_data_accessed=False,diagnostic_only=True,
        description='Select the worst neuron after score sealing. Counterfactual masks its single cross-neuron query only, with all other labels unchanged. Not deployable.',
        sources=evidence,source_sha256=sha(Path(__file__)),replicates=len(s.c),nodes=len(gt),neurons=len(s.den),
        primary_neuron=k,other_neuron=int(gt[other][0]),old_segment=int(prev),old_segment_nodes=int((old==prev).sum()),
        new_segment=lab,new_primary_nodes=int(own.sum()),foreign_nodes=int(other.sum()),old_foreign_label=int(old[other][0]),
        old_segment_pure=True,foreign_index=int(np.flatnonzero(other)[0]),contribution_pp=float(delta[k-1]),
        rest_contribution_pp=float(delta.sum()-delta[k-1]),paired_delta_pp=float(delta.sum()),
        fixed_oracle_gain=gain,fixed_oracle_metrics=metrics,
        oracle_best_of_two_backbones=observed['oracle_best_per_neuron'],
        shared_missing=observed['missing_in_both'],old_missing=base[0]['missing_nodes'],
        common_missing_fraction=observed['missing_in_both']/base[0]['missing_nodes'],
        threshold_target=70,shortfall_to_target_pp=70-sealed['metrics']['nerl_percent'])


if __name__=='__main__':
    record=diagnose()
    out=D/'final_neuron_audit.json'
    if out.exists():assert json.loads(out.read_bytes())==record
    else:
        with out.open('xb') as f:f.write((json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
    print(sha(out),record['primary_neuron'],record['other_neuron'],record['new_primary_nodes'],record['foreign_nodes'],
          record['fixed_oracle_gain'],record['fixed_oracle_metrics']['nerl_percent'],record['shortfall_to_target_pp'])
