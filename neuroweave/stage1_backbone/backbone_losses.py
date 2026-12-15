"""Post-seal, full-volume upper bounds. No fitted or deployable decision uses these labels."""
from final_crosscheck import D, read, strict_inputs, sha, ref_keys, Score
import sys
from pathlib import Path
import json
import numpy as np


class Audit:
    def __init__(self):
        self.s = s = Score()
        self.gt, self.u, self.v = s.gt, s.u, s.v
        assert np.array_equal(self.gt[self.u], self.gt[self.v])
        assert s.c.shape == (2000, 412) and (s.c.sum(1) == 412).all() and (s.den > 0).all()
        self.boot_den = s.c @ s.den
        self.total = s.den.sum()

    def stat(self, num):
        draws = 100 * (self.s.c @ num) / self.boot_den
        return dict(pp=float(100 * num.sum() / self.total),
                    ci95_pp=np.quantile(draws, [.025, .975]).tolist())

    def ceiling(self, foreground):
        kept = foreground[self.u] & foreground[self.v]
        length = np.bincount(self.gt[self.u[kept]], weights=self.s.w[kept], minlength=413)[1:]
        return length**2

    def parts(self, y):
        """Pure squared lengths, then split mixed, link within GT, restore coverage."""
        s, g, u, v = self.s, self.gt, self.u, self.v
        y = np.asarray(y, dtype=np.int64)
        assert y.shape == g.shape and y.min() >= 0 and y.max() < 2**32
        code, idx = np.unique(y * 413 + g, return_inverse=True)
        labels, owner = np.divmod(code, 413)
        _, index, multiplicity = np.unique(labels, return_inverse=True, return_counts=True)
        mixed = (multiplicity[index] > 1) & (labels > 0)
        hit = (y[u] == y[v]) & (y[u] > 0)
        lengths = np.bincount(idx[u[hit]], weights=s.w[hit], minlength=len(code))
        squared = lengths**2
        pure = np.bincount(owner, weights=squared * ~mixed, minlength=413)[1:]
        split = np.bincount(owner, weights=squared, minlength=413)[1:]
        visible = self.ceiling(y > 0)
        assert np.all(visible >= split - .05) and np.all(split >= pure)
        losses = dict(mixed=split-pure, fragmentation=visible-split, coverage=s.den-visible)
        np.testing.assert_allclose(sum(losses.values()) + pure, s.den, rtol=1e-12)
        missing = int((y==0).sum())
        record = dict(observed=self.stat(pure), split_mixed=self.stat(split),
            correct_all_links=self.stat(visible), loss={k:self.stat(x) for k,x in losses.items()},
            missing_nodes=missing, node_recall=1-missing/len(y),
            mixed_labels=int(np.unique(labels[mixed]).size), mixed_nodes=int(mixed[idx].sum()),
            cut_edges=int(((y[u]!=y[v]) & (y[u]>0) & (y[v]>0)).sum()),
            covered_length_fraction=float(s.w[(y[u]>0)&(y[v]>0)].sum()/s.w.sum()))
        return record, pure, losses

    def paired(self, baseline, result, old_y, new_y):
        _, old, old_loss = baseline
        _, new, new_loss = result
        delta = new-old
        component = {k:old_loss[k]-new_loss[k] for k in old_loss}
        np.testing.assert_allclose(sum(component.values()), delta, atol=1.e-4, rtol=1.e-12)
        true_union = self.ceiling((old_y>0) | (new_y>0))
        change = dict(nerl=self.stat(delta), contributions={k:self.stat(x) for k,x in component.items()},
            recovered_nodes=int(((old_y==0) & (new_y>0)).sum()),
            newly_missing_nodes=int(((old_y>0) & (new_y==0)).sum()),
            missing_in_both=int(((old_y==0) & (new_y==0)).sum()),
            oracle_union_with_all_links=self.stat(true_union),
            oracle_union_over_new_link_ceiling=self.stat(true_union-self.ceiling(new_y>0)),
            oracle_best_per_neuron=self.stat(np.maximum(old,new)))
        scaled = delta * 100 / self.total
        order = np.argsort(scaled,kind='stable')
        def details(i):
            return dict(neuron=int(i+1), delta_pp=float(scaled[i]),
                        contributions_pp={k:float(v[i]*100/self.total) for k,v in component.items()})
        change['worst']=[details(i) for i in order if scaled[i]<-1.e-9][:10]
        change['best']=[details(i) for i in order[::-1] if scaled[i]>1.e-9][:10]
        change['positive_part']=self.stat(np.maximum(delta,0))
        change['negative_part']=self.stat(np.minimum(delta,0))
        return change


def compute(control):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    prefix = 'compact_control' if control else 'compact_live'
    seal = 'control_crosscheck.json' if control else 'full_crosscheck.json'
    proof = strict_inputs(['oracle_ceiling_audit.json', prefix+'/nodes.npy', 'score_parity.json', seal])
    audit = read('oracle_ceiling_audit.json')
    accepted = read(seal)
    assert accepted['input_sha256'][prefix+'/nodes.npy'] == proof[prefix+'/nodes.npy']
    assert accepted['nodes_reconstructed'] and accepted['all_paired_intervals_checked']
    assert accepted['kind'] == ('GRN3_GASP_control' if control else 'train100_val_full')
    assert accepted['split']==audit['split']=='base/val/seed100'
    assert read('score_parity.json')['metric_vectors_sha256'] == sha(D/'metric_vectors.npz')
    b = Audit()
    base = {name:b.parts(y) for name,y in b.s.ref.items()}
    reference = {}
    for name,(rec,num,loss) in base.items():
        truth = audit['coverage'][name]
        assert rec['missing_nodes']==truth['missing'] and rec['mixed_labels']==truth['mixed_count']
        assert rec['mixed_nodes']==truth['mixed_nodes'] and rec['cut_edges']==truth['direct_skeleton_cuts']
        np.testing.assert_allclose(100*(b.s.c@num)/b.boot_den,b.s.b[name][0],atol=1.e-9,rtol=0)
        reference[name]=rec
    for rec, oracle in ((reference['GRN3_GASP']['split_mixed'],audit['native_split']),
                        (reference['E13_v3_M2']['split_mixed'],audit['ordered']['split_impure']['metrics']),
                        (reference['E13_v3_M2']['correct_all_links'],audit['ordered']['same_id_disconnected_residual']['metrics'])):
        np.testing.assert_allclose([rec['pp'],*rec['ci95_pp']],
            [oracle['nerl_percent'],*oracle['nerl_ci95_pct']],atol=1.e-9,rtol=0)
    y = np.load(D/prefix/'nodes.npy', allow_pickle=False)
    result = b.parts(y)
    m = accepted['metrics']
    np.testing.assert_allclose(result[0]['observed']['pp'],m['nerl_percent'],atol=1.e-9,rtol=0)
    assert result[0]['missing_nodes']==m['missing_nodes'] and result[0]['mixed_labels']==m['mixed_labels']
    comparisons = {}
    for ref in ref_keys:
        change=b.paired(base[ref],result,b.s.ref[ref],y)
        paired=m['paired'][ref]
        np.testing.assert_allclose([change['nerl']['pp'],*change['nerl']['ci95_pp']],
            [paired['nerl_delta_pp'],*paired['nerl_ci95_pp']],rtol=0,atol=1.e-9)
        comparisons[ref]=change
    return dict(kind=accepted['kind'],split=accepted['split'],bootstrap_replicates=2000,
                validation_fit_used=False,test_data_accessed=False,diagnostic_only=True,
                definition='Mixed labels are separated by neuron, then nonzero segments are joined by neuron, '
                'then missing coverage is restored to the official denominator. Contributions are old minus new '
                'loss. Order matters. Union and best-neuron values use ground truth and cannot be deployed.',
                inputs=proof,source_sha256=sha(Path(__file__)),references=reference,
                measured=result[0],paired=comparisons)


def save(control):
    report = compute(control)
    path = D/('control_loss_audit.json' if control else 'train100_loss_audit.json')
    if path.exists():
        assert read(path) == report
    else:
        with path.open('xb') as f:
            f.write((json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
    print(path.name,sha(path),report['kind'],report['measured']['loss'])
    return path


if __name__ == '__main__':
    assert sys.argv[1:] in ([], ['--control'])
    save('--control' in sys.argv)
