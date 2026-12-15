"""Audit after predictions are sealed. Compute conditional upper bounds, not fitted decisions."""
from whole_score import *
def owners(y,g):
    keys=np.unique(y.astype('i8')*413+g)
    l,t=np.divmod(keys,413)
    o=np.full(max(y.max(),30000)+1,-2,dtype=np.int32)
    o[l]=t
    o[np.flatnonzero(np.bincount(l)>1)]=-1
    o[0]=0
    return o
def audit():
    s=Score()
    x=np.load(D/'front100.npz')
    y=x['core'];q=x['rows'];ids=x['ids']
    own=owners(y,s.gt)
    ok=(own[ids]==s.gt[q,None])&(ids>0)
    def oracle(mask):
        new=y.copy()
        valid=ok&mask
        # Prefer the longest matching anchor by total internally covered skeleton length.
        lengths=np.bincount(y[s.u],weights=s.w*(y[s.u]==y[s.v]),minlength=len(own))
        tgt=ids[np.arange(len(q)),np.where(valid,lengths[ids],-1).argmax(axis=1)]
        new[q[valid.any(1)]]=tgt[valid.any(1)]
        assert np.all(own[new[new!=y]]==s.gt[new!=y])
        return dict(assigned=int(valid.any(1).sum()),**s.measure(new))
    table={}
    for tag in ['front_model_5_on_100','front_model_5_6_on_100']:
        f=D/(tag+'.npz')
        if not f.exists():continue
        spec=json.loads(f.with_suffix('.sealed.json').read_bytes())
        assert spec['segmentation_sha256']==sha(f)
        res={}
        with np.load(f) as z:
            for k in z.files:
                pred=z[k].astype('i8')
                mod=pred!=y;assert not (y[mod]>0).any()
                agree=(own[pred]==s.gt)&mod
                wrong=(own[pred]>0)&mod&~agree
                pure_only=np.where(agree,pred,y)
                affected=np.unique(pred[wrong])
                attributable=s.measure(pure_only)
                measured=s.measure(pred)
                res[k]=dict(accepted=int(mod.sum()),same_owner=int(agree.sum()),known_other=int(wrong.sum()),mixed_or_unobserved=int(mod.sum()-agree.sum()-wrong.sum()),newly_mixed_known=int(len(affected)),isolated_correct_only=attributable,net=measured,removed_gain_pp=attributable['nerl_percent']-measured['nerl_percent'])
        table[tag]=res
    out=dict(split='base/val/seed100',test_data_accessed=False,validation_fit_used=False,evaluation_only=True,rows=len(q),candidates_nonempty=int((ids[:,0]>0).sum()),unambiguous_true_anchor_available=int(ok.any(1).sum()),top_one_oracle=oracle(np.arange(3)==0),top_three_longest_oracle=oracle(True),policies=table,definition='GT used after sealing only. Hypothetical removal of all assignments except matches to previously pure observed anchors. Select longest compatible label for multi-hit queries. No label union. This is a witness for coverage, not a mathematical optimum over assignments.')
    dest=D/('front_failure_'+str(len(table))+'.json')
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print(dest.name,out['unambiguous_true_anchor_available'],out['top_one_oracle']['nerl_percent'],out['top_three_longest_oracle']['nerl_percent'])
    for tag,t in table.items():print(tag,[(k,v['same_owner'],v['known_other'],v['newly_mixed_known'],round(v['isolated_correct_only']['nerl_percent'],4),round(v['removed_gain_pp'],4)) for k,v in t.items()])
if __name__=='__main__':audit()
