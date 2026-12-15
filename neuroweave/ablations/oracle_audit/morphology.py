"""Morphological proxies on mixed objects. No image-derived causal or synapse labels."""
from physical import *
from scipy import ndimage as ndi
import zarr,h5py
from collections import Counter
def scan():
    cases=read(O/'oracle_ceiling_audit.json')['mixed_cases']
    z=zarr.open_group(str(V/'data.zarr'),mode='r')
    seg=z['seg'];img=z['img']
    m=load(O/'physical_map.npz')
    x=load(G.parent/'cache/cc067/global_index.npz',['query_coordinates'])['query_coordinates']
    idx=load(G/'fragment_index.npz',['lookup'])['lookup']
    lut=np.r_[0,m['fragments']][idx]
    rows=[]
    for c in cases:
        label=c['label']
        pts=np.array(c['xyz'])
        low=np.maximum(0,pts.min(0)-[42,42,20])
        high=np.minimum(seg.shape,pts.max(0)+[43,43,21])
        roi=tuple(map(slice,low,high))
        s=seg[roi];i=img[roi+(0,)].astype(np.float32)
        pred=np.zeros(s.shape,np.int64)
        for j in range(low[0]//32,(high[0]-1)//32+1):
            l=max(j*32,low[0]);h=min(j*32+32,high[0])
            with h5py.File(G/'fragments'/f'slab_{j:03d}.h5','r') as f:
                pred[l-low[0]:h-low[0]]=lut[f['main'][(slice(l-j*32,h-j*32),*roi[1:])]]
        matches=pred==label
        assert np.all(matches[tuple((pts-low).T)])
        owners=s[tuple((pts-low).T)]
        assert owners[0]!=owners[1] and min(owners)>0
        radii=[]
        for p,g in zip(pts-low,owners):
            r=ndi.distance_transform_edt(s==g,sampling=(9,9,20))
            radii.append(float(r[tuple(p)]))
        face=0; cross=0; edge=[]
        for axis in range(3):
            aa,bb=[slice(None)]*3,[slice(None)]*3
            aa[axis]=slice(None,-1);bb[axis]=slice(1,None)
            aa=tuple(aa);bb=tuple(bb)
            q=((s[aa]==owners[0])&(s[bb]==owners[1]))|((s[bb]==owners[0])&(s[aa]==owners[1]))
            face+=q.sum()
            u=q&matches[aa]&matches[bb];cross+=u.sum()
            edge.extend((.5*(i[aa]+i[bb]))[u].tolist())
        minority=min(c['owner_nodes'])
        rows.append(dict(**c,owners_nearest=owners.tolist(),radii_nm=radii,minority=minority,thin_proxy=min(radii)<=45,edge_proxy=c['edge_clearance_nm']<=500,direct_gt_faces=int(face),same_prediction_cross_gt_faces=int(cross),bridged_face_intensity_median=float(np.median(edge)) if edge else None,center_intensity=i[tuple((pts-low).T)].tolist()))
    groups={}
    for k,f in [('native_overlap',lambda x:x['native']),('minority_le2',lambda x:x['minority']<=2),('thin_le45nm',lambda x:x['thin_proxy']),('edge_le500nm',lambda x:x['edge_proxy']),('bridged_gt_face_in_roi',lambda x:x['same_prediction_cross_gt_faces']>0)]:
        kept=[x for x in rows if f(x)]
        groups[k]=dict(count=len(kept),isolated_pp=sum(x['gain_pp'] for x in kept))
    write('morphology.json',dict(split='base/val/seed100',validation_fit_used=False,test_data_accessed=False,cases=rows,groups_overlap=groups,scope='Nearest pair of distinct skeleton owners per mixed label. Local EDT radius at those points. Direct face counts in the local bounding box plus 42/42/20 voxels. Proxies overlap. No synapse ground truth or causal identification.'))
    print(groups,flush=True)
if __name__=='__main__':scan()
