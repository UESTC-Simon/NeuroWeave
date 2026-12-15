"""Compute matched marginal contrasts for the registered volume and long-feature axes."""

import os

from common_v3 import OUT, SPEC, case_path
from long_contract import guard, load, publish, read, sha
from validate_v3 import paired


def scored(path,kind):
    marker=path/(kind+'_val.json')
    if not marker.is_file():
        return None
    report=read(marker)
    deploy=path/(kind+'_deployment.npz')
    assert report['deployment_sha256']==sha(deploy)
    return report, (report['metrics'],load(deploy,['draws'])['draws'])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    guard(OUT,(),())
    small,big=(5,),(5,6)
    comparisons=[
        ('expand_cpu',case_path(big,False),case_path(small,False)),
        ('expand_r2r3',case_path(big,True),case_path(small,True)),
        ('r2r3_seed5',case_path(small,True),case_path(small,False)),
        ('r2r3_multivol',case_path(big,True),case_path(big,False))]
    results={}
    for tag,new,old in comparisons:
        rows={}
        for kind in SPEC['recipes']:
            a,b=scored(new,kind),scored(old,kind)
            if a is not None and b is not None:
                assert a[0]['references']==b[0]['references']
                rows[kind]=paired(a[1],b[1])
        results[tag]=rows
    publish(OUT/'paired_ablation_contrasts.json',results)


if __name__=='__main__':
    main()
