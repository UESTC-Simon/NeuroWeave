"""Shared E13-v3 configuration and read-only dependency setup."""

import hashlib
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path('/202608/202608/haojiang/NISB')
EXP=ROOT/'experiments'
RUN=ROOT/'runs'
NAME='nisb_compliant_linker_multivol_20261208'
V2='nisb_e13_v2_ablation_20261208'
R2R3='nisb_long_r2r3_unseen_20261208'
sys.path[:0]=[str(EXP/R2R3),str(EXP/'nisb_compliant_linker_20261206'),str(EXP/V2)]
from long_contract import E11, E13, guard, read, sha, space, training_source

SPEC=read(HERE/'preregistration.json')
OUT=RUN/NAME


def seeds_arg(value):
    if value=='5':
        return (5,)
    if value=='5,6':
        return (5,6)
    raise ValueError('Expected --seeds 5 or --seeds 5,6')


def case_path(seeds,with_long):
    return OUT/('seed'+'-'.join(map(str,seeds)))/('r2r3' if with_long else 'cpu_long')


def arguments(parser):
    parser.add_argument('--seeds',type=seeds_arg,default=(5,6))
    parser.add_argument('--with-long-r2r3',action='store_true')
    parser.add_argument('--recipes',choices=('all','M0','M1','M2'),default='all')
    return parser


def contract(seeds,with_long):
    from io_e13 import recipe_digest

    deps=[HERE/name for name in ('common_v3.py','train_v3.py','validate_v3.py','purity_v3.py','compare_v3.py','preregistration.json')]
    deps += [EXP/V2/name for name in ('models_v2.py','purity_v2.py','preregistration.json')]
    deps += [EXP/R2R3/'long_contract.py']
    source={str(p.relative_to(ROOT)):sha(p) for p in deps}
    combined=hashlib.sha256(repr(sorted(source.items())).encode()).hexdigest()
    return dict(seeds=list(seeds),with_long_r2r3=with_long,source_sha256=source,
                recipe_sha256=combined,e13_recipe_sha256=recipe_digest())


def setup(role,out,seeds):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    space()
    out.mkdir(parents=True,exist_ok=True)
    if role=='train':
        sources=[training_source(seed) for seed in seeds]
        guard(out,tuple(d for _,d in sources),tuple([r for r,_ in sources]+[RUN/R2R3/f'seed{s}' for s in seeds]))
    else:
        # Historical replay uses several sealed validation archives. Exclude all E11 runs.
        history=('nisb_compliant_linker_20261206','nisb_residual_budget_20261204','nisb_e10_diagnostics_20261205',
                 'pytc_visual_fusion_20261126','pytc_long_gap_1000nm_20261126','pytc_gap_bridge_pilot_20261125',
                 'pytc_gain_aware_linking_20261126','pytc_backbone_gasp_20261108','pytc_backbone_validation_20261108',
                 'pytc_ab_stack_verify_20261126','pytc_large_seg_linking_20261126','nisb_non_affinity_20261128',
                 'pytc_ab_frozen_test_20261126')
        physical_stats=RUN/'pytc_false_merge_split_20261126/fragment_stats.npz'
        guard(out,(ROOT/'data/base/val/seed100',),(*[RUN/n for n in history],physical_stats))
        from fit_e13 import HistGradientBoostingClassifier, LogisticRegression, StandardScaler

        def blocked(*args,**kwargs):
            raise PermissionError('Validation cannot fit estimators or scalers')

        for cls in (HistGradientBoostingClassifier,LogisticRegression,StandardScaler):
            cls.fit=blocked
            if hasattr(cls,'partial_fit'):
                cls.partial_fit=blocked
