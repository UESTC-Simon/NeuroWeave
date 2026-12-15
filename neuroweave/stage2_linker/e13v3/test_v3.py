import os
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from common_v3 import case_path, seeds_arg
from long_contract import NAMES
from purity_v3 import demote
# The tested functions are platform independent. The command entry points use Linux flock.
with patch.dict(sys.modules, {'fcntl':object()}) if os.name=='nt' else nullcontext():
    from train_v3 import assemble_short, concatenate_visual, split_folds
    from validate_v3 import paired, predict


class Predictor:
    def __init__(self, probabilities):
        self.probabilities=np.asarray(probabilities,dtype=float)
        self.last_input=None

    def predict(self,value):
        self.last_input=value
        return self.probabilities.copy()


class MultiVolumeTests(unittest.TestCase):
    def test_isolated_output_matrix(self):
        paths={case_path(seeds,long) for seeds in (seeds_arg('5'),seeds_arg('5,6')) for long in (False,True)}
        self.assertEqual(len(paths),4)
        with self.assertRaises(ValueError):
            seeds_arg('6,5')

    def test_training_blocks_and_row_alignment(self):
        xyz=np.array([[10,10,1],[10,1800,1],[1800,10,1],[1800,1800,1]])
        short=dict(X=np.zeros((4,42)),xyz1=xyz,xyz2=xyz,min_voxels=np.full(4,10000))
        visual=dict(rows=np.array([3,1,0,2]),hc=np.ones((4,49)),M2=np.ones((4,198)))
        combined=assemble_short([(short,visual),(dict(short,X=np.full((4,42),9.)),visual)])
        np.testing.assert_array_equal(combined.blocks,np.arange(8))
        np.testing.assert_array_equal(combined.x[:,0],[0,0,0,0,9,9,9,9])
        for held,train in split_folds(range(8)):
            self.assertEqual(set(train),set(range(8))-{held})
            for inner_held,inner_train in split_folds(train):
                self.assertEqual(set(inner_train),set(range(8))-{held,inner_held})

    def test_purity_demotes_only_positives_with_impure_endpoints(self):
        y=np.array([1,1,2,0,1])
        ids=np.array([[1,0,2],[1,2,3],[1,2,3],[1,0,2],[2,2,1]])
        good=np.array([False,True,True,False])
        np.testing.assert_array_equal(demote(y,ids,good),[1,0,2,0,1])

    def test_merge_visual_training_rows_per_volume(self):
        banks=[dict(rows=[0],R2=[[10]],R3=[[11]]),dict(rows=[1],R2=[[20]],R3=[[21]])]
        matrix,labels=concatenate_visual([dict(X=np.array([[1],[2]])),dict(X=np.array([[3],[4]]))],
                                         banks,[np.array([2,0]),np.array([0,1])])
        np.testing.assert_array_equal(matrix,[[1,10,11],[4,20,21]])
        np.testing.assert_array_equal(labels,[2,1])

    def test_validation_long_fallback_and_exact_column_order(self):
        class Short:
            def predict(self,x):
                return np.array([.31]),{}

        long=dict(feature_names=np.array(['cpu']),X=np.arange(3)[:,None])
        routes=dict(feature_names=np.array(['bridge']),X=np.ones((1,1)))
        base=Predictor([.1,.2,.3])
        enhanced=Predictor([.91])
        models=dict(short=Short(),long=base,long_enhanced=enhanced,bridge=Predictor([.4]),
                    names=dict(long=['cpu'],bridge=['bridge']),long_enhanced_names=['cpu',*NAMES])
        bank=dict(rows=np.array([1]),R2=np.full((1,110),2),R3=np.full((1,14),3))
        result,_=predict(models,None,long,routes,bank)
        np.testing.assert_array_equal(result['long'],[.1,.91,.3])
        np.testing.assert_array_equal(enhanced.last_input[0],[1]+[2]*110+[3]*14)
        unaugmented,_=predict(models,None,long,routes,None)
        np.testing.assert_array_equal(unaugmented['long'],[.1,.2,.3])

    def test_paired_bootstrap_draws(self):
        center=dict(nerl_percent=1.,voi=2.)
        reference=np.arange(4000).reshape(2,2000)
        delta=paired((center,reference+2),(center,reference))
        self.assertEqual(delta['nerl_ci95_pp'],[2.,2.])
        self.assertEqual(delta['nerl_delta_pp'],0.)


if __name__=='__main__':
    unittest.main()
