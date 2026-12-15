import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from long_contract import R2_NAMES, R3_NAMES, check_bank, eligible, load, save, sha


class LongContractTests(unittest.TestCase):
    def test_nominal_shell_and_sizes(self):
        pool=dict(distance_squared_nm=np.array([500**2,500**2+1,800**2,800**2+1,700**2]),
                  min_voxels=np.array([10000,10000,10000,10000,9999]))
        np.testing.assert_array_equal(eligible(pool),[1,2])

    def test_archive_schema_checks_nonfinite_and_row_order(self):
        rows=np.array([2,7])
        bank=dict(rows=rows,R2_names=R2_NAMES,R3_names=R3_NAMES,
                  R2=np.zeros((2,len(R2_NAMES)),np.float32),R3=np.zeros((2,len(R3_NAMES)),np.float32))
        self.assertEqual((len(R2_NAMES),len(R3_NAMES)),(110,14))
        check_bank(bank,rows)
        with self.assertRaises(AssertionError):
            check_bank(bank,rows[::-1])
        with self.assertRaises(AssertionError):
            check_bank(dict(bank,R2_names=R2_NAMES[::-1]),rows)
        bank['R3'][0,0]=np.nan
        with self.assertRaises(AssertionError):
            check_bank(bank,rows)

    def test_atomic_npz_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory,patch('long_contract.space'):
            path=Path(directory)/'part.npz'
            save(path,rows=np.arange(6),R2=np.zeros((6,110),np.float32))
            first=sha(path)
            np.testing.assert_array_equal(load(path)['rows'],np.arange(6))
            self.assertFalse(path.with_suffix('.npz.part').exists())
            save(path,rows=np.arange(7),R2=np.zeros((7,110),np.float32))
            self.assertNotEqual(sha(path),first)
            np.testing.assert_array_equal(load(path)['rows'],np.arange(7))


if __name__=='__main__':
    unittest.main()
