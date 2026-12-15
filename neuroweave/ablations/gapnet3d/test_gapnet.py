"""CPU-only qualification for data roles, XYZ extraction and model symmetry."""

import io
import unittest

import numpy as np
import torch

from gapnet_contract import OUT, ROOT, VAL, eligible, role_rule, train_seed
from gapnet_data import box, crop, spatial_rows
from gapnet_fusion import fit, matrix
from gapnet_model import GapNet, exchange, pack, reflect, tta


class ArrayVolume:
    def __init__(self):
        self.shape = (14, 13, 10)
        x, y, z = np.indices(self.shape)
        self.em = (17*x+y+z).astype(np.uint8)
        self.aff = np.stack([(64*i+4*x+2*y+z)/512 for i in range(6)]).astype(np.float16)
        self.pred = np.where(y > 6, 9, np.where(x < 5, 1, np.where(x > 7, 2, 0))).astype(np.uint32)

    def image(self, lo, hi):
        return self.em[box(lo, hi)]

    def affinities(self, lo, hi):
        # Two stacked X shards, with the seam deliberately inside the crops.
        pieces = []
        for a, b in ((0, 6), (6, self.shape[0])):
            start, stop = max(a, lo[0]), min(b, hi[0])
            if start < stop:
                pieces.append(self.aff[(slice(None), *box((start, *lo[1:]), (stop, *hi[1:])))])
        return np.concatenate(pieces, axis=1)

    def labels(self, lo, hi):
        return self.pred[box(lo, hi)]


class GapNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_seed101_and_validation_fits_denied(self):
        for role in ("gate", "train", "components", "meta", "val", "crop_val", "infer_val"):
            with self.assertRaises(PermissionError):
                role_rule(ROOT / "data/base/test/seed101/data.zarr/img", role, 5)
        for role in ("gate", "train", "components", "meta"):
            for file in (VAL / "data.zarr/img", VAL / "skeleton.h5", OUT / "val/rows.npz"):
                with self.assertRaises(PermissionError):
                    role_rule(file, role, 5)
        with self.assertRaises(PermissionError):
            role_rule(OUT / "seed6/gate.npz", "train", 5)
        with self.assertRaises(PermissionError):
            role_rule(VAL / "data.zarr/seg", "infer_val", 100)
        role_rule(VAL / "data.zarr/img/0.0.0.0", "crop_val", 100)
        for seed in (100, 101):
            with self.assertRaises(PermissionError):
                train_seed(seed)
        np.testing.assert_array_equal(eligible(np.array([9999, 10000, 10000]), np.array([1, .01, .009])), [1])

    def test_cross_volume_fusion(self):
        z = matrix(np.array([.15, .9]), np.array([.25, .85]), np.array([.30, .95]))
        with self.assertRaises(PermissionError):
            fit({5: (5, z), 6: (5, z)}, {5: [2, 1], 6: [2, 1]})
        with self.assertRaises(PermissionError):
            fit({5: (6, z), 100: (5, z)}, {5: [2, 1], 100: [2, 1]})
        models = fit({5: (6, z), 6: (5, z)}, {5: [2, 1], 6: [2, 1]})
        self.assertTrue(all(x >= 0 for x in models["monotone_fusion"][1:]))

    def test_native_x_order_and_voxel_identity(self):
        fixture = ArrayVolume()
        a = np.array([[1, 1, 1], [4, 6, 9]])
        b = np.array([[8, 2, 1], [9, 5, 9]])
        patch = np.array([10, 10, 8])
        rows = spatial_rows({"xyz1_local": a * 16, "xyz2_local": b * 16}, np.array([1, 0]))
        np.testing.assert_array_equal(rows, [0, 1])
        for i in rows:
            em, aff, mask = crop(fixture, a[i], b[i], 1, 2, patch, fixture.shape)
            origin = (a[i] + b[i]) // 2 - patch // 2
            for dst in np.ndindex(*patch):
                j = origin + dst
                direct = tuple(j.clip(0, np.array(fixture.shape)-1))
                self.assertEqual(em[dst], fixture.em[direct])
                if np.array_equal(j, direct):
                    np.testing.assert_array_equal(aff[(slice(None), *dst)], fixture.aff[(slice(None), *direct)])
                    self.assertEqual(mask[dst], {0: 0, 1: 1, 2: 2, 9: 4}[fixture.pred[direct]])
                else:
                    self.assertFalse(aff[(slice(None), *dst)].any())
                    self.assertEqual(mask[dst], 0)
            self.assertEqual(mask[tuple(a[i]-origin)], 1)
            self.assertEqual(mask[tuple(b[i]-origin)], 2)
        with self.assertRaises(ValueError):
            crop(fixture, a[0], b[0], 2, 1, patch, fixture.shape)

    def test_directed_affinity_reanchoring(self):
        x = torch.zeros(1, 10, 14, 12, 12)
        x[0, 1, 2, 4, 5] = 1
        x[0, 4, 2, 4, 5] = 0.5
        x[0, 2, 2, 4, 5] = 0.25
        y = reflect(x, 0)
        self.assertEqual(y[0, 1, 14-1-(2+1), 4, 5], 1)
        self.assertEqual(y[0, 4, 14-1-(2+10), 4, 5], 0.5)
        self.assertEqual(y[0, 2, 14-1-2, 4, 5], 0.25)
        self.assertEqual(y[0, 4, 4:, 4, 5].count_nonzero(), 0)

    def test_cpu_train_checkpoint_and_exact_ab_symmetry(self):
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        shape = (2, 16, 16, 16)
        data = (rng.integers(0, 256, shape, dtype=np.uint8),
                rng.random((2, 6, *shape[1:])).astype(np.float16),
                rng.choice(np.array([0, 1, 2, 4], dtype=np.uint8), shape))
        x = pack(data, np.arange(2), torch.device("cpu"))
        model = GapNet()
        self.assertGreater(sum(p.numel() for p in model.parameters()), 2_000_000)
        opt = torch.optim.AdamW(model.parameters())
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), torch.tensor([0., 1.]))
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(loss))
        ckpt = io.BytesIO()
        torch.save({"model": model.state_dict(), "op": opt.state_dict(), "step": 1}, ckpt)
        ckpt.seek(0)
        restored = GapNet().eval()
        state = torch.load(ckpt, weights_only=True)
        restored.load_state_dict(state["model"])
        self.assertEqual(state["step"], 1)
        p = tta(restored, x)
        torch.testing.assert_close(p, tta(restored, exchange(x)), rtol=0, atol=0)
        self.assertTrue(torch.logical_and(p >= 0, p <= 1).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
