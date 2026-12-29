import unittest

import numpy as np
import torch

from fsgd import run
from geometry import local_geometry, select_targets, standardize


class MethodTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.c = rng.random((48, 2))
        self.x = rng.random((48, 14))
        self.y = rng.random((48, 6))
        self.labels = np.arange(48) % 2

    def test_frames(self):
        z = standardize(self.y)
        p, c, partner = local_geometry(self.x, z)
        basis = np.concatenate((p, c), axis=2)
        gram = basis.transpose(0, 2, 1) @ basis
        np.testing.assert_allclose(gram, np.broadcast_to(np.eye(11), gram.shape), atol=1e-6)
        self.assertTrue(np.all(partner != np.arange(len(z))))

    def test_ties(self):
        z = standardize(np.ones_like(self.y))
        _, c, partner = local_geometry(self.x, z)
        self.assertFalse(c.any())
        self.assertTrue(np.all(partner != np.arange(len(z))))
        targets = select_targets(z, np.arange(len(z)), self.labels)
        np.testing.assert_array_equal(targets, np.arange(1, 25, 2))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            run(self.c, self.x, self.y, self.labels * 0)
        with self.assertRaises(ValueError):
            run(self.c, self.x, -self.y, self.labels)

    def test_pipeline(self):
        result = run(self.c, self.x, self.y, self.labels, fixed={0: 0.5},
                     surrogate_epochs=1, generator_epochs=1)
        self.assertTrue(all(np.isfinite(a).all() for a in result.values()))
        designs = result["designs"]
        self.assertEqual(designs.shape, (12, 14))
        self.assertTrue(np.all((designs >= 0) & (designs <= 1)))
        self.assertTrue(np.all(designs[:, 0] == 0.5))
        self.assertTrue(self.labels[result["target_indices"]].all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
