import unittest

import numpy as np
import torch

from fsgd import run, proposal_loss
from models import NeuralFunctionalFrame, LatentProposal, projector_loss
from geometry import training_references, select_targets, standardize


class MethodTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.c = rng.random((48, 2))
        self.x = rng.random((48, 14))
        self.y = rng.random((48, 6))
        self.labels = np.arange(48) % 2

    def test_frames(self):
        z = standardize(self.y)
        p, c, partner = training_references(self.x, z)
        basis = np.concatenate((p, c), axis=2)
        gram = basis.transpose(0, 2, 1) @ basis
        np.testing.assert_allclose(gram, np.broadcast_to(np.eye(11), gram.shape), atol=1e-6)
        self.assertTrue(np.all(partner != np.arange(len(z))[:, None]))

    def test_ties(self):
        z = standardize(np.ones_like(self.y))
        _, c, partner = training_references(self.x, z)
        self.assertFalse(c.any())
        self.assertTrue(np.all(partner != np.arange(len(z))[:, None]))
        targets = select_targets(z, np.arange(len(z)), self.labels)
        np.testing.assert_array_equal(targets, np.arange(1, 25, 2))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            run(self.c, self.x, self.y, self.labels * 0)
        with self.assertRaises(ValueError):
            run(self.c, self.x, -self.y, self.labels)

    def test_neural_frame(self):
        torch.manual_seed(42)
        network = NeuralFunctionalFrame(2, 14)
        anchor = torch.randn(4, 22)
        dx, dz = torch.randn(4, 32, 14), torch.randn(4, 32, 6)
        p, c = network(anchor, dx, dz)
        q = torch.cat((p, c), dim=2)
        torch.testing.assert_close(q.transpose(1, 2) @ q, torch.eye(11).expand(4, -1, -1),
                                   atol=1e-5, rtol=1e-5)
        other = network(anchor, dx.flip(1), dz.flip(1))
        torch.testing.assert_close((p, c), other, atol=1e-5, rtol=1e-5)
        self.assertEqual(projector_loss(p, -p).item(), 0)
        projector_loss(p, torch.randn_like(p)).backward()
        self.assertGreater(network.neighbour_encoder[0].weight.grad.norm().item(), 0)

    def test_proposals(self):
        proposal = LatentProposal(2)
        latent = proposal(torch.randn(3, 8))
        self.assertEqual(latent.shape, (3, 16, 12))
        self.assertLessEqual(latent.abs().max().item(), 3)
        zeros = torch.zeros(3, 16)
        loss = proposal_loss(zeros, zeros, latent)
        self.assertLess(loss.item(), proposal_loss(zeros, zeros, latent * 0).item())
        loss.backward()
        self.assertGreater(proposal.net[0].weight.grad.norm().item(), 0)

    def test_pipeline(self):
        result = run(self.c, self.x, self.y, self.labels, fixed={0: 0.5},
                     frame_epochs=1, surrogate_epochs=1, generator_epochs=1, proposal_epochs=1)
        self.assertTrue(all(np.isfinite(a).all() for a in result.values()))
        designs = result["designs"]
        self.assertEqual(designs.shape, (12, 14))
        self.assertTrue(np.all((designs >= 0) & (designs <= 1)))
        self.assertTrue(np.all(designs[:, 0] == 0.5))
        self.assertTrue(self.labels[result["target_indices"]].all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
