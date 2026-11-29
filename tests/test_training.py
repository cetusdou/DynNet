import unittest
from types import SimpleNamespace

import numpy as np
import torch

from pathlib import Path

from models.dynnet import Bool7D, DynNet, DynNet_Hard, EMT_Sim
from train.loss import drift_loss, soft_constraint_loss
from train.train import train_alternating, train_omega, train_s, train_variance_net
from utils.initialization import source_thresholds_from_bimodality


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = DynNet(0.1, 1.0, 0.3, 2)
        self.y0 = torch.rand(5, 2) + 0.5
        self.yf = torch.rand(5, 2) + 0.5
        self.net = torch.tensor([[1, -1], [0, 1]])
        self.gmm = SimpleNamespace(weights_=np.array([1.0]),
                                   means_=np.array([[1.0, 1.0]]),
                                   covariances_=np.array([np.eye(2)]))

    def test_stage_isolation_and_alternation(self):
        original_d = self.model.D.detach().clone()
        original_s = self.model.s.detach().clone()
        self.assertTrue(torch.isfinite(drift_loss(self.model.velocity_estimator, self.yf)))
        self.assertTrue(torch.isfinite(soft_constraint_loss(self.model, self.net)))
        self.assertEqual(len(train_omega(self.model, self.y0, self.yf, self.net,
                                         1, 1.0)), 1)
        torch.testing.assert_close(self.model.D, original_d)
        torch.testing.assert_close(self.model.s, original_s)
        self.assertEqual(len(train_s(self.model, self.y0, self.yf, self.gmm,
                                     (1.0, 1.0), 1, num_steps=2)), 1)
        torch.testing.assert_close(self.model.D, original_d)
        history = train_alternating(self.model, self.y0, self.yf, self.net,
                                    self.gmm, rounds=2, ab_epochs=1, s_epochs=1,
                                    s_lrs=[0.005, 0.01], num_steps=2)
        self.assertEqual([row['s_lr'] for row in history], [0.005, 0.01])
        torch.testing.assert_close(self.model.D, original_d)

    def test_noise_stage_and_checkpoint_compatibility(self):
        old_state = self.model.state_dict()
        self.assertEqual(set(old_state), set(DynNet(0.1, 1, 1, 2).state_dict()))
        self.assertEqual(len(train_variance_net(self.model, self.y0, self.gmm,
                                                1, num_steps=2)), 1)
        two_hidden = DynNet(0.1, 1, 1, 2, noise_hidden_dims=(32, 32))
        self.assertEqual(two_hidden.variance_estimator(self.y0).shape, self.y0.shape)

    def test_source_thresholds(self):
        rng = np.random.default_rng(1)
        samples = np.column_stack((np.r_[rng.normal(2, .2, 100), rng.normal(8, .2, 100)],
                                   np.ones(200)))
        thresholds = source_thresholds_from_bimodality(samples)
        self.assertTrue(2 < thresholds[0] < 8)
        self.assertEqual(thresholds[1], 1.0)

    def test_released_misa_checkpoint_loads(self):
        checkpoint = (Path(__file__).resolve().parents[1] / 'models' /
                      'checkpoints' / 'MISA_MS' / 'MISA_TS.pth')
        model = DynNet_Hard(0.1, 0.2, self.net)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        self.assertEqual(model(self.y0)[1].shape, self.y0.shape)

    def test_legacy_model_forward_calls(self):
        emt = EMT_Sim(0.1, self.net)
        self.assertEqual(emt(self.y0)[-1].shape, self.y0.shape)
        bool_model = Bool7D(2, 0.1, torch.eye(7))
        ode, sde = bool_model(torch.rand(4, 7) + 0.5)
        self.assertEqual(ode.shape, (4, 3, 7))
        self.assertEqual(sde.shape, (4, 3, 7))


if __name__ == '__main__':
    unittest.main()
