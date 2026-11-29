import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pathlib import Path

from models.dynnet import Bool7D, DynNet, DynNet_Hard, EMT_Sim
from train.loss import drift_loss, soft_constraint_loss
from train.train import train_alternating, train_noise, train_omega, train_s, train_variance_net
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

    def test_observation_steps_and_kl_direction(self):
        early = SimpleNamespace(weights_=np.array([0.25, 0.75]),
                                means_=np.array([[0.5, 0.5], [1.5, 1.5]]),
                                covariances_=np.array([np.eye(2), np.eye(2)]))
        targets = {3: self.gmm, 1: early}
        # Return distinct, differentiable states so the selected steps can be checked.
        def trajectory(model, y0, num_steps):
            self.assertEqual(num_steps, 3)
            return [y0 + step + 0 * (model.s.sum() + model.D.sum()
                                     + model.fc_layer_activation.weight.sum())
                    for step in range(num_steps + 1)]

        with patch('train.train.euler_solver_sde', side_effect=trajectory):
            with patch('train.train.weight_loss', side_effect=lambda state, *args: state.mean()) as loss:
                history = train_alternating(
                    self.model, self.y0, self.yf, self.net, None,
                    rounds=1, ab_epochs=1, s_epochs=1, ab_mu=0.0,
                    s_mu=(0.0, 1.0), ab_weight_mu=1.0, constraint=False,
                    gmm_by_step=targets,
                )
                self.assertAlmostEqual(history[0]['ab_losses'][0], self.y0.mean().item() + 2, places=6)
                self.assertAlmostEqual(history[0]['s_losses'][0], self.y0.mean().item() + 2, places=6)
                self.assertEqual(loss.call_count, 4)
                for call, step in zip(loss.call_args_list, (1, 3, 1, 3)):
                    torch.testing.assert_close(call.args[0], self.y0 + step)
                    self.assertIs(call.args[1], targets[step].weights_)

            with patch('train.train.kl_loss', side_effect=lambda state, *args, **kwargs: state.mean()) as loss:
                history = train_variance_net(self.model, self.y0, None, 1,
                                             gmm_by_step=targets, bandwidth=0.5)
                self.assertAlmostEqual(history[0], self.y0.mean().item() + 2, places=6)
                self.assertEqual(loss.call_count, 2)
                for call, step in zip(loss.call_args_list, (1, 3)):
                    torch.testing.assert_close(call.args[0], self.y0 + step)
                    self.assertIs(call.args[1], targets[step].weights_)
                    self.assertTrue(call.kwargs['simulated_first'])
                    self.assertEqual(call.kwargs['bw'], 0.5)

    def test_train_noise_fits_mlp_then_scale_and_keeps_drift_fixed(self):
        updates = []

        def fit_stage(*args, **kwargs):
            before = {name: p.detach().clone()
                      for name, p in self.model.named_parameters()}
            losses = train_variance_net(*args, **kwargs)
            changed = {name for name, p in self.model.named_parameters()
                       if not torch.equal(p.detach(), before[name])}
            updates.append(changed)
            return losses

        with patch('train.train.train_variance_net', side_effect=fit_stage):
            history = train_noise(
                self.model, self.y0, gmm_by_step={1: self.gmm, 3: self.gmm},
                mlp_epochs=1, scale_epochs=1,
            )
        mlp_updates, scale_updates = updates
        self.assertTrue(mlp_updates)
        self.assertTrue(all(name.startswith('variance_net.') for name in mlp_updates))
        self.assertEqual(scale_updates, {'D'})
        self.assertEqual(len(history['mlp_losses']), 1)
        self.assertEqual(len(history['scale_losses']), 1)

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
