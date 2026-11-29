"""Staged training for DynNet with source or edge Hill thresholds.

For multiple snapshots, fit a full-covariance GMM to each observed expression
matrix and key the fitted GMMs by Euler step from the initial snapshot. For
example, steps 10 and 25 for h=0.1 represent elapsed times 1.0 and 2.5.

    targets = {10: gmm_at_first_observation, 25: gmm_at_last_observation}
    train_alternating(model, y0, yf, ref_grn, None, gmm_by_step=targets,
                      s_lrs=selected_s_rates, rounds=len(selected_s_rates))
    train_noise(model, y0, gmm_by_step=targets, bandwidth=chosen_bandwidth,
                mlp_epochs=50, scale_epochs=30, mlp_lr=0.003, scale_lr=0.015)

y0 and yf are the initial and final observed expression tensors. Load the
pretrained model before fitting if its checkpoint is available.
"""

from contextlib import contextmanager
from numbers import Integral

import torch

from train.loss import drift_loss, kl_loss, soft_constraint_loss, weight_loss
from utils.solver import euler_solver_sde


def _set_trainable(model, stage):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if stage == 'ab':
        parameters = list(model.fc_layer_activation.parameters()) + list(model.fc_layer_repression.parameters())
    elif stage == 's':
        parameters = [model.s]
    elif stage == 'noise':
        parameters = list(model.variance_net.parameters()) + [model.D]
    elif stage == 'noise_scale':
        parameters = [model.D]
    elif stage == 'noise_mlp':
        parameters = list(model.variance_net.parameters())
    else:
        raise ValueError(f'Unknown training stage: {stage}')
    for parameter in parameters:
        parameter.requires_grad_(True)
    return parameters


@contextmanager
def _deterministic_drift(model):
    """Disable noise temporarily without replacing checkpoint parameter D."""
    with torch.no_grad():
        original_d = model.D.detach().clone()
        model.D.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            model.D.copy_(original_d)


def _observation_targets(gmm_by_step):
    """Sort fitted full-covariance GMMs by Euler step from the initial snapshot."""
    targets = tuple(gmm_by_step.items())
    if not targets or any(
        isinstance(step, bool) or not isinstance(step, Integral) or step < 0
        for step, _ in targets
    ):
        raise ValueError('gmm_by_step must map nonnegative integer Euler steps to fitted GMMs.')
    targets = sorted(targets)
    if targets[-1][0] == 0:
        raise ValueError('Include at least one observation after the initial snapshot.')
    return targets


def _mean_weight_loss(model, y0, targets):
    trajectory = euler_solver_sde(model, y0, num_steps=targets[-1][0])
    return torch.stack([
        weight_loss(trajectory[step], gmm.weights_, gmm.means_,
                    gmm.covariances_, gmm.weights_)
        for step, gmm in targets
    ]).mean()


def train_omega(model, y0, yf, ref_grn, num_epochs, mu, lr=1e-4,
                constraint=True, constraint_weight=1.0, *,
                gmm_by_step=None, weight_mu=0.0):
    """Update A/B, with optional weight matching at the observed steps."""
    if weight_mu and gmm_by_step is None:
        raise ValueError('Provide gmm_by_step when enabling A/B weight matching.')
    targets = _observation_targets(gmm_by_step) if weight_mu else None
    parameters = _set_trainable(model, 'ab')
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    with _deterministic_drift(model):
        for _ in range(num_epochs):
            optimizer.zero_grad()
            loss = mu * drift_loss(model.velocity_estimator, yf)
            if targets is not None:
                loss = loss + weight_mu * _mean_weight_loss(model, y0, targets)
            if constraint:
                loss = loss + constraint_weight * soft_constraint_loss(model, ref_grn)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return losses


def train_s(model, y0, yf, gmm, mu, num_epochs, lr=0.01, num_steps=100, *,
            gmm_by_step=None):
    """Update S using terminal drift and mean weight loss over observed steps.

    Supply a fitted GMM per Euler step via gmm_by_step. With this argument,
    pass None for gmm; the largest observed step sets the integration horizon.
    """
    targets = (_observation_targets(gmm_by_step) if gmm_by_step is not None
               else [(num_steps, gmm)])
    if len(mu) != 2:
        raise ValueError('mu must contain drift and mixture-weight coefficients.')
    parameters = _set_trainable(model, 's')
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    with _deterministic_drift(model):
        for _ in range(num_epochs):
            optimizer.zero_grad()
            loss = (mu[0] * drift_loss(model.velocity_estimator, yf)
                    + mu[1] * _mean_weight_loss(model, y0, targets))
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.s.clamp_(min=1e-6)
            losses.append(loss.item())
    return losses


def train_variance_net(model, y0, gmm, num_epochs, lr=0.01, num_steps=100, *,
                       gmm_by_step=None, bandwidth=1.0, kde_grid=None,
                       l2_weight=0.0, stage='joint'):
    """Calibrate the diagonal noise amplitude after drift training.

    stage='mlp' fits the MLP with D fixed. stage='scale' fits D with the MLP
    fixed. stage='joint' fits both together. The drift is fixed in each case.
    Use train_noise to run the MLP stage followed by the scale stage.

    With gmm_by_step, pass None for gmm. Average KL(simulated KDE || observed
    GMM) over observed steps (Eq. 4). bandwidth is the Gaussian kernel
    standard deviation in expression units. l2_weight controls an optional
    squared parameter penalty. The legacy single-GMM call retains its KL direction.
    """
    stages = {'joint': 'noise', 'scale': 'noise_scale', 'mlp': 'noise_mlp'}
    if stage not in stages:
        raise ValueError("stage must be 'joint', 'scale', or 'mlp'.")
    multiple_times = gmm_by_step is not None
    targets = (_observation_targets(gmm_by_step) if multiple_times
               else [(num_steps, gmm)])
    parameters = _set_trainable(model, stages[stage])
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    for _ in range(num_epochs):
        optimizer.zero_grad()
        trajectory = euler_solver_sde(model, y0, num_steps=targets[-1][0])
        loss = torch.stack([
            kl_loss(trajectory[step], target.weights_, target.means_,
                    target.covariances_, x=kde_grid, bw=bandwidth,
                    simulated_first=multiple_times)
            for step, target in targets
        ]).mean()
        if l2_weight:
            loss = loss + l2_weight * sum(p.square().sum() for p in parameters)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def train_noise(model, y0, gmm=None, *, mlp_epochs, scale_epochs,
                mlp_lr=0.01, scale_lr=0.01, num_steps=100, gmm_by_step=None,
                bandwidth=1.0, kde_grid=None, l2_weight=0.0):
    """Fit the noise MLP first with D fixed, then fit D with the MLP fixed.

    Both stages use the same observation targets and KDE settings. Return
    one loss series per stage.
    """
    if mlp_epochs < 1 or scale_epochs < 1:
        raise ValueError('Both noise stages must have at least one epoch.')
    loss_options = {
        'num_steps': num_steps,
        'gmm_by_step': gmm_by_step,
        'bandwidth': bandwidth,
        'kde_grid': kde_grid,
        'l2_weight': l2_weight,
    }
    mlp_losses = train_variance_net(
        model, y0, gmm, mlp_epochs, lr=mlp_lr, stage='mlp', **loss_options
    )
    scale_losses = train_variance_net(
        model, y0, gmm, scale_epochs, lr=scale_lr, stage='scale', **loss_options
    )
    return {'mlp_losses': mlp_losses, 'scale_losses': scale_losses}


def train_alternating(model, y0, yf, ref_grn, gmm, *, rounds=20,
                      ab_epochs=100, s_epochs=100, ab_mu=1.0, s_mu=(1.0, 1.0),
                      ab_lr=1e-4, s_lrs=None, constraint=True,
                      constraint_weight=1.0, num_steps=100,
                      gmm_by_step=None, ab_weight_mu=0.0):
    """Alternate A/B and S updates, with a chosen S learning rate each round.

    Supply ``s_lrs`` as a sequence or ``(round_index, model) -> rate`` callback.
    The constant default is a smoke-test value, not a paper reproduction recipe.
    Set gmm_by_step to use weight matching across observations in the S stage.
    ab_weight_mu optionally enables the same term in the A/B stage.
    """
    if gmm_by_step is not None:
        _observation_targets(gmm_by_step)
    if rounds < 1:
        raise ValueError('rounds must be positive.')
    if s_lrs is None:
        s_lrs = [0.01] * rounds
    if not callable(s_lrs) and len(s_lrs) != rounds:
        raise ValueError('s_lrs must have one entry per round.')
    history = []
    for index in range(rounds):
        ab_losses = train_omega(model, y0, yf, ref_grn, ab_epochs, ab_mu,
                                lr=ab_lr, constraint=constraint,
                                constraint_weight=constraint_weight,
                                gmm_by_step=gmm_by_step, weight_mu=ab_weight_mu)
        s_lr = s_lrs(index, model) if callable(s_lrs) else s_lrs[index]
        if s_lr <= 0:
            raise ValueError('Every S learning rate must be positive.')
        s_losses = train_s(model, y0, yf, gmm, s_mu, s_epochs,
                           lr=s_lr, num_steps=num_steps, gmm_by_step=gmm_by_step)
        history.append({'round': index + 1, 's_lr': s_lr,
                        'ab_losses': ab_losses, 's_losses': s_losses})
    return history
