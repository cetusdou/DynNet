"""Staged training for the source-threshold DynNet model."""

from contextlib import contextmanager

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


def train_omega(model, y0, yf, ref_grn, num_epochs, mu, lr=1e-4,
                constraint=True, constraint_weight=1.0):
    """Update only A and B; retain the historical function signature."""
    parameters = _set_trainable(model, 'ab')
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    with _deterministic_drift(model):
        for _ in range(num_epochs):
            optimizer.zero_grad()
            loss = mu * drift_loss(model.velocity_estimator, yf)
            if constraint:
                loss = loss + constraint_weight * soft_constraint_loss(model, ref_grn)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return losses


def train_s(model, y0, yf, gmm, mu, num_epochs, lr=0.01, num_steps=100):
    """Update source-gene thresholds S using drift and terminal state weights."""
    if len(mu) != 2:
        raise ValueError('mu must contain drift and mixture-weight coefficients.')
    parameters = _set_trainable(model, 's')
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    with _deterministic_drift(model):
        for _ in range(num_epochs):
            optimizer.zero_grad()
            simulated = euler_solver_sde(model, y0, num_steps=num_steps)[-1]
            target_weights = gmm.weights_ * yf.shape[0]
            loss = (mu[0] * drift_loss(model.velocity_estimator, yf)
                    + mu[1] * weight_loss(simulated, gmm.weights_, gmm.means_,
                                           gmm.covariances_, target_weights))
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.s.clamp_(min=1e-6)
            losses.append(loss.item())
    return losses


def train_variance_net(model, y0, gmm, num_epochs, lr=0.01, num_steps=100):
    """Calibrate the MLP and diagonal multiplier D after drift training."""
    parameters = _set_trainable(model, 'noise')
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    for _ in range(num_epochs):
        optimizer.zero_grad()
        simulated = euler_solver_sde(model, y0, num_steps=num_steps)[-1]
        loss = kl_loss(simulated, gmm.weights_, gmm.means_, gmm.covariances_)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def train_alternating(model, y0, yf, ref_grn, gmm, *, rounds=20,
                      ab_epochs=100, s_epochs=100, ab_mu=1.0, s_mu=(1.0, 1.0),
                      ab_lr=1e-4, s_lrs=None, constraint=True,
                      constraint_weight=1.0, num_steps=100):
    """Alternate A/B and S updates, with a chosen S learning rate each round.

    Supply ``s_lrs`` as a sequence or ``(round_index, model) -> rate`` callback.
    The constant default is a smoke-test value, not a paper reproduction recipe.
    """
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
                                constraint_weight=constraint_weight)
        s_lr = s_lrs(index, model) if callable(s_lrs) else s_lrs[index]
        if s_lr <= 0:
            raise ValueError('Every S learning rate must be positive.')
        s_losses = train_s(model, y0, yf, gmm, s_mu, s_epochs,
                           lr=s_lr, num_steps=num_steps)
        history.append({'round': index + 1, 's_lr': s_lr,
                        'ab_losses': ab_losses, 's_losses': s_losses})
    return history
