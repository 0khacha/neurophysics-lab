"""
Physics-aware loss functions for the NeurophysicsLab project.

This module provides differentiable loss functions that encode physical priors
(energy conservation, latent smoothness) alongside standard prediction losses.
All functions operate on PyTorch tensors and are compatible with autograd.
"""

import torch
import torch.nn.functional as F


def prediction_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute the mean squared error between predicted and true next states.

    This is the primary supervised signal that trains the model to accurately
    forecast the next dynamical state from a trajectory window.

    Args:
        predicted: Predicted next state tensor of shape ``(batch, state_dim)``.
        target: Ground-truth next state tensor of the same shape.

    Returns:
        Scalar MSE loss averaged over the batch and state dimensions.
    """
    return F.mse_loss(predicted, target)


def energy_loss(
    predicted_energy: torch.Tensor,
    true_energy: torch.Tensor,
    epsilon: float = 0.01,
) -> torch.Tensor:
    """Penalise violations of energy conservation.

    Uses a soft hinge: deviations smaller than *epsilon* are tolerated (loss = 0),
    while larger deviations incur a linear penalty.

    .. math::

        L_{\\text{energy}} = \\frac{1}{N} \\sum_i
            \\max\\bigl(0,\\; |E_{\\text{pred},i} - E_{\\text{true},i}| - \\epsilon\\bigr)

    Args:
        predicted_energy: Predicted scalar energies, shape ``(batch,)``.
        true_energy: Ground-truth scalar energies, same shape.
        epsilon: Tolerance below which energy deviations are not penalised.
            Defaults to ``0.01``.

    Returns:
        Scalar energy-conservation loss.
    """
    deviation = torch.abs(predicted_energy - true_energy)
    return torch.mean(F.relu(deviation - epsilon))


def smoothness_loss(latent_sequence: torch.Tensor) -> torch.Tensor:
    """Penalise large jumps between consecutive latent representations.

    Encourages the encoder to map temporally adjacent states to nearby points
    in latent space, which improves interpolation and downstream symbolic
    regression.

    .. math::

        L_{\\text{smooth}} = \\frac{1}{T-1} \\sum_{t=1}^{T-1}
            \\|z_t - z_{t-1}\\|^2

    Args:
        latent_sequence: Latent vectors arranged in temporal order, shape
            ``(seq_len, latent_dim)`` **or** ``(batch, seq_len, latent_dim)``.

    Returns:
        Scalar smoothness loss. Returns ``0`` (on the correct device) when the
        sequence length is less than 2.
    """
    # Handle both 2-D (seq_len, latent_dim) and 3-D (batch, seq_len, latent_dim)
    if latent_sequence.dim() == 2:
        latent_sequence = latent_sequence.unsqueeze(0)  # -> (1, seq_len, latent_dim)

    seq_len = latent_sequence.size(1)
    if seq_len < 2:
        return torch.tensor(0.0, device=latent_sequence.device, dtype=latent_sequence.dtype)

    diffs = latent_sequence[:, 1:, :] - latent_sequence[:, :-1, :]  # (batch, seq_len-1, latent_dim)
    return torch.mean(torch.sum(diffs ** 2, dim=-1))


def physics_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    predicted_energy: torch.Tensor,
    true_energy: torch.Tensor,
    latent_sequence: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the combined physics-aware training loss.

    Aggregates three objectives with tuneable weighting coefficients:

    .. math::

        L = \\alpha \\, L_{\\text{pred}} + \\beta \\, L_{\\text{energy}}
            + \\gamma \\, L_{\\text{smooth}}

    Args:
        predicted: Predicted next state, shape ``(batch, state_dim)``.
        target: Ground-truth next state, same shape.
        predicted_energy: Predicted energies, shape ``(batch,)``.
        true_energy: True energies, same shape.
        latent_sequence: Latent vectors, shape ``(seq_len, latent_dim)`` or
            ``(batch, seq_len, latent_dim)``.
        alpha: Weight for the prediction (MSE) loss. Default ``1.0``.
        beta: Weight for the energy-conservation loss. Default ``0.5``.
        gamma: Weight for the latent-smoothness loss. Default ``0.1``.

    Returns:
        A tuple ``(total_loss, loss_dict)`` where *loss_dict* maps component
        names to their **unweighted** scalar values::

            {
                "prediction_loss": ...,
                "energy_loss": ...,
                "smoothness_loss": ...,
                "total_loss": ...,
            }
    """
    l_pred = prediction_loss(predicted, target)
    l_energy = energy_loss(predicted_energy, true_energy)
    l_smooth = smoothness_loss(latent_sequence)

    total = alpha * l_pred + beta * l_energy + gamma * l_smooth

    loss_dict = {
        "prediction_loss": l_pred.detach(),
        "energy_loss": l_energy.detach(),
        "smoothness_loss": l_smooth.detach(),
        "total_loss": total.detach(),
    }
    return total, loss_dict


def energy_violation_metric(
    predicted_energy: torch.Tensor,
    true_energy: torch.Tensor,
) -> torch.Tensor:
    """Compute the mean absolute energy violation across a batch.

    This is a *metric* (not a training loss) that reports how far the
    model's energy predictions deviate from ground truth, averaged over the
    batch.

    .. math::

        \\text{violation} = \\frac{1}{N} \\sum_i |E_{\\text{pred},i} - E_{\\text{true},i}|

    Args:
        predicted_energy: Predicted scalar energies, shape ``(batch,)``.
        true_energy: Ground-truth scalar energies, same shape.

    Returns:
        Scalar mean absolute energy deviation.
    """
    return torch.mean(torch.abs(predicted_energy - true_energy))
