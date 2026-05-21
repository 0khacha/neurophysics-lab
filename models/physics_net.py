"""
PhysicsNet — a GRU-based encoder–decoder for learning energy-aware dynamics.

This module provides:

* :class:`PhysicsNet` — the core neural network that ingests a window of
  dynamical states and predicts the next state, a latent representation,
  and a scalar energy estimate.
* :class:`TrajectoryDataset` — a :class:`torch.utils.data.Dataset` that
  converts raw trajectory arrays into sliding-window samples.
* :func:`get_system_dims` — returns dimension metadata for each supported
  physical system.
* :func:`create_model` — convenience factory that instantiates a correctly
  configured :class:`PhysicsNet` for a given system.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# System dimension helpers
# ---------------------------------------------------------------------------

#: Supported system identifiers.
SystemType = Literal["projectile", "spring", "orbit"]


def get_system_dims(
    system: SystemType,
) -> tuple[int, list[int], int]:
    """Return dimensionality metadata for a supported physical system.

    Each system stores its trajectory data as a 2-D NumPy array where each row
    is a time step and columns hold ``[t, state…, energies…]``.  This helper
    maps a system name to:

    * **input_dim** — number of state variables the model sees per time step.
    * **state_col_indices** — column indices into the raw trajectory array that
      correspond to the state variables.
    * **energy_col_index** — column index for the total energy.

    Args:
        system: One of ``'projectile'``, ``'spring'``, or ``'orbit'``.

    Returns:
        ``(input_dim, state_col_indices, energy_col_index)``

    Raises:
        ValueError: If *system* is not one of the three supported names.

    Examples:
        >>> get_system_dims('projectile')
        (4, [1, 2, 3, 4], 7)
        >>> get_system_dims('spring')
        (2, [1, 2], 5)
        >>> get_system_dims('orbit')
        (4, [1, 2, 3, 4], 6)
    """
    if system == "projectile":
        # Columns: t, x, y, vx, vy, KE, PE, E_total
        return 4, [1, 2, 3, 4], 7
    elif system == "spring":
        # Columns: t, x, v, KE, PE, E_total
        return 2, [1, 2], 5
    elif system == "orbit":
        # Columns: t, x, y, vx, vy, KE, E_total
        return 4, [1, 2, 3, 4], 6
    else:
        raise ValueError(
            f"Unknown system '{system}'. Choose from 'projectile', 'spring', or 'orbit'."
        )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class TrajectoryDataset(Dataset):
    """Sliding-window dataset over raw trajectory arrays.

    Each sample consists of:

    * **window** — a ``(window, input_dim)`` tensor of consecutive states that
      serves as the model input.
    * **target** — a ``(input_dim,)`` tensor containing the state immediately
      after the window (the prediction target).
    * **energy** — a scalar tensor with the total energy at the target time
      step.

    Args:
        trajectories: List of NumPy arrays, each of shape ``(T, num_cols)``
            where *T* may vary across trajectories.
        window: Number of consecutive time steps in each input window.
            Defaults to ``20``.
        system: Physical system identifier used to look up column indices.
            One of ``'projectile'``, ``'spring'``, or ``'orbit'``.
            Defaults to ``'projectile'``.

    Raises:
        ValueError: If a trajectory is too short to produce even one sample
            (i.e. its length is ``<= window``).
    """

    def __init__(
        self,
        trajectories: list[np.ndarray],
        window: int = 20,
        system: SystemType = "projectile",
    ) -> None:
        super().__init__()

        input_dim, state_cols, energy_col = get_system_dims(system)

        self.windows: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        self.energies: list[torch.Tensor] = []

        for traj in trajectories:
            T = traj.shape[0]
            if T <= window:
                raise ValueError(
                    f"Trajectory of length {T} is too short for window={window}. "
                    f"Need at least {window + 1} time steps."
                )

            states = traj[:, state_cols].astype(np.float32)   # (T, input_dim)
            energy = traj[:, energy_col].astype(np.float32)    # (T,)

            for start in range(T - window):
                win = torch.from_numpy(states[start : start + window])       # (window, input_dim)
                tgt = torch.from_numpy(states[start + window])               # (input_dim,)
                eng = torch.tensor(energy[start + window], dtype=torch.float32)  # scalar

                self.windows.append(win)
                self.targets.append(tgt)
                self.energies.append(eng)

    # -- Dataset protocol ----------------------------------------------------

    def __len__(self) -> int:
        """Return the total number of sliding-window samples."""
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retrieve the *idx*-th sample.

        Returns:
            ``(window, target, energy)`` tensors.
        """
        return self.windows[idx], self.targets[idx], self.energies[idx]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class PhysicsNet(nn.Module):
    """GRU encoder–decoder with an auxiliary energy prediction head.

    Architecture overview::

        Input (batch, seq_len, input_dim)
          │
          ▼
        ┌──────────────────────┐
        │ 2-layer GRU encoder  │
        └──────────┬───────────┘
                   │ h_n[-1]  (batch, hidden_dim)
                   ▼
        ┌──────────────────────┐
        │ Linear latent proj   │  → (batch, latent_dim)
        └──────────┬───────────┘
                   │
           ┌───────┴────────┐
           ▼                ▼
        ┌────────┐   ┌──────────┐
        │Decoder │   │Energy    │
        │ MLP    │   │  head    │
        └───┬────┘   └────┬─────┘
            │              │
            ▼              ▼
        predicted       predicted
         state           energy
       (batch, out)    (batch,)

    Args:
        input_dim: Dimensionality of each time-step's state vector.
            4 for projectile/orbit (x, y, vx, vy), 2 for spring (x, v).
        hidden_dim: GRU hidden-state size. Default ``128``.
        latent_dim: Latent-space dimensionality. Default ``32``.
        output_dim: Predicted state dimensionality.  Defaults to *input_dim*
            when ``None``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()

        if output_dim is None:
            output_dim = input_dim

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        # Encoder: 2-layer GRU
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
        )

        # Latent projection
        self.latent_proj = nn.Linear(hidden_dim, latent_dim)

        # Energy predictor: small MLP from latent to scalar energy
        self.energy_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Decoder: 2-layer MLP (three linear layers with two ReLU activations)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    # -- Forward pass --------------------------------------------------------

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a full forward pass.

        Args:
            x: Input tensor of shape ``(batch, seq_len, input_dim)``.

        Returns:
            A tuple ``(predicted_state, latent, predicted_energy)`` where:

            * **predicted_state** has shape ``(batch, output_dim)``.
            * **latent** has shape ``(batch, latent_dim)``.
            * **predicted_energy** has shape ``(batch,)``.
        """
        # Encode the full sequence
        _, h_n = self.encoder(x)  # h_n: (num_layers, batch, hidden_dim)
        h = h_n[-1]  # last layer's final hidden state: (batch, hidden_dim)

        # Project to latent space
        latent = self.latent_proj(h)  # (batch, latent_dim)

        # Decode predicted next state
        predicted_state = self.decoder(latent)  # (batch, output_dim)

        # Predict scalar energy
        predicted_energy = self.energy_head(latent).squeeze(-1)  # (batch,)

        return predicted_state, latent, predicted_energy

    # -- Utility -------------------------------------------------------------

    @torch.no_grad()
    def get_latent(self, trajectory: np.ndarray, window: int = 20) -> np.ndarray:
        """Extract latent vectors from a full trajectory using sliding windows.

        The model is applied to every contiguous window of *window* time steps,
        producing one latent vector per window.  The model is set to eval mode
        for the duration and no gradients are computed.

        Args:
            trajectory: A NumPy array of shape ``(seq_len, input_dim)``
                containing the raw state sequence.
            window: Sliding window size. Default ``20``.

        Returns:
            A NumPy array of shape ``(num_windows, latent_dim)`` where
            ``num_windows = seq_len - window + 1``.

        Raises:
            ValueError: If the trajectory is shorter than *window*.
        """
        seq_len = trajectory.shape[0]
        if seq_len < window:
            raise ValueError(
                f"Trajectory length {seq_len} is shorter than window={window}."
            )

        was_training = self.training
        self.eval()

        # Build all sliding windows as a single batch.
        # sliding_window_view on a (seq_len, input_dim) array with axis=0
        # returns shape (num_windows, input_dim, window), so we transpose
        # axes 1 and 2 to get (num_windows, window, input_dim).
        windows = np.lib.stride_tricks.sliding_window_view(
            trajectory, window_shape=window, axis=0,
        )  # (num_windows, input_dim, window)
        windows = np.ascontiguousarray(
            windows.transpose(0, 2, 1)
        )  # (num_windows, window, input_dim)

        x = torch.from_numpy(windows.astype(np.float32))

        # Move to the same device as model parameters
        device = next(self.parameters()).device
        x = x.to(device)

        _, latent, _ = self.forward(x)

        if was_training:
            self.train()

        return latent.cpu().numpy()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_model(
    system: SystemType,
    hidden_dim: int = 128,
    latent_dim: int = 32,
    device: str = "cpu",
) -> PhysicsNet:
    """Instantiate a :class:`PhysicsNet` configured for a given physical system.

    Args:
        system: One of ``'projectile'``, ``'spring'``, or ``'orbit'``.
        hidden_dim: GRU hidden-state size. Default ``128``.
        latent_dim: Latent-space dimensionality. Default ``32``.
        device: PyTorch device string (e.g. ``'cpu'``, ``'cuda'``).
            Default ``'cpu'``.

    Returns:
        A :class:`PhysicsNet` instance moved to *device*.
    """
    input_dim, _, _ = get_system_dims(system)
    model = PhysicsNet(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
    )
    return model.to(device)
