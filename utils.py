"""
Shared utility functions for the NeurophysicsLab research platform.

Provides common helpers used across training, evaluation, and
symbolic regression scripts.
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.physics_net import PhysicsNet


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.

    Configures seeds for Python's random module, NumPy, PyTorch CPU,
    and PyTorch CUDA. Also sets CuDNN to deterministic mode.

    Args:
        seed: Integer seed value. Default ``42``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(
    system: str,
    checkpoint_dir: Path,
    device: str = "cpu",
) -> PhysicsNet:
    """Load a trained PhysicsNet model from a checkpoint.

    Args:
        system: Physical system name.
        checkpoint_dir: Directory with saved checkpoints.
        device: Device string.

    Returns:
        Loaded and eval-mode :class:`PhysicsNet` model.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    ckpt_path = checkpoint_dir / f"{system}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. "
            f"Train first with: python train.py --system {system}"
        )

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = PhysicsNet(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        latent_dim=checkpoint["latent_dim"],
        output_dim=checkpoint["output_dim"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_trajectories(system: str, data_dir: Path) -> list[np.ndarray]:
    """Load trajectory data from disk or generate if missing.

    Args:
        system: Physical system name.
        data_dir: Data directory path.

    Returns:
        List of trajectory NumPy arrays.
    """
    traj_path = data_dir / f"{system}_trajectories.npy"

    if traj_path.exists():
        return list(np.load(str(traj_path), allow_pickle=True))

    print(f"[DATA] Generating {system} trajectories...")
    from data.simulate import simulate_projectile, simulate_spring, simulate_orbit

    generators = {
        "projectile": simulate_projectile,
        "spring": simulate_spring,
        "orbit": simulate_orbit,
    }
    raw = generators[system](n_trajectories=2000, seed=42)
    trajectories = [item["data"] for item in raw]
    data_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(traj_path), np.array(trajectories, dtype=object), allow_pickle=True)
    return trajectories
