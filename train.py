"""
Training script for NeurophysicsLab physics-aware neural networks.

Trains a PhysicsNet model on trajectory data from one of three physical systems
(projectile, spring, orbit) using a composite loss that enforces energy
conservation alongside standard state prediction accuracy.

Usage::

    python train.py --system projectile
    python train.py --system spring --epochs 150 --beta 1.0
    python train.py --system orbit --lr 5e-4 --batch_size 128

The script automatically generates training data if not found on disk,
splits into train/val sets, trains with early-stopping on validation loss,
and saves the best checkpoint along with training curves and metrics.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure the project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.physics_net import TrajectoryDataset, create_model, get_system_dims
from models.losses import physics_loss, energy_violation_metric
from utils import set_seed, load_trajectories





def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    alpha: float,
    beta: float,
    gamma: float,
    device: torch.device,
) -> dict[str, float]:
    """Run one full training epoch.

    Args:
        model: The PhysicsNet model.
        loader: Training DataLoader.
        optimizer: Optimizer instance.
        alpha: Weight for prediction loss.
        beta: Weight for energy loss.
        gamma: Weight for smoothness loss.
        device: Computation device.

    Returns:
        Dictionary of averaged metrics for the epoch:
        ``total_loss``, ``prediction_loss``, ``energy_loss``,
        ``smoothness_loss``, ``energy_violation``.
    """
    model.train()
    metrics = {
        "total_loss": 0.0,
        "prediction_loss": 0.0,
        "energy_loss": 0.0,
        "smoothness_loss": 0.0,
        "energy_violation": 0.0,
    }
    n_batches = 0

    for windows, targets, energies in loader:
        windows = windows.to(device)
        targets = targets.to(device)
        energies = energies.to(device)

        predicted_state, latent, predicted_energy = model(windows)

        loss, loss_dict = physics_loss(
            predicted=predicted_state,
            target=targets,
            predicted_energy=predicted_energy,
            true_energy=energies,
            latent_sequence=latent,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        ev = energy_violation_metric(predicted_energy, energies)

        metrics["total_loss"] += loss_dict["total_loss"].item()
        metrics["prediction_loss"] += loss_dict["prediction_loss"].item()
        metrics["energy_loss"] += loss_dict["energy_loss"].item()
        metrics["smoothness_loss"] += loss_dict["smoothness_loss"].item()
        metrics["energy_violation"] += ev.item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in metrics.items()}


@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    alpha: float,
    beta: float,
    gamma: float,
    device: torch.device,
) -> dict[str, float]:
    """Run one full validation epoch.

    Args:
        model: The PhysicsNet model.
        loader: Validation DataLoader.
        alpha: Weight for prediction loss.
        beta: Weight for energy loss.
        gamma: Weight for smoothness loss.
        device: Computation device.

    Returns:
        Dictionary of averaged validation metrics (same keys as
        :func:`train_epoch`).
    """
    model.eval()
    metrics = {
        "total_loss": 0.0,
        "prediction_loss": 0.0,
        "energy_loss": 0.0,
        "smoothness_loss": 0.0,
        "energy_violation": 0.0,
    }
    n_batches = 0

    for windows, targets, energies in loader:
        windows = windows.to(device)
        targets = targets.to(device)
        energies = energies.to(device)

        predicted_state, latent, predicted_energy = model(windows)

        _, loss_dict = physics_loss(
            predicted=predicted_state,
            target=targets,
            predicted_energy=predicted_energy,
            true_energy=energies,
            latent_sequence=latent,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )

        ev = energy_violation_metric(predicted_energy, energies)

        metrics["total_loss"] += loss_dict["total_loss"].item()
        metrics["prediction_loss"] += loss_dict["prediction_loss"].item()
        metrics["energy_loss"] += loss_dict["energy_loss"].item()
        metrics["smoothness_loss"] += loss_dict["smoothness_loss"].item()
        metrics["energy_violation"] += ev.item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in metrics.items()}


def plot_training_curves(
    history: dict[str, list[float]],
    system: str,
    output_dir: Path,
) -> None:
    """Save training curve plots to disk.

    Generates a figure with three subplots:
    1. Train vs Val total loss
    2. Individual loss components over epochs
    3. Energy violation over epochs

    Args:
        history: Dictionary mapping metric names to lists of per-epoch values.
        system: System name for the title and filename.
        output_dir: Directory to save the figure into.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Training Curves — {system.capitalize()}", fontsize=14, fontweight="bold")

    epochs = range(1, len(history["train_total_loss"]) + 1)

    # Plot 1: Train vs Val loss
    axes[0].plot(epochs, history["train_total_loss"], label="Train Loss", color="#6366f1", linewidth=1.5)
    axes[0].plot(epochs, history["val_total_loss"], label="Val Loss", color="#f97316", linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total Loss")
    axes[0].set_title("Train vs Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale("log")

    # Plot 2: Loss components
    axes[1].plot(epochs, history["train_prediction_loss"], label="Prediction", linewidth=1.2)
    axes[1].plot(epochs, history["train_energy_loss"], label="Energy", linewidth=1.2)
    axes[1].plot(epochs, history["train_smoothness_loss"], label="Smoothness", linewidth=1.2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss Component")
    axes[1].set_title("Loss Components (Train)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale("log")

    # Plot 3: Energy violation
    axes[2].plot(epochs, history["train_energy_violation"], label="Train", color="#ef4444", linewidth=1.5)
    axes[2].plot(epochs, history["val_energy_violation"], label="Val", color="#22c55e", linewidth=1.5)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Mean |ΔE|")
    axes[2].set_title("Energy Violation")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = output_dir / f"{system}_training.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Training curves saved to {fig_path}")


def main() -> None:
    """Entry point for the training script.

    Parses command-line arguments, loads/generates data, creates a model,
    trains for the specified number of epochs, and saves checkpoints,
    training curves, and metrics.
    """
    parser = argparse.ArgumentParser(
        description="Train PhysicsNet on trajectory data from a physical system."
    )
    parser.add_argument(
        "--system",
        type=str,
        required=True,
        choices=["projectile", "spring", "orbit"],
        help="Physical system to train on.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for DataLoaders.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for prediction loss.")
    parser.add_argument("--beta", type=float, default=0.5, help="Weight for energy conservation loss.")
    parser.add_argument("--gamma", type=float, default=0.1, help="Weight for latent smoothness loss.")
    parser.add_argument("--window", type=int, default=20, help="Sliding window size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    args = parser.parse_args()

    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CONFIG] System: {args.system} | Device: {device}")
    print(f"[CONFIG] α={args.alpha}, β={args.beta}, γ={args.gamma}")
    print(f"[CONFIG] Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")

    # Directories
    data_dir = PROJECT_ROOT / "data"
    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    plots_dir = PROJECT_ROOT / "plots"
    results_dir = PROJECT_ROOT / "results"
    for d in [checkpoint_dir, plots_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load data
    trajectories = load_trajectories(args.system, data_dir)
    print(f"[DATA] Loaded {len(trajectories)} trajectories")

    # Filter out trajectories too short for the window
    min_len = args.window + 1
    trajectories = [t for t in trajectories if t.shape[0] >= min_len]
    print(f"[DATA] {len(trajectories)} trajectories with >= {min_len} steps")

    # Train/val split
    n_train = int(0.8 * len(trajectories))
    train_trajs = trajectories[:n_train]
    val_trajs = trajectories[n_train:]

    print(f"[DATA] Train: {len(train_trajs)}, Val: {len(val_trajs)}")

    # Datasets and loaders
    train_dataset = TrajectoryDataset(train_trajs, window=args.window, system=args.system)
    val_dataset = TrajectoryDataset(val_trajs, window=args.window, system=args.system)

    print(f"[DATA] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # Model
    model = create_model(args.system, device=str(device))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] Total params: {total_params:,} | Trainable: {trainable_params:,}")

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Training history
    history: dict[str, list[float]] = {
        "train_total_loss": [],
        "train_prediction_loss": [],
        "train_energy_loss": [],
        "train_smoothness_loss": [],
        "train_energy_violation": [],
        "val_total_loss": [],
        "val_prediction_loss": [],
        "val_energy_loss": [],
        "val_smoothness_loss": [],
        "val_energy_violation": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    checkpoint_path = checkpoint_dir / f"{args.system}_best.pt"

    print(f"\n{'='*70}")
    print(f"  Training {args.system.capitalize()} — {args.epochs} epochs")
    print(f"{'='*70}\n")

    start_time = time.time()

    for epoch in tqdm(range(1, args.epochs + 1), desc="Training", unit="epoch"):
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer,
            args.alpha, args.beta, args.gamma, device,
        )

        # Validate
        val_metrics = validate_epoch(
            model, val_loader,
            args.alpha, args.beta, args.gamma, device,
        )

        # Step scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Record history
        for key in ["total_loss", "prediction_loss", "energy_loss", "smoothness_loss", "energy_violation"]:
            history[f"train_{key}"].append(train_metrics[key])
            history[f"val_{key}"].append(val_metrics[key])
        history["learning_rate"].append(current_lr)

        # Save best checkpoint
        if val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": best_val_loss,
                    "system": args.system,
                    "input_dim": model.input_dim,
                    "hidden_dim": model.hidden_dim,
                    "latent_dim": model.latent_dim,
                    "output_dim": model.output_dim,
                    "args": vars(args),
                },
                checkpoint_path,
            )

        # Periodic logging
        if epoch % 10 == 0 or epoch == 1:
            tqdm.write(
                f"  Epoch {epoch:>3d}/{args.epochs} | "
                f"Train Loss: {train_metrics['total_loss']:.6f} | "
                f"Val Loss: {val_metrics['total_loss']:.6f} | "
                f"Energy Viol: {val_metrics['energy_violation']:.6f} | "
                f"LR: {current_lr:.2e}"
            )

    elapsed = time.time() - start_time

    # Plot training curves
    plot_training_curves(history, args.system, plots_dir)

    # Save metrics
    metrics_path = results_dir / f"{args.system}_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[RESULTS] Training metrics saved to {metrics_path}")

    # Print summary table
    print(f"\n{'='*70}")
    print(f"  TRAINING SUMMARY — {args.system.capitalize()}")
    print(f"{'='*70}")
    print(f"  {'Metric':<30s} {'Value':>15s}")
    print(f"  {'-'*30} {'-'*15}")
    print(f"  {'Total training time':<30s} {elapsed:>12.1f} s")
    print(f"  {'Best epoch':<30s} {best_epoch:>15d}")
    print(f"  {'Best val loss':<30s} {best_val_loss:>15.6f}")
    print(f"  {'Final train MSE':<30s} {history['train_prediction_loss'][-1]:>15.6f}")
    print(f"  {'Final val MSE':<30s} {history['val_prediction_loss'][-1]:>15.6f}")
    print(f"  {'Final train energy viol.':<30s} {history['train_energy_violation'][-1]:>15.6f}")
    print(f"  {'Final val energy viol.':<30s} {history['val_energy_violation'][-1]:>15.6f}")
    print(f"  {'Checkpoint saved to':<30s} {str(checkpoint_path):>15s}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
