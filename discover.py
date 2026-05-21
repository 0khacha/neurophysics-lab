"""
Symbolic regression discovery script for NeurophysicsLab.

After training a PhysicsNet model, this script extracts latent representations
from test trajectories and uses PySR (symbolic regression) to find
human-readable mathematical expressions relating the learned latent features
to known physical quantities (energy, angular momentum, etc.).

Usage::

    python discover.py --system projectile
    python discover.py --system spring --n_test 500 --niterations 40
    python discover.py --system orbit --niterations 80

The goal is to rediscover conservation laws such as:
- E = ½mv² + mgy (projectile)
- E = ½kx² + ½mv² (spring)
- L = m(x·vy - y·vx) (orbit)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure the project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.physics_net import PhysicsNet, get_system_dims
from utils import set_seed, load_model, load_trajectories





def extract_latents_and_targets(
    model: PhysicsNet,
    trajectories: list[np.ndarray],
    system: str,
    window: int = 20,
) -> dict[str, np.ndarray]:
    """Extract latent representations and physical quantities from trajectories.

    For each trajectory, runs the model's ``get_latent`` method with sliding
    windows and collects the corresponding true physical quantities from the
    raw data at matching time indices.

    Args:
        model: Trained PhysicsNet model.
        trajectories: List of raw trajectory arrays.
        system: Physical system name, determines which quantities to extract.
        window: Sliding window size for latent extraction.

    Returns:
        Dictionary mapping quantity names to NumPy arrays. Always includes
        ``'latents'`` (shape ``(N, 32)``), plus system-specific physical
        quantities.
    """
    _, state_cols, energy_col = get_system_dims(system)

    all_latents = []
    all_quantities: dict[str, list[np.ndarray]] = {}

    for traj in trajectories:
        if traj.shape[0] < window:
            continue

        # Extract states for the model
        states = traj[:, state_cols].astype(np.float32)
        latents = model.get_latent(states, window=window)  # (num_windows, 32)

        # The latent at index i corresponds to window [i, i+window-1]
        # and predicts state at time i+window
        # We use the center of the window (i + window//2) for physical quantities
        n_windows = latents.shape[0]

        all_latents.append(latents)

        # Extract physical quantities at the target time step (end of window)
        target_indices = np.arange(window, window + n_windows)
        # Clip to valid range
        target_indices = np.clip(target_indices, 0, traj.shape[0] - 1)

        if system == "projectile":
            # Columns: t, x, y, vx, vy, E_kinetic, E_potential, E_total
            vx = traj[target_indices, 3]
            vy = traj[target_indices, 4]
            y = traj[target_indices, 2]
            v_squared = vx**2 + vy**2

            for name, values in [
                ("E_total", traj[target_indices, 7]),
                ("E_kinetic", traj[target_indices, 5]),
                ("E_potential", traj[target_indices, 6]),
                ("v_squared", v_squared),
                ("y", y),
            ]:
                all_quantities.setdefault(name, []).append(values)

        elif system == "spring":
            # Columns: t, x, v, E_kinetic, E_potential, E_total
            x = traj[target_indices, 1]
            v = traj[target_indices, 2]

            for name, values in [
                ("E_total", traj[target_indices, 5]),
                ("E_kinetic", traj[target_indices, 3]),
                ("E_potential", traj[target_indices, 4]),
                ("x_squared", x**2),
                ("v_squared", v**2),
            ]:
                all_quantities.setdefault(name, []).append(values)

        elif system == "orbit":
            # Columns: t, x, y, vx, vy, r, E_total, L
            x = traj[target_indices, 1]
            y_pos = traj[target_indices, 2]
            vx = traj[target_indices, 3]
            vy = traj[target_indices, 4]
            r = traj[target_indices, 5]

            for name, values in [
                ("E_total", traj[target_indices, 6]),
                ("L", traj[target_indices, 7]),
                ("v_squared", vx**2 + vy**2),
                ("inv_r", 1.0 / np.maximum(r, 1e-10)),
            ]:
                all_quantities.setdefault(name, []).append(values)

    result = {"latents": np.concatenate(all_latents, axis=0)}
    for name, arrays in all_quantities.items():
        result[name] = np.concatenate(arrays, axis=0)

    print(f"[EXTRACT] Collected {result['latents'].shape[0]} latent vectors")
    for name in all_quantities:
        print(f"  {name}: shape {result[name].shape}, range [{result[name].min():.4f}, {result[name].max():.4f}]")

    return result


def run_symbolic_regression(
    latents: np.ndarray,
    targets: np.ndarray,
    target_name: str,
    niterations: int = 40,
    max_samples: int = 10000,
) -> list[dict]:
    """Run PySR symbolic regression to find equations relating latents to a target.

    Fits a :class:`PySRRegressor` model with the specified configuration to
    discover symbolic expressions mapping latent dimensions to a scalar
    physical quantity.

    Args:
        latents: Latent vectors, shape ``(N, latent_dim)``.
        targets: Target physical quantity, shape ``(N,)``.
        target_name: Name of the target quantity for display.
        niterations: Number of PySR iterations. Default ``40``.
        max_samples: Maximum number of samples to use. Default ``10000``.

    Returns:
        List of dicts, each containing:
        ``equation_string``, ``latex_form``, ``r2_score``, ``complexity``.
    """
    try:
        from pysr import PySRRegressor
    except ImportError:
        print("[WARNING] PySR not installed. Install with: pip install pysr")
        print("         Returning placeholder results.")
        return [{
            "equation_string": f"placeholder({target_name})",
            "latex_form": f"\\text{{placeholder}}({target_name})",
            "r2_score": 0.0,
            "complexity": 0,
        }]

    # Subsample if too many points
    if latents.shape[0] > max_samples:
        idx = np.random.choice(latents.shape[0], max_samples, replace=False)
        X = latents[idx]
        y = targets[idx]
    else:
        X = latents
        y = targets

    # Remove NaN/Inf
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X = X[mask]
    y = y[mask]

    if len(y) < 100:
        print(f"[WARNING] Only {len(y)} valid samples for {target_name}, skipping.")
        return []

    print(f"\n[PYSR] Fitting {target_name} with {X.shape[0]} samples, {niterations} iterations...")

    model = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "*", "-", "/"],
        unary_operators=["sin", "cos", "sqrt", "exp"],
        populations=20,
        maxsize=25,
        parsimony=0.01,
        random_state=42,
        deterministic=True,
        procs=1,
        multithreading=False,
        temp_equation_file=True,
        verbosity=0,
    )

    model.fit(X, y)

    # Extract top equations
    equations = model.equations_
    if equations is None or len(equations) == 0:
        print(f"[WARNING] No equations discovered for {target_name}")
        return []

    # Sort by score (R²-like metric), take top 3
    results = []
    sorted_eqs = equations.sort_values("loss", ascending=True).head(3)

    for _, row in sorted_eqs.iterrows():
        eq_str = str(row.get("equation", row.get("sympy_format", "unknown")))
        complexity = int(row.get("complexity", 0))

        # Compute R² score
        try:
            y_pred = model.predict(X, index=row.name if hasattr(row, 'name') else 0)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / max(ss_tot, 1e-10)
        except Exception:
            r2 = float(row.get("score", 0.0))

        # Try to get LaTeX form
        try:
            from sympy import latex, sympify
            latex_form = latex(sympify(eq_str))
        except Exception:
            latex_form = eq_str

        results.append({
            "equation_string": eq_str,
            "latex_form": latex_form,
            "r2_score": float(r2),
            "complexity": complexity,
        })

    return results


def main() -> None:
    """Entry point for the symbolic regression discovery script.

    Loads a trained model, extracts latent representations from test
    trajectories, and runs PySR to discover equations relating latent
    features to physical quantities.
    """
    parser = argparse.ArgumentParser(
        description="Discover conservation laws via symbolic regression on PhysicsNet latents."
    )
    parser.add_argument(
        "--system",
        type=str,
        required=True,
        choices=["projectile", "spring", "orbit"],
        help="Physical system to analyse.",
    )
    parser.add_argument("--n_test", type=int, default=500, help="Number of test trajectories.")
    parser.add_argument("--niterations", type=int, default=40, help="PySR iterations per target.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    set_seed(args.seed)

    # Paths
    data_dir = PROJECT_ROOT / "data"
    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = load_model(args.system, checkpoint_dir)

    # Load test data
    all_trajs = load_trajectories(args.system, data_dir)
    trajectories = all_trajs[-args.n_test:]
    print(f"[DATA] Using {len(trajectories)} test trajectories")

    # Extract latents and physical quantities
    data = extract_latents_and_targets(model, trajectories, args.system)
    latents = data["latents"]

    # Determine targets based on system
    if args.system == "projectile":
        target_quantities = {
            "E_total": data["E_total"],
            "E_kinetic": data["E_kinetic"],
            "E_potential": data["E_potential"],
        }
        known_equations = {
            "E_total": "E = ½mv² + mgy",
            "E_kinetic": "E_k = ½mv²",
            "E_potential": "E_p = mgy",
        }
    elif args.system == "spring":
        target_quantities = {
            "E_total": data["E_total"],
            "E_kinetic": data["E_kinetic"],
            "E_potential": data["E_potential"],
        }
        known_equations = {
            "E_total": "E = ½mv² + ½kx²",
            "E_kinetic": "E_k = ½mv²",
            "E_potential": "E_p = ½kx²",
        }
    elif args.system == "orbit":
        target_quantities = {
            "E_total": data["E_total"],
            "L": data["L"],
            "v_squared": data["v_squared"],
        }
        known_equations = {
            "E_total": "E = ½mv² - GMm/r",
            "L": "L = m(x·vy - y·vx)",
            "v_squared": "v² = vx² + vy²",
        }
    else:
        raise ValueError(f"Unknown system: {args.system}")

    # Run symbolic regression for each target
    all_results = []
    for target_name, target_values in target_quantities.items():
        equations = run_symbolic_regression(
            latents, target_values, target_name,
            niterations=args.niterations,
        )

        for eq in equations:
            eq["target_quantity"] = target_name
            eq["known_equation"] = known_equations.get(target_name, "Unknown")

        all_results.extend(equations)

        # Print results
        print(f"\n{'─'*60}")
        print(f"  {target_name} — Top Equations")
        print(f"{'─'*60}")
        for i, eq in enumerate(equations, 1):
            print(f"  {i}. {eq['equation_string']}")
            print(f"     R² = {eq['r2_score']:.4f} | Complexity = {eq['complexity']}")
            print(f"     Known: {eq['known_equation']}")
        print()

    # Save results
    output_path = results_dir / "discovered_equations.json"

    # Load existing results if present and merge
    existing = {}
    if output_path.exists():
        with open(output_path, "r") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = {}

    existing[args.system] = all_results

    with open(output_path, "w") as f:
        json.dump(existing, f, indent=2)

    print(f"[RESULTS] Discovered equations saved to {output_path}")

    # Print final summary
    print(f"\n{'='*70}")
    print(f"  DISCOVERY SUMMARY — {args.system.capitalize()}")
    print(f"{'='*70}")
    print(f"  {'Target':<20s} {'Best R²':>10s} {'Best Equation':<40s}")
    print(f"  {'-'*20} {'-'*10} {'-'*40}")

    seen_targets = set()
    for eq in all_results:
        if eq["target_quantity"] not in seen_targets:
            seen_targets.add(eq["target_quantity"])
            print(
                f"  {eq['target_quantity']:<20s} "
                f"{eq['r2_score']:>10.4f} "
                f"{eq['equation_string'][:40]:<40s}"
            )
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
