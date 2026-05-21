"""
NeurophysicsLab — Physics Data Simulation Module
==========================================

Generates synthetic trajectory data for three canonical physics systems:

1. **Projectile** (gravity): 2D ballistic motion under uniform gravity.
2. **Spring** (harmonic oscillator): 1D mass-spring system.
3. **Orbit**: 2D gravitational orbit around a central mass.

Each system produces 2000 trajectories with randomised initial conditions.
All random seeds are fixed to 42 for reproducibility.

Usage
-----
    python data/simulate.py                       # from project root
    python simulate.py                            # from data/ directory

Output
------
For each system ``{system}`` the following files are written to ``data/``:

* ``{system}_trajectories.npy``  – list of per-trajectory numpy arrays
* ``{system}_params.npy``        – list of parameter dicts
* ``{system}_sample.csv``        – first 5 trajectories (CSV, with trajectory_id)

Sample trajectory plots are saved to ``plots/``.
"""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------

SEED: int = 42
"""Master random seed used throughout the module."""

N_TRAJECTORIES: int = 2000
"""Number of trajectories to generate per system."""

DATA_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parent
"""Absolute path to the ``data/`` directory."""

PLOTS_DIR: pathlib.Path = DATA_DIR.parent / "plots"
"""Absolute path to the ``plots/`` directory."""

# Physics constants
G_ACCEL: float = 9.81
"""Acceleration due to gravity (m/s²) for the projectile system."""

G_GRAV: float = 6.674e-11
"""Gravitational constant (m³ kg⁻¹ s⁻²) for the orbit system."""

M_CENTRAL: float = 1e12
"""Central mass (kg) for the orbit system."""


# ===================================================================
# System 1 — Projectile (gravity)
# ===================================================================

def simulate_projectile_trajectory(
    vx0: float,
    vy0: float,
    dt: float = 0.01,
    g: float = G_ACCEL,
    m: float = 1.0,
) -> np.ndarray:
    """Simulate 2-D projectile motion under uniform gravity.

    The equations of motion are:

    .. math::
        \\ddot{x} = 0, \\quad \\ddot{y} = -g

    Energy bookkeeping (with ground at y = 0):

    * :math:`E_k = \\tfrac{1}{2} m (v_x^2 + v_y^2)`
    * :math:`E_p = m g y`
    * :math:`E   = E_k + E_p`

    Parameters
    ----------
    vx0 : float
        Initial horizontal velocity (m/s).
    vy0 : float
        Initial vertical velocity (m/s).
    dt : float, optional
        Time step in seconds (default 0.01).
    g : float, optional
        Gravitational acceleration (default 9.81 m/s²).
    m : float, optional
        Mass of the projectile (default 1.0 kg).

    Returns
    -------
    np.ndarray
        Array of shape ``(N, 8)`` with columns
        ``[t, x, y, vx, vy, E_kinetic, E_potential, E_total]``.
    """
    x, y = 0.0, 0.0
    vx, vy = vx0, vy0
    t = 0.0

    records: list[list[float]] = []
    while True:
        ek = 0.5 * m * (vx ** 2 + vy ** 2)
        ep = m * g * y
        et = ek + ep
        records.append([t, x, y, vx, vy, ek, ep, et])

        # Advance using analytic (Euler is exact for constant acceleration)
        x += vx * dt
        y += vy * dt
        vy -= g * dt
        t += dt

        if y < 0.0:
            break

    return np.array(records, dtype=np.float64)


def generate_projectile_trajectories(
    n: int = N_TRAJECTORIES,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    """Generate *n* projectile trajectories with random initial velocities.

    Parameters
    ----------
    n : int
        Number of trajectories to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Each dict contains:
        - ``'params'``: dict with keys ``vx0``, ``vy0``, ``m``, ``g``
        - ``'data'``: np.ndarray of shape ``(T, 8)``
        - ``'columns'``: list of column names
    """
    rng = np.random.RandomState(seed)
    columns = ["t", "x", "y", "vx", "vy", "E_kinetic", "E_potential", "E_total"]

    trajectories: list[dict[str, Any]] = []
    for _ in range(n):
        vx0 = rng.uniform(5.0, 20.0)
        vy0 = rng.uniform(10.0, 30.0)
        data = simulate_projectile_trajectory(vx0, vy0)
        trajectories.append({
            "params": {"vx0": vx0, "vy0": vy0, "m": 1.0, "g": G_ACCEL},
            "data": data,
            "columns": columns,
        })
    return trajectories


# ===================================================================
# System 2 — Spring (harmonic oscillator)
# ===================================================================

def simulate_spring_trajectory(
    k: float,
    m: float,
    x0: float,
    v0: float,
    n_steps: int = 200,
    dt: float = 0.05,
) -> np.ndarray:
    """Simulate a 1-D harmonic oscillator (mass on a spring).

    The equation of motion is:

    .. math::
        m \\ddot{x} = -k x

    Energy bookkeeping:

    * :math:`E_k = \\tfrac{1}{2} m v^2`
    * :math:`E_p = \\tfrac{1}{2} k x^2`
    * :math:`E   = E_k + E_p`

    Integration uses the *symplectic Euler* (semi-implicit Euler) method
    which preserves energy much better than explicit Euler for oscillators.

    Parameters
    ----------
    k : float
        Spring constant (N/m).
    m : float
        Mass (kg).
    x0 : float
        Initial displacement (m).
    v0 : float
        Initial velocity (m/s).
    n_steps : int, optional
        Number of time steps (default 200).
    dt : float, optional
        Time step in seconds (default 0.05).

    Returns
    -------
    np.ndarray
        Array of shape ``(n_steps + 1, 6)`` with columns
        ``[t, x, v, E_kinetic, E_potential, E_total]``.
    """
    x, v = x0, v0
    t = 0.0

    records: list[list[float]] = []
    for _ in range(n_steps + 1):
        ek = 0.5 * m * v ** 2
        ep = 0.5 * k * x ** 2
        et = ek + ep
        records.append([t, x, v, ek, ep, et])

        # Symplectic Euler: update v first, then x
        a = -k / m * x
        v += a * dt
        x += v * dt
        t += dt

    return np.array(records, dtype=np.float64)


def generate_spring_trajectories(
    n: int = N_TRAJECTORIES,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    """Generate *n* harmonic-oscillator trajectories with random parameters.

    Parameters
    ----------
    n : int
        Number of trajectories to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Each dict contains:
        - ``'params'``: dict with keys ``k``, ``m``, ``x0``, ``v0``
        - ``'data'``: np.ndarray of shape ``(201, 6)``
        - ``'columns'``: list of column names
    """
    rng = np.random.RandomState(seed)
    columns = ["t", "x", "v", "E_kinetic", "E_potential", "E_total"]

    trajectories: list[dict[str, Any]] = []
    for _ in range(n):
        k = rng.uniform(0.5, 5.0)
        m = 1.0
        x0 = rng.uniform(-2.0, 2.0)
        v0 = rng.uniform(-1.0, 1.0)
        data = simulate_spring_trajectory(k, m, x0, v0)
        trajectories.append({
            "params": {"k": k, "m": m, "x0": x0, "v0": v0},
            "data": data,
            "columns": columns,
        })
    return trajectories


# ===================================================================
# System 3 — Circular orbit
# ===================================================================

def _orbit_derivatives(
    t: float,
    state: np.ndarray,
    GM: float,
) -> np.ndarray:
    """Right-hand side for the two-body orbit ODE.

    State vector: ``[x, y, vx, vy]``

    Equations of motion:

    .. math::
        \\ddot{\\mathbf{r}} = -\\frac{GM}{|\\mathbf{r}|^3} \\mathbf{r}

    Parameters
    ----------
    t : float
        Current time (unused — autonomous system).
    state : np.ndarray
        State vector ``[x, y, vx, vy]``.
    GM : float
        Gravitational parameter :math:`G M`.

    Returns
    -------
    np.ndarray
        Derivative vector ``[vx, vy, ax, ay]``.
    """
    x, y, vx, vy = state
    r3 = (x ** 2 + y ** 2) ** 1.5
    ax = -GM * x / r3
    ay = -GM * y / r3
    return np.array([vx, vy, ax, ay])


def simulate_orbit_trajectory(
    r0: float,
    G: float = G_GRAV,
    M: float = M_CENTRAL,
    perturbation_frac: float = 0.02,
    rng: np.random.RandomState | None = None,
) -> np.ndarray:
    """Simulate a near-circular orbit around a central mass.

    The satellite starts at ``(r0, 0)`` with velocity ``(0, v_circ + δv)``
    where :math:`v_{\\text{circ}} = \\sqrt{GM/r_0}` and δv is a small random
    perturbation to produce a slightly elliptical orbit.

    The integration spans one full orbital period
    :math:`T = 2\\pi r_0 / v_{\\text{circ}}`.

    Conserved quantities recorded:

    * Total energy:
      :math:`E = \\tfrac{1}{2} m v^2 - \\frac{G M m}{r}`  (with m = 1)
    * Angular momentum:
      :math:`L = x v_y - y v_x`

    Parameters
    ----------
    r0 : float
        Initial orbital radius (m).
    G : float, optional
        Gravitational constant.
    M : float, optional
        Central mass (kg).
    perturbation_frac : float, optional
        Fractional perturbation applied to the circular velocity.
    rng : np.random.RandomState or None
        Random state for the perturbation; if *None* no perturbation.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, 8)`` with columns
        ``[t, x, y, vx, vy, r, E_total, L]``.
    """
    GM = G * M
    v_circ = np.sqrt(GM / r0)

    # Small random perturbation to make orbit slightly elliptical
    if rng is not None:
        delta_v = rng.uniform(-perturbation_frac, perturbation_frac) * v_circ
    else:
        delta_v = 0.0
    vy0 = v_circ + delta_v

    # Orbital period (approximate, for circular)
    T_orbit = 2.0 * np.pi * r0 / v_circ

    # Initial state: satellite at (r0, 0), moving in +y direction
    y0 = np.array([r0, 0.0, 0.0, vy0])

    # Solve with RK45
    t_span = (0.0, T_orbit)
    t_eval = np.linspace(0.0, T_orbit, 500)

    sol = solve_ivp(
        fun=lambda t, s: _orbit_derivatives(t, s, GM),
        t_span=t_span,
        y0=y0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
    )

    if not sol.success:
        raise RuntimeError(f"Orbit integration failed: {sol.message}")

    ts = sol.t                    # (N,)
    xs, ys = sol.y[0], sol.y[1]   # positions
    vxs, vys = sol.y[2], sol.y[3] # velocities

    rs = np.sqrt(xs ** 2 + ys ** 2)

    # Total specific energy: E = 0.5*v² - GM/r  (mass m=1)
    v2 = vxs ** 2 + vys ** 2
    E_total = 0.5 * v2 - GM / rs

    # Angular momentum: L = x*vy - y*vx  (mass m=1)
    L = xs * vys - ys * vxs

    data = np.column_stack([ts, xs, ys, vxs, vys, rs, E_total, L])
    return data


def generate_orbit_trajectories(
    n: int = N_TRAJECTORIES,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    """Generate *n* orbit trajectories with random orbital radii.

    Parameters
    ----------
    n : int
        Number of trajectories to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Each dict contains:
        - ``'params'``: dict with keys ``r0``, ``v_circ``, ``G``, ``M``
        - ``'data'``: np.ndarray of shape ``(500, 8)``
        - ``'columns'``: list of column names
    """
    rng = np.random.RandomState(seed)
    columns = ["t", "x", "y", "vx", "vy", "r", "E_total", "L"]

    trajectories: list[dict[str, Any]] = []
    for _ in range(n):
        r0 = rng.uniform(50.0, 200.0)
        v_circ = np.sqrt(G_GRAV * M_CENTRAL / r0)
        data = simulate_orbit_trajectory(r0, rng=rng)
        trajectories.append({
            "params": {
                "r0": r0,
                "v_circ": v_circ,
                "G": G_GRAV,
                "M": M_CENTRAL,
            },
            "data": data,
            "columns": columns,
        })
    return trajectories


# ===================================================================
# Saving utilities
# ===================================================================

def save_trajectories(
    trajectories: List[Dict[str, Any]],
    system_name: str,
    output_dir: pathlib.Path = DATA_DIR,
) -> None:
    """Persist trajectory data as ``.npy`` arrays and a sample CSV.

    Files written:
    * ``{system}_trajectories.npy`` — list of data arrays
    * ``{system}_params.npy``       — list of param dicts
    * ``{system}_sample.csv``       — first 5 trajectories concatenated

    Parameters
    ----------
    trajectories : list of dict
        Trajectory dicts as returned by the ``generate_*`` functions.
    system_name : str
        System identifier (e.g. ``'projectile'``).
    output_dir : pathlib.Path
        Directory to write files into.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract arrays and params
    data_arrays = [traj["data"] for traj in trajectories]
    param_dicts = [traj["params"] for traj in trajectories]
    columns = trajectories[0]["columns"]

    # Save numpy files
    np.save(
        str(output_dir / f"{system_name}_trajectories.npy"),
        np.array(data_arrays, dtype=object),
        allow_pickle=True,
    )
    np.save(
        str(output_dir / f"{system_name}_params.npy"),
        np.array(param_dicts, dtype=object),
        allow_pickle=True,
    )

    # Build sample CSV from first 5 trajectories
    frames: list[pd.DataFrame] = []
    for idx in range(min(5, len(trajectories))):
        df = pd.DataFrame(trajectories[idx]["data"], columns=columns)
        df.insert(0, "trajectory_id", idx)
        frames.append(df)

    sample_df = pd.concat(frames, ignore_index=True)
    csv_path = output_dir / f"{system_name}_sample.csv"
    sample_df.to_csv(csv_path, index=False)

    print(
        f"  [{system_name}] Saved {len(trajectories)} trajectories  "
        f"→  {system_name}_trajectories.npy, "
        f"{system_name}_params.npy, "
        f"{system_name}_sample.csv"
    )


# ===================================================================
# Plotting
# ===================================================================

def plot_sample_trajectories(
    system: str,
    n: int = 5,
    trajectories: List[Dict[str, Any]] | None = None,
) -> None:
    """Generate and save sample trajectory plots for a given system.

    If *trajectories* is ``None`` they are loaded from the ``.npy`` files in
    ``DATA_DIR``.

    Plots are saved to ``plots/{system}_sample.png``.

    Parameters
    ----------
    system : str
        One of ``'projectile'``, ``'spring'``, ``'orbit'``.
    n : int, optional
        Number of sample trajectories to plot (default 5).
    trajectories : list of dict or None
        Pre-generated trajectories; loaded from disk when *None*.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load from disk if not provided
    if trajectories is None:
        data_arrays = np.load(
            str(DATA_DIR / f"{system}_trajectories.npy"),
            allow_pickle=True,
        )
        param_dicts = np.load(
            str(DATA_DIR / f"{system}_params.npy"),
            allow_pickle=True,
        )
        if system == "projectile":
            columns = ["t", "x", "y", "vx", "vy", "E_kinetic", "E_potential", "E_total"]
        elif system == "spring":
            columns = ["t", "x", "v", "E_kinetic", "E_potential", "E_total"]
        elif system == "orbit":
            columns = ["t", "x", "y", "vx", "vy", "r", "E_total", "L"]
        else:
            raise ValueError(f"Unknown system: {system}")
        trajectories = [
            {"params": param_dicts[i], "data": data_arrays[i], "columns": columns}
            for i in range(len(data_arrays))
        ]

    samples = trajectories[:n]

    if system == "projectile":
        _plot_projectile(samples)
    elif system == "spring":
        _plot_spring(samples)
    elif system == "orbit":
        _plot_orbit(samples)
    else:
        raise ValueError(f"Unknown system: {system}")


def _plot_projectile(samples: List[Dict[str, Any]]) -> None:
    """Plot projectile trajectory samples (x–y and energy vs time).

    Parameters
    ----------
    samples : list of dict
        Subset of projectile trajectory dicts.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax_traj = axes[0]
    ax_energy = axes[1]

    for i, traj in enumerate(samples):
        d = traj["data"]
        t, x, y = d[:, 0], d[:, 1], d[:, 2]
        ek, ep, et = d[:, 5], d[:, 6], d[:, 7]

        ax_traj.plot(x, y, label=f"Traj {i}")
        ax_energy.plot(t, et, label=f"E_total {i}")

    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.set_title("Projectile Trajectories (x vs y)")
    ax_traj.legend(fontsize=8)
    ax_traj.grid(True, alpha=0.3)

    ax_energy.set_xlabel("t (s)")
    ax_energy.set_ylabel("Energy (J)")
    ax_energy.set_title("Total Energy vs Time")
    ax_energy.legend(fontsize=8)
    ax_energy.grid(True, alpha=0.3)

    fig.tight_layout()
    path = PLOTS_DIR / "projectile_sample.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot → {path}")


def _plot_spring(samples: List[Dict[str, Any]]) -> None:
    """Plot spring oscillator samples (displacement and energy vs time).

    Parameters
    ----------
    samples : list of dict
        Subset of spring trajectory dicts.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax_disp = axes[0]
    ax_energy = axes[1]

    for i, traj in enumerate(samples):
        d = traj["data"]
        t, x = d[:, 0], d[:, 1]
        ek, ep, et = d[:, 3], d[:, 4], d[:, 5]

        ax_disp.plot(t, x, label=f"Traj {i}")
        ax_energy.plot(t, et, label=f"E_total {i}")

    ax_disp.set_xlabel("t (s)")
    ax_disp.set_ylabel("x (m)")
    ax_disp.set_title("Spring Displacement vs Time")
    ax_disp.legend(fontsize=8)
    ax_disp.grid(True, alpha=0.3)

    ax_energy.set_xlabel("t (s)")
    ax_energy.set_ylabel("Energy (J)")
    ax_energy.set_title("Total Energy vs Time")
    ax_energy.legend(fontsize=8)
    ax_energy.grid(True, alpha=0.3)

    fig.tight_layout()
    path = PLOTS_DIR / "spring_sample.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot → {path}")


def _plot_orbit(samples: List[Dict[str, Any]]) -> None:
    """Plot orbit samples (x–y orbit and energy + angular momentum).

    Parameters
    ----------
    samples : list of dict
        Subset of orbit trajectory dicts.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax_orbit = axes[0]
    ax_energy = axes[1]
    ax_angmom = axes[2]

    for i, traj in enumerate(samples):
        d = traj["data"]
        t = d[:, 0]
        x, y = d[:, 1], d[:, 2]
        E_total = d[:, 6]
        L = d[:, 7]

        ax_orbit.plot(x, y, label=f"Traj {i}")
        ax_energy.plot(t, E_total, label=f"E {i}")
        ax_angmom.plot(t, L, label=f"L {i}")

    ax_orbit.set_xlabel("x (m)")
    ax_orbit.set_ylabel("y (m)")
    ax_orbit.set_title("Orbits (x vs y)")
    ax_orbit.set_aspect("equal")
    ax_orbit.legend(fontsize=8)
    ax_orbit.grid(True, alpha=0.3)
    ax_orbit.plot(0, 0, "k*", markersize=12, label="Central mass")

    ax_energy.set_xlabel("t (s)")
    ax_energy.set_ylabel("Energy (J/kg)")
    ax_energy.set_title("Total Specific Energy vs Time")
    ax_energy.legend(fontsize=8)
    ax_energy.grid(True, alpha=0.3)

    ax_angmom.set_xlabel("t (s)")
    ax_angmom.set_ylabel("L (m²/s)")
    ax_angmom.set_title("Specific Angular Momentum vs Time")
    ax_angmom.legend(fontsize=8)
    ax_angmom.grid(True, alpha=0.3)

    fig.tight_layout()
    path = PLOTS_DIR / "orbit_sample.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot → {path}")


# ===================================================================
# Top-level driver
# ===================================================================

def generate_all() -> Dict[str, List[Dict[str, Any]]]:
    """Generate, save, and plot all three physics systems.

    This is the main entry point for data generation.  It:

    1. Generates 2000 trajectories for each system.
    2. Saves ``.npy`` and ``.csv`` files to ``data/``.
    3. Produces sample trajectory plots in ``plots/``.

    Returns
    -------
    dict
        Mapping from system name to list of trajectory dicts.
    """
    print("=" * 60)
    print("NeurophysicsLab — Generating simulation data")
    print("=" * 60)

    all_data: dict[str, list[dict[str, Any]]] = {}

    # --- Projectile ---
    print("\n[1/3] Generating projectile trajectories ...")
    projectile_trajs = generate_projectile_trajectories()
    save_trajectories(projectile_trajs, "projectile")
    plot_sample_trajectories("projectile", n=5, trajectories=projectile_trajs)
    all_data["projectile"] = projectile_trajs

    # --- Spring ---
    print("\n[2/3] Generating spring (harmonic oscillator) trajectories ...")
    spring_trajs = generate_spring_trajectories()
    save_trajectories(spring_trajs, "spring")
    plot_sample_trajectories("spring", n=5, trajectories=spring_trajs)
    all_data["spring"] = spring_trajs

    # --- Orbit ---
    print("\n[3/3] Generating orbit trajectories ...")
    orbit_trajs = generate_orbit_trajectories()
    save_trajectories(orbit_trajs, "orbit")
    plot_sample_trajectories("orbit", n=5, trajectories=orbit_trajs)
    all_data["orbit"] = orbit_trajs

    print("\n" + "=" * 60)
    print("All data generated successfully.")
    print("=" * 60)

    return all_data


# ===================================================================
# Convenience wrappers (interface expected by train.py / discover.py)
# ===================================================================

def simulate_projectile(n_trajectories: int = N_TRAJECTORIES, seed: int = SEED) -> List[Dict[str, Any]]:
    """Generate projectile trajectories (wrapper for ``generate_projectile_trajectories``).

    This wrapper provides the interface expected by ``train.py`` and
    ``discover.py``:  ``simulate_projectile(n_trajectories=..., seed=...)``.

    Parameters
    ----------
    n_trajectories : int
        Number of trajectories to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Each dict has keys ``'data'``, ``'columns'``, ``'params'``.
    """
    return generate_projectile_trajectories(n=n_trajectories, seed=seed)


def simulate_spring(n_trajectories: int = N_TRAJECTORIES, seed: int = SEED) -> List[Dict[str, Any]]:
    """Generate spring (harmonic oscillator) trajectories.

    Wrapper for ``generate_spring_trajectories`` with the interface expected
    by ``train.py`` and ``discover.py``.

    Parameters
    ----------
    n_trajectories : int
        Number of trajectories to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Each dict has keys ``'data'``, ``'columns'``, ``'params'``.
    """
    return generate_spring_trajectories(n=n_trajectories, seed=seed)


def simulate_orbit(n_trajectories: int = N_TRAJECTORIES, seed: int = SEED) -> List[Dict[str, Any]]:
    """Generate orbit trajectories.

    Wrapper for ``generate_orbit_trajectories`` with the interface expected
    by ``train.py`` and ``discover.py``.

    Parameters
    ----------
    n_trajectories : int
        Number of trajectories to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Each dict has keys ``'data'``, ``'columns'``, ``'params'``.
    """
    return generate_orbit_trajectories(n=n_trajectories, seed=seed)


# ===================================================================
# CLI entry point
# ===================================================================

if __name__ == "__main__":
    generate_all()
