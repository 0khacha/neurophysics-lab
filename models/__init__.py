"""
models — Physics-informed neural network components for NeurophysicsLab.

Public API
----------
.. autoclass:: PhysicsNet
.. autoclass:: TrajectoryDataset
.. autofunction:: create_model
.. autofunction:: get_system_dims
.. autofunction:: prediction_loss
.. autofunction:: energy_loss
.. autofunction:: smoothness_loss
.. autofunction:: physics_loss
.. autofunction:: energy_violation_metric
"""

from .losses import (
    energy_loss,
    energy_violation_metric,
    physics_loss,
    prediction_loss,
    smoothness_loss,
)
from .physics_net import (
    PhysicsNet,
    TrajectoryDataset,
    create_model,
    get_system_dims,
)

__all__ = [
    # Model
    "PhysicsNet",
    "TrajectoryDataset",
    "create_model",
    "get_system_dims",
    # Losses
    "prediction_loss",
    "energy_loss",
    "smoothness_loss",
    "physics_loss",
    "energy_violation_metric",
]
