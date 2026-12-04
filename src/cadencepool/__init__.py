"""CadencePool public API."""

from .budget import BudgetPolicy
from .codec import BlockCodec, CodecConfig
from .fanout import (
    ConflictError,
    Delivery,
    DeliveryReceipt,
    FanoutCoordinator,
    FanoutMerge,
    FanoutRegistry,
    FanoutSession,
    MergeResult,
    Successor,
    run_fanout_demo,
    run_fanout_scenario,
    scatter_contribution,
)
from .reclaim import ActivationPool
from .tensor import Tensor, TensorLayout
from .training import TrainingSession

__all__ = [
    "ActivationPool",
    "BlockCodec",
    "BudgetPolicy",
    "CodecConfig",
    "Tensor",
    "TensorLayout",
    "TrainingSession",
    # fan-out / scatter merge
    "FanoutMerge",
    "FanoutRegistry",
    "FanoutCoordinator",
    "FanoutSession",
    "Successor",
    "Delivery",
    "DeliveryReceipt",
    "MergeResult",
    "ConflictError",
    "scatter_contribution",
    "run_fanout_scenario",
    "run_fanout_demo",
]

__version__ = "0.1.0"
