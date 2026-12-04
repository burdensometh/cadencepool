"""Training-side shim: fan-out gradient scattering for shared views."""

from ..fanout.coordinator import (
    FanoutCoordinator,
    FanoutSession,
    Successor,
    SuccessorRun,
    successor_gradient,
)
from ..fanout.core import Delivery, DeliveryReceipt, FanoutMerge, MergeResult
from ..fanout.scatter import scatter_contribution, scatter_tensor

__all__ = [
    "FanoutCoordinator", "FanoutSession", "Successor", "SuccessorRun", "successor_gradient",
    "FanoutMerge", "Delivery", "DeliveryReceipt", "MergeResult",
    "scatter_contribution", "scatter_tensor",
]
