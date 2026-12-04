"""Convenience alias module: successor handles and coordinator."""

from .fanout.coordinator import (
    FanoutCoordinator,
    FanoutRunner,
    FanoutSession,
    Successor,
    SuccessorCoordinator,
    SuccessorRun,
    successor_gradient,
)
from .fanout.core import Delivery, DeliveryReceipt, FanoutMerge, MergeResult

__all__ = [
    "Successor", "SuccessorRun", "FanoutCoordinator", "FanoutSession",
    "FanoutRunner", "SuccessorCoordinator", "successor_gradient",
    "FanoutMerge", "Delivery", "DeliveryReceipt", "MergeResult",
]
