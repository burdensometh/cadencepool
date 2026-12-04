"""Shim for ``cadencepool.fanout_merge`` vocabulary."""

from .fanout.core import (
    ContributionMerge,
    Delivery,
    DeliveryReceipt,
    Fanout,
    FanOut,
    FanoutMerge,
    FanoutRegistry,
    Merge,
    MergeResult,
    SuccessorMerge,
)
from .fanout.coordinator import FanoutCoordinator, FanoutSession, Successor

__all__ = [
    "FanoutMerge", "FanoutRegistry", "FanoutCoordinator", "FanoutSession", "Successor",
    "Merge", "ContributionMerge", "SuccessorMerge", "Fanout", "FanOut",
    "Delivery", "DeliveryReceipt", "MergeResult",
]
