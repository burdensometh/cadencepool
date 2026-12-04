"""CadencePool fan-out: one shared view, multiple successors, scatter-merged
real contributions with idempotent delivery, conflict detection,
cancellation-safe resources and persisted per-position provenance.
"""

from ..errors import (
    ConflictError,
    DeliveryConflictError,
    FanoutConflictError,
    FanoutError,
    IdentityConflictError,
    SubmissionConflictError,
    SuccessorConflictError,
    UnknownSuccessorError,
)
from .coordinator import (
    FanoutCoordinator,
    FanoutRunner,
    FanoutSession,
    Successor,
    SuccessorCoordinator,
    SuccessorRun,
    successor_gradient,
)
from .core import (
    Delivery,
    DeliveryReceipt,
    FanoutMerge,
    FanoutRegistry,
    MergeResult,
    MergeRegistry,
    MergeLedger,
    ContributionMerge,
    SuccessorMerge,
    Fanout,
    FanOut,
    FanoutManager,
    merge_fanout,
)
from .scatter import (
    content_digest,
    delivery_fingerprint,
    gather_physical,
    logical_physical_indices,
    scatter_add,
    scatter_contribution,
    scatter_tensor,
    scatter_to_base,
    scatter_gradient,
    unscatter_subtract,
)
from .scenario import run_fanout_demo, run_fanout_scenario

__all__ = [
    # errors
    "FanoutError", "ConflictError", "DeliveryConflictError", "FanoutConflictError",
    "IdentityConflictError", "SubmissionConflictError", "SuccessorConflictError",
    "UnknownSuccessorError",
    # core ledger
    "Delivery", "DeliveryReceipt", "MergeResult", "FanoutMerge", "FanoutRegistry",
    "MergeRegistry", "MergeLedger", "ContributionMerge", "SuccessorMerge",
    "Fanout", "FanOut", "FanoutManager", "merge_fanout",
    # coordinator
    "Successor", "SuccessorRun", "FanoutCoordinator", "FanoutSession",
    "FanoutRunner", "SuccessorCoordinator", "successor_gradient",
    # scatter
    "content_digest", "delivery_fingerprint", "logical_physical_indices",
    "scatter_add", "scatter_contribution", "scatter_tensor",
    "scatter_to_base", "scatter_gradient",
    "unscatter_subtract", "gather_physical",
    # scenario / demo
    "run_fanout_scenario", "run_fanout_demo",
]
