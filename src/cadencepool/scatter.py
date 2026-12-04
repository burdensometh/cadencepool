"""Convenience alias module: layout-aware scatter primitives."""

from .fanout.scatter import (
    content_digest,
    delivery_fingerprint,
    gather_physical,
    logical_physical_indices,
    scatter_add,
    scatter_contribution,
    scatter_tensor,
    unscatter_subtract,
)

__all__ = [
    "content_digest", "delivery_fingerprint", "logical_physical_indices",
    "scatter_add", "scatter_contribution", "scatter_tensor",
    "unscatter_subtract", "gather_physical",
]
