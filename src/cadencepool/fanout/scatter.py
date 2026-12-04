"""Layout-aware scattering of successor contributions into base storage.

A shared view (for example a transpose) exposes logical elements in an order
that differs from the underlying physical storage.  A successor computes a
real contribution (typically a gradient with respect to the view) in the
view's *logical* order.  Scattering maps every logical position back to the
physical storage index named by the view layout and accumulates the value
there.  The mapping is driven entirely by :class:`~cadencepool.tensor.TensorLayout`,
so transposes, reversed axes and offsets are handled without silently
treating the view as a contiguous tensor.
"""

from __future__ import annotations

from hashlib import sha256
from struct import pack
from typing import Sequence

from ..errors import LayoutError
from ..tensor import Tensor, TensorLayout, contiguous_strides


def content_digest(values: Sequence[float]) -> str:
    """Deterministic SHA-256 over the logical values as big-endian doubles."""
    digest = sha256()
    for value in values:
        digest.update(pack("!d", float(value)))
    return digest.hexdigest()


def layout_is_plain(layout: TensorLayout, storage_size: int | None = None) -> bool:
    """True for an identity-style layout: offset 0 with contiguous strides.

    Transposes, reversed axes and offset slices are not plain, which lets
    callers distinguish the shared view from its contiguous base when argument
    order is ambiguous.
    """
    if layout.offset != 0:
        return False
    if layout.strides != contiguous_strides(layout.shape):
        return False
    if layout.min_storage_index != 0:
        return False
    if storage_size is not None and layout.max_storage_index >= storage_size:
        return False
    return True


def layout_digest(layout: TensorLayout) -> str:
    return layout.identity()


def delivery_fingerprint(layout_id: str, values: Sequence[float]) -> str:
    """Fingerprint of a submission: its layout identity plus its content."""
    return sha256(f"{layout_id}|{content_digest(values)}".encode("ascii")).hexdigest()


def logical_physical_indices(layout: TensorLayout) -> tuple[int, ...]:
    """Physical storage indices in the layout's logical traversal order."""
    return tuple(layout.logical_storage_indices())


def validate_contribution_shape(layout: TensorLayout, values: Sequence[float]) -> None:
    if len(values) != layout.numel:
        raise LayoutError(
            f"contribution has {len(values)} values but view layout addresses {layout.numel} logical elements"
        )


def scatter_add(
    accumulator: list[float],
    layout: TensorLayout,
    values: Sequence[float],
) -> tuple[int, ...]:
    """Add logical-order ``values`` into ``accumulator`` at layout-mapped slots.

    Returns the physical indices touched, in logical order.  The accumulator
    is mutated in place; its length must cover every addressed index.
    """
    validate_contribution_shape(layout, values)
    indices = logical_physical_indices(layout)
    for value, physical_index in zip(values, indices):
        if physical_index < 0 or physical_index >= len(accumulator):
            raise LayoutError(
                f"physical index {physical_index} outside accumulator of size {len(accumulator)}"
            )
        accumulator[physical_index] += float(value)
    return indices


def scatter_contribution(
    layout: TensorLayout,
    values: Sequence[float],
    accumulator: list[float] | None = None,
    *,
    storage_size: int | None = None,
) -> tuple[list[float], tuple[int, ...]]:
    """Scatter one logical-order contribution into a physical vector.

    When ``accumulator`` is omitted a zero vector large enough for the
    layout (or ``storage_size``) is allocated.  Returns ``(accumulator,
    physical_indices)``.
    """
    validate_contribution_shape(layout, values)
    indices = logical_physical_indices(layout)
    if accumulator is None:
        size = storage_size or (max(indices, default=-1) + 1)
        accumulator = [0.0] * size
    scatter_add(accumulator, layout, values)
    return accumulator, indices


def scatter_tensor(view: Tensor, contribution: Tensor) -> tuple[list[float], tuple[int, ...]]:
    """Scatter a contribution tensor ordered like ``view`` into view storage."""
    return scatter_contribution(view.layout, contribution.values, storage_size=len(view.storage.values))


def unscatter_subtract(
    accumulator: list[float],
    layout: TensorLayout,
    values: Sequence[float],
    physical_indices: Sequence[int] | None = None,
) -> None:
    """Subtract a previously scattered contribution (used by cancellation).

    Callers that want exact ledger reconstruction should prefer rebuilding
    the accumulator from the remaining deliveries; this helper is provided
    for incremental withdrawal.
    """
    indices = tuple(physical_indices) if physical_indices is not None else logical_physical_indices(layout)
    for value, physical_index in zip(values, indices):
        accumulator[physical_index] -= float(value)


def gather_physical(physical_values: Sequence[float], layout: TensorLayout) -> list[float]:
    """Read physical slots in the layout's logical order (the inverse view)."""
    return [float(physical_values[index]) for index in logical_physical_indices(layout)]


# Vocabulary aliases.
scatter_to_base = scatter_contribution
scatter_gradient = scatter_contribution
