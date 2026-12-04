from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..errors import LayoutError
from .layout import TensorLayout, contiguous_strides


@dataclass(frozen=True, slots=True)
class LogicalSlice:
    """A logical selection over a tensor's logical coordinate frame.

    Blocks are partitioned over the canonical row-major logical ordinal
    sequence of the saved layout (the same sequence produced by
    :meth:`TensorLayout.logical_indices` and consumed by
    :meth:`BlockCodec.split_values`).  A logical slice therefore addresses
    that frame, never physical storage offsets -- which is what makes slicing
    a transposed or reversed view return values in the view's own order.

    Two modes are supported:

    * ``flat`` -- a Python ``slice`` (or a single ``int`` index) over the
      flattened logical ordinal sequence.  This is the direct counterpart of
      ``EncodedBlock.logical_start`` / ``logical_count`` and
      :meth:`BlockCodec.decode_slice`.
    * ``axes`` -- one ``slice``/``int`` spec per tensor axis, NumPy style
      (``tensor[rows, cols]``).  Trailing axes omitted from the spec tuple
      are treated as ``slice(None)``; an integer spec fixes and collapses
      that axis in the result shape.
    """

    mode: str
    specs: tuple[Any, ...]

    @classmethod
    def flat(cls, selection: slice | int | None = None) -> "LogicalSlice":
        if selection is None:
            selection = slice(None)
        if isinstance(selection, bool):
            raise LayoutError("boolean slice specs are not supported")
        if isinstance(selection, int):
            selection = slice(selection, selection + 1)
        if not isinstance(selection, slice):
            raise LayoutError("a flat logical slice must be a slice or an integer index")
        return cls("flat", (selection,))

    @classmethod
    def flat_bounds(
        cls,
        start: int | None = None,
        stop: int | None = None,
        step: int | None = None,
    ) -> "LogicalSlice":
        return cls.flat(slice(start, stop, step))

    @classmethod
    def axes(cls, specs: Sequence[Any]) -> "LogicalSlice":
        normalized = tuple(specs)
        if not normalized:
            raise LayoutError("an axes slice requires at least one axis spec")
        for axis, spec in enumerate(normalized):
            if isinstance(spec, bool) or not isinstance(spec, (slice, int)):
                raise LayoutError(f"axis {axis} spec must be a slice or an integer index")
        return cls("axes", normalized)

    @classmethod
    def coerce(cls, selection: Any) -> "LogicalSlice":
        """Accept every convenient slice spelling and normalize it."""
        if isinstance(selection, LogicalSlice):
            return selection
        if selection is None:
            return cls.flat()
        if isinstance(selection, slice):
            return cls.flat(selection)
        if isinstance(selection, bool):
            raise LayoutError("boolean slice selections are not supported")
        if isinstance(selection, int):
            return cls.flat(selection)
        if isinstance(selection, (tuple, list)):
            return cls.axes(selection)
        raise LayoutError(f"unsupported logical slice selection: {type(selection).__name__}")

    def to_dict(self) -> dict[str, Any]:
        def encode(spec: Any) -> dict[str, Any]:
            if isinstance(spec, slice):
                return {
                    "kind": "slice",
                    "start": spec.start,
                    "stop": spec.stop,
                    "step": spec.step,
                }
            return {"kind": "index", "index": spec}

        return {"mode": self.mode, "specs": [encode(spec) for spec in self.specs]}


# Convenience aliases for the same logical-selection type.
TensorSlice = LogicalSlice
SliceSpec = LogicalSlice


@dataclass(frozen=True, slots=True)
class ResolvedSlice:
    """A normalized slice: ordered global logical ordinals plus result shape."""

    ordinals: tuple[int, ...]
    output_shape: tuple[int, ...]
    mode: str

    @property
    def count(self) -> int:
        return len(self.ordinals)


def _axis_coordinates(spec: slice | int, size: int, axis: int) -> tuple[list[int], bool]:
    """Return ``(coordinates_in_spec_order, axis_collapsed)`` for one axis."""
    if isinstance(spec, int):
        index = spec
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise LayoutError(f"index {spec} is outside axis {axis} of size {size}")
        return [index], True
    start, stop, step = spec.indices(size)
    return list(range(start, stop, step)), False


def resolve_logical_slice(layout: TensorLayout, selection: LogicalSlice) -> ResolvedSlice:
    """Map a logical selection to global logical ordinals in output order.

    Ordinals are row-major positions in ``layout.shape`` space -- exactly the
    indices into the logical value sequence the pool blocks partition.  The
    layout's physical strides never enter this mapping, so a slice over a
    transposed or reversed view is resolved against the view's own logical
    order and the assembled result keeps that order.
    """
    numel = layout.numel

    if selection.mode == "flat":
        spec = selection.specs[0]
        if isinstance(spec, int):
            index = spec
            if index < 0:
                index += numel
            if index < 0 or index >= numel:
                raise LayoutError(f"logical index {spec} is outside tensor of {numel} elements")
            ordinals = (index,)
        else:
            start, stop, step = spec.indices(numel)
            ordinals = tuple(range(start, stop, step))
        if not ordinals:
            raise LayoutError("logical slice selects no elements")
        return ResolvedSlice(ordinals, (len(ordinals),), "flat")

    specs = list(selection.specs)
    rank = layout.rank
    if len(specs) > rank:
        raise LayoutError(f"slice provides {len(specs)} axis specs but tensor rank is {rank}")
    specs.extend([slice(None)] * (rank - len(specs)))

    axis_coordinates: list[list[int]] = []
    kept_shape: list[int] = []
    for axis, (spec, size) in enumerate(zip(specs, layout.shape)):
        coordinates, collapsed = _axis_coordinates(spec, size, axis)
        if not coordinates:
            raise LayoutError(f"logical slice selects no elements on axis {axis}")
        axis_coordinates.append(coordinates)
        if not collapsed:
            kept_shape.append(len(coordinates))

    # Ordinal strides are those of the canonical row-major logical sequence,
    # not the (possibly non-contiguous) physical layout strides.
    ordinal_strides = contiguous_strides(layout.shape)
    coordinates = [0] * rank
    ordinals: list[int] = []

    def walk(axis: int) -> None:
        if axis == rank:
            ordinals.append(sum(value * stride for value, stride in zip(coordinates, ordinal_strides)))
            return
        for value in axis_coordinates[axis]:
            coordinates[axis] = value
            walk(axis + 1)

    walk(0)
    if not ordinals:
        raise LayoutError("logical slice selects no elements")
    # The codebase represents scalars as shape (1,), never ().
    output_shape = tuple(kept_shape) if kept_shape else (1,)
    return ResolvedSlice(tuple(ordinals), output_shape, "axes")
