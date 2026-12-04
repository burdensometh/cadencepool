from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..codec.block import EncodedBlock
from ..errors import CodecError
from ..tensor import Storage, Tensor, TensorLayout
from ..tensor.slice import LogicalSlice, ResolvedSlice


@dataclass(slots=True)
class SliceBlockPlan:
    """One intersecting block and the exact local span to decode."""

    block: EncodedBlock
    lo: int
    hi: int
    needed_locals: tuple[int, ...]


def plan_slice_blocks(
    blocks: Sequence[EncodedBlock], resolved: ResolvedSlice
) -> list[SliceBlockPlan]:
    """Find the blocks intersecting a resolved logical slice.

    Blocks partition the logical ordinal sequence into contiguous ranges
    ``[logical_start, logical_start + logical_count)``.  Only blocks that hold
    at least one selected ordinal are returned; each plan carries the minimal
    block-local contiguous span covering its selected indices so the codec can
    decode just that span via :meth:`BlockCodec.decode_slice`.
    """
    starts = [block.logical_start for block in blocks]
    grouped: dict[int, list[int]] = {}
    for ordinal in resolved.ordinals:
        index = bisect_right(starts, ordinal) - 1
        if index < 0 or index >= len(blocks):
            raise CodecError(f"logical ordinal {ordinal} is not covered by any manifest block")
        block = blocks[index]
        local = ordinal - block.logical_start
        if local < 0 or local >= block.logical_count:
            raise CodecError(
                f"logical ordinal {ordinal} lies outside block {block.content_id}"
            )
        grouped.setdefault(index, []).append(local)

    plans: list[SliceBlockPlan] = []
    for index in sorted(grouped):
        needed = tuple(sorted(set(grouped[index])))
        plans.append(SliceBlockPlan(blocks[index], needed[0], needed[-1] + 1, needed))
    return plans


@dataclass(slots=True)
class SliceLease(Tensor):
    """A decoded logical slice plus the accounting for the partial lease.

    It is a real :class:`~cadencepool.tensor.Tensor` (contiguous, with the
    sliced output shape and values in slice order), so callers can use it
    exactly like a whole-tensor lease result.  The extra fields report which
    blocks were touched and how many bytes the slice actually reached.
    """

    activation_id: str = ""
    mode: str = "flat"
    selection: dict[str, Any] = field(default_factory=dict)
    block_ids: tuple[str, ...] = ()
    decode_count: int = 0
    selected_count: int = 0
    decoded_block_bytes: int = 0
    decoded_payload_bytes: int = 0

    @classmethod
    def build(
        cls,
        *,
        activation_id: str,
        selection: LogicalSlice,
        resolved: ResolvedSlice,
        values: Sequence[float],
        block_ids: Sequence[str],
        decode_count: int,
        decoded_block_bytes: int,
        decoded_payload_bytes: int,
        name: str,
    ) -> "SliceLease":
        layout = TensorLayout.contiguous(resolved.output_shape)
        return cls(
            Storage([float(value) for value in values]),
            layout,
            name,
            activation_id=activation_id,
            mode=selection.mode,
            selection=selection.to_dict(),
            block_ids=tuple(block_ids),
            decode_count=decode_count,
            selected_count=resolved.count,
            decoded_block_bytes=decoded_block_bytes,
            decoded_payload_bytes=decoded_payload_bytes,
        )

    @property
    def tensor(self) -> "SliceLease":
        """The decoded slice tensor (this object itself)."""
        return self

    @property
    def touched_bytes(self) -> int:
        """Actual logical float bytes reached by the slice (``count * 8``)."""
        return self.selected_count * 8

    @property
    def logical_bytes(self) -> int:
        return self.touched_bytes

    @property
    def requested_bytes(self) -> int:
        return self.touched_bytes

    @property
    def bytes_touched(self) -> int:
        return self.touched_bytes

    @property
    def physical_bytes(self) -> int:
        """Physical encoded bytes of every block decoded for this slice."""
        return self.decoded_block_bytes

    @property
    def block_bytes(self) -> int:
        return self.decoded_block_bytes

    @property
    def block_count(self) -> int:
        return len(self.block_ids)

    @property
    def decoded_block_count(self) -> int:
        return self.decode_count

    @property
    def nbytes(self) -> int:
        """Logical byte count of the sliced values (``numel * 8``)."""
        return self.touched_bytes

    @property
    def byte_count(self) -> int:
        return self.touched_bytes

    @property
    def actual_bytes(self) -> int:
        return self.touched_bytes

    @property
    def bytes(self) -> int:
        """Alias for :attr:`touched_bytes` (logical slice bytes)."""
        return self.touched_bytes

    @property
    def decoded_bytes(self) -> int:
        """Alias for :attr:`decoded_block_bytes` (physical block bytes)."""
        return self.decoded_block_bytes

    @property
    def touched_blocks(self) -> tuple[str, ...]:
        return self.block_ids

    @property
    def decoded_blocks(self) -> tuple[str, ...]:
        return self.block_ids

    def report(self) -> dict[str, Any]:
        return {
            "activation_id": self.activation_id,
            "mode": self.mode,
            "selection": self.selection,
            "output_shape": list(self.layout.shape),
            "selected_count": self.selected_count,
            "touched_bytes": self.touched_bytes,
            "logical_bytes": self.logical_bytes,
            "decode_count": self.decode_count,
            "decoded_blocks": list(self.block_ids),
            "decoded_block_bytes": self.decoded_block_bytes,
            "decoded_payload_bytes": self.decoded_payload_bytes,
            "physical_bytes": self.physical_bytes,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.report()

    def __iter__(self):  # type: ignore[override]
        # Convenience for ``tensor, report = lease`` style callers.
        yield self
        yield self.report()
