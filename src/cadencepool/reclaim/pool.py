from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from threading import RLock
from typing import Any, Callable, Iterator

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..errors import LeaseError, PoolStateError
from ..tensor import Tensor
from ..tensor.slice import LogicalSlice, resolve_logical_slice
from .slice import SliceLease, plan_slice_blocks


@dataclass(slots=True)
class BlockRecord:
    block: EncodedBlock
    saved_refs: int = 0
    lease_refs: int = 0


@dataclass(slots=True)
class SavedActivation:
    activation_id: str
    encoded: EncodedTensor
    microbatch: str
    policy_version: str
    decisions: tuple[BudgetResult, ...]
    storage_generation: int
    released: bool = False

    @property
    def fallback_blocks(self) -> int:
        return sum(item.decision is BudgetDecision.LOSSLESS_FALLBACK for item in self.decisions)


@dataclass(slots=True)
class PoolMetrics:
    current_bytes: int = 0
    peak_bytes: int = 0
    blocks_created: int = 0
    blocks_reused: int = 0
    blocks_reclaimed: int = 0
    decode_count: int = 0
    fallback_blocks: int = 0
    slice_leases: int = 0
    slice_blocks_decoded: int = 0
    slice_touched_bytes: int = 0
    slice_decoded_block_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "blocks_created": self.blocks_created,
            "blocks_reused": self.blocks_reused,
            "blocks_reclaimed": self.blocks_reclaimed,
            "decode_count": self.decode_count,
            "fallback_blocks": self.fallback_blocks,
            "slice_leases": self.slice_leases,
            "slice_blocks_decoded": self.slice_blocks_decoded,
            "slice_touched_bytes": self.slice_touched_bytes,
            "slice_decoded_block_bytes": self.slice_decoded_block_bytes,
        }


class ActivationPool:
    """Owns encoded blocks and protects them with saved and decode references."""

    def __init__(
        self,
        codec: BlockCodec | None = None,
        policy: BudgetPolicy | None = None,
        byte_limit: int | None = None,
    ) -> None:
        self.codec = codec or BlockCodec()
        self.policy = policy or BudgetPolicy()
        self.byte_limit = byte_limit
        self._blocks: dict[str, BlockRecord] = {}
        self._activations: dict[str, SavedActivation] = {}
        self._microbatches: dict[str, set[str]] = {}
        self._lock = RLock()
        self._ids = count(1)
        self.metrics = PoolMetrics()
        self.fault_hook: Callable[[str], None] | None = None

    def _fault(self, point: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point)

    def _admit_block(self, block: EncodedBlock) -> None:
        record = self._blocks.get(block.content_id)
        if record is not None:
            if record.block.layout_id != block.layout_id or record.block.checksum != block.checksum:
                raise PoolStateError("content identity collision")
            record.saved_refs += 1
            self.metrics.blocks_reused += 1
            return
        projected = self.metrics.current_bytes + block.physical_bytes
        if self.byte_limit is not None and projected > self.byte_limit:
            raise PoolStateError(f"pool byte limit {self.byte_limit} would be exceeded")
        self._blocks[block.content_id] = BlockRecord(block, saved_refs=1)
        self.metrics.blocks_created += 1
        self.metrics.current_bytes = projected
        self.metrics.peak_bytes = max(self.metrics.peak_bytes, projected)

    def save(self, tensor: Tensor, microbatch: str = "default") -> SavedActivation:
        evaluator = BudgetEvaluator(self.codec, self.policy)
        decisions: list[BudgetResult] = []
        layout_id = tensor.layout.identity()
        for start, values in self.codec.split_values(tensor):
            decisions.append(evaluator.evaluate(values, start, layout_id))
        encoded = self.codec.make_tensor(tensor, [item.block for item in decisions])
        activation_id = sha256(
            f"{encoded.tensor_id}:{microbatch}:{next(self._ids)}".encode("utf-8")
        ).hexdigest()[:24]
        admitted: list[str] = []
        with self._lock:
            try:
                for decision in decisions:
                    self._admit_block(decision.block)
                    admitted.append(decision.block.content_id)
                self._fault("after-block-admission")
                saved = SavedActivation(
                    activation_id, encoded, microbatch, self.policy.version,
                    tuple(decisions), tensor.storage.generation,
                )
                self._activations[activation_id] = saved
                self._microbatches.setdefault(microbatch, set()).add(activation_id)
                self.metrics.fallback_blocks += saved.fallback_blocks
                return saved
            except Exception:
                for block_id in admitted:
                    self._drop_saved_ref(block_id)
                raise

    def get(self, activation_id: str) -> SavedActivation:
        try:
            return self._activations[activation_id]
        except KeyError as exc:
            raise PoolStateError(f"unknown activation {activation_id}") from exc

    @contextmanager
    def lease(
        self,
        activation_id: str,
        selection: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Iterator[Tensor]:
        """Lease a saved activation for backward decoding.

        With no slice selection this is the original whole-tensor lease: every
        manifest block is pinned and the full tensor is decoded.  Passing a
        logical slice (a :class:`~cadencepool.tensor.LogicalSlice`, a
        ``slice``/integer, or a tuple of per-axis specs) delegates to
        :meth:`lease_slice`, which decodes only intersecting blocks and yields
        a :class:`SliceLease` (a ``Tensor`` with byte/decode accounting).
        """
        if selection is not None or args or kwargs:
            with self.lease_slice(activation_id, selection, *args, **kwargs) as sliced:
                yield sliced
            return
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                raise LeaseError("cannot decode a released activation")
            records: list[BlockRecord] = []
            for manifest_block in saved.encoded.blocks:
                record = self._blocks.get(manifest_block.content_id)
                if record is None:
                    raise LeaseError(f"block {manifest_block.content_id} has been reclaimed")
                record.lease_refs += 1
                records.append(record)
            materialized = EncodedTensor(
                saved.encoded.tensor_id, saved.encoded.name, saved.encoded.layout,
                tuple(record.block for record in records), saved.encoded.original_bytes,
                saved.encoded.codec_version,
            )
        try:
            self._fault("before-decode")
            tensor = self.codec.decode_tensor(materialized)
            self.metrics.decode_count += 1
            yield tensor
        finally:
            with self._lock:
                for record in records:
                    record.lease_refs -= 1
                    if record.lease_refs < 0:
                        raise LeaseError("negative lease reference count")
                    self._maybe_reclaim(record.block.content_id)

    @staticmethod
    def _normalize_slice_request(
        selection: Any,
        start: int | None,
        stop: int | None,
        step: int | None,
    ) -> LogicalSlice:
        # Keyword bounds: lease_slice(id, start=2, stop=5)
        if selection is None and (start is not None or stop is not None or step is not None):
            return LogicalSlice.flat(slice(start, stop, step))
        # Positional numeric bounds: lease_slice(id, 2, 5) binds
        # selection=2, start=5 in the flexible signature below.
        if (
            isinstance(selection, int)
            and not isinstance(selection, bool)
            and start is not None
            and stop is None
        ):
            return LogicalSlice.flat(slice(selection, start, step))
        return LogicalSlice.coerce(selection)

    @contextmanager
    def lease_slice(
        self,
        activation_id: str,
        selection: Any = None,
        start: int | None = None,
        stop: int | None = None,
        step: int | None = None,
        **extra: Any,
    ) -> Iterator[SliceLease]:
        """Lease only the blocks intersecting a logical tensor slice.

        ``selection`` accepts a :class:`LogicalSlice`, a flat ``slice`` (or
        integer ordinal), or a tuple of per-axis ``slice``/``int`` specs.
        The positional ``lease_slice(id, start, stop)`` spelling is also
        accepted, as are the ``slice=``/``logical_slice=`` keyword aliases.
        Only intersecting blocks get lease references and are decoded (via
        :meth:`BlockCodec.decode_slice`); untouched blocks are neither counted
        nor materialized.  The yielded :class:`SliceLease` is a contiguous
        ``Tensor`` of the sliced shape in correct logical order and carries
        ``touched_bytes`` and block accounting.
        """
        if selection is None:
            selection = extra.pop("slice", None)
            if selection is None:
                selection = extra.pop("logical_slice", None)
            if selection is None:
                selection = extra.pop("slice_spec", None)
        if extra:
            raise TypeError(
                f"lease_slice() got unexpected keyword argument(s): {sorted(extra)}"
            )
        request = self._normalize_slice_request(selection, start, stop, step)
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                raise LeaseError("cannot decode a released activation")
            resolved = resolve_logical_slice(saved.encoded.layout, request)
            plans = plan_slice_blocks(saved.encoded.blocks, resolved)
            pinned: list[BlockRecord] = []
            try:
                for plan in plans:
                    record = self._blocks.get(plan.block.content_id)
                    if record is None:
                        raise LeaseError(f"block {plan.block.content_id} has been reclaimed")
                    record.lease_refs += 1
                    pinned.append(record)
            except Exception:
                for record in pinned:
                    record.lease_refs -= 1
                raise

        try:
            self._fault("before-decode")
            values_by_ordinal: dict[int, float] = {}
            decoded_block_bytes = 0
            decoded_payload_bytes = 0
            for plan in plans:
                span = self.codec.decode_slice(plan.block, plan.lo, plan.hi)
                width = plan.hi - plan.lo
                decoded_block_bytes += plan.block.physical_bytes
                if plan.block.mode == "lossless":
                    decoded_payload_bytes += width * 8
                else:
                    decoded_payload_bytes += width
                for local, value in zip(range(plan.lo, plan.hi), span):
                    values_by_ordinal[plan.block.logical_start + local] = value
            values = [values_by_ordinal[ordinal] for ordinal in resolved.ordinals]
            lease = SliceLease.build(
                activation_id=activation_id,
                selection=request,
                resolved=resolved,
                values=values,
                block_ids=[plan.block.content_id for plan in plans],
                decode_count=len(plans),
                decoded_block_bytes=decoded_block_bytes,
                decoded_payload_bytes=decoded_payload_bytes,
                name=f"{saved.encoded.name}.slice",
            )
            self.metrics.decode_count += len(plans)
            self.metrics.slice_leases += 1
            self.metrics.slice_blocks_decoded += len(plans)
            self.metrics.slice_touched_bytes += resolved.count * 8
            self.metrics.slice_decoded_block_bytes += decoded_block_bytes
            yield lease
        finally:
            with self._lock:
                for record in pinned:
                    record.lease_refs -= 1
                    if record.lease_refs < 0:
                        raise LeaseError("negative lease reference count")
                    self._maybe_reclaim(record.block.content_id)

    @contextmanager
    def lease_range(
        self,
        activation_id: str,
        start: int,
        stop: int | None = None,
        step: int | None = None,
    ) -> Iterator[SliceLease]:
        """Flat logical-range lease: ``lease_range(id, stop)`` or ``(id, start, stop)``."""
        if stop is None:
            start, stop = 0, start
        with self.lease_slice(activation_id, slice(start, stop, step)) as sliced:
            yield sliced

    # Descriptive aliases for the partial-lease entry point.
    slice_lease = lease_slice
    lease_logical_slice = lease_slice
    lease_tensor_slice = lease_slice
    request_slice = lease_slice
    partial_lease = lease_slice
    slice_decode = lease_slice

    def _drop_saved_ref(self, block_id: str) -> None:
        record = self._blocks.get(block_id)
        if record is None:
            return
        record.saved_refs -= 1
        if record.saved_refs < 0:
            raise PoolStateError("negative saved reference count")
        self._maybe_reclaim(block_id)

    def _maybe_reclaim(self, block_id: str) -> None:
        record = self._blocks.get(block_id)
        if record and record.saved_refs == 0 and record.lease_refs == 0:
            self.metrics.current_bytes -= record.block.physical_bytes
            self.metrics.blocks_reclaimed += 1
            del self._blocks[block_id]

    def release(self, activation_id: str) -> bool:
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                return False
            saved.released = True
            for block in saved.encoded.blocks:
                self._drop_saved_ref(block.content_id)
            self._microbatches.get(saved.microbatch, set()).discard(activation_id)
            return True

    def cancel_microbatch(self, microbatch: str) -> int:
        with self._lock:
            activation_ids = list(self._microbatches.get(microbatch, ()))
        released = sum(self.release(activation_id) for activation_id in activation_ids)
        return released

    def active_activation_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(key for key, value in self._activations.items() if not value.released))

    def audit(self) -> dict[str, object]:
        with self._lock:
            return {
                "active_activations": len(self.active_activation_ids()),
                "stored_blocks": len(self._blocks),
                "microbatches": {key: len(value) for key, value in sorted(self._microbatches.items()) if value},
                "metrics": self.metrics.to_dict(),
                "references": {
                    key: {"saved": value.saved_refs, "leases": value.lease_refs}
                    for key, value in sorted(self._blocks.items())
                },
            }

