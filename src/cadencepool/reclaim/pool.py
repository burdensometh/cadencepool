from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from threading import RLock
from typing import Callable, Iterator

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..errors import LeaseError, PoolStateError
from ..tensor import Tensor
from .memory import block_buffer_bytes, lease_buffer_bytes, manifest_buffer_bytes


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
    """Byte ledgers and counters for the pool.

    The physical ledgers measure real Python buffers (see ``memory.py``).
    ``resident_*`` tracks buffers the pool itself holds: encoded blocks with
    their outlier side tables, plus saved-tensor manifests. ``transient_*``
    tracks the decode buffers of live leases. ``current_bytes`` and
    ``peak_bytes`` are the physical totals (resident + transient).

    ``logical_*`` keeps the legacy logical payload estimate
    (``EncodedBlock.physical_bytes``) as a separate statistic. It is a
    content-size formula, not a buffer measurement, and must not be read as
    the physical peak.
    """

    resident_current_bytes: int = 0
    resident_peak_bytes: int = 0
    transient_current_bytes: int = 0
    transient_peak_bytes: int = 0
    peak_bytes: int = 0
    logical_current_bytes: int = 0
    logical_peak_bytes: int = 0
    blocks_created: int = 0
    blocks_reused: int = 0
    blocks_reclaimed: int = 0
    decode_count: int = 0
    fallback_blocks: int = 0

    @property
    def current_bytes(self) -> int:
        return self.resident_current_bytes + self.transient_current_bytes

    def to_dict(self) -> dict[str, int]:
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "resident_current_bytes": self.resident_current_bytes,
            "resident_peak_bytes": self.resident_peak_bytes,
            "transient_current_bytes": self.transient_current_bytes,
            "transient_peak_bytes": self.transient_peak_bytes,
            "logical_current_bytes": self.logical_current_bytes,
            "logical_peak_bytes": self.logical_peak_bytes,
            "blocks_created": self.blocks_created,
            "blocks_reused": self.blocks_reused,
            "blocks_reclaimed": self.blocks_reclaimed,
            "decode_count": self.decode_count,
            "fallback_blocks": self.fallback_blocks,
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
        self._live_lease_buffers: list[int] = []
        self._lock = RLock()
        self._ids = count(1)
        self.metrics = PoolMetrics()
        self.fault_hook: Callable[[str], None] | None = None

    def _fault(self, point: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point)

    def _add_resident_bytes(self, amount: int) -> None:
        metrics = self.metrics
        metrics.resident_current_bytes += amount
        metrics.resident_peak_bytes = max(metrics.resident_peak_bytes, metrics.resident_current_bytes)
        metrics.peak_bytes = max(metrics.peak_bytes, metrics.current_bytes)

    def _drop_resident_bytes(self, amount: int) -> None:
        self.metrics.resident_current_bytes -= amount

    def _add_transient_bytes(self, amount: int) -> None:
        self._live_lease_buffers.append(amount)
        metrics = self.metrics
        metrics.transient_current_bytes += amount
        metrics.transient_peak_bytes = max(metrics.transient_peak_bytes, metrics.transient_current_bytes)
        metrics.peak_bytes = max(metrics.peak_bytes, metrics.current_bytes)

    def _drop_transient_bytes(self, amount: int) -> None:
        self._live_lease_buffers.remove(amount)
        self.metrics.transient_current_bytes -= amount

    def _add_logical_bytes(self, amount: int) -> None:
        metrics = self.metrics
        metrics.logical_current_bytes += amount
        metrics.logical_peak_bytes = max(metrics.logical_peak_bytes, metrics.logical_current_bytes)

    def _drop_logical_bytes(self, amount: int) -> None:
        self.metrics.logical_current_bytes -= amount

    def _admit_block(self, block: EncodedBlock) -> None:
        record = self._blocks.get(block.content_id)
        if record is not None:
            if record.block.layout_id != block.layout_id or record.block.checksum != block.checksum:
                raise PoolStateError("content identity collision")
            record.saved_refs += 1
            self.metrics.blocks_reused += 1
            return
        block_bytes = block_buffer_bytes(block)
        projected = self.metrics.resident_current_bytes + block_bytes
        if self.byte_limit is not None and projected > self.byte_limit:
            raise PoolStateError(f"pool byte limit {self.byte_limit} would be exceeded")
        self._blocks[block.content_id] = BlockRecord(block, saved_refs=1)
        self.metrics.blocks_created += 1
        self._add_resident_bytes(block_bytes)
        self._add_logical_bytes(block.physical_bytes)

    def _register_activation(self, saved: SavedActivation) -> None:
        self._activations[saved.activation_id] = saved
        self._microbatches.setdefault(saved.microbatch, set()).add(saved.activation_id)
        self._add_resident_bytes(manifest_buffer_bytes(saved.encoded))
        self.metrics.fallback_blocks += saved.fallback_blocks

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
                self._register_activation(saved)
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
    def lease(self, activation_id: str) -> Iterator[Tensor]:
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
        charged = 0
        try:
            self._fault("before-decode")
            tensor = self.codec.decode_tensor(materialized)
            charged = lease_buffer_bytes(tensor)
            with self._lock:
                self._add_transient_bytes(charged)
                self.metrics.decode_count += 1
            yield tensor
        finally:
            with self._lock:
                if charged:
                    self._drop_transient_bytes(charged)
                for record in records:
                    record.lease_refs -= 1
                    if record.lease_refs < 0:
                        raise LeaseError("negative lease reference count")
                    self._maybe_reclaim(record.block.content_id)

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
            self._drop_resident_bytes(block_buffer_bytes(record.block))
            self._drop_logical_bytes(record.block.physical_bytes)
            self.metrics.blocks_reclaimed += 1
            del self._blocks[block_id]

    def release(self, activation_id: str) -> bool:
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                return False
            saved.released = True
            self._drop_resident_bytes(manifest_buffer_bytes(saved.encoded))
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

    def recount(self) -> dict[str, int]:
        """Recompute the byte ledgers from the live objects.

        The incremental metrics must always agree with this recount: after a
        rolled-back save or an abnormal lease exit, the current bytes return
        to exactly these recomputable values.
        """
        with self._lock:
            resident = sum(block_buffer_bytes(record.block) for record in self._blocks.values())
            resident += sum(
                manifest_buffer_bytes(saved.encoded)
                for saved in self._activations.values()
                if not saved.released
            )
            transient = sum(self._live_lease_buffers)
            logical = sum(record.block.physical_bytes for record in self._blocks.values())
            return {
                "resident_current_bytes": resident,
                "transient_current_bytes": transient,
                "current_bytes": resident + transient,
                "logical_current_bytes": logical,
            }

    def audit(self) -> dict[str, object]:
        with self._lock:
            return {
                "active_activations": len(self.active_activation_ids()),
                "stored_blocks": len(self._blocks),
                "microbatches": {key: len(value) for key, value in sorted(self._microbatches.items()) if value},
                "metrics": self.metrics.to_dict(),
                "recount": self.recount(),
                "references": {
                    key: {"saved": value.saved_refs, "leases": value.lease_refs}
                    for key, value in sorted(self._blocks.items())
                },
            }

