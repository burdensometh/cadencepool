from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from itertools import count
from struct import pack
from threading import RLock
from typing import Callable, Iterable, Iterator, Sequence

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..errors import LeaseError, PoolStateError
from ..tensor import Storage, Tensor, TensorLayout


class SaveSemantics(str, Enum):
    """How a saved activation relates to the storage it was read from.

    ``SNAPSHOT`` (the legacy behaviour) encodes the logical values at save time and
    never observes the source storage again.  ``COPY_ON_WRITE`` keeps an alias until
    the first write, then freezes only the physical positions that the write would
    overwrite before the value changes.  Either way a later write through any shared
    view is invisible to backward unless the caller explicitly saved again.
    """

    SNAPSHOT = "snapshot"
    COPY_ON_WRITE = "copy-on-write"


_SEMANTICS_ALIASES = {
    "snapshot": SaveSemantics.SNAPSHOT,
    "snapshot-at-save": SaveSemantics.SNAPSHOT,
    "save-snapshot": SaveSemantics.SNAPSHOT,
    "copy-on-write": SaveSemantics.COPY_ON_WRITE,
    "copy_on_write": SaveSemantics.COPY_ON_WRITE,
    "cow": SaveSemantics.COPY_ON_WRITE,
}


def parse_semantics(value: SaveSemantics | str | None) -> SaveSemantics:
    if value is None:
        return SaveSemantics.SNAPSHOT
    if isinstance(value, SaveSemantics):
        return value
    key = str(value).strip().lower()
    try:
        return _SEMANTICS_ALIASES[key]
    except KeyError as exc:
        raise PoolStateError(f"unknown save semantics {value!r}") from exc


@dataclass(slots=True)
class BlockRecord:
    block: EncodedBlock
    saved_refs: int = 0
    lease_refs: int = 0


class _CopyOnWriteTracker:
    """Frozen physical values for one copy-on-write saved activation.

    The domain is the set of physical storage positions addressed by the saved
    layout.  A physical write is relevant exactly when it intersects that domain,
    independent of whether it arrived through the base tensor, a transpose, or a
    strided sub-view.
    """

    __slots__ = (
        "storage",
        "layout",
        "domain",
        "domain_set",
        "frozen",
        "copied_indices",
        "pool",
        "copied_values",
        "attached",
    )

    def __init__(self, pool: "ActivationPool", storage: Storage, layout: TensorLayout) -> None:
        self.storage = storage
        self.layout = layout
        domain: list[int] = []
        seen: set[int] = set()
        for index in layout.logical_storage_indices():
            if index not in seen:
                seen.add(index)
                domain.append(index)
        self.domain = tuple(domain)
        self.domain_set = frozenset(seen)
        self.frozen: dict[int, float] = {}
        self.copied_indices: set[int] = set()
        self.pool = pool
        self.copied_values = 0
        self.attached = False

    def pending_indices(self, indices: tuple[int, ...]) -> tuple[int, ...]:
        intersection = self.domain_set.intersection(indices)
        if not intersection:
            return ()
        return tuple(index for index in intersection if index not in self.frozen)

    def freeze(self, indices: tuple[int, ...]) -> int:
        """Freeze save-time values; returns the number of newly copied values."""
        if not indices:
            return 0
        source = self.storage.values
        for index in indices:
            self.frozen[index] = source[index]
            self.copied_indices.add(index)
        self.copied_values += len(indices)
        self.pool._charge_copied_bytes(len(indices) * 8)
        return len(indices)

    def logical_values(self) -> list[float]:
        storage = self.storage
        frozen = self.frozen
        return [
            frozen[index] if index in frozen else storage.values[index]
            for index in self.layout.logical_storage_indices()
        ]

    def drop_frozen(self) -> int:
        """Release retained frozen values and return the bytes they held."""
        retained = len(self.frozen) * 8
        self.frozen.clear()
        return retained

    @property
    def retained_bytes(self) -> int:
        return len(self.frozen) * 8

    @property
    def retained_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self.frozen))


def _contiguous_windows(indices: Iterable[int]) -> tuple[tuple[int, int], ...]:
    windows: list[tuple[int, int]] = []
    for index in sorted(set(indices)):
        if windows and windows[-1][1] == index:
            windows[-1] = (windows[-1][0], index + 1)
        else:
            windows.append((index, index + 1))
    return tuple(windows)


class _StorageWriteGroup:
    """One pool-wide write listener coordinating every copy-on-write tracker.

    Several saved activations may alias the same storage through different layouts.
    A write must be accepted or rejected for all of them together: budget checks run
    first across all affected trackers, then all freezes commit.  Splitting them into
    independent listeners would let one tracker freeze while another vetoes, leaving
    the frozen state inconsistent with the value list.
    """

    __slots__ = ("pool", "storage", "trackers", "listener_id")

    def __init__(self, pool: "ActivationPool", storage: Storage) -> None:
        self.pool = pool
        self.storage = storage
        self.trackers: dict[_CopyOnWriteTracker, None] = {}
        self.listener_id: int | None = None

    def attach(self, tracker: _CopyOnWriteTracker) -> None:
        self.trackers[tracker] = None
        tracker.attached = True
        if self.listener_id is None:
            self.listener_id = self.storage.add_write_listener(self.on_write)

    def detach(self, tracker: _CopyOnWriteTracker) -> None:
        self.trackers.pop(tracker, None)
        tracker.attached = False
        if not self.trackers and self.listener_id is not None:
            self.storage.remove_write_listener(self.listener_id)
            self.listener_id = None

    def on_write(self, storage: Storage, indices: tuple[int, ...]) -> None:
        pool = self.pool
        with pool._lock:
            plans: list[tuple[_CopyOnWriteTracker, tuple[int, ...]]] = []
            total_bytes = 0
            for tracker in tuple(self.trackers):
                pending = tracker.pending_indices(indices)
                if pending:
                    plans.append((tracker, pending))
                    total_bytes += len(pending) * 8
            if not plans:
                return
            # Vet the whole write before freezing anything.  A veto raises from the
            # listener, which runs before the value list is mutated.
            pool._check_copied_capacity(total_bytes)
            for tracker, pending in plans:
                tracker.freeze(pending)


@dataclass(slots=True)
class SavedActivation:
    activation_id: str
    _encoded: EncodedTensor | None
    microbatch: str
    policy_version: str
    _decisions: tuple[BudgetResult, ...]
    storage_generation: int
    _pool: "ActivationPool | None" = field(default=None, repr=False, compare=False)
    _tracker: _CopyOnWriteTracker | None = field(default=None, repr=False, compare=False)
    semantics: SaveSemantics = SaveSemantics.SNAPSHOT
    encoded_name: str = field(default="activation", repr=False, compare=False)
    released: bool = False

    @property
    def encoded(self) -> EncodedTensor:
        if self._encoded is None:
            if self._pool is None:
                raise PoolStateError("activation has no materializer")
            self._pool._materialize(self)
        assert self._encoded is not None
        return self._encoded

    @property
    def decisions(self) -> tuple[BudgetResult, ...]:
        if self._encoded is None and self._pool is not None and not self.released:
            self._pool._materialize(self)
        return self._decisions

    @property
    def mode(self) -> SaveSemantics:
        return self.semantics

    @property
    def materialized(self) -> bool:
        return self._encoded is not None

    @property
    def fallback_blocks(self) -> int:
        return sum(item.decision is BudgetDecision.LOSSLESS_FALLBACK for item in self.decisions)

    @property
    def copied_values(self) -> int:
        return self._tracker.copied_values if self._tracker is not None else 0

    @property
    def copied_bytes(self) -> int:
        return self.copied_values * 8

    @property
    def frozen_bytes(self) -> int:
        return self._tracker.retained_bytes if self._tracker is not None else 0

    @property
    def frozen_storage_indices(self) -> tuple[int, ...]:
        if self._tracker is None:
            return ()
        return self._tracker.retained_indices

    @property
    def copied_indices(self) -> tuple[int, ...]:
        if self._tracker is None:
            return ()
        return tuple(sorted(self._tracker.copied_indices))

    @property
    def copied_windows(self) -> tuple[tuple[int, int], ...]:
        """Contiguous physical windows that were actually duplicated, as [start, stop)."""
        return _contiguous_windows(self.copied_indices)

    @property
    def copied_window(self) -> tuple[int, int] | None:
        """Bounding physical window of all frozen values, as [start, stop)."""
        windows = self.copied_windows
        if not windows:
            return None
        return windows[0][0], windows[-1][1]

    @property
    def aliased_storage_id(self) -> str | None:
        return self._tracker.storage.storage_id if self._tracker is not None else None

    def to_manifest(self) -> dict[str, object]:
        return {
            "activation_id": self.activation_id,
            "encoded": self.encoded.to_dict(),
            "microbatch": self.microbatch,
            "policy_version": self.policy_version,
            "storage_generation": self.storage_generation,
            "semantics": self.semantics.value,
            "decisions": [item.to_dict() for item in self.decisions],
        }


@dataclass(slots=True)
class PoolMetrics:
    current_bytes: int = 0
    peak_bytes: int = 0
    blocks_created: int = 0
    blocks_reused: int = 0
    blocks_reclaimed: int = 0
    decode_count: int = 0
    fallback_blocks: int = 0
    frozen_bytes: int = 0
    copy_on_write_bytes: int = 0

    @property
    def stored_bytes(self) -> int:
        """Bytes held by encoded blocks, excluding copy-on-write frozen values."""
        return self.current_bytes - self.frozen_bytes

    def to_dict(self) -> dict[str, int]:
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "blocks_created": self.blocks_created,
            "blocks_reused": self.blocks_reused,
            "blocks_reclaimed": self.blocks_reclaimed,
            "decode_count": self.decode_count,
            "fallback_blocks": self.fallback_blocks,
            "frozen_bytes": self.frozen_bytes,
            "copy_on_write_bytes": self.copy_on_write_bytes,
        }


class ActivationPool:
    """Owns encoded blocks and protects them with saved and decode references."""

    def __init__(
        self,
        codec: BlockCodec | None = None,
        policy: BudgetPolicy | None = None,
        byte_limit: int | None = None,
        save_semantics: SaveSemantics | str | None = None,
    ) -> None:
        self.codec = codec or BlockCodec()
        self.policy = policy or BudgetPolicy()
        self.byte_limit = byte_limit
        self.default_semantics = parse_semantics(save_semantics)
        self._blocks: dict[str, BlockRecord] = {}
        self._activations: dict[str, SavedActivation] = {}
        self._microbatches: dict[str, set[str]] = {}
        self._write_groups: dict[Storage, _StorageWriteGroup] = {}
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
        self.metrics.current_bytes += block.physical_bytes
        self.metrics.peak_bytes = max(self.metrics.peak_bytes, self.metrics.current_bytes)

    def _check_copied_capacity(self, byte_count: int) -> None:
        if self.byte_limit is None or byte_count <= 0:
            return
        if self.metrics.current_bytes + byte_count > self.byte_limit:
            raise PoolStateError(
                f"pool byte limit {self.byte_limit} would be exceeded by copy-on-write"
            )

    def _charge_copied_bytes(self, byte_count: int) -> None:
        if byte_count <= 0:
            return
        self.metrics.current_bytes += byte_count
        self.metrics.frozen_bytes += byte_count
        self.metrics.copy_on_write_bytes += byte_count
        self.metrics.peak_bytes = max(self.metrics.peak_bytes, self.metrics.current_bytes)

    def _release_copied_bytes(self, byte_count: int) -> None:
        if byte_count <= 0:
            return
        self.metrics.current_bytes -= byte_count
        self.metrics.frozen_bytes -= byte_count
        if self.metrics.frozen_bytes < 0:
            raise PoolStateError("negative frozen byte count")

    def _encode_values(
        self, values: Sequence[float], layout: TensorLayout, name: str
    ) -> tuple[EncodedTensor, tuple[BudgetResult, ...]]:
        evaluator = BudgetEvaluator(self.codec, self.policy)
        layout_id = layout.identity()
        block_size = self.codec.config.block_size
        decisions = tuple(
            evaluator.evaluate(values[start : start + block_size], start, layout_id)
            for start in range(0, len(values), block_size)
        )
        digest = sha256()
        for value in values:
            digest.update(pack("!d", value))
        tensor_id = sha256(f"{digest.hexdigest()}:{layout_id}".encode("ascii")).hexdigest()
        encoded = EncodedTensor(
            tensor_id, name, layout, tuple(item.block for item in decisions), len(values) * 8
        )
        return encoded, decisions

    def _materialize(self, saved: SavedActivation) -> None:
        with self._lock:
            if saved._encoded is not None:
                return
            if saved.released:
                raise LeaseError("cannot decode a released activation")
            tracker = saved._tracker
            if tracker is None:
                raise PoolStateError("copy-on-write activation lost its tracker")
            encoded, decisions = self._encode_values(
                tracker.logical_values(), tracker.layout, saved.encoded_name
            )
            admitted: list[str] = []
            try:
                for decision in decisions:
                    self._admit_block(decision.block)
                    admitted.append(decision.block.content_id)
                self._fault("after-block-admission")
                saved._encoded = encoded
                saved._decisions = decisions
                self.metrics.fallback_blocks += sum(
                    item.decision is BudgetDecision.LOSSLESS_FALLBACK for item in decisions
                )
            except Exception:
                for block_id in admitted:
                    self._drop_saved_ref(block_id)
                raise
            retained = self._detach_tracker(tracker)
            self._release_copied_bytes(retained)

    def _attach_tracker(self, tracker: _CopyOnWriteTracker) -> None:
        storage = tracker.storage
        group = self._write_groups.get(storage)
        if group is None:
            group = _StorageWriteGroup(self, storage)
            self._write_groups[storage] = group
        group.attach(tracker)

    def _detach_tracker(self, tracker: _CopyOnWriteTracker) -> int:
        group = self._write_groups.get(tracker.storage)
        if group is not None:
            group.detach(tracker)
            if not group.trackers:
                del self._write_groups[tracker.storage]
        return tracker.drop_frozen()

    def _snapshot_save(self, tensor: Tensor, microbatch: str) -> SavedActivation:
        encoded, decisions = self._encode_values(tensor.values, tensor.layout, tensor.name)
        return SavedActivation(
            activation_id="",
            _encoded=encoded,
            microbatch=microbatch,
            policy_version=self.policy.version,
            _decisions=decisions,
            storage_generation=tensor.storage.generation,
            _pool=self,
            semantics=SaveSemantics.SNAPSHOT,
            encoded_name=tensor.name,
        )

    def save(
        self,
        tensor: Tensor,
        microbatch: str = "default",
        semantics: SaveSemantics | str | None = None,
        *,
        copy_on_write: bool | None = None,
    ) -> SavedActivation:
        """Save a tensor for backward.

        The legacy call (``save(tensor)`` or ``save(tensor, microbatch)``) takes a
        snapshot at save time, exactly as before.  ``copy_on_write=True`` (or
        ``semantics='copy-on-write'``) defers the snapshot: the pool aliases the source
        storage and freezes only the physically overlapping positions that a later
        write is about to overwrite, before that write happens.
        """
        if semantics is not None and copy_on_write is not None:
            requested = SaveSemantics.COPY_ON_WRITE if copy_on_write else SaveSemantics.SNAPSHOT
            if parse_semantics(semantics) is not requested:
                raise PoolStateError("conflicting save semantics arguments")
        if semantics is not None:
            resolved = parse_semantics(semantics)
        elif copy_on_write is not None:
            resolved = SaveSemantics.COPY_ON_WRITE if copy_on_write else SaveSemantics.SNAPSHOT
        else:
            resolved = self.default_semantics

        if resolved is SaveSemantics.SNAPSHOT:
            return self._store_snapshot(tensor, microbatch)
        return self._store_copy_on_write(tensor, microbatch)

    def save_snapshot(self, tensor: Tensor, microbatch: str = "default") -> SavedActivation:
        return self._store_snapshot(tensor, microbatch)

    def save_copy_on_write(self, tensor: Tensor, microbatch: str = "default") -> SavedActivation:
        return self._store_copy_on_write(tensor, microbatch)

    def _store_snapshot(self, tensor: Tensor, microbatch: str) -> SavedActivation:
        saved = self._snapshot_save(tensor, microbatch)
        return self._register(saved)

    def _store_copy_on_write(self, tensor: Tensor, microbatch: str) -> SavedActivation:
        tracker = _CopyOnWriteTracker(self, tensor.storage, tensor.layout)
        saved = SavedActivation(
            activation_id="",
            _encoded=None,
            microbatch=microbatch,
            policy_version=self.policy.version,
            _decisions=(),
            storage_generation=tensor.storage.generation,
            _pool=self,
            _tracker=tracker,
            semantics=SaveSemantics.COPY_ON_WRITE,
            encoded_name=tensor.name,
        )
        return self._register(saved)

    def _register(self, saved: SavedActivation) -> SavedActivation:
        encoded = saved._encoded
        if encoded is not None:
            suffix = encoded.tensor_id
        else:
            tracker0 = saved._tracker
            assert tracker0 is not None
            suffix = sha256(
                f"cow:{tracker0.storage.storage_id}:{tracker0.layout.identity()}".encode("utf-8")
            ).hexdigest()
        with self._lock:
            activation_id = sha256(
                f"{suffix}:{saved.microbatch}:{next(self._ids)}".encode("utf-8")
            ).hexdigest()[:24]
            saved.activation_id = activation_id
            try:
                self._fault("before-registration")
                if encoded is not None:
                    admitted: list[str] = []
                    try:
                        for item in encoded.blocks:
                            self._admit_block(item)
                            admitted.append(item.content_id)
                        self._fault("after-block-admission")
                    except Exception:
                        for block_id in admitted:
                            self._drop_saved_ref(block_id)
                        raise
                    self.metrics.fallback_blocks += sum(
                        item.decision is BudgetDecision.LOSSLESS_FALLBACK for item in saved._decisions
                    )
                else:
                    tracker = saved._tracker
                    assert tracker is not None
                    self._attach_tracker(tracker)
                self._activations[activation_id] = saved
                self._microbatches.setdefault(saved.microbatch, set()).add(activation_id)
                return saved
            except Exception:
                tracker = saved._tracker
                if tracker is not None and tracker.attached:
                    self._detach_tracker(tracker)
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
            self._materialize(saved)
            encoded = saved.encoded
            records: list[BlockRecord] = []
            for manifest_block in encoded.blocks:
                record = self._blocks.get(manifest_block.content_id)
                if record is None:
                    raise LeaseError(f"block {manifest_block.content_id} has been reclaimed")
                record.lease_refs += 1
                records.append(record)
            materialized = EncodedTensor(
                encoded.tensor_id, encoded.name, encoded.layout,
                tuple(record.block for record in records), encoded.original_bytes,
                encoded.codec_version,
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
            tracker = saved._tracker
            if tracker is not None:
                retained = self._detach_tracker(tracker)
                self._release_copied_bytes(retained)
            encoded = saved._encoded
            if encoded is not None:
                for block in encoded.blocks:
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
                "copy_on_write": {
                    activation_id: {
                        "frozen_bytes": saved.frozen_bytes,
                        "copied_bytes": saved.copied_bytes,
                        "copied_windows": list(saved.copied_windows),
                        "materialized": saved.materialized,
                        "aliased_storage": saved.aliased_storage_id,
                    }
                    for activation_id, saved in sorted(self._activations.items())
                    if not saved.released and saved.semantics is SaveSemantics.COPY_ON_WRITE
                },
            }
