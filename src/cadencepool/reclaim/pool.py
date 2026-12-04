from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from threading import Event, RLock
from typing import Callable, Iterator

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..errors import LeaseError, PoolStateError, RecomputeError
from ..tensor import Tensor
from .recompute import RecomputeRecipe


@dataclass(slots=True)
class BlockRecord:
    block: EncodedBlock
    saved_refs: int = 0
    lease_refs: int = 0
    dependency_refs: int = 0


@dataclass(slots=True)
class SavedActivation:
    activation_id: str
    encoded: EncodedTensor
    microbatch: str
    policy_version: str
    decisions: tuple[BudgetResult, ...]
    storage_generation: int
    released: bool = False
    recipe: RecomputeRecipe | None = None
    evicted: bool = False
    verified_digest: str = ""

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
    evictions: int = 0
    evicted_bytes: int = 0
    recomputes: int = 0
    recompute_failures: int = 0
    recompute_shares: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "blocks_created": self.blocks_created,
            "blocks_reused": self.blocks_reused,
            "blocks_reclaimed": self.blocks_reclaimed,
            "decode_count": self.decode_count,
            "fallback_blocks": self.fallback_blocks,
            "evictions": self.evictions,
            "evicted_bytes": self.evicted_bytes,
            "recomputes": self.recomputes,
            "recompute_failures": self.recompute_failures,
            "recompute_shares": self.recompute_shares,
        }


@dataclass(slots=True)
class _RecomputeFlight:
    """One in-flight recompute; concurrent leases of the same activation join it."""

    event: Event = field(default_factory=Event)
    tensor: Tensor | None = None
    error: BaseException | None = None
    waiters: int = 0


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
        self._flights: dict[str, _RecomputeFlight] = {}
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

    def _check_recipe_source(self, recipe: RecomputeRecipe, activation_id: str) -> SavedActivation:
        if recipe.source_activation_id == activation_id:
            raise PoolStateError("recompute source cannot be the activation itself")
        source = self.get(recipe.source_activation_id)
        if source.released:
            raise PoolStateError("recompute source has been released")
        if source.evicted:
            raise PoolStateError("recompute source must be a retained activation, not an evicted one")
        return source

    def save(
        self,
        tensor: Tensor,
        microbatch: str = "default",
        *,
        recipe: RecomputeRecipe | None = None,
    ) -> SavedActivation:
        evaluator = BudgetEvaluator(self.codec, self.policy)
        decisions: list[BudgetResult] = []
        layout_id = tensor.layout.identity()
        for start, values in self.codec.split_values(tensor):
            decisions.append(evaluator.evaluate(values, start, layout_id))
        encoded = self.codec.make_tensor(tensor, [item.block for item in decisions])
        activation_id = sha256(
            f"{encoded.tensor_id}:{microbatch}:{next(self._ids)}".encode("utf-8")
        ).hexdigest()[:24]
        verified_digest = ""
        if recipe is not None:
            with self._lock:
                self._check_recipe_source(recipe, activation_id)
            # Anchor the trust chain while the recipe is known to be fresh: the
            # replay must run now, and its digest becomes what every later
            # recompute (eviction check and backward restore) is verified against.
            replayed = self._replay_recipe(recipe)
            if tuple(replayed.layout.shape) != tuple(tensor.layout.shape):
                raise PoolStateError("recipe replays to a shape that differs from the saved tensor")
            verified_digest = replayed.content_digest()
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
                    recipe=recipe, verified_digest=verified_digest,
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

    # ------------------------------------------------------------------
    # Eviction of recomputable activations
    # ------------------------------------------------------------------

    def evict(self, activation_id: str) -> bool:
        """Drop the stored blocks of a recomputable activation.

        The recompute is verified against the digest anchored at save time
        before anything is dropped; if it fails, the retained blocks are left
        untouched. Non-recomputable activations keep their storage.
        """
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                raise PoolStateError("cannot evict a released activation")
            if saved.evicted:
                return False
            recipe = saved.recipe
            if recipe is None:
                raise PoolStateError("activation is not recomputable")
            source = self._check_recipe_source(recipe, activation_id)
            self._check_no_evicted_dependents(activation_id)
        # Verified outside the lock; a failure here changes nothing.
        self._recompute_verified(saved)
        with self._lock:
            if saved.released:
                raise PoolStateError("activation was released during eviction")
            if source.released or source.evicted:
                raise PoolStateError("recompute source changed state during eviction")
            self._check_no_evicted_dependents(activation_id)
            source_records: list[BlockRecord] = []
            for block in source.encoded.blocks:
                record = self._blocks.get(block.content_id)
                if record is None:
                    raise PoolStateError("recompute source blocks were reclaimed during eviction")
                source_records.append(record)
            for record in source_records:
                record.dependency_refs += 1
            try:
                before = self.metrics.current_bytes
                for block in saved.encoded.blocks:
                    self._drop_saved_ref(block.content_id)
                freed = before - self.metrics.current_bytes
            except Exception:
                for record in source_records:
                    record.dependency_refs -= 1
                raise
            saved.evicted = True
            self.metrics.evictions += 1
            self.metrics.evicted_bytes += freed
            return True

    def evict_microbatch(self, microbatch: str) -> int:
        """Evict every recomputable activation of one training step.

        Activations without a recompute recipe are previous operators'
        non-replayable results and stay retained.
        """
        with self._lock:
            activation_ids = sorted(self._microbatches.get(microbatch, ()))
        evicted = 0
        for activation_id in activation_ids:
            saved = self.get(activation_id)
            if saved.released or saved.evicted or saved.recipe is None:
                continue
            if self.evict(activation_id):
                evicted += 1
        return evicted

    def _check_no_evicted_dependents(self, activation_id: str) -> None:
        for other in self._activations.values():
            if (
                not other.released
                and other.evicted
                and other.recipe is not None
                and other.recipe.source_activation_id == activation_id
            ):
                raise PoolStateError("activation has evicted dependents and must stay retained")

    # ------------------------------------------------------------------
    # Recompute machinery
    # ------------------------------------------------------------------

    def _decode_retained(self, activation_id: str) -> Tensor:
        """Decode a stored activation for recompute, guarding its blocks meanwhile."""
        with self._lock:
            saved = self.get(activation_id)
            if saved.evicted:
                raise RecomputeError("recompute source is evicted; only retained activations can be replayed from")
            records: list[BlockRecord] = []
            for manifest_block in saved.encoded.blocks:
                record = self._blocks.get(manifest_block.content_id)
                if record is None:
                    raise RecomputeError(f"recompute source block {manifest_block.content_id} has been reclaimed")
                record.lease_refs += 1
                records.append(record)
            materialized = EncodedTensor(
                saved.encoded.tensor_id, saved.encoded.name, saved.encoded.layout,
                tuple(record.block for record in records), saved.encoded.original_bytes,
                saved.encoded.codec_version,
            )
        try:
            tensor = self.codec.decode_tensor(materialized)
            self.metrics.decode_count += 1
            return tensor
        finally:
            with self._lock:
                for record in records:
                    record.lease_refs -= 1
                    if record.lease_refs < 0:
                        raise LeaseError("negative lease reference count")
                    self._maybe_reclaim(record.block.content_id)

    def _replay_recipe(self, recipe: RecomputeRecipe) -> Tensor:
        self._fault("before-recompute")
        source = self._decode_retained(recipe.source_activation_id)
        replayed = recipe.replay(source)
        if not isinstance(replayed, Tensor):
            raise RecomputeError("recipe replay did not return a Tensor")
        return replayed

    def _recompute_verified(self, saved: SavedActivation) -> Tensor:
        recipe = saved.recipe
        if recipe is None:
            raise PoolStateError("evicted activation has no recompute recipe")
        replayed = self._replay_recipe(recipe)
        if tuple(replayed.layout.shape) != tuple(saved.encoded.layout.shape):
            raise RecomputeError("recomputed activation shape differs from the saved tensor")
        if replayed.content_digest() != saved.verified_digest:
            raise RecomputeError("recomputed activation failed verification")
        return replayed

    @contextmanager
    def _lease_recomputed(self, saved: SavedActivation) -> Iterator[Tensor]:
        activation_id = saved.activation_id
        with self._lock:
            flight = self._flights.get(activation_id)
            if flight is None:
                flight = _RecomputeFlight()
                self._flights[activation_id] = flight
                leader = True
            else:
                flight.waiters += 1
                leader = False
        if not leader:
            flight.event.wait()
            with self._lock:
                released = saved.released
                if not released and flight.error is None:
                    self.metrics.recompute_shares += 1
            if released:
                raise LeaseError("cannot decode a released activation")
            if flight.error is not None:
                raise RecomputeError("shared recompute did not produce a verified result") from flight.error
            # Only the verified leader result is ever shared.
            yield flight.tensor
            return
        tensor: Tensor | None = None
        error: BaseException | None = None
        try:
            candidate = self._recompute_verified(saved)
            with self._lock:
                cancelled = saved.released
            if cancelled:
                error = LeaseError("cannot decode a released activation")
            else:
                tensor = candidate
        except BaseException as exc:
            error = exc
        with self._lock:
            flight.tensor = tensor
            flight.error = error
            if self._flights.get(activation_id) is flight:
                del self._flights[activation_id]
            if tensor is not None:
                self.metrics.recomputes += 1
            elif not isinstance(error, LeaseError):
                self.metrics.recompute_failures += 1
            flight.event.set()
        if error is not None:
            raise error
        yield tensor

    # ------------------------------------------------------------------
    # Leases and references
    # ------------------------------------------------------------------

    @contextmanager
    def lease(self, activation_id: str) -> Iterator[Tensor]:
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                raise LeaseError("cannot decode a released activation")
            if saved.evicted:
                stored: tuple[list[BlockRecord], EncodedTensor] | None = None
            else:
                records: list[BlockRecord] = []
                for manifest_block in saved.encoded.blocks:
                    record = self._blocks.get(manifest_block.content_id)
                    if record is None:
                        raise LeaseError(f"block {manifest_block.content_id} has been reclaimed")
                    record.lease_refs += 1
                    records.append(record)
                stored = (
                    records,
                    EncodedTensor(
                        saved.encoded.tensor_id, saved.encoded.name, saved.encoded.layout,
                        tuple(record.block for record in records), saved.encoded.original_bytes,
                        saved.encoded.codec_version,
                    ),
                )
        if stored is None:
            with self._lease_recomputed(saved) as tensor:
                yield tensor
            return
        records, materialized = stored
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
        if record and record.saved_refs == 0 and record.lease_refs == 0 and record.dependency_refs == 0:
            self.metrics.current_bytes -= record.block.physical_bytes
            self.metrics.blocks_reclaimed += 1
            del self._blocks[block_id]

    def _unpin_source(self, saved: SavedActivation) -> None:
        recipe = saved.recipe
        if recipe is None:
            return
        source = self._activations.get(recipe.source_activation_id)
        if source is None:
            raise PoolStateError("recompute source activation is missing")
        for block in source.encoded.blocks:
            record = self._blocks.get(block.content_id)
            if record is None:
                raise PoolStateError("pinned recompute source block is missing")
            record.dependency_refs -= 1
            if record.dependency_refs < 0:
                raise PoolStateError("negative dependency reference count")
            self._maybe_reclaim(block.content_id)

    def release(self, activation_id: str) -> bool:
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                return False
            saved.released = True
            if saved.evicted:
                self._unpin_source(saved)
            else:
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
                "evicted_activations": sum(
                    1 for value in self._activations.values() if value.evicted and not value.released
                ),
                "stored_blocks": len(self._blocks),
                "microbatches": {key: len(value) for key, value in sorted(self._microbatches.items()) if value},
                "metrics": self.metrics.to_dict(),
                "references": {
                    key: {
                        "saved": value.saved_refs,
                        "leases": value.lease_refs,
                        "dependencies": value.dependency_refs,
                    }
                    for key, value in sorted(self._blocks.items())
                },
            }
