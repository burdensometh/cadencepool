from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import count
from threading import RLock
from typing import Any, Callable, Iterator

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..errors import LeaseError, PoolStateError, ReceiptConflict, ReceiptError, ReceiptInProgress
from ..tensor import Tensor
from .receipt import (
    BackwardReceipt,
    GradientLedger,
    Gradients,
    coerce_gradients,
)


def _request_digest(activation_id: str, training_step: str, microbatch: str) -> str:
    raw = f"{activation_id}:{training_step}:{microbatch}".encode("utf-8")
    return sha256(raw).hexdigest()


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
    completions: int = 0
    completion_replays: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "blocks_created": self.blocks_created,
            "blocks_reused": self.blocks_reused,
            "blocks_reclaimed": self.blocks_reclaimed,
            "decode_count": self.decode_count,
            "fallback_blocks": self.fallback_blocks,
            "completions": self.completions,
            "completion_replays": self.completion_replays,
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
        # Idempotent backward completion state.  ``_receipts`` is append-only:
        # a committed receipt is the durable proof that this activation's
        # backward pass already happened.
        self._receipts: dict[str, BackwardReceipt] = {}
        self._in_progress: dict[str, str] = {}
        self._ledger = GradientLedger()
        self._completion_count = 0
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
            for block in saved.encoded.blocks:
                self._drop_saved_ref(block.content_id)
            self._microbatches.get(saved.microbatch, set()).discard(activation_id)
            return True

    # ------------------------------------------------------------------
    # Idempotent backward completion
    # ------------------------------------------------------------------

    def complete(
        self,
        activation_id: str,
        training_step: str,
        gradients: Any,
        *,
        microbatch: str | None = None,
        loss: float | None = None,
    ) -> BackwardReceipt:
        """Publish the backward result for one activation exactly once.

        ``training_step`` names the training step that owns this completion.
        The pair ``(activation_id, training_step)`` is the idempotency key; an
        activation may only be completed by one step, so a second step that
        tries to reuse the same activation is rejected rather than silently
        de-duplicated by activation id alone.

        The call is transactional:

        * If it fails before the receipt is published (including the
          ``before-receipt-publish`` fault point), nothing has been released
          or accumulated, and the caller may retry the same request safely.
        * Once the receipt is published, the activation is released and the
          gradients are added to the ledger exactly once.  A retry -- for
          example after the response was lost -- returns the identical
          receipt without releasing again or accumulating again.
        """
        if not training_step:
            raise ReceiptError("training_step is required to complete a backward pass")
        step = str(training_step)
        with self._lock:
            # Check the committed receipt first: after a snapshot reopen the
            # activation record itself may be gone, but a retry of the same
            # request must still replay the committed result.
            existing = self._receipts.get(activation_id)
            if existing is not None:
                batch = existing.microbatch if microbatch is None else str(microbatch)
                digest = _request_digest(activation_id, step, batch)
                if existing.training_step != step:
                    raise ReceiptConflict(
                        f"activation {activation_id} was already completed by training step "
                        f"{existing.training_step!r}, not {step!r}"
                    )
                if existing.microbatch != batch:
                    raise ReceiptConflict(
                        f"activation {activation_id} was completed for microbatch "
                        f"{existing.microbatch!r}, not {batch!r}"
                    )
                if existing.request_digest != digest:
                    raise ReceiptConflict(
                        f"activation {activation_id} was completed with a different request"
                    )
                self.metrics.completion_replays += 1
                return existing

            saved = self.get(activation_id)
            if saved.released:
                raise LeaseError(
                    f"activation {activation_id} was already released without a completion receipt"
                )
            batch = saved.microbatch if microbatch is None else str(microbatch)
            digest = _request_digest(activation_id, step, batch)

            running = self._in_progress.get(activation_id)
            if running is not None:
                raise ReceiptInProgress(
                    f"activation {activation_id} is already being completed by training step {running!r}"
                )

            # Gradients are only required for a fresh completion.  A replay
            # must not need the caller to re-supply them.
            payload = coerce_gradients(gradients)
            return self._publish(activation_id, saved, step, batch, digest, payload, loss)

    def _publish(
        self,
        activation_id: str,
        saved: SavedActivation,
        step: str,
        batch: str,
        digest: str,
        gradients: Gradients,
        loss: float | None,
    ) -> BackwardReceipt:
        # Keep a private copy so later mutation of caller-owned tensors cannot
        # change what a replay returns.
        snapshot = gradients.clone()
        self._in_progress[activation_id] = step
        added = False
        try:
            self._ledger.add(snapshot)
            added = True
            self._fault("after-gradient-accumulation")
            receipt = BackwardReceipt(
                activation_id, step, batch, digest, snapshot, released=False, loss=loss,
            )
            # Faults before this line leave no receipt; the caller may retry
            # the same request safely because nothing was published.
            self._fault("before-receipt-publish")
        except Exception:
            if added:
                self._ledger.remove(snapshot)
            raise
        finally:
            # Publication is the boundary: only the pre-publish section is
            # rollable, so ``_in_progress`` is cleared before publishing.
            self._in_progress.pop(activation_id, None)

        # Publish: from here on the completion is committed and a retry must
        # replay this exact result even if the caller never sees this response.
        published = replace(receipt, released=True)
        self._receipts[activation_id] = published
        self._completion_count += 1
        self.metrics.completions += 1
        if not saved.released:
            saved.released = True
            for block in saved.encoded.blocks:
                self._drop_saved_ref(block.content_id)
            self._microbatches.get(saved.microbatch, set()).discard(activation_id)
        # A fault after publication is observable to the caller but the
        # completion stays committed, matching a lost response.
        self._fault("after-receipt-publish")
        return published

    def receipt(self, activation_id: str) -> BackwardReceipt | None:
        """Return the published completion receipt for an activation, if any."""
        with self._lock:
            return self._receipts.get(activation_id)

    def receipts(self) -> tuple[BackwardReceipt, ...]:
        with self._lock:
            return tuple(self._receipts[key] for key in sorted(self._receipts))

    def is_completed(self, activation_id: str) -> bool:
        with self._lock:
            return activation_id in self._receipts

    @property
    def completed_count(self) -> int:
        with self._lock:
            return self._completion_count

    def aggregate_count(self) -> int:
        """How many gradients have been accumulated (must equal completions)."""
        with self._lock:
            return self._ledger.count

    def accumulated_gradients(self) -> Gradients:
        """The exactly-once total of every committed receipt's gradients."""
        with self._lock:
            return self._ledger.snapshot()

    def _restore_receipt(
        self,
        receipt: BackwardReceipt,
        *,
        count_ledger: bool = True,
    ) -> None:
        """Reinstall a receipt loaded from a snapshot.

        A restored receipt is already committed, so the activation it names is
        released and its gradients are ledgered once; a later retry with the
        same request replays instead of accumulating again.
        """
        with self._lock:
            existing = self._receipts.get(receipt.activation_id)
            if existing is not None:
                if existing.training_step != receipt.training_step:
                    raise ReceiptConflict(
                        f"activation {receipt.activation_id} already completed by "
                        f"training step {existing.training_step!r}"
                    )
                return
            if count_ledger:
                self._ledger.add(receipt.gradients)
            saved = self._activations.get(receipt.activation_id)
            if saved is not None and not saved.released:
                saved.released = True
                for block in saved.encoded.blocks:
                    self._drop_saved_ref(block.content_id)
                self._microbatches.get(saved.microbatch, set()).discard(receipt.activation_id)
            published = replace(receipt, released=True)
            self._receipts[receipt.activation_id] = published
            self._completion_count += 1
            if count_ledger:
                self.metrics.completions += 1

    def restore_ledger(self, ledger: GradientLedger) -> None:
        with self._lock:
            self._ledger = ledger

    def ledger(self) -> GradientLedger:
        with self._lock:
            return self._ledger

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
                "completions": {
                    "committed": len(self._receipts),
                    "gradient_contributions": self._ledger.count,
                },
                "metrics": self.metrics.to_dict(),
                "references": {
                    key: {"saved": value.saved_refs, "leases": value.lease_refs}
                    for key, value in sorted(self._blocks.items())
                },
            }

