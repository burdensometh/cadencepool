from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import count
from threading import RLock
from typing import Callable, Iterator

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..codec.block import BlockPayload
from ..errors import LeaseError, PoolStateError
from ..tensor import Tensor


def payload_record_key(content_id: str, layout_id: str) -> str:
    """Pool identity of a shared payload inside one layout compatibility domain.

    Content identity alone is position-free; the layout domain keeps manifests
    with incompatible layouts from borrowing the same physical payload.
    """
    return f"{content_id}::{layout_id}"


@dataclass(slots=True)
class PayloadRecord:
    """One physically stored content payload for one layout compatibility domain."""

    payload: BlockPayload
    layout_id: str
    saved_refs: int = 0
    lease_refs: int = 0

    @property
    def key(self) -> str:
        return payload_record_key(self.payload.content_id, self.layout_id)

    @property
    def physical_bytes(self) -> int:
        return self.payload.physical_bytes


# Backwards-compatible alias for anyone importing the record type.
BlockRecord = PayloadRecord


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

    def to_dict(self) -> dict[str, int]:
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "blocks_created": self.blocks_created,
            "blocks_reused": self.blocks_reused,
            "blocks_reclaimed": self.blocks_reclaimed,
            "decode_count": self.decode_count,
            "fallback_blocks": self.fallback_blocks,
        }


class ActivationPool:
    """Owns content payloads and protects them with saved and decode references.

    The pool separates a block's *content payload* (content-addressed and
    shareable across microbatches and logical positions) from the *manifest
    entry* carried by each ``SavedActivation`` (its own ``logical_start`` and
    ``layout_id``).  Payloads are shared only within a layout compatibility
    domain; releasing an activation drops exactly the references its own
    manifest entries hold.
    """

    def __init__(
        self,
        codec: BlockCodec | None = None,
        policy: BudgetPolicy | None = None,
        byte_limit: int | None = None,
    ) -> None:
        self.codec = codec or BlockCodec()
        self.policy = policy or BudgetPolicy()
        self.byte_limit = byte_limit
        self._payloads: dict[str, PayloadRecord] = {}
        self._activations: dict[str, SavedActivation] = {}
        self._microbatches: dict[str, set[str]] = {}
        self._lock = RLock()
        self._ids = count(1)
        self.metrics = PoolMetrics()
        self.fault_hook: Callable[[str], None] | None = None

    def _fault(self, point: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point)

    @staticmethod
    def _record_key(block: EncodedBlock) -> str:
        return payload_record_key(block.content_id, block.layout_id)

    def _admit_block(self, block: EncodedBlock) -> str:
        """Admit one manifest entry's payload; return its pool record key.

        A matching ``(content_id, layout_id)`` record shares the payload and
        bumps the saved reference.  Equal content under a different layout is a
        different compatibility domain and therefore gets its own record --
        incompatible manifests never borrow the same payload.
        """
        key = self._record_key(block)
        record = self._payloads.get(key)
        if record is not None:
            if record.payload.checksum != block.checksum:
                raise PoolStateError("content identity collision")
            record.saved_refs += 1
            self.metrics.blocks_reused += 1
            return key
        projected = self.metrics.current_bytes + block.physical_bytes
        if self.byte_limit is not None and projected > self.byte_limit:
            raise PoolStateError(f"pool byte limit {self.byte_limit} would be exceeded")
        payload = BlockPayload.from_block(block)
        self._payloads[key] = PayloadRecord(payload, block.layout_id, saved_refs=1)
        self.metrics.blocks_created += 1
        self.metrics.current_bytes = projected
        self.metrics.peak_bytes = max(self.metrics.peak_bytes, projected)
        return key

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
                    admitted.append(self._admit_block(decision.block))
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
                for key in admitted:
                    self._drop_saved_ref(key)
                raise

    def get(self, activation_id: str) -> SavedActivation:
        try:
            return self._activations[activation_id]
        except KeyError as exc:
            raise PoolStateError(f"unknown activation {activation_id}") from exc

    @contextmanager
    def lease(self, activation_id: str) -> Iterator[Tensor]:
        bindings: list[tuple[PayloadRecord, EncodedBlock, str]] = []
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                raise LeaseError("cannot decode a released activation")
            for entry in saved.encoded.blocks:
                key = self._record_key(entry)
                record = self._payloads.get(key)
                if record is None:
                    raise LeaseError(f"block {entry.content_id} has been reclaimed")
                record.lease_refs += 1
                # Materialise the decode block from the shared payload but with
                # THIS manifest entry's own placement: a shared payload can sit
                # at a different logical start in another entry/manifest.
                materialized = record.payload.as_block(entry.logical_start, entry.layout_id)
                bindings.append((record, materialized, key))
            materialized = EncodedTensor(
                saved.encoded.tensor_id, saved.encoded.name, saved.encoded.layout,
                tuple(block for _record, block, _key in bindings),
                saved.encoded.original_bytes,
                saved.encoded.codec_version,
            )
        try:
            self._fault("before-decode")
            tensor = self.codec.decode_tensor(materialized)
            self.metrics.decode_count += 1
            yield tensor
        finally:
            with self._lock:
                for record, _block, key in bindings:
                    record.lease_refs -= 1
                    if record.lease_refs < 0:
                        raise LeaseError("negative lease reference count")
                    self._maybe_reclaim(key)

    def _drop_saved_ref(self, key: str) -> None:
        record = self._payloads.get(key)
        if record is None:
            return
        record.saved_refs -= 1
        if record.saved_refs < 0:
            raise PoolStateError("negative saved reference count")
        self._maybe_reclaim(key)

    def _maybe_reclaim(self, key: str) -> None:
        record = self._payloads.get(key)
        if record and record.saved_refs == 0 and record.lease_refs == 0:
            self.metrics.current_bytes -= record.physical_bytes
            self.metrics.blocks_reclaimed += 1
            del self._payloads[key]

    def release(self, activation_id: str) -> bool:
        with self._lock:
            saved = self.get(activation_id)
            if saved.released:
                return False
            saved.released = True
            # Each manifest entry drops exactly its own saved reference.  If
            # several entries (or several activations) share one payload
            # record, the other references keep the payload alive.
            for entry in saved.encoded.blocks:
                self._drop_saved_ref(self._record_key(entry))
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
            records = list(self._payloads.items())
            content_domains: dict[str, int] = {}
            for _key, record in records:
                content_id = record.payload.content_id
                content_domains[content_id] = content_domains.get(content_id, 0) + 1
            references: dict[str, dict[str, int]] = {}
            for key, record in sorted(records):
                content_id = record.payload.content_id
                # Keep the historical content-id key whenever one content identity
                # has a single layout domain; disambiguate with the record key when
                # layout-incompatible manifests hold separate copies.
                ref_key = content_id if content_domains[content_id] == 1 else key
                references[ref_key] = {
                    "saved": record.saved_refs,
                    "leases": record.lease_refs,
                }
            return {
                "active_activations": len(self.active_activation_ids()),
                "stored_blocks": len(self._payloads),
                "microbatches": {key: len(value) for key, value in sorted(self._microbatches.items()) if value},
                "metrics": self.metrics.to_dict(),
                "references": references,
            }
