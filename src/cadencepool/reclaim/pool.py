from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from threading import RLock
from typing import Callable, Iterator, Sequence

from ..budget import BudgetDecision, BudgetPolicy
from ..budget.policy import BudgetEvaluator, BudgetResult
from ..codec import BlockCodec, EncodedBlock, EncodedTensor
from ..contracts import OperatorContract
from ..errors import LeaseError, PoolStateError
from ..tensor import Tensor


def _normalize_contracts(
    contracts: Sequence[OperatorContract] | None,
) -> tuple[OperatorContract, ...]:
    """Deduplicate declared contracts by their (kind, name) identity.

    A block shared by several successor operators must satisfy every contract
    ever declared for it, so contracts are identified rather than replaced.
    Within one save the same contract is only evaluated once; across saves the
    pool unions the requirements (see ``_admit_block``).
    """
    if not contracts:
        return ()
    seen: set[tuple[str, str]] = set()
    normalized: list[OperatorContract] = []
    for contract in contracts:
        if not isinstance(contract, OperatorContract):
            raise TypeError("save contracts must be OperatorContract instances")
        identity = (contract.kind, contract.name)
        if identity not in seen:
            seen.add(identity)
            normalized.append(contract)
    return tuple(normalized)


@dataclass(slots=True)
class BlockRecord:
    block: EncodedBlock
    saved_refs: int = 0
    lease_refs: int = 0
    contract_names: tuple[str, ...] = ()


@dataclass(slots=True)
class SavedActivation:
    activation_id: str
    encoded: EncodedTensor
    microbatch: str
    policy_version: str
    decisions: tuple[BudgetResult, ...]
    storage_generation: int
    contracts: tuple[OperatorContract, ...] = ()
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

    def _admit_block(
        self,
        block: EncodedBlock,
        contracts: Sequence[OperatorContract] = (),
    ) -> None:
        record = self._blocks.get(block.content_id)
        if record is not None:
            if record.block.layout_id != block.layout_id or record.block.checksum != block.checksum:
                raise PoolStateError("content identity collision")
            record.saved_refs += 1
            self._merge_contracts(record, contracts)
            self.metrics.blocks_reused += 1
            return
        projected = self.metrics.current_bytes + block.physical_bytes
        if self.byte_limit is not None and projected > self.byte_limit:
            raise PoolStateError(f"pool byte limit {self.byte_limit} would be exceeded")
        self._blocks[block.content_id] = BlockRecord(
            block, saved_refs=1,
            contract_names=tuple(sorted(contract.name for contract in contracts)),
        )
        self.metrics.blocks_created += 1
        self.metrics.current_bytes = projected
        self.metrics.peak_bytes = max(self.metrics.peak_bytes, projected)

    @staticmethod
    def _merge_contracts(
        record: BlockRecord, contracts: Sequence[OperatorContract]
    ) -> None:
        """Union a new save's contracts into an existing block record.

        Requirements accumulate: a later save can add contract names but can
        never remove or overwrite the requirements an earlier consumer placed
        on the same content-addressed block.
        """
        if not contracts:
            return
        existing = set(record.contract_names)
        existing.update(contract.name for contract in contracts)
        record.contract_names = tuple(sorted(existing))

    def save(
        self,
        tensor: Tensor,
        microbatch: str = "default",
        contracts: Sequence[OperatorContract] | None = None,
    ) -> SavedActivation:
        normalized = _normalize_contracts(contracts)
        evaluator = BudgetEvaluator(self.codec, self.policy)
        decisions: list[BudgetResult] = []
        layout_id = tensor.layout.identity()
        for start, values in self.codec.split_values(tensor):
            decisions.append(evaluator.evaluate(values, start, layout_id, normalized))
        encoded = self.codec.make_tensor(tensor, [item.block for item in decisions])
        activation_id = sha256(
            f"{encoded.tensor_id}:{microbatch}:{next(self._ids)}".encode("utf-8")
        ).hexdigest()[:24]
        admitted: list[str] = []
        with self._lock:
            try:
                for decision in decisions:
                    self._admit_block(decision.block, normalized)
                    admitted.append(decision.block.content_id)
                self._fault("after-block-admission")
                saved = SavedActivation(
                    activation_id, encoded, microbatch, self.policy.version,
                    tuple(decisions), tensor.storage.generation, normalized,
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
                    key: {
                        "saved": value.saved_refs,
                        "leases": value.lease_refs,
                        "contracts": list(value.contract_names),
                    }
                    for key, value in sorted(self._blocks.items())
                },
            }

