from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..budget import BudgetPolicy, ErrorCertificate
from ..budget.policy import BudgetDecision, BudgetResult
from ..codec import EncodedTensor
from ..errors import SnapshotError
from .pool import ActivationPool, SavedActivation
from .receipt import BackwardReceipt, GradientLedger


class SnapshotCodec:
    CURRENT_VERSION = 2

    @classmethod
    def dump(cls, pool: ActivationPool, path: str | Path) -> None:
        activations = []
        for activation_id in pool.active_activation_ids():
            saved = pool.get(activation_id)
            activations.append(
                {
                    "activation_id": saved.activation_id,
                    "encoded": saved.encoded.to_dict(),
                    "microbatch": saved.microbatch,
                    "policy_version": saved.policy_version,
                    "storage_generation": saved.storage_generation,
                    "decisions": [item.to_dict() for item in saved.decisions],
                }
            )
        document = {
            "format": "cadencepool-snapshot",
            "version": cls.CURRENT_VERSION,
            "policy": pool.policy.to_dict(),
            "codec": {
                "block_size": pool.codec.config.block_size,
                "codebook_size": pool.codec.config.codebook_size,
                "outlier_sigma": pool.codec.config.outlier_sigma,
                "refinement_rounds": pool.codec.config.refinement_rounds,
            },
            "activations": activations,
            # Committed completions outlive the activations they completed:
            # their block payloads are reclaimed, but the receipt (and the
            # gradient ledger totals) must survive a reopen so retries replay.
            "completions": [receipt.to_dict() for receipt in pool.receipts()],
            "gradient_ledger": pool.ledger().to_dict(),
        }
        Path(path).write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")

    @classmethod
    def dump_v1(cls, pool: ActivationPool, path: str | Path) -> None:
        """Real old writer: v1 has one global absolute threshold and no certificates."""
        activations = []
        for activation_id in pool.active_activation_ids():
            saved = pool.get(activation_id)
            activations.append(
                {
                    "id": saved.activation_id,
                    "tensor": saved.encoded.to_dict(),
                    "batch": saved.microbatch,
                    "absolute_budget": pool.policy.max_absolute,
                }
            )
        document = {"format": "cadencepool-snapshot", "version": 1, "activations": activations}
        Path(path).write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")

    @classmethod
    def _load_v1(cls, document: dict[str, Any]) -> ActivationPool:
        from ..codec import BlockCodec, CodecConfig

        entries = document.get("activations", [])
        absolute = max((float(item.get("absolute_budget", 0.08)) for item in entries), default=0.08)
        pool = ActivationPool(BlockCodec(CodecConfig()), BudgetPolicy(max_absolute=absolute, version="budget-v1-import"))
        for item in entries:
            encoded = EncodedTensor.from_dict(item["tensor"])
            decisions = []
            for block in encoded.blocks:
                decoded = pool.codec.decode_block(block)
                exact = ErrorCertificate.compare(decoded, decoded)
                decision = BudgetDecision.QUANTIZED if block.mode == "quantized" else BudgetDecision.LOSSLESS_FALLBACK
                decisions.append(BudgetResult(block, exact, decision, ("v1-import",), "budget-v1-import"))
            cls._restore_activation(pool, str(item["id"]), encoded, str(item.get("batch", "legacy")), tuple(decisions), 0)
        return pool

    @classmethod
    def _restore_activation(
        cls,
        pool: ActivationPool,
        activation_id: str,
        encoded: EncodedTensor,
        microbatch: str,
        decisions: tuple[BudgetResult, ...],
        storage_generation: int,
    ) -> None:
        admitted: list[str] = []
        try:
            for block in encoded.blocks:
                pool._admit_block(block)
                admitted.append(block.content_id)
            saved = SavedActivation(
                activation_id, encoded, microbatch,
                decisions[0].policy_version if decisions else pool.policy.version,
                decisions, storage_generation,
            )
            pool._activations[activation_id] = saved
            pool._microbatches.setdefault(microbatch, set()).add(activation_id)
            pool.metrics.fallback_blocks += saved.fallback_blocks
        except Exception:
            for block_id in admitted:
                pool._drop_saved_ref(block_id)
            raise

    @classmethod
    def load(cls, path: str | Path) -> ActivationPool:
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SnapshotError(f"cannot read snapshot: {exc}") from exc
        if document.get("format") != "cadencepool-snapshot":
            raise SnapshotError("not a CadencePool snapshot")
        version = int(document.get("version", 0))
        if version == 1:
            return cls._load_v1(document)
        if version != cls.CURRENT_VERSION:
            raise SnapshotError(f"unsupported snapshot version {version}")
        from ..codec import BlockCodec, CodecConfig

        pool = ActivationPool(BlockCodec(CodecConfig(**document["codec"])), BudgetPolicy.from_dict(document["policy"]))
        for item in document.get("activations", []):
            encoded = EncodedTensor.from_dict(item["encoded"])
            decisions = tuple(
                BudgetResult(
                    block=encoded.blocks[index],
                    certificate=ErrorCertificate.from_dict(raw["certificate"]),
                    decision=BudgetDecision(raw["decision"]),
                    reasons=tuple(str(x) for x in raw.get("reasons", [])),
                    policy_version=str(raw["policy_version"]),
                )
                for index, raw in enumerate(item["decisions"])
            )
            cls._restore_activation(
                pool, str(item["activation_id"]), encoded, str(item["microbatch"]),
                decisions, int(item.get("storage_generation", 0)),
            )
        # Reinstall committed completions.  Their gradients are reconstructed
        # from the snapshot rather than re-derived, so a retry after reopen
        # returns the exact committed result and does not accumulate again.
        ledger_value = document.get("gradient_ledger")
        ledger = GradientLedger.from_dict(ledger_value) if ledger_value is not None else None
        count_ledger = ledger is None
        if ledger is not None:
            pool.restore_ledger(ledger)
        for raw in document.get("completions", []):
            receipt = BackwardReceipt.from_dict(raw)
            pool._restore_receipt(receipt, count_ledger=count_ledger)
        return pool

