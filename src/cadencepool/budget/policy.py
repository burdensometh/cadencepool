from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from ..codec import BlockCodec, EncodedBlock
from ..contracts import BlockContractOutcome, OperatorContract
from ..errors import BudgetError
from .certificate import ErrorCertificate


class BudgetDecision(str, Enum):
    QUANTIZED = "quantized"
    LOSSLESS_FALLBACK = "lossless-fallback"


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    max_absolute: float = 0.08
    max_relative: float = 0.20
    max_l2_relative: float = 0.08
    preserve_sign: bool = False
    version: str = "budget-v2"

    def __post_init__(self) -> None:
        if min(self.max_absolute, self.max_relative, self.max_l2_relative) < 0:
            raise BudgetError("budget thresholds cannot be negative")
        if not self.version:
            raise BudgetError("policy version is required")

    def accepts(self, certificate: ErrorCertificate) -> tuple[bool, tuple[str, ...]]:
        reasons: list[str] = []
        if certificate.max_absolute > self.max_absolute:
            reasons.append("max-absolute")
        if certificate.max_relative > self.max_relative:
            reasons.append("max-relative")
        if certificate.l2_relative > self.max_l2_relative:
            reasons.append("l2-relative")
        if self.preserve_sign and certificate.sign_flips:
            reasons.append("sign-preservation")
        return not reasons, tuple(reasons)

    def to_dict(self) -> dict[str, object]:
        return {
            "max_absolute": self.max_absolute,
            "max_relative": self.max_relative,
            "max_l2_relative": self.max_l2_relative,
            "preserve_sign": self.preserve_sign,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "BudgetPolicy":
        return cls(
            float(value["max_absolute"]), float(value["max_relative"]),
            float(value["max_l2_relative"]), bool(value.get("preserve_sign", False)),
            str(value.get("version", "budget-v1")),
        )


@dataclass(frozen=True, slots=True)
class BudgetResult:
    block: EncodedBlock
    certificate: ErrorCertificate
    decision: BudgetDecision
    reasons: tuple[str, ...]
    policy_version: str
    contract_outcomes: tuple[BlockContractOutcome, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "block": self.block.to_dict(),
            "certificate": self.certificate.to_dict(),
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "policy_version": self.policy_version,
            "contract_outcomes": [outcome.to_dict() for outcome in self.contract_outcomes],
        }


class BudgetEvaluator:
    def __init__(self, codec: BlockCodec, policy: BudgetPolicy) -> None:
        self.codec = codec
        self.policy = policy

    def evaluate(
        self,
        values: Sequence[float],
        logical_start: int,
        layout_id: str,
        contracts: Sequence[OperatorContract] = (),
    ) -> BudgetResult:
        candidate = self.codec.encode_candidate(values, logical_start, layout_id)
        decoded = self.codec.decode_block(candidate)
        certificate = ErrorCertificate.compare(values, decoded)
        accepted, reasons = self.policy.accepts(certificate)
        outcomes = tuple(
            contract.evaluate(values, decoded, certificate) for contract in contracts
        )
        contract_reasons = tuple(
            reason
            for outcome in outcomes
            if not outcome.accepted
            for reason in outcome.reasons
        )
        if accepted and not contract_reasons:
            return BudgetResult(
                candidate, certificate, BudgetDecision.QUANTIZED, (),
                self.policy.version, outcomes,
            )
        fallback = self.codec.lossless(values, logical_start, layout_id)
        exact = ErrorCertificate.compare(values, self.codec.decode_block(fallback))
        return BudgetResult(
            fallback, exact, BudgetDecision.LOSSLESS_FALLBACK,
            reasons + contract_reasons, self.policy.version, outcomes,
        )

