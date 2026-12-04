"""Per-operator error contracts for saved activation blocks.

A budget policy bounds how far a decoded block may drift from the original
values. Some backward operators need a stronger, structural guarantee: ReLU
selects gradients from the *sign* of its saved input, so a quantized block that
straddles zero can pass every numeric budget while silently flipping a gradient
on or off. :class:`OperatorContract` expresses those extra requirements.

Contracts are evaluated per block, alongside the ordinary budget. A block is
stored quantized only when its budget certificate is acceptable *and* every
declared contract accepts it; otherwise that block alone falls back to the
lossless encoding. Entry points without a declared contract keep the existing
budget-only behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from ..budget import ErrorCertificate
from ..errors import BudgetError


class ContractVerdict(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class BlockContractOutcome:
    """Verdict of one contract against one block's quantized candidate.

    The outcome always describes the *quantized* candidate, including when the
    block ultimately falls back: a rejected outcome is the record of why the
    lossless encoding was chosen. The lossless block itself always satisfies
    every contract, so no rejection can persist after fallback.
    """

    contract_name: str
    contract_kind: str
    verdict: ContractVerdict
    reasons: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        return self.verdict is ContractVerdict.ACCEPTED

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_name": self.contract_name,
            "contract_kind": self.contract_kind,
            "verdict": self.verdict.value,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "BlockContractOutcome":
        return cls(
            contract_name=str(value["contract_name"]),
            contract_kind=str(value["contract_kind"]),
            verdict=ContractVerdict(str(value["verdict"])),
            reasons=tuple(str(item) for item in value.get("reasons", [])),
        )


class OperatorContract:
    """Base class for per-operator block error contracts.

    A contract inspects the original block values, the values decoded from the
    quantized candidate and the error certificate already computed for the
    budget decision. It returns a verdict plus machine-readable reasons.
    Subclasses have a unique ``kind`` used for snapshot persistence.
    """

    kind: str = "operator"

    def __init__(self, name: str | None = None) -> None:
        chosen = name or self.kind
        if not chosen:
            raise BudgetError("operator contract requires a name")
        self.name = chosen

    def evaluate(
        self,
        original: Sequence[float],
        decoded: Sequence[float],
        certificate: ErrorCertificate,
    ) -> BlockContractOutcome:
        raise NotImplementedError

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "name": self.name}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OperatorContract":
        kind = str(value["kind"])
        name = value.get("name")
        contract_type = _CONTRACT_TYPES.get(kind)
        if contract_type is None:
            raise BudgetError(f"unknown operator contract kind {kind!r}")
        return contract_type(name=None if name is None else str(name))


_CONTRACT_TYPES: dict[str, type[OperatorContract]] = {}


def _register(contract_type: type[OperatorContract]) -> type[OperatorContract]:
    _CONTRACT_TYPES[contract_type.kind] = contract_type
    return contract_type


def contract_from_dict(value: dict[str, Any]) -> OperatorContract:
    return OperatorContract.from_dict(value)


@_register
class ReLUSignContract(OperatorContract):
    """Reject quantized blocks that move any element across zero.

    ReLU backward gates each gradient on whether its saved input is positive.
    A decoded value that crosses zero relative to the original element changes
    that gate and corrupts the gradient even when the numeric error budget is
    met. When the candidate contains such a cross-zero element the block is
    rejected, which drives the per-block lossless fallback; the fallback values
    are exact and therefore always accepted.
    """

    kind = "relu-sign"

    def evaluate(
        self,
        original: Sequence[float],
        decoded: Sequence[float],
        certificate: ErrorCertificate,
    ) -> BlockContractOutcome:
        if len(original) != len(decoded):
            raise BudgetError("contract inputs differ in length")
        if certificate.sign_flips:
            reasons = (f"relu-sign:cross-zero:{certificate.sign_flips}",)
            return BlockContractOutcome(self.name, self.kind, ContractVerdict.REJECTED, reasons)
        return BlockContractOutcome(self.name, self.kind, ContractVerdict.ACCEPTED, ())
