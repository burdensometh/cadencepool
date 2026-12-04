from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from ..errors import PoolStateError
from ..tensor import Tensor


def coerce_gradients(value: Any) -> Gradients:
    """Accept a Gradients record, a ``(grad_input, grad_weight, grad_bias)``
    triple, a dict, or any object exposing the three gradient attributes."""
    if isinstance(value, Gradients):
        return value
    if isinstance(value, dict):
        return Gradients.from_dict(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 3:
            raise PoolStateError("gradient tuple must contain three entries")
        return Gradients(*value)
    try:
        return Gradients(value.grad_input, value.grad_weight, value.grad_bias)
    except AttributeError as exc:
        raise PoolStateError("cannot interpret the supplied gradients") from exc


def tensor_to_dict(tensor: Tensor) -> dict[str, object]:
    """Plain JSON form of a tensor, used to persist completed gradients."""
    return {
        "name": tensor.name,
        "shape": list(tensor.layout.shape),
        "values": list(tensor.values),
    }


def tensor_from_dict(value: dict[str, Any]) -> Tensor:
    shape = tuple(int(item) for item in value["shape"])
    return Tensor.from_values(
        (float(item) for item in value["values"]), shape, str(value.get("name", "tensor"))
    )


@dataclass(frozen=True, slots=True)
class Gradients:
    """Gradients produced by one completed backward pass."""

    grad_input: Tensor | None = None
    grad_weight: Tensor | None = None
    grad_bias: Tensor | None = None

    def named(self) -> Iterator[tuple[str, Tensor]]:
        for name in ("grad_input", "grad_weight", "grad_bias"):
            value = getattr(self, name)
            if value is not None:
                yield name, value

    def clone(self) -> "Gradients":
        return Gradients(
            self.grad_input.clone_contiguous("receipt.grad_input") if self.grad_input is not None else None,
            self.grad_weight.clone_contiguous("receipt.grad_weight") if self.grad_weight is not None else None,
            self.grad_bias.clone_contiguous("receipt.grad_bias") if self.grad_bias is not None else None,
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {}
        for name, tensor in self.named():
            document[name] = tensor_to_dict(tensor)
        return document

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "Gradients":
        value = value or {}
        return cls(
            tensor_from_dict(value["grad_input"]) if "grad_input" in value else None,
            tensor_from_dict(value["grad_weight"]) if "grad_weight" in value else None,
            tensor_from_dict(value["grad_bias"]) if "grad_bias" in value else None,
        )


@dataclass(frozen=True, slots=True)
class BackwardReceipt:
    """A committed, replayable record of one activation's backward pass.

    The receipt is the publication token: once it exists, retrying the same
    ``(activation_id, training_step)`` request returns these exact gradients
    without decoding, releasing, or accumulating anything a second time.

    ``training_step`` is not an arbitrary replay key.  It is bound to the
    activation, so a *different* training step presenting the same
    ``activation_id`` is a misuse and is rejected -- the receipt cannot be
    used to de-duplicate work by activation id alone.
    """

    activation_id: str
    training_step: str
    microbatch: str
    request_digest: str
    gradients: Gradients
    released: bool = True
    loss: float | None = None

    @property
    def grad_input(self) -> Tensor | None:
        return self.gradients.grad_input

    @property
    def grad_weight(self) -> Tensor | None:
        return self.gradients.grad_weight

    @property
    def grad_bias(self) -> Tensor | None:
        return self.gradients.grad_bias

    def to_dict(self) -> dict[str, object]:
        return {
            "activation_id": self.activation_id,
            "training_step": self.training_step,
            "microbatch": self.microbatch,
            "request_digest": self.request_digest,
            "gradients": self.gradients.to_dict(),
            "released": self.released,
            "loss": self.loss,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BackwardReceipt":
        loss = value.get("loss")
        return cls(
            activation_id=str(value["activation_id"]),
            training_step=str(value["training_step"]),
            microbatch=str(value.get("microbatch", "default")),
            request_digest=str(value.get("request_digest", "")),
            gradients=Gradients.from_dict(value.get("gradients")),
            released=bool(value.get("released", True)),
            loss=float(loss) if loss is not None else None,
        )


#: The historical spelling for the same concept.  Both names refer to the
#: same immutable record so callers can use whichever term they prefer.
CompletionReceipt = BackwardReceipt


@dataclass(slots=True)
class GradientLedger:
    """Accumulates committed gradients exactly once per receipt."""

    grad_input: Tensor | None = None
    grad_weight: Tensor | None = None
    grad_bias: Tensor | None = None
    count: int = 0

    def _combine(self, name: str, tensor: Tensor, sign: float) -> None:
        current = getattr(self, name)
        if current is None:
            setattr(self, name, tensor.clone_contiguous(f"accumulated.{name}"))
            return
        if current.layout.shape != tensor.layout.shape:
            raise PoolStateError(f"{name} shape differs from the accumulated gradient")
        values = [left + sign * right for left, right in zip(current.values, tensor.values)]
        setattr(self, name, Tensor.from_values(values, current.layout.shape, current.name))

    def add(self, gradients: Gradients) -> None:
        for name, tensor in gradients.named():
            self._combine(name, tensor, 1.0)
        self.count += 1

    def remove(self, gradients: Gradients) -> None:
        """Roll back one :meth:`add`; used when publication fails."""
        if self.count <= 0:
            raise PoolStateError("gradient ledger is already empty")
        for name, tensor in gradients.named():
            self._combine(name, tensor, -1.0)
        self.count -= 1
        if self.count == 0:
            self.grad_input = None
            self.grad_weight = None
            self.grad_bias = None

    def total(self, name: str) -> Tensor | None:
        if name not in {"grad_input", "grad_weight", "grad_bias"}:
            raise PoolStateError(f"unknown gradient name {name}")
        return getattr(self, name)

    def snapshot(self) -> Gradients:
        """An independent copy of the accumulated totals."""
        return Gradients(
            self.grad_input.clone_contiguous("accumulated.grad_input") if self.grad_input is not None else None,
            self.grad_weight.clone_contiguous("accumulated.grad_weight") if self.grad_weight is not None else None,
            self.grad_bias.clone_contiguous("accumulated.grad_bias") if self.grad_bias is not None else None,
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {"count": self.count}
        for name, tensor in (
            ("grad_input", self.grad_input),
            ("grad_weight", self.grad_weight),
            ("grad_bias", self.grad_bias),
        ):
            if tensor is not None:
                document[name] = tensor_to_dict(tensor)
        return document

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "GradientLedger":
        value = value or {}
        return cls(
            grad_input=tensor_from_dict(value["grad_input"]) if "grad_input" in value else None,
            grad_weight=tensor_from_dict(value["grad_weight"]) if "grad_weight" in value else None,
            grad_bias=tensor_from_dict(value["grad_bias"]) if "grad_bias" in value else None,
            count=int(value.get("count", 0)),
        )
