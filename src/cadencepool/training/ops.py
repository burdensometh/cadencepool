from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..errors import LayoutError
from ..reclaim.recompute import RecomputeRecipe
from ..tensor import Tensor


def _matrix(values: Sequence[float], rows: int, cols: int) -> list[list[float]]:
    if len(values) != rows * cols:
        raise LayoutError("matrix shape does not match values")
    return [list(values[row * cols : (row + 1) * cols]) for row in range(rows)]


@dataclass(frozen=True, slots=True)
class Linear:
    weight: Tensor
    bias: Tensor | None = None

    def forward(self, activation: Tensor) -> Tensor:
        if activation.layout.rank != 2 or self.weight.layout.rank != 2:
            raise LayoutError("linear requires rank-two activation and weight")
        batch, features = activation.layout.shape
        outputs, weight_features = self.weight.layout.shape
        if features != weight_features:
            raise LayoutError("linear feature dimensions differ")
        x = _matrix(activation.values, batch, features)
        w = _matrix(self.weight.values, outputs, features)
        bias = self.bias.values if self.bias is not None else [0.0] * outputs
        if len(bias) != outputs:
            raise LayoutError("bias size differs from output width")
        result = [sum(x[row][col] * w[out][col] for col in range(features)) + bias[out]
                  for row in range(batch) for out in range(outputs)]
        return Tensor.from_values(result, (batch, outputs), "linear.output")

    def backward(self, activation: Tensor, grad_output: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        batch, features = activation.layout.shape
        outputs, _ = self.weight.layout.shape
        if grad_output.layout.shape != (batch, outputs):
            raise LayoutError("linear gradient shape differs from output")
        x = _matrix(activation.values, batch, features)
        w = _matrix(self.weight.values, outputs, features)
        dy = _matrix(grad_output.values, batch, outputs)
        dx = [sum(dy[row][out] * w[out][feature] for out in range(outputs))
              for row in range(batch) for feature in range(features)]
        dw = [sum(dy[row][out] * x[row][feature] for row in range(batch))
              for out in range(outputs) for feature in range(features)]
        db = [sum(dy[row][out] for row in range(batch)) for out in range(outputs)]
        return (
            Tensor.from_values(dx, (batch, features), "linear.grad_input"),
            Tensor.from_values(dw, (outputs, features), "linear.grad_weight"),
            Tensor.from_values(db, (outputs,), "linear.grad_bias") if self.bias is not None else None,
        )

    def replay_recipe(self, source_activation_id: str) -> RecomputeRecipe:
        """Plan to recompute this layer's output from the retained step input.

        The recipe closes over the operator parameters (weight and bias) only;
        everything else comes from the source activation at restore time.
        """
        return RecomputeRecipe(source_activation_id, "linear.forward", lambda source: self.forward(source))


class ReLU:
    @staticmethod
    def forward(activation: Tensor) -> Tensor:
        return activation.with_logical_values([max(0.0, value) for value in activation.values], "relu.output")

    @staticmethod
    def backward(saved_input: Tensor, grad_output: Tensor) -> Tensor:
        if saved_input.layout.shape != grad_output.layout.shape:
            raise LayoutError("ReLU saved input and gradient shapes differ")
        values = [gradient if original > 0 else 0.0 for original, gradient in zip(saved_input.values, grad_output.values)]
        return saved_input.with_logical_values(values, "relu.grad_input")


class Sum:
    @staticmethod
    def forward(activation: Tensor) -> float:
        return sum(activation.values)

    @staticmethod
    def backward(activation: Tensor, gradient: float = 1.0) -> Tensor:
        return activation.with_logical_values([gradient] * activation.numel, "sum.grad_input")

