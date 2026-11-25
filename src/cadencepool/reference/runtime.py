from __future__ import annotations

from dataclasses import dataclass

from ..tensor import Tensor
from ..training.ops import Linear, ReLU, Sum


@dataclass(frozen=True, slots=True)
class ReferenceResult:
    loss: float
    hidden: Tensor
    grad_input: Tensor
    grad_weight: Tensor
    grad_bias: Tensor | None


def reference_linear_relu_sum(activation: Tensor, layer: Linear) -> ReferenceResult:
    hidden = layer.forward(activation)
    output = ReLU.forward(hidden)
    loss = Sum.forward(output)
    grad_output = Sum.backward(output)
    grad_hidden = ReLU.backward(hidden, grad_output)
    grad_input, grad_weight, grad_bias = layer.backward(activation, grad_hidden)
    return ReferenceResult(loss, hidden, grad_input, grad_weight, grad_bias)

