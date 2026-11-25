from __future__ import annotations

from ..tensor import Tensor
from ..training.ops import Linear, ReLU, Sum


def finite_difference_weight_gradient(
    activation: Tensor, layer: Linear, epsilon: float = 1e-6
) -> Tensor:
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    gradients: list[float] = []
    original = layer.weight.values
    for index in range(len(original)):
        plus = original.copy()
        minus = original.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        plus_layer = Linear(Tensor.from_values(plus, layer.weight.layout.shape), layer.bias)
        minus_layer = Linear(Tensor.from_values(minus, layer.weight.layout.shape), layer.bias)
        plus_loss = Sum.forward(ReLU.forward(plus_layer.forward(activation)))
        minus_loss = Sum.forward(ReLU.forward(minus_layer.forward(activation)))
        gradients.append((plus_loss - minus_loss) / (2 * epsilon))
    return Tensor.from_values(gradients, layer.weight.layout.shape, "finite-difference.grad_weight")

