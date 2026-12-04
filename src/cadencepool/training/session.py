from __future__ import annotations

from dataclasses import dataclass

from ..reclaim import ActivationPool, SavedActivation
from ..tensor import Tensor
from .ops import Linear, ReLU, Sum


@dataclass(frozen=True, slots=True)
class TrainingResult:
    loss: float
    grad_input: Tensor
    grad_weight: Tensor
    grad_bias: Tensor | None
    saved_activation_id: str
    pool_audit: dict[str, object]


class TrainingSession:
    """Small, real forward/backward connector used by demos and tests."""

    def __init__(self, pool: ActivationPool) -> None:
        self.pool = pool

    def save_for_backward(self, tensor: Tensor, microbatch: str) -> SavedActivation:
        return self.pool.save(tensor, microbatch)

    def linear_relu_sum(
        self,
        activation: Tensor,
        layer: Linear,
        microbatch: str = "default",
        *,
        recompute: bool = False,
    ) -> TrainingResult:
        hidden = layer.forward(activation)
        saved_input: SavedActivation | None = None
        if recompute:
            # Per-step choice: retain only the step input and evict the
            # recomputable hidden activation. Backward restores it by replaying
            # the operator on the retained input, verified against the digest
            # anchored when the recipe was registered.
            saved_input = self.save_for_backward(activation, microbatch)
            saved = self.pool.save(
                hidden, microbatch, recipe=layer.replay_recipe(saved_input.activation_id)
            )
            self.pool.evict(saved.activation_id)
        else:
            saved = self.save_for_backward(hidden, microbatch)
        try:
            output = ReLU.forward(hidden)
            loss = Sum.forward(output)
            grad_output = Sum.backward(output)
            with self.pool.lease(saved.activation_id) as decoded_hidden:
                grad_hidden = ReLU.backward(decoded_hidden, grad_output)
            grad_input, grad_weight, grad_bias = layer.backward(activation, grad_hidden)
        finally:
            self.pool.release(saved.activation_id)
            if saved_input is not None:
                self.pool.release(saved_input.activation_id)
        return TrainingResult(
            loss, grad_input, grad_weight, grad_bias, saved.activation_id, self.pool.audit()
        )

    def decode_saved(self, activation_id: str) -> Tensor:
        with self.pool.lease(activation_id) as tensor:
            return tensor.clone_contiguous()
