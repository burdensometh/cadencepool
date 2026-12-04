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

    def linear_relu_sum(self, activation: Tensor, layer: Linear, microbatch: str = "default") -> TrainingResult:
        hidden = layer.forward(activation)
        saved = self.save_for_backward(hidden, microbatch)
        output = ReLU.forward(hidden)
        loss = Sum.forward(output)
        grad_output = Sum.backward(output)
        with self.pool.lease(saved.activation_id) as decoded_hidden:
            grad_hidden = ReLU.backward(decoded_hidden, grad_output)
        grad_input, grad_weight, grad_bias = layer.backward(activation, grad_hidden)
        self.pool.release(saved.activation_id)
        return TrainingResult(
            loss, grad_input, grad_weight, grad_bias, saved.activation_id, self.pool.audit()
        )

    def decode_saved(self, activation_id: str) -> Tensor:
        with self.pool.lease(activation_id) as tensor:
            return tensor.clone_contiguous()

    def fanout_view(
        self,
        base: Tensor,
        view: Tensor | None = None,
        *,
        microbatch: str = "fanout-shared",
        merge_id: str | None = None,
        save_shared_view: bool = True,
    ):
        """Create a :class:`~cadencepool.fanout.FanoutCoordinator` on this pool.

        One forward's shared view can then be handed to multiple successors;
        their real gradients are layout-scattered into the base and merged
        with idempotent delivery and per-position provenance.
        """
        from ..fanout.coordinator import FanoutCoordinator

        return FanoutCoordinator(
            base,
            view,
            pool=self.pool,
            microbatch=microbatch,
            merge_id=merge_id,
            save_shared_view=save_shared_view,
        )

