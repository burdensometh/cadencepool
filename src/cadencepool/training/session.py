from __future__ import annotations

from dataclasses import dataclass

from ..reclaim import ActivationPool, BackwardReceipt, Gradients, SavedActivation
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
    training_step: str = ""
    replayed: bool = False

    @property
    def gradients(self) -> Gradients:
        return Gradients(self.grad_input, self.grad_weight, self.grad_bias)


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
        training_step: str | None = None,
        activation_id: str | None = None,
    ) -> TrainingResult:
        """Run one forward/backward step and publish an idempotent receipt.

        ``training_step`` is the idempotency key.  If it is omitted a fresh
        step name is minted from this saved activation, so the first call
        completes normally; re-invoking with the same explicit step name after
        a timeout replays the committed receipt instead of releasing or
        accumulating twice.

        Supplying ``activation_id`` (and the same ``training_step``) lets a
        caller resume a previously saved activation after a timeout: if its
        receipt is already committed, this returns the replay without running
        the forward pass again.
        """
        if activation_id is not None:
            step = self._resolved_step(activation_id, training_step)
            existing = self.pool.receipt(activation_id)
            if existing is not None:
                # Replay only when the retry names the same training step; a
                # different step is a misuse and the pool rejects it.
                self.pool.complete(activation_id, step, None, microbatch=microbatch)
                return self.replay(existing, self.pool.audit())
            # A retry that never reached publication resumes the same saved
            # activation instead of saving (and leaking) a second one.
            hidden = layer.forward(activation)
            saved_id = activation_id
        else:
            hidden = layer.forward(activation)
            saved_id = self.save_for_backward(hidden, microbatch).activation_id
            step = self._resolved_step(saved_id, training_step)
        output = ReLU.forward(hidden)
        loss = Sum.forward(output)
        grad_output = Sum.backward(output)
        with self.pool.lease(saved_id) as decoded_hidden:
            grad_hidden = ReLU.backward(decoded_hidden, grad_output)
        grad_input, grad_weight, grad_bias = layer.backward(activation, grad_hidden)
        # The pool performs the release and gradient accumulation itself as
        # part of the exactly-once publication.  There is deliberately no
        # separate ``pool.release`` here: a retry must not release twice.
        receipt = self.pool.complete(
            saved_id,
            step,
            Gradients(grad_input, grad_weight, grad_bias),
            microbatch=microbatch,
            loss=loss,
        )
        return TrainingResult(
            loss,
            receipt.grad_input,
            receipt.grad_weight,
            receipt.grad_bias,
            saved_id,
            self.pool.audit(),
            training_step=receipt.training_step,
            replayed=False,
        )

    @staticmethod
    def _resolved_step(activation_id: str, training_step: str | None) -> str:
        return f"step-{activation_id}" if training_step is None else str(training_step)

    @staticmethod
    def replay(receipt: BackwardReceipt, pool_audit: dict[str, object] | None = None) -> TrainingResult:
        """Materialize a :class:`TrainingResult` from a committed receipt."""
        return TrainingResult(
            receipt.loss if receipt.loss is not None else 0.0,
            receipt.grad_input,
            receipt.grad_weight,
            receipt.grad_bias,
            receipt.activation_id,
            pool_audit or {},
            training_step=receipt.training_step,
            replayed=True,
        )

    def decode_saved(self, activation_id: str) -> Tensor:
        with self.pool.lease(activation_id) as tensor:
            return tensor.clone_contiguous()

