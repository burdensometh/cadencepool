"""Pool-aware coordinator for one forward shared by multiple successors.

The coordinator owns:

* the shared view handed to every successor in a single forward;
* an optional :class:`~cadencepool.reclaim.ActivationPool` in which the view
  activation is saved once (so codec block decisions -- quantized and
  lossless-fallback -- are exercised exactly like the rest of the runtime);
* a :class:`FanoutMerge` ledger that scatters every successor's real
  contribution back to the base physical storage;
* successor handles with optional microbatch/activation linkage, so
  cancelling one successor withdraws only its contribution (and, when
  requested, its own microbatch) while the other contribution and the
  shared activation remain leaseable.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

from ..tensor import Tensor
from .core import DeliveryReceipt, FanoutMerge, MergeResult


@dataclass(slots=True)
class Successor:
    """Handle for one downstream branch consuming the shared view."""

    successor_id: str
    microbatch: str | None = None
    activation_id: str | None = None
    label: str = ""
    cancelled: bool = False
    deliveries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "successor_id": self.successor_id,
            "microbatch": self.microbatch,
            "activation_id": self.activation_id,
            "label": self.label,
            "cancelled": self.cancelled,
            "deliveries": self.deliveries,
        }


def successor_gradient(view: Tensor, layer: Any) -> Tensor:
    """Run a real linear+ReLU+sum successor and return its view gradient.

    This is the same operator chain used by
    :func:`cadencepool.reference.reference_linear_relu_sum`; it is kept here
    as the production-side successor computation so the fan-out path carries
    genuine gradients rather than synthetic vectors.
    """
    from ..training.ops import ReLU, Sum

    hidden = layer.forward(view)
    output = ReLU.forward(hidden)
    grad_output = Sum.backward(output)
    grad_hidden = ReLU.backward(hidden, grad_output)
    grad_input, _grad_weight, _grad_bias = layer.backward(view, grad_hidden)
    return grad_input


def _is_pool_like(value: Any) -> bool:
    return (
        value is not None
        and hasattr(value, "save")
        and hasattr(value, "lease")
        and hasattr(value, "register_fanout")
    )


@dataclass(slots=True)
class SuccessorRun:
    successor: Successor
    gradient: Tensor
    receipt: DeliveryReceipt | None = None


class FanoutCoordinator:
    """Drive the one-forward / many-successors / scatter-merge flow."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        microbatch: str = kwargs.pop("microbatch", "fanout-shared")
        merge_id: str | None = kwargs.pop("merge_id", None)
        save_shared_view: bool = kwargs.pop("save_shared_view", True)
        base: Tensor | None = kwargs.pop("base", None)
        view: Tensor | None = kwargs.pop("view", None)
        pool: Any = kwargs.pop("pool", None)

        # Accept the documented order (base, view, pool) as well as
        # pool-first styles such as FanoutCoordinator(pool, base, view).
        positional_tensors: list[Tensor] = []
        for value in args:
            if _is_pool_like(value):
                if pool is None:
                    pool = value
            elif isinstance(value, Tensor):
                positional_tensors.append(value)
            elif value is None:
                continue
            else:
                raise TypeError(f"unsupported FanoutCoordinator argument: {type(value)!r}")
        if base is None and positional_tensors:
            base = positional_tensors[0]
        if view is None and len(positional_tensors) >= 2:
            view = positional_tensors[-1]
        if view is None:
            if base is None:
                raise TypeError("FanoutCoordinator requires a base tensor and/or shared view")
            # A single base tensor: the canonical shared view is its transpose.
            view = base.transpose(name=f"{base.name}.fanout-view")
        # If arguments arrived as (view, base) with a non-plain second tensor,
        # infer the roles from the explicit layouts.
        if isinstance(base, Tensor) and isinstance(view, Tensor):
            from .scatter import layout_is_plain

            view_plain = layout_is_plain(view.layout, len(view.storage.values))
            base_plain = layout_is_plain(base.layout, len(base.storage.values))
            if view_plain and not base_plain:
                base, view = view, base

        self.base = base
        self.view = view
        self.pool = pool
        self.microbatch = microbatch
        self.shared_saved: Any = None
        if pool is not None and save_shared_view:
            self.shared_saved = pool.save(self.view, microbatch)
        self.merge = FanoutMerge(view=self.view, base=self.base, merge_id=merge_id)
        if pool is not None and hasattr(pool, "register_fanout"):
            pool.register_fanout(self.merge)
        self._successors: dict[str, Successor] = {}

    # ------------------------------------------------------------- resources
    @property
    def shared_activation_id(self) -> str | None:
        return self.shared_saved.activation_id if self.shared_saved is not None else None

    def register_successor(
        self,
        successor_id: str,
        *,
        microbatch: str | None = None,
        activation_id: str | None = None,
        label: str = "",
    ) -> Successor:
        sid = str(successor_id)
        if sid in self._successors:
            return self._successors[sid]
        successor = Successor(
            successor_id=sid,
            microbatch=microbatch or f"{self.microbatch}:{sid}",
            activation_id=activation_id,
            label=label,
        )
        self._successors[sid] = successor
        return successor

    def successor(self, successor_id: str) -> Successor:
        return self._successors[str(successor_id)]

    @property
    def successors(self) -> tuple[Successor, ...]:
        return tuple(self._successors.values())

    @contextmanager
    def decoded_shared_view(self) -> Iterator[Tensor]:
        """Lease the pool-decoded shared view (mixed codec modes included).

        Without a pool (or with saving disabled) the exact original view is
        yielded.  The yielded tensor is contiguous in the view's logical
        order; scatter still uses the original explicit layout.
        """
        if self.shared_saved is None or self.pool is None:
            yield self.view
            return
        with self.pool.lease(self.shared_saved.activation_id) as decoded:
            yield decoded

    def lease_shared_view(self) -> Tensor:
        """Convenience: decode the shared view into an independent tensor."""
        if self.shared_saved is None or self.pool is None:
            return self.view.clone_contiguous(name=f"{self.view.name}.leased")
        with self.pool.lease(self.shared_saved.activation_id) as decoded:
            return decoded.clone_contiguous(name=f"{self.view.name}.leased")

    # ------------------------------------------------------------- delivery
    def deliver(
        self,
        successor_id: str,
        contribution: Tensor | Sequence[float],
        *,
        label: str = "",
    ) -> DeliveryReceipt:
        sid = str(successor_id)
        if sid not in self._successors:
            self.register_successor(sid, label=label)
        receipt = self.merge.deliver(sid, contribution, label=label)
        handle = self._successors[sid]
        handle.deliveries += 1
        return receipt

    def run_successor(
        self,
        successor_id: str,
        layer: Any,
        *,
        view: Tensor | None = None,
        label: str = "",
        deliver: bool = True,
    ) -> SuccessorRun:
        """Compute a real successor gradient on ``view`` and deliver it."""
        sid = str(successor_id)
        self.register_successor(sid, label=label)
        source_view = view if view is not None else self.view
        gradient = successor_gradient(source_view, layer)
        receipt = self.merge.deliver(sid, gradient, label=label) if deliver else None
        self._successors[sid].deliveries += 1 if deliver else 0
        return SuccessorRun(self._successors[sid], gradient, receipt)

    def run_successor_from_pool_view(
        self, successor_id: str, layer: Any, *, label: str = ""
    ) -> SuccessorRun:
        """Lease the codec-decoded shared view, run the successor, deliver."""
        with self.decoded_shared_view() as decoded:
            run = self.run_successor(successor_id, layer, view=decoded, label=label)
        return run

    # ------------------------------------------------------------- lifecycle
    def cancel_successor(
        self,
        successor_id: str,
        *,
        cancel_microbatch: bool = False,
    ) -> bool:
        """Cancel one successor.

        The successor's scattered contribution is withdrawn from the merge.
        When ``cancel_microbatch`` is set and the coordinator owns a pool,
        the successor's private microbatch activations are released too; the
        shared view activation is never released by this call.
        """
        sid = str(successor_id)
        withdrawn = self.merge.cancel(sid)
        handle = self._successors.get(sid)
        if handle is not None:
            handle.cancelled = True
        if cancel_microbatch and self.pool is not None and handle is not None and handle.microbatch:
            self.pool.cancel_microbatch(handle.microbatch)
        return withdrawn

    cancel = cancel_successor

    def merge_result(self) -> MergeResult:
        return self.merge.merge()

    def finish(self) -> MergeResult:
        return self.merge.merge()

    def provenance_at(self, physical_index: int) -> tuple[str, ...]:
        return self.merge.provenance_at(physical_index)

    def provenance(self) -> dict[int, tuple[str, ...]]:
        return self.merge.provenance_map()


# Vocabulary aliases.
FanoutSession = FanoutCoordinator
FanoutRunner = FanoutCoordinator
SuccessorCoordinator = FanoutCoordinator
