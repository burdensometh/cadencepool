"""End-to-end fan-out scenario with an independent reference check.

The scenario mirrors the task contract:

1. One forward produces a base tensor and an explicit transpose *view* of its
   shared storage.
2. The view is saved once in an :class:`ActivationPool` whose per-block budget
   decisions yield both ``quantized`` and ``lossless-fallback`` blocks.
3. Two different successors run real linear+ReLU+sum backwards on the
   pool-decoded view and deliver their gradients to a :class:`FanoutCoordinator`.
4. Duplicate delivery is deduplicated; same-id/different-content conflicts
   raise; cancelling one successor leaves the other contribution and the
   shared activation usable.
5. A snapshot is dumped and reopened; per-physical-position provenance is
   queried on the restored pool.
6. The merged physical vector is compared with an independently implemented
   reference (``cadencepool.reference`` plus a manual layout scatter).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..budget import BudgetPolicy
from ..codec import BlockCodec, CodecConfig
from ..errors import ConflictError
from ..reclaim import ActivationPool, SnapshotCodec
from ..reference import compare_values, reference_linear_relu_sum
from ..tensor import Tensor
from ..training import Linear
from .coordinator import FanoutCoordinator
from .scatter import logical_physical_indices


def build_fanout_base() -> Tensor:
    return Tensor.from_values(
        [0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3), "fanout-base"
    )


def build_successor_layers() -> dict[str, Linear]:
    # The shared transpose view has shape (3, 2), so each successor maps
    # 2 features to 2 outputs.
    return {
        "successor-a": Linear(
            Tensor.from_values([0.7, -0.2, 0.4, 0.3], (2, 2), "weight-a"),
            Tensor.from_values([0.05, -0.15], (2,), "bias-a"),
        ),
        "successor-b": Linear(
            Tensor.from_values([0.2, 0.6, -0.4, 0.1], (2, 2), "weight-b"),
            Tensor.from_values([0.10, -0.05], (2,), "bias-b"),
        ),
    }


def independent_scatter_reference(
    view: Tensor, layers: dict[str, Linear], source: Tensor | None = None
) -> tuple[list[float], dict[str, list[float]]]:
    """Straight-line independent reference: per-successor analytic gradient
    through ``reference_linear_relu_sum``, scattered by the view layout."""
    scatter_layout = view.layout
    indices = logical_physical_indices(scatter_layout)
    size = len(source.storage.values) if source is not None else len(view.storage.values)
    merged = [0.0] * size
    per_successor: dict[str, list[float]] = {}
    for sid, layer in layers.items():
        reference_source = source if source is not None else view
        result = reference_linear_relu_sum(reference_source, layer)
        grad_values = result.grad_input.values
        physical = [0.0] * size
        for value, index in zip(grad_values, indices):
            merged[index] += value
            physical[index] += value
        per_successor[sid] = physical
    return merged, per_successor


def run_fanout_scenario(path: str | Path | None = None) -> dict[str, Any]:
    base = build_fanout_base()
    view = base.transpose(0, 1, "fanout-base.transpose")

    codec = BlockCodec(CodecConfig(block_size=4, codebook_size=3, outlier_sigma=2.0))
    policy = BudgetPolicy(0.10, 0.45, 0.16, preserve_sign=True)
    pool = ActivationPool(codec, policy)

    coordinator = FanoutCoordinator(base, view, pool=pool, microbatch="fanout-shared")
    layers = build_successor_layers()

    # The pool save is the "one forward hands the view to the runtime" step;
    # inspect the mixed block decisions (quantized + fidelity fallback).
    saved = coordinator.shared_saved
    block_modes = [item.block.mode for item in saved.decisions]
    block_reasons = [list(item.reasons) for item in saved.decisions]

    # Lease the decoded (possibly mixed-mode reconstructed) view once and run
    # both real successors against that same decoded view.
    gradients: dict[str, Tensor] = {}
    with coordinator.decoded_shared_view() as decoded_view:
        decoded_values = list(decoded_view.values)
        for sid, layer in layers.items():
            run = coordinator.run_successor(sid, layer, view=decoded_view)
            gradients[sid] = run.gradient

    merged_before_cancel = list(coordinator.merge.accumulator)
    provenance_before = coordinator.merge.physical_sources()
    active_before_cancel = list(coordinator.merge.active_successor_ids)
    scattered_heads_before = {
        sid: list(coordinator.merge.scattered_contribution(sid)[:4]) for sid in layers
    }

    # Independent reference computed from the SAME decoded values the
    # successors saw (isolates scatter/merge correctness from codec error).
    decoded_reference_tensor = Tensor.from_values(decoded_values, view.layout.shape, "decoded-ref")
    ref_on_decoded, ref_per_successor = independent_scatter_reference(
        view, layers, source=decoded_reference_tensor
    )
    check_decoded = compare_values(merged_before_cancel, ref_on_decoded)

    # Independent reference computed from the EXACT original view: this is
    # the end-to-end fidelity check under mixed quantization/fallback modes.
    ref_on_original, _ = independent_scatter_reference(view, layers)
    check_original = compare_values(merged_before_cancel, ref_on_original)

    # Clause: a single successor's repeated delivery counts once.
    duplicate_receipt = coordinator.deliver("successor-a", gradients["successor-a"])
    merged_after_duplicate = list(coordinator.merge.accumulator)
    duplicate_unchanged = merged_after_duplicate == merged_before_cancel

    # Clause: same identity with changed gradient content conflicts.
    conflict_record: dict[str, Any] = {"raised": False}
    try:
        changed = Tensor.from_values(
            [value + 0.37 for value in gradients["successor-a"].values],
            gradients["successor-a"].layout.shape,
            "changed-gradient",
        )
        coordinator.deliver("successor-a", changed)
    except ConflictError as exc:
        conflict_record = {"raised": True, "error_type": type(exc).__name__, "message": str(exc)}

    # Clause: snapshot close + reopen -> provenance query per physical position.
    directory: Path | None = None
    snapshot_path = Path(path) if path is not None else None
    if snapshot_path is None:
        directory = Path(tempfile.mkdtemp(prefix="cadencepool-fanout-"))
        snapshot_path = directory / "fanout-pool.json"
    else:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    SnapshotCodec.dump(pool, snapshot_path)
    reopened = SnapshotCodec.load(snapshot_path)
    restored_merge = reopened.get_fanout(coordinator.merge.merge_id)
    restored_provenance = restored_merge.physical_sources()
    reopen_matches = restored_provenance == provenance_before
    reopened_lease_ok = True
    reopened_decoded_head: list[float] = []
    try:
        with reopened.lease(coordinator.shared_activation_id) as reopened_view:
            reopened_decoded_head = reopened_view.values[:4]
    except Exception as exc:  # pragma: no cover - reported if broken
        reopened_lease_ok = False
        reopened_decoded_head = [f"lease-error:{exc}"]  # type: ignore[list-item]

    # Clause: cancel one successor; the other contribution and the shared
    # activation remain available.
    cancelled = coordinator.cancel_successor("successor-a")
    merged_after_cancel = list(coordinator.merge.accumulator)
    expected_only_b = coordinator.merge.scattered_contribution("successor-b")
    cancel_matches_b = merged_after_cancel == list(expected_only_b)
    shared_lease_after_cancel: list[float] = []
    lease_after_cancel_ok = True
    try:
        with pool.lease(coordinator.shared_activation_id) as still_alive:
            shared_lease_after_cancel = still_alive.values
    except Exception as exc:  # pragma: no cover
        lease_after_cancel_ok = False
        shared_lease_after_cancel = [f"lease-error:{exc}"]  # type: ignore[list-item]

    audit = pool.audit()

    return {
        "contract": "one-view-two-successors fan-out scatter merge",
        "shared_view": {
            "base_shape": list(base.layout.shape),
            "view_shape": list(view.layout.shape),
            "view_strides": list(view.layout.strides),
            "logical_to_physical": logical_physical_indices(view.layout),
            "view_values": list(view.values),
        },
        "codec_modes": {
            "block_modes": block_modes,
            "block_reasons": block_reasons,
            "quantized_blocks": block_modes.count("quantized"),
            "lossless_blocks": block_modes.count("lossless"),
        },
        "successors": {
            sid: {
                "gradient_shape": list(gradient.layout.shape),
                "gradient_head": list(gradient.values[:4]),
                "scattered_physical_head": scattered_heads_before[sid],
            }
            for sid, gradient in gradients.items()
        },
        "merge_before_cancel": {
            "physical_values": merged_before_cancel,
            "provenance": provenance_before,
            "active_successors": active_before_cancel,
        },
        "duplicate_delivery": {
            "receipt": duplicate_receipt.to_dict(),
            "duplicate_flag": duplicate_receipt.duplicate,
            "merged_unchanged": duplicate_unchanged,
        },
        "identity_conflict": conflict_record,
        "snapshot_reopen": {
            "path": str(snapshot_path),
            "restored_merge_id": getattr(restored_merge, "merge_id", None),
            "provenance": restored_provenance,
            "provenance_matches_before_close": reopen_matches,
            "shared_activation_lease_ok": reopened_lease_ok,
            "reopened_decoded_head": reopened_decoded_head,
            "snapshot_version": 2,
        },
        "cancel_one_successor": {
            "cancelled_id": "successor-a",
            "cancelled": cancelled,
            "merged_physical_after_cancel": merged_after_cancel,
            "matches_remaining_successor_b": cancel_matches_b,
            "remaining_provenance": coordinator.merge.physical_sources(),
            "shared_activation_lease_after_cancel_ok": lease_after_cancel_ok,
            "shared_decoded_values_head": shared_lease_after_cancel[:4],
        },
        "independent_reference": {
            "vs_reference_on_decoded_view": check_decoded.to_dict(),
            "vs_reference_on_original_view": check_original.to_dict(),
            "note": "decoded comparison isolates scatter/merge; original comparison includes mixed codec error",
        },
        "pool_audit": audit,
    }


def run_fanout_demo() -> dict[str, Any]:
    """JSON-safe report for ``cadencepool fanout`` and the demo suite."""
    return run_fanout_scenario()
