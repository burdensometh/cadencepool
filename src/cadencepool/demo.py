from __future__ import annotations

import json
from math import sin
from tempfile import TemporaryDirectory
from pathlib import Path

from .budget import BudgetPolicy
from .codec import BlockCodec, CodecConfig
from .reclaim import ActivationPool, SnapshotCodec
from .reference import compare_gradients, reference_linear_relu_sum
from .tensor import Tensor
from .training import Linear, TrainingSession


def build_layer() -> Linear:
    return Linear(
        Tensor.from_values([0.7, -0.2, 0.4, 0.3, 0.8, -0.5], (2, 3), "weight"),
        Tensor.from_values([0.05, -0.15], (2,), "bias"),
    )


def run_demo() -> dict[str, object]:
    codec = BlockCodec(CodecConfig(block_size=4, codebook_size=3, outlier_sigma=2.0))
    pool = ActivationPool(codec, BudgetPolicy(0.10, 0.45, 0.16, preserve_sign=True))
    ordinary = Tensor.from_values([sin(index / 3) for index in range(12)], (3, 4), "ordinary")
    ordinary_saved = pool.save(ordinary, "compress")
    with pool.lease(ordinary_saved.activation_id) as decoded:
        ordinary_values = decoded.values

    fallback_pool = ActivationPool(codec, BudgetPolicy(0.0, 0.0, 0.0, preserve_sign=True))
    mixed = Tensor.from_values([0.0, 0.0, 0.0, 8.0, 0.0, 0.1, 0.2, 0.3], (2, 4), "mixed")
    mixed_saved = fallback_pool.save(mixed, "fallback")

    base = Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3), "base")
    shared_view = base.transpose(0, 1, "base.transpose")
    view_saved = pool.save(shared_view, "view")
    with pool.lease(view_saved.activation_id) as decoded_view:
        view_values = decoded_view.values

    alias_pool = ActivationPool(codec, BudgetPolicy(0.0, 0.0, 0.0, preserve_sign=True))
    alias_base = Tensor.from_values([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), "alias-base")
    alias_view = alias_base.transpose(0, 1, "alias-view")
    snapshot_saved = alias_pool.save(alias_view, "alias-snapshot")
    copy_on_write_saved = alias_pool.save(alias_view, "alias-cow", copy_on_write=True)
    # A write through the base touches a physical position the transposed view also
    # addresses; copy-on-write freezes exactly that window before it changes.
    alias_base.write((0, 1), 200.0)
    with alias_pool.lease(snapshot_saved.activation_id) as decoded_snapshot:
        alias_snapshot_values = decoded_snapshot.values
    with alias_pool.lease(copy_on_write_saved.activation_id) as decoded_cow:
        alias_cow_values = decoded_cow.values
    alias_report = {
        "saved_semantics": [snapshot_saved.semantics.value, copy_on_write_saved.semantics.value],
        "source_after_write": alias_base.values,
        "copied_physical_indices": list(copy_on_write_saved.copied_indices),
        "copied_windows": [list(window) for window in copy_on_write_saved.copied_windows],
        "copy_on_write_frozen_bytes": alias_pool.metrics.copy_on_write_bytes,
        "snapshot_matches_copy_on_write": alias_snapshot_values == alias_cow_values,
        "snapshot_values": alias_snapshot_values,
        "copy_on_write_values": alias_cow_values,
    }

    session_pool = ActivationPool(codec, BudgetPolicy(0.06, 0.4, 0.12, preserve_sign=True))
    session = TrainingSession(session_pool)
    layer = build_layer()
    reference = reference_linear_relu_sum(base, layer)
    result = session.linear_relu_sum(base, layer, "train-0")
    gradient_difference = compare_gradients(reference.grad_weight, result.grad_weight)

    multi = ActivationPool(codec, BudgetPolicy(0.08, 0.5, 0.15))
    saved_ids = []
    for batch in range(4):
        tensor = Tensor.from_values([sin(batch + index / 7) for index in range(32)], (4, 8), f"batch-{batch}")
        saved_ids.append(multi.save(tensor, f"micro-{batch}").activation_id)
    peak = multi.metrics.peak_bytes
    for activation_id in saved_ids:
        with multi.lease(activation_id):
            pass
        multi.release(activation_id)

    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "pool.json"
        SnapshotCodec.dump(pool, snapshot)
        restored = SnapshotCodec.load(snapshot)
        restored_count = len(restored.active_activation_ids())

    report = {
        "compress_run": {
            "input_values": ordinary.numel,
            "stored_bytes": ordinary_saved.encoded.physical_bytes,
            "original_bytes": ordinary_saved.encoded.original_bytes,
            "decoded_head": ordinary_values[:4],
        },
        "budget_fallback": {
            "block_modes": [item.block.mode for item in mixed_saved.decisions],
            "reasons": [list(item.reasons) for item in mixed_saved.decisions],
        },
        "shared_view_backward": {
            "layout": shared_view.layout.to_dict(),
            "decoded_values": view_values,
            "gradient_difference": gradient_difference.to_dict(),
        },
        "alias_write_semantics": alias_report,
        "microbatch_audit": {
            "peak_physical_bytes": peak,
            "bytes_after_release": multi.metrics.current_bytes,
            "decode_count": multi.metrics.decode_count,
        },
        "snapshot": {"restored_activations": restored_count},
    }
    return report


def print_demo() -> None:
    print(json.dumps(run_demo(), indent=2, sort_keys=True, allow_nan=True))

