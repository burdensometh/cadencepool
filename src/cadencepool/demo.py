from __future__ import annotations

import json
from math import sin
from tempfile import TemporaryDirectory
from pathlib import Path

from .budget import BudgetPolicy
from .codec import BlockCodec, CodecConfig
from .contracts import ContractVerdict, ReLUSignContract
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

    # Operator error contract: the loose numeric budget accepts the quantized
    # block, but the ReLU sign contract rejects its cross-zero element and the
    # block falls back to the lossless encoding with the reason recorded.
    sign_codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
    sign_policy = BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)
    cross_zero = Tensor.from_values(
        [-0.02, 0.02, 0.02, 0.02, 0.02, 1.0, 1.0, 1.0], (2, 4), "cross-zero"
    )
    uncontracted = ActivationPool(sign_codec, sign_policy).save(cross_zero, "plain")
    contracted_pool = ActivationPool(sign_codec, sign_policy)
    contracted = contracted_pool.save(cross_zero, "gated", [ReLUSignContract()])
    outcome = contracted.decisions[0].contract_outcomes[0]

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
        "microbatch_audit": {
            "peak_physical_bytes": peak,
            "bytes_after_release": multi.metrics.current_bytes,
            "decode_count": multi.metrics.decode_count,
        },
        "operator_contract": {
            "budget_only_decision": uncontracted.decisions[0].decision.value,
            "contract_verdict": outcome.verdict.value,
            "contract_reasons": list(outcome.reasons),
            "fallback_decision": contracted.decisions[0].decision.value,
            "fallback_block_modes": [item.block.mode for item in contracted.decisions],
        },
        "snapshot": {"restored_activations": restored_count},
    }
    return report


def print_demo() -> None:
    print(json.dumps(run_demo(), indent=2, sort_keys=True, allow_nan=True))

