# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs four flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

## Shared-view fan-out and scatter merge

One forward can hand the same explicit view to two different successors. Each successor computes a real contribution (a gradient with respect to the view's logical order); `cadencepool.fanout` scatters that contribution through the view layout back into the base tensor's physical storage and accumulates it:

```python
from cadencepool import ActivationPool, BudgetPolicy, BlockCodec, CodecConfig, Tensor
from cadencepool.fanout import FanoutCoordinator

base = Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3))
view = base.transpose()                      # shares base.storage; logical order [0,3,1,4,2,5]
pool = ActivationPool(BlockCodec(CodecConfig(block_size=4, codebook_size=3)),
                      BudgetPolicy(0.10, 0.45, 0.16, preserve_sign=True))

coordinator = FanoutCoordinator(base, view, pool=pool, microbatch="fanout-shared")
with coordinator.decoded_shared_view() as decoded:   # mixed quantized/lossless blocks
    coordinator.run_successor("successor-a", layer_a, view=decoded)
    coordinator.run_successor("successor-b", layer_b, view=decoded)

coordinator.merge.provenance_at(0)          # ("successor-a", "successor-b")
coordinator.cancel_successor("successor-a")  # withdraws only a's scatter
coordinator.merge.provenance_at(0)          # ("successor-b",)
with pool.lease(coordinator.shared_activation_id) as tensor:
    ...                                      # the shared activation is still usable
```

Delivery ledger semantics (`FanoutMerge.deliver`):

* the same successor identity with the same layout/content fingerprint is a deduplicated repeat — the contribution is counted once (`DeliveryReceipt.duplicate=True`);
* the same identity with a different layout identity or gradient content raises `cadencepool.errors.ConflictError` without mutating the ledger;
* `cancel(successor_id)` removes exactly that successor's scattered contribution and provenance; the other contributions and the pool activation stay alive (block refs are content-addressed and reference counted);
* `SnapshotCodec.dump`/`load` persist every registered merge under `"fanouts"`; after reopen, `pool.get_fanout(...)` / `pool.fanout_provenance(merge_id, physical_index)` answer which valid successors source each physical position.

The end-to-end contract — including mixed `quantized` + `lossless-fallback` blocks and comparison against the independent `cadencepool.reference` implementation — is executable:

```bash
PYTHONPATH=src python -m cadencepool fanout /tmp/fanout-pool.json
PYTHONPATH=src python examples/fanout_reference_check.py /tmp/fanout-pool.json
PYTHONPATH=src python -m unittest tests.test_fanout_acceptance -v
```

The `fanout_two_successors` key of `run_demo()` carries the same scenario report. Convenience import paths include `cadencepool.fanout.merge.FanoutMerge`, `cadencepool.merge`, `cadencepool.successor`, `cadencepool.scatter`, `cadencepool.fanout_merge`, and `cadencepool.training.fanout`; `TrainingSession.fanout_view(...)` builds a coordinator bound to a session's pool.
