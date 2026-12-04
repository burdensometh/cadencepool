# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs four flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

## Idempotent backward completion

`ActivationPool.complete(activation_id, training_step, gradients)` publishes a
`BackwardReceipt` exactly once per activation. The idempotency key is the
`(activation_id, training_step)` pair, not the activation id alone:

* If completion fails before the receipt is published (fault points
  `after-gradient-accumulation` / `before-receipt-publish`), nothing is
  released or accumulated and the caller can safely retry the same request.
* Once published, the activation is released and its gradients are added to
  the pool's `GradientLedger` exactly once. A retry — including one that
  arrives after the response was lost — replays the identical receipt and
  does not decode, release, or accumulate again.
* A different `training_step` presenting an already-completed activation is
  rejected with `ReceiptConflict`; this prevents one step's completion from
  masking another step's misuse.
* Committed receipts and ledger totals are written into v2 snapshots. A
  reopened pool still recognizes a submitted completion, even though the
  completed activation's blocks have already been reclaimed.

```python
receipt = pool.complete(saved.activation_id, "train-123", gradients)
# retry after a timeout:
same = pool.complete(saved.activation_id, "train-123", None)  # same receipt
```


