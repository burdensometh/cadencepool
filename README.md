# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs four flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

## Logical slice leases

A backward lease can request a logical slice instead of the whole saved tensor. The slice is resolved against the saved layout's logical order (the same row-major sequence the blocks partition), so slicing a transposed or reversed view still returns values in that view's correct order. Only blocks intersecting the slice are pinned and decoded with `BlockCodec.decode_slice`; untouched blocks gain no lease reference, no decode count, and no temporary decoded memory. The yielded `SliceLease` is itself a contiguous `Tensor` of the sliced shape and carries the accounting (`touched_bytes` is the actual logical float bytes of the slice; `decode_count`/`block_ids` name the decoded blocks; `decoded_block_bytes` is their physical footprint).

```python
from cadencepool import ActivationPool, BudgetPolicy, BlockCodec, CodecConfig, LogicalSlice, Tensor

pool = ActivationPool(BlockCodec(CodecConfig(block_size=4)), BudgetPolicy(0.0, 0.0, 0.0, True))
saved = pool.save(Tensor.from_values([i / 7 for i in range(32)], (4, 8)), "mb0")

# Flat logical range over the block-partitioned logical sequence.
with pool.lease_slice(saved.activation_id, slice(6, 20)) as lease:
    lease.values            # reconstructed values for logical ordinals [6, 20)
    lease.touched_bytes     # 14 * 8: actual logical bytes reached
    lease.decode_count      # number of intersecting blocks actually decoded
    lease.block_ids         # content ids of those blocks

# NumPy-style per-axis specs over the tensor's logical axes (tuple form).
with pool.lease_slice(saved.activation_id, (slice(1, 3), slice(2, 6))) as lease:
    lease.layout.shape      # (2, 4), values in slice order

# The ordinary whole-tensor lease is unchanged: it yields a plain Tensor and
# increments PoolMetrics.decode_count once per lease.
with pool.lease(saved.activation_id) as full:
    full.values
```

While a slice lease is open, its pinned blocks stay alive even if `pool.release(activation_id)` drops the activation's saved references; non-intersecting blocks of the released activation are reclaimed immediately, and the pinned blocks are reclaimed when the slice lease exits. Releasing a saved activation before leasing, or leasing an unknown id, raises the same `LeaseError`/`PoolStateError` as the whole-tensor path.

