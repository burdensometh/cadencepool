# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

## Memory accounting

The pool keeps two physical byte ledgers measured from real Python buffers (`sys.getsizeof`, see `cadencepool.reclaim.memory`): a resident ledger for encoded blocks (compressed payloads plus their exact outlier side tables) and saved-tensor manifests, and a transient ledger for the decode buffers of live leases. Blocks shared between activations are stored and charged once, while concurrent leases charge their independent decode buffers separately. `metrics.current_bytes` and `metrics.peak_bytes` are the physical totals (resident + transient); `metrics.logical_current_bytes` and `metrics.logical_peak_bytes` retain the legacy logical payload estimate as a separate statistic that must not be read as the physical peak. The ledgers are transactional: a rolled-back save or an abnormal lease exit returns the current bytes to exactly the value `pool.recount()` recomputes from the live objects.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs four flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

