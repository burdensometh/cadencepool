# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

Activations that can be replayed from a retained same-step input and operator parameters may be evicted per training step: `pool.save(tensor, microbatch, recipe=...)` registers a recompute recipe, and `pool.evict(...)` / `pool.evict_microbatch(...)` drop the stored blocks only after a verification recompute succeeds. Backward restores through the normal `pool.lease(...)`: the pool replays the recipe on the retained source, checks the result against the digest anchored when the recipe was registered, and hands out only verified results — concurrent leases of the same activation share a single verified recompute. Activations without a recipe (previous operators' non-replayable results) stay retained, and a retained source is pinned for as long as an evicted activation depends on it. A failed or cancelled recompute consumes nothing: the saved reference and the dependency pins remain intact for a retry.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs five flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, a multi-microbatch memory/error audit, and per-step eviction with verified recompute. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

