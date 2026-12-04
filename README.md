# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs four flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

Block storage separates the **content payload** (mode, codebook, codes, the canonical outlier side table, raw bytes, checksum and a content identity derived from those bytes alone) from the **manifest entry** (the tensor layout and the block's `logical_start`). Identical canonical bytes therefore share one payload record across microbatches and across different logical positions, while every manifest keeps its own layout and start and leases decode with that placement. The outlier side table is canonicalised by index order, so shuffled but equivalent tables share one identity and checksum. Payload records are reference counted per manifest entry: releasing one activation drops only its own references, and equal content under incompatible layouts (different layout identities) is stored as separate compatibility-domain records and never borrowed. Snapshot loading still reads version 1 and version 2 documents; legacy v2 content identities that embedded the logical start are accepted and remain fully decodable.

