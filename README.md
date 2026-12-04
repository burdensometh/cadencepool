# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
PYTHONPATH=src python -m cadencepool backfill fixtures/v1/pool.json fixtures/v2/pool.json
```

The demo runs four flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

`cadencepool backfill` upgrades a v1 snapshot to v2 by computing a per-block certificate for every block. It is resumable: progress is checkpointed block by block in a sidecar `*.journal` next to the destination, so an interrupted run continues from verified entries without repeating or skipping blocks. The source file is opened read-only and is never rewritten; the destination is validated through the ordinary `SnapshotCodec.load` entry point (decoded values must match the v1 loader exactly) and published atomically. Blocks that fail their checksum are reported as `corrupted`, blocks of an activation whose reconstruction cannot be decoded as `unprocessed`, and everything else as `migrated`; when any block is corrupt or unprocessed the v2 file is not published. Use `--report PATH` to write the per-block classification and `--journal PATH` to place the journal elsewhere.

