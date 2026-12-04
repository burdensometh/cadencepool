# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs five flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, save-time versus copy-on-write alias semantics, and a multi-microbatch memory/error audit. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v2.

## Saved-activation alias semantics

`ActivationPool.save` decides when a saved activation is detached from the storage it
was read from:

- **snapshot (default)** — `pool.save(tensor)` encodes the logical values immediately.
  Any later write, through any aliasing view, is invisible to backward. This is the
  legacy behaviour and is unchanged by the new option.
- **copy-on-write** — `pool.save(tensor, copy_on_write=True)` or
  `pool.save(tensor, semantics="copy-on-write")` keeps an alias until the first write.
  The storage reports the *physical* positions a write will touch; the pool freezes
  only those positions that intersect the saved layout's physical domain, before the
  value changes. Later writes to frozen positions are ignored, writes outside the
  frozen window are not copied, and the frozen bytes are charged to `current_bytes`
  and `peak_bytes`. A pool can set a default with `ActivationPool(..., save_semantics="cow")`.

Either way, a subsequent write never becomes visible to backward unless the caller
explicitly saves again, and repeated writes to an already-frozen position do not
double-charge. Because base tensors and transpose/reverse/strided views share one
`Storage`, a write through any of them is resolved by physical overlap, not by logical
layout. When several copy-on-write saves alias the same storage, one grouped listener
vets the whole write before freezing anything: if the byte limit rejects the copy, the
source storage is left untouched.

`SavedActivation.semantics`, `.copied_bytes`, `.copied_indices`, `.copied_windows` and
the pool's `frozen_bytes`/`copy_on_write_bytes` metrics expose what was actually copied.
Snapshot v2 records the semantics per activation; loading restores every activation as a
plain snapshot over its encoded blocks.

