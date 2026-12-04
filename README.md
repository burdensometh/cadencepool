# CadencePool

CadencePool is a small training-activation runtime. It stores real floating-point activations as independently budgeted blocks, falls back to lossless bytes for blocks that cannot meet their error contract, and decodes only when backward execution asks for a saved tensor. Tensor layouts and shared views are explicit, so a transpose does not silently become a different contiguous tensor.

The implementation uses only Python's standard library. It is intentionally CPU-oriented: the useful outputs are reconstructed values, physical byte counts, block decisions, lease state, and gradient comparisons rather than simulated device counters.

```bash
PYTHONPATH=src python -m cadencepool demo
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/make_v1_fixture.py fixtures/v1/pool.json
```

The demo runs five flows: ordinary compression, per-block fidelity fallback, backward through a shared transpose view, a multi-microbatch memory/error audit, and an operator error contract that forces a lossless block when quantization would move an element across zero. Snapshots are JSON for inspection; block payloads are encoded binary bytes with checksums. A v1 writer remains available solely to produce representative old material, while the normal writer emits v3 (v1 and v2 snapshots remain readable).

## Operator error contracts

A numeric budget bounds how far a decoded block may drift from the original values, but some backward operators need a structural guarantee instead. ReLU gates each gradient on the *sign* of its saved input, so a quantized block can pass every numeric budget while flipping an element across zero and silently turning a gradient on or off.

`save()` accepts an optional sequence of `OperatorContract` objects (for example `ReLUSignContract`). Each block is evaluated against the budget **and** every declared contract:

- **accept** — the quantized block is stored when the budget and all contracts accept it;
- **fidelity fallback** — the block is stored lossless when the budget or any contract rejects the quantized candidate;
- the per-block `BudgetResult` records each contract's verdict (`accepted`/`rejected`) and machine-readable reasons, including the `relu-sign:cross-zero:<n>` reason.

When the same content-addressed block is saved again for a different successor operator, the pool **unions** the contract names on its block record: a later save can add requirements but can never remove or overwrite an earlier consumer's requirements, and a block must satisfy every contract ever declared for it. Entry points that declare no contract keep the existing budget-only behaviour unchanged. Contracts and their per-block outcomes are persisted in the v3 snapshot and restored on load.

