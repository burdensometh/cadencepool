"""Real Python buffer accounting for pool-resident and lease-transient objects.

The pool keeps two physical byte ledgers:

* a resident ledger for encoded blocks (compressed payloads plus their exact
  outlier side tables) and saved-tensor manifests, and
* a transient ledger for the decoded tensors materialized by live leases.

Every function here is a deterministic pure function of the object it
measures, so the incremental ledger can always be checked against a fresh
recount (see ``ActivationPool.recount``). The measure is structural: each
object is charged its own ``sys.getsizeof`` footprint plus the objects it
owns — floats inside codebooks and value buffers, outlier records and their
values, and identity strings. Ints are not charged (small-int cache). Objects
shared with structures outside the ledger (for example a source tensor's
layout or name) are charged per owning structure.

Blocks shared between activations live once in the pool's block store and are
charged once; the manifest measure therefore excludes the block objects
themselves and charges only the manifest structure around them.
"""

from __future__ import annotations

import sys

from ..codec import EncodedBlock, EncodedTensor
from ..codec.block import Outlier
from ..tensor import Tensor, TensorLayout


def layout_buffer_bytes(layout: TensorLayout) -> int:
    """Real buffer footprint of a tensor layout (object plus shape/strides)."""
    return sys.getsizeof(layout) + sys.getsizeof(layout.shape) + sys.getsizeof(layout.strides)


def outlier_table_bytes(outliers: tuple[Outlier, ...]) -> int:
    """Real buffer footprint of a block's exact outlier side table."""
    total = sys.getsizeof(outliers)
    for item in outliers:
        total += sys.getsizeof(item) + sys.getsizeof(item.value)
    return total


def block_buffer_bytes(block: EncodedBlock) -> int:
    """Real buffer footprint of one resident encoded block.

    Covers the block object, the compressed ``codes`` and lossless
    ``raw_payload`` byte buffers, the codebook tuple and its centroids, the
    outlier side table, and the identity strings.
    """
    total = sys.getsizeof(block)
    total += sys.getsizeof(block.codes)
    total += sys.getsizeof(block.raw_payload)
    total += sys.getsizeof(block.codebook)
    for centroid in block.codebook:
        total += sys.getsizeof(centroid)
    total += outlier_table_bytes(block.outliers)
    total += sys.getsizeof(block.mode)
    total += sys.getsizeof(block.checksum)
    total += sys.getsizeof(block.content_id)
    total += sys.getsizeof(block.layout_id)
    return total


def manifest_buffer_bytes(encoded: EncodedTensor) -> int:
    """Real buffer footprint of a saved tensor manifest.

    The manifest's block tuple is charged, but the block objects themselves
    are not: shared blocks live in the pool's block store and are charged
    there exactly once.
    """
    total = sys.getsizeof(encoded)
    total += sys.getsizeof(encoded.blocks)
    total += layout_buffer_bytes(encoded.layout)
    total += sys.getsizeof(encoded.tensor_id)
    total += sys.getsizeof(encoded.name)
    return total


def lease_buffer_bytes(tensor: Tensor) -> int:
    """Real buffer footprint of a decoded lease tensor.

    Each lease decodes its own tensor, so concurrent leases charge their
    independent decode buffers separately. Covers the tensor, storage and
    layout objects plus the materialized value list and its floats.
    """
    values = tensor.storage.values
    total = sys.getsizeof(tensor) + sys.getsizeof(tensor.storage)
    total += layout_buffer_bytes(tensor.layout)
    total += sys.getsizeof(values)
    for value in values:
        total += sys.getsizeof(value)
    return total
