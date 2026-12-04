from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256
from struct import iter_unpack, pack
from typing import Iterable, Sequence

from ..errors import CodecError
from ..tensor import Tensor, TensorLayout
from .block import EncodedBlock, EncodedTensor, Outlier, content_identity


@dataclass(frozen=True, slots=True)
class CodecConfig:
    block_size: int = 32
    codebook_size: int = 8
    outlier_sigma: float = 3.5
    refinement_rounds: int = 8

    def __post_init__(self) -> None:
        if self.block_size < 2:
            raise CodecError("block_size must be at least 2")
        if self.codebook_size < 2 or self.codebook_size > 256:
            raise CodecError("codebook_size must lie in [2, 256]")
        if self.refinement_rounds < 1:
            raise CodecError("refinement_rounds must be positive")


class BlockCodec:
    """Deterministic scalar codebook codec with an exact outlier side table."""

    def __init__(self, config: CodecConfig | None = None) -> None:
        self.config = config or CodecConfig()

    @staticmethod
    def _finite(values: Sequence[float]) -> list[float]:
        return [value for value in values if math.isfinite(value)]

    def _outlier_indices(self, values: Sequence[float]) -> set[int]:
        finite = self._finite(values)
        special = {index for index, value in enumerate(values) if not math.isfinite(value)}
        if len(finite) < 3:
            return special
        mean = sum(finite) / len(finite)
        variance = sum((value - mean) ** 2 for value in finite) / len(finite)
        deviation = math.sqrt(variance)
        if deviation == 0.0:
            return special
        threshold = self.config.outlier_sigma * deviation
        return special | {
            index for index, value in enumerate(values)
            if math.isfinite(value) and abs(value - mean) > threshold
        }

    def _initial_codebook(self, values: Sequence[float]) -> list[float]:
        if not values:
            return [0.0]
        ordered = sorted(values)
        count = min(self.config.codebook_size, len(set(ordered)))
        if count == 1:
            return [ordered[0]]
        return [ordered[round(index * (len(ordered) - 1) / (count - 1))] for index in range(count)]

    @staticmethod
    def _nearest(value: float, codebook: Sequence[float]) -> int:
        return min(range(len(codebook)), key=lambda index: (abs(value - codebook[index]), index))

    def _refine(self, values: Sequence[float]) -> tuple[tuple[float, ...], bytes]:
        codebook = self._initial_codebook(values)
        if not values:
            return (0.0,), b""
        for _ in range(self.config.refinement_rounds):
            groups: list[list[float]] = [[] for _ in codebook]
            for value in values:
                groups[self._nearest(value, codebook)].append(value)
            updated = [sum(group) / len(group) if group else codebook[index] for index, group in enumerate(groups)]
            updated.sort()
            if updated == codebook:
                break
            codebook = updated
        codes = bytes(self._nearest(value, codebook) for value in values)
        return tuple(codebook), codes

    def encode_candidate(self, values: Sequence[float], logical_start: int, layout_id: str) -> EncodedBlock:
        if not values:
            raise CodecError("cannot encode an empty block")
        outlier_indices = self._outlier_indices(values)
        train_values = [value for index, value in enumerate(values) if index not in outlier_indices]
        codebook, compact_codes = self._refine(train_values)
        code_iter = iter(compact_codes)
        codes = bytearray()
        outliers: list[Outlier] = []
        for index, value in enumerate(values):
            if index in outlier_indices:
                codes.append(0)
                outliers.append(Outlier(index, value))
            else:
                codes.append(next(code_iter))
        provisional = EncodedBlock(
            logical_start, len(values), "quantized", codebook, bytes(codes), tuple(outliers), b"", "", "", layout_id
        )
        checksum = provisional.payload_checksum()
        # Content identity covers the canonical payload only: it never includes
        # the logical start or the manifest layout, so identical encoded bytes
        # produced at different positions share one content identity.
        identity = content_identity(checksum)
        return EncodedBlock(
            logical_start, len(values), "quantized", codebook, bytes(codes), tuple(outliers), b"", checksum, identity, layout_id
        )

    def lossless(self, values: Sequence[float], logical_start: int, layout_id: str) -> EncodedBlock:
        raw = b"".join(pack("!d", value) for value in values)
        provisional = EncodedBlock(logical_start, len(values), "lossless", (), b"", (), raw, "", "", layout_id)
        checksum = provisional.payload_checksum()
        identity = content_identity(checksum)
        return EncodedBlock(logical_start, len(values), "lossless", (), b"", (), raw, checksum, identity, layout_id)

    def decode_block(self, block: EncodedBlock) -> list[float]:
        block.verify()
        if block.mode == "lossless":
            return [item[0] for item in iter_unpack("!d", block.raw_payload)]
        if not block.codebook:
            raise CodecError("quantized block has no codebook")
        values = [block.codebook[code] for code in block.codes]
        for outlier in block.outliers:
            values[outlier.index] = outlier.value
        return values

    def decode_slice(self, block: EncodedBlock, start: int, stop: int) -> list[float]:
        if start < 0 or stop < start or stop > block.logical_count:
            raise CodecError("invalid block slice")
        block.verify()
        if block.mode == "lossless":
            begin = start * 8
            end = stop * 8
            return [item[0] for item in iter_unpack("!d", block.raw_payload[begin:end])]
        outlier_map = {item.index: item.value for item in block.outliers}
        return [outlier_map.get(index, block.codebook[block.codes[index]]) for index in range(start, stop)]

    def make_tensor(self, tensor: Tensor, blocks: Sequence[EncodedBlock]) -> EncodedTensor:
        tensor_id = sha256(
            f"{tensor.content_digest()}:{tensor.layout.identity()}".encode("ascii")
        ).hexdigest()
        return EncodedTensor(tensor_id, tensor.name, tensor.layout, tuple(blocks), tensor.numel * 8)

    def decode_tensor(self, encoded: EncodedTensor) -> Tensor:
        values: list[float] = []
        expected = 0
        for block in encoded.blocks:
            if block.logical_start != expected:
                raise CodecError("blocks are missing or out of order")
            if block.layout_id != encoded.layout.identity():
                raise CodecError("block layout identity differs from tensor manifest")
            values.extend(self.decode_block(block))
            expected += block.logical_count
        if expected != encoded.layout.numel:
            raise CodecError("decoded count differs from tensor layout")
        # The logical result keeps the source shape. The original strides remain in the manifest
        # and identity checks, while the materialized lease is deliberately contiguous.
        return Tensor.from_values(values, encoded.layout.shape, f"{encoded.name}.decoded")

    def split_values(self, tensor: Tensor) -> Iterable[tuple[int, list[float]]]:
        values = tensor.values
        for start in range(0, len(values), self.config.block_size):
            yield start, values[start : start + self.config.block_size]

