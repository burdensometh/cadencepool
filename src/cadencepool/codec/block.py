from __future__ import annotations

import base64
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Iterable, Sequence

from ..errors import IntegrityError
from ..tensor import TensorLayout


def canonical_outliers(outliers: Iterable["Outlier"]) -> tuple["Outlier", ...]:
    """Return the outlier side table in its canonical (index) order.

    The side table is a set of ``(index, value)`` pairs: its wire order has
    no semantic meaning.  Canonicalising here makes every equivalent ordering
    hash and share as the same content.
    """
    return tuple(sorted(outliers, key=lambda item: item.index))


def compute_payload_checksum(
    *,
    mode: str,
    codebook: Sequence[float],
    codes: bytes,
    raw_payload: bytes,
    outliers: Iterable["Outlier"],
) -> str:
    """Canonical SHA-256 over the encoded *content* only.

    The preimage deliberately contains neither ``logical_start`` nor
    ``layout_id``: a payload is the same bytes wherever a manifest places it.
    Outlier pairs are serialised in canonical index order so shuffled side
    tables produce the same digest.  The field encoding is unchanged from the
    v1/v2 writer, so legacy snapshots keep verifying.
    """
    digest = sha256()
    digest.update(mode.encode("ascii"))
    digest.update(codes)
    digest.update(raw_payload)
    for value in codebook or ():
        digest.update(repr(value).encode("ascii"))
    for outlier in canonical_outliers(outliers):
        digest.update(f"{outlier.index}:{outlier.value!r}".encode("ascii"))
    return digest.hexdigest()


def content_identity(checksum: str) -> str:
    """Derive the content identity from the canonical payload checksum alone.

    Logical position (``logical_start``) and the owning layout are excluded by
    construction; layout compatibility is enforced separately by the pool's
    record key.
    """
    return sha256(f"cadencepool-block-content-v1:{checksum}".encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class Outlier:
    index: int
    value: float

    def to_dict(self) -> dict[str, object]:
        return {"index": self.index, "value": self.value}


@dataclass(frozen=True, slots=True)
class BlockPayload:
    """The position-free content of one encoded block.

    This is the shareable unit: identical canonical bytes have one
    ``content_id`` regardless of the logical start or layout a manifest uses.
    """

    mode: str
    logical_count: int
    codebook: tuple[float, ...]
    codes: bytes
    outliers: tuple[Outlier, ...]
    raw_payload: bytes
    checksum: str
    content_id: str

    @classmethod
    def from_block(cls, block: "EncodedBlock") -> "BlockPayload":
        return cls(
            mode=block.mode,
            logical_count=block.logical_count,
            codebook=block.codebook,
            codes=block.codes,
            outliers=block.outliers,
            raw_payload=block.raw_payload,
            checksum=block.checksum,
            content_id=block.content_id,
        )

    @property
    def physical_bytes(self) -> int:
        metadata = 48 + len(self.codebook) * 8 + len(self.outliers) * 12
        return metadata + len(self.codes) + len(self.raw_payload)

    def as_block(self, logical_start: int, layout_id: str) -> "EncodedBlock":
        """Attach a manifest placement (start + layout) to this payload."""
        return EncodedBlock(
            logical_start=logical_start,
            logical_count=self.logical_count,
            mode=self.mode,
            codebook=self.codebook,
            codes=self.codes,
            outliers=self.outliers,
            raw_payload=self.raw_payload,
            checksum=self.checksum,
            content_id=self.content_id,
            layout_id=layout_id,
        )


@dataclass(frozen=True, slots=True)
class EncodedBlock:
    """A manifest entry: payload content plus its placement in one tensor.

    The field order is part of the public construction contract (tests build
    broken blocks positionally), so placement fields stay first.
    """

    logical_start: int
    logical_count: int
    mode: str
    codebook: tuple[float, ...]
    codes: bytes
    outliers: tuple[Outlier, ...]
    raw_payload: bytes
    checksum: str
    content_id: str
    layout_id: str

    def __post_init__(self) -> None:
        # Normalise the side table order for every construction path, including
        # JSON import and direct (possibly shuffled) construction.
        canonical = canonical_outliers(self.outliers)
        if canonical != self.outliers:
            object.__setattr__(self, "outliers", canonical)

    @property
    def payload(self) -> BlockPayload:
        return BlockPayload.from_block(self)

    @property
    def physical_bytes(self) -> int:
        return self.payload.physical_bytes

    def payload_checksum(self) -> str:
        return compute_payload_checksum(
            mode=self.mode,
            codebook=self.codebook,
            codes=self.codes,
            raw_payload=self.raw_payload,
            outliers=self.outliers,
        )

    def verify(self) -> None:
        if self.payload_checksum() != self.checksum:
            raise IntegrityError(f"block {self.content_id} checksum mismatch")
        if self.mode not in {"quantized", "lossless"}:
            raise IntegrityError(f"unsupported block mode {self.mode}")
        if self.mode == "quantized" and len(self.codes) != self.logical_count:
            raise IntegrityError("quantized code count differs from logical count")
        if self.mode == "lossless" and len(self.raw_payload) != self.logical_count * 8:
            raise IntegrityError("lossless payload has the wrong byte count")
        seen: set[int] = set()
        for outlier in self.outliers:
            if outlier.index < 0 or outlier.index >= self.logical_count:
                raise IntegrityError("outlier index lies outside block")
            if outlier.index in seen:
                raise IntegrityError("duplicate outlier index")
            seen.add(outlier.index)

    def to_dict(self) -> dict[str, object]:
        return {
            "logical_start": self.logical_start,
            "logical_count": self.logical_count,
            "mode": self.mode,
            "codebook": list(self.codebook),
            "codes": base64.b64encode(self.codes).decode("ascii"),
            "outliers": [item.to_dict() for item in self.outliers],
            "raw_payload": base64.b64encode(self.raw_payload).decode("ascii"),
            "checksum": self.checksum,
            "content_id": self.content_id,
            "layout_id": self.layout_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EncodedBlock":
        block = cls(
            logical_start=int(value["logical_start"]),
            logical_count=int(value["logical_count"]),
            mode=str(value["mode"]),
            codebook=tuple(float(x) for x in value.get("codebook", [])),
            codes=base64.b64decode(value.get("codes", "")),
            outliers=tuple(Outlier(int(x["index"]), float(x["value"])) for x in value.get("outliers", [])),
            raw_payload=base64.b64decode(value.get("raw_payload", "")),
            checksum=str(value["checksum"]),
            content_id=str(value["content_id"]),
            layout_id=str(value["layout_id"]),
        )
        block.verify()
        return block


@dataclass(frozen=True, slots=True)
class EncodedTensor:
    tensor_id: str
    name: str
    layout: TensorLayout
    blocks: tuple[EncodedBlock, ...]
    original_bytes: int
    codec_version: int = 2

    @property
    def physical_bytes(self) -> int:
        return 96 + sum(block.physical_bytes for block in self.blocks)

    @property
    def compression_ratio(self) -> float:
        return self.original_bytes / self.physical_bytes if self.physical_bytes else 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "tensor_id": self.tensor_id,
            "name": self.name,
            "layout": self.layout.to_dict(),
            "blocks": [block.to_dict() for block in self.blocks],
            "original_bytes": self.original_bytes,
            "codec_version": self.codec_version,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EncodedTensor":
        return cls(
            tensor_id=str(value["tensor_id"]),
            name=str(value.get("name", "restored")),
            layout=TensorLayout.from_dict(value["layout"]),
            blocks=tuple(EncodedBlock.from_dict(x) for x in value["blocks"]),
            original_bytes=int(value["original_bytes"]),
            codec_version=int(value.get("codec_version", 1)),
        )
