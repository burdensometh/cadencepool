from __future__ import annotations

import base64
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from ..errors import IntegrityError
from ..tensor import TensorLayout


@dataclass(frozen=True, slots=True)
class Outlier:
    index: int
    value: float

    def to_dict(self) -> dict[str, object]:
        return {"index": self.index, "value": self.value}


@dataclass(frozen=True, slots=True)
class EncodedBlock:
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

    @property
    def physical_bytes(self) -> int:
        metadata = 48 + len(self.codebook) * 8 + len(self.outliers) * 12
        return metadata + len(self.codes) + len(self.raw_payload)

    def payload_checksum(self) -> str:
        digest = sha256()
        digest.update(self.mode.encode("ascii"))
        digest.update(self.codes)
        digest.update(self.raw_payload)
        for value in self.codebook:
            digest.update(repr(value).encode("ascii"))
        for outlier in self.outliers:
            digest.update(f"{outlier.index}:{outlier.value!r}".encode("ascii"))
        return digest.hexdigest()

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

