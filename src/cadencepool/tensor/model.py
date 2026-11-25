from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from struct import pack
from typing import Iterable, Sequence

from ..errors import LayoutError
from .layout import TensorLayout


_storage_ids = count(1)


@dataclass(slots=True)
class Storage:
    values: list[float]
    storage_id: str = field(default_factory=lambda: f"storage-{next(_storage_ids)}")
    generation: int = 0

    def mutate(self, index: int, value: float) -> None:
        self.values[index] = float(value)
        self.generation += 1

    @property
    def physical_bytes(self) -> int:
        return len(self.values) * 8


@dataclass(slots=True)
class Tensor:
    storage: Storage
    layout: TensorLayout
    name: str = "tensor"

    def __post_init__(self) -> None:
        self.layout.validate_storage_size(len(self.storage.values))

    @classmethod
    def from_values(
        cls, values: Iterable[float], shape: Sequence[int] | None = None, name: str = "tensor"
    ) -> "Tensor":
        data = [float(x) for x in values]
        target_shape = tuple(shape) if shape is not None else (len(data),)
        layout = TensorLayout.contiguous(target_shape)
        if layout.numel != len(data):
            raise LayoutError("shape does not match value count")
        return cls(Storage(data), layout, name)

    @property
    def values(self) -> list[float]:
        return [self.storage.values[index] for index in self.layout.logical_storage_indices()]

    @property
    def numel(self) -> int:
        return self.layout.numel

    def view(self, layout: TensorLayout, name: str | None = None) -> "Tensor":
        return Tensor(self.storage, layout, name or f"{self.name}.view")

    def transpose(self, left: int = 0, right: int = 1, name: str | None = None) -> "Tensor":
        return self.view(self.layout.transpose(left, right), name or f"{self.name}.T")

    def reverse(self, axis: int, name: str | None = None) -> "Tensor":
        return self.view(self.layout.reverse(axis), name or f"{self.name}.reverse")

    def clone_contiguous(self, name: str | None = None) -> "Tensor":
        return Tensor.from_values(self.values, self.layout.shape, name or f"{self.name}.clone")

    def content_digest(self) -> str:
        digest = sha256()
        for value in self.values:
            digest.update(pack("!d", value))
        return digest.hexdigest()

    def storage_digest(self) -> str:
        digest = sha256()
        digest.update(self.storage.storage_id.encode("utf-8"))
        digest.update(str(self.storage.generation).encode("ascii"))
        digest.update(self.layout.identity().encode("ascii"))
        return digest.hexdigest()

    def with_logical_values(self, values: Sequence[float], name: str | None = None) -> "Tensor":
        if len(values) != self.numel:
            raise LayoutError("replacement value count differs from tensor size")
        return Tensor.from_values(values, self.layout.shape, name or self.name)

