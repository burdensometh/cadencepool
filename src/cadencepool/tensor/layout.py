from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import prod
from typing import Iterable, Iterator, Sequence

from ..errors import LayoutError


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    stride = 1
    result: list[int] = []
    for size in reversed(tuple(shape)):
        result.append(stride)
        stride *= size
    return tuple(reversed(result))


@dataclass(frozen=True, slots=True)
class TensorLayout:
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int = 0

    def __post_init__(self) -> None:
        if not self.shape:
            raise LayoutError("a scalar must use shape (1,)")
        if len(self.shape) != len(self.strides):
            raise LayoutError("shape and strides have different ranks")
        if any(size <= 0 for size in self.shape):
            raise LayoutError("all dimensions must be positive")
        if self.offset < 0:
            raise LayoutError("storage offset cannot be negative")

    @classmethod
    def contiguous(cls, shape: Sequence[int]) -> "TensorLayout":
        normalized = tuple(int(x) for x in shape)
        return cls(normalized, contiguous_strides(normalized))

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return prod(self.shape)

    @property
    def is_contiguous(self) -> bool:
        return self.strides == contiguous_strides(self.shape)

    @property
    def max_storage_index(self) -> int:
        position = self.offset
        for size, stride in zip(self.shape, self.strides):
            if stride >= 0:
                position += (size - 1) * stride
        return position

    @property
    def min_storage_index(self) -> int:
        position = self.offset
        for size, stride in zip(self.shape, self.strides):
            if stride < 0:
                position += (size - 1) * stride
        return position

    def validate_storage_size(self, storage_size: int) -> None:
        if self.min_storage_index < 0 or self.max_storage_index >= storage_size:
            raise LayoutError(
                f"layout addresses [{self.min_storage_index}, {self.max_storage_index}] "
                f"outside storage of {storage_size} values"
            )

    def logical_indices(self) -> Iterator[tuple[int, ...]]:
        current = [0] * self.rank
        for _ in range(self.numel):
            yield tuple(current)
            for axis in range(self.rank - 1, -1, -1):
                current[axis] += 1
                if current[axis] < self.shape[axis]:
                    break
                current[axis] = 0

    def storage_index(self, index: Sequence[int]) -> int:
        if len(index) != self.rank:
            raise LayoutError("index rank does not match tensor rank")
        result = self.offset
        for axis, (part, size, stride) in enumerate(zip(index, self.shape, self.strides)):
            if part < 0 or part >= size:
                raise LayoutError(f"index {part} is outside axis {axis} of size {size}")
            result += part * stride
        return result

    def logical_storage_indices(self) -> Iterator[int]:
        for index in self.logical_indices():
            yield self.storage_index(index)

    def transpose(self, left: int, right: int) -> "TensorLayout":
        rank = self.rank
        left %= rank
        right %= rank
        shape = list(self.shape)
        strides = list(self.strides)
        shape[left], shape[right] = shape[right], shape[left]
        strides[left], strides[right] = strides[right], strides[left]
        return TensorLayout(tuple(shape), tuple(strides), self.offset)

    def reverse(self, axis: int) -> "TensorLayout":
        axis %= self.rank
        strides = list(self.strides)
        offset = self.offset + (self.shape[axis] - 1) * strides[axis]
        strides[axis] = -strides[axis]
        return TensorLayout(self.shape, tuple(strides), offset)

    def identity(self) -> str:
        raw = f"{self.shape}|{self.strides}|{self.offset}".encode("ascii")
        return sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {"shape": list(self.shape), "strides": list(self.strides), "offset": self.offset}

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "TensorLayout":
        return cls(
            tuple(int(x) for x in value["shape"]),
            tuple(int(x) for x in value["strides"]),
            int(value.get("offset", 0)),
        )

