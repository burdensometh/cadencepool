from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from struct import pack
from typing import Callable, Iterable, Sequence

from ..errors import LayoutError
from .layout import TensorLayout


_storage_ids = count(1)
_listener_ids = count(1)

WriteListener = Callable[["Storage", tuple[int, ...]], None]


class StorageValues(list):
    """A fixed-length value list that reports physical writes before mutating.

    Saved activations may alias live storage.  Every value assignment therefore has to
    pass through this object before the underlying list changes, so that a copy-on-write
    snapshot can freeze the old value of exactly the physical positions that are about to
    be overwritten.  Sizes never change: tensor layouts address a fixed storage extent.

    The write protocol is pre-mutation: listeners run before the value list changes and
    may raise to veto, and nothing has been committed at that point, so a rejected write
    leaves both the storage and every listening snapshot untouched.
    """

    __slots__ = ("_storage",)

    def __init__(self, values: Iterable[float], storage: "Storage") -> None:
        super().__init__(float(value) for value in values)
        self._storage = storage

    def _commit(self, indices: Iterable[int], apply: Callable[[], None]) -> None:
        self._storage._perform_write(tuple(sorted(set(indices))), apply)

    @staticmethod
    def _reject_resize() -> None:
        raise LayoutError("storage length is fixed; resizing writes are unsupported")

    def __setitem__(self, key: int | slice, value: float | Iterable[float]) -> None:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            expected = len(range(start, stop, step))
            replacement = [float(item) for item in value]  # type: ignore[arg-type]
            if len(replacement) != expected:
                self._reject_resize()
            self._commit(
                range(start, stop, step),
                lambda: list.__setitem__(self, key, replacement),
            )
            return
        normalized = key if key >= 0 else len(self) + key
        if normalized < 0 or normalized >= len(self):
            raise IndexError("storage index out of range")
        converted = float(value)  # type: ignore[arg-type]
        self._commit((normalized,), lambda: list.__setitem__(self, key, converted))

    def __delitem__(self, key: int | slice) -> None:
        self._reject_resize()

    def append(self, value: float) -> None:
        self._reject_resize()

    def extend(self, values: Iterable[float]) -> None:
        self._reject_resize()

    def insert(self, index: int, value: float) -> None:
        self._reject_resize()

    def pop(self, index: int = -1) -> float:
        self._reject_resize()
        raise AssertionError("unreachable")

    def remove(self, value: float) -> None:
        self._reject_resize()

    def clear(self) -> None:
        self._reject_resize()

    def __iadd__(self, values: Iterable[float]):  # type: ignore[override]
        self._reject_resize()
        raise AssertionError("unreachable")

    def __imul__(self, count_: int):  # type: ignore[override]
        self._reject_resize()
        raise AssertionError("unreachable")

    def reverse(self) -> None:
        # A reorder can change every position, so the conservative physical window is
        # the whole storage.  This is correct but intentionally not a common path.
        self._commit(range(len(self)), lambda: list.reverse(self))

    def sort(self, *, key=None, reverse: bool = False) -> None:
        self._commit(range(len(self)), lambda: list.sort(self, key=key, reverse=reverse))


@dataclass(slots=True, eq=False)
class Storage:
    values: list[float]
    storage_id: str = field(default_factory=lambda: f"storage-{next(_storage_ids)}")
    generation: int = 0
    _listeners: dict[int, WriteListener] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.values, StorageValues) and self.values._storage is not self:
            # Never re-home another storage's value list: its write listeners belong
            # to the storage that owns it.  Copy the payload into a fresh list.
            self.values = StorageValues(list(self.values), self)
        elif not isinstance(self.values, StorageValues):
            self.values = StorageValues(self.values, self)

    def _perform_write(self, indices: tuple[int, ...], apply: Callable[[], None]) -> None:
        if indices:
            # Listeners run before the value list changes so copy-on-write snapshots can
            # capture the save-time values.  A listener may raise to veto the write;
            # nothing has been mutated yet, so the write is all-or-nothing.
            for listener in tuple(self._listeners.values()):
                listener(self, indices)
        apply()
        self.generation += 1

    def add_write_listener(self, listener: WriteListener) -> int:
        listener_id = next(_listener_ids)
        self._listeners[listener_id] = listener
        return listener_id

    def remove_write_listener(self, listener_id: int) -> None:
        self._listeners.pop(listener_id, None)

    @property
    def listener_count(self) -> int:
        return len(self._listeners)

    def mutate(self, index: int, value: float) -> None:
        self.values[index] = value

    def write(self, indices: Sequence[int], values: Sequence[float] | float) -> None:
        """Write several physical positions as one logical operation."""
        if isinstance(values, (int, float)):
            values = [float(values)]
        if len(indices) != len(values):
            raise LayoutError("storage write index/value count differs")
        checked: list[int] = []
        for index in indices:
            normalized = index if index >= 0 else len(self.values) + index
            if normalized < 0 or normalized >= len(self.values):
                raise IndexError(f"storage index {index} out of range")
            checked.append(normalized)
        normalized_values = [float(value) for value in values]

        def apply() -> None:
            for index, value in zip(checked, normalized_values):
                list.__setitem__(self.values, index, value)

        self._perform_write(tuple(sorted(set(checked))), apply)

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

    def _logical_index(self, index: int | Sequence[int]) -> tuple[int, ...]:
        if isinstance(index, int):
            if self.layout.rank != 1:
                raise LayoutError("an integer index is only valid for a rank-one tensor")
            return (index,)
        return tuple(int(part) for part in index)

    def storage_index(self, index: int | Sequence[int]) -> int:
        return self.layout.storage_index(self._logical_index(index))

    def __getitem__(self, index: int | Sequence[int]) -> float:
        return self.storage.values[self.storage_index(index)]

    def __setitem__(self, index: int | Sequence[int], value: float) -> None:
        self.write(index, value)

    def write(self, index: int | Sequence[int], value: float) -> None:
        """Write one logical position; aliases resolve to one physical position."""
        self.storage.write((self.storage_index(index),), (value,))

    def write_many(self, entries: Iterable[tuple[int | Sequence[int], float]]) -> None:
        """Write several logical positions in one physical-overlap-aware operation."""
        physical: list[int] = []
        values: list[float] = []
        for index, value in entries:
            physical.append(self.storage_index(index))
            values.append(value)
        self.storage.write(physical, values)

    def write_flat(self, start: int, values: Sequence[float]) -> None:
        """Write a contiguous logical region starting at a flat logical position."""
        if start < 0 or start + len(values) > self.numel:
            raise LayoutError("logical write region falls outside the tensor")
        entries: list[tuple[tuple[int, ...], float]] = []
        for flat, logical in enumerate(self.layout.logical_indices()):
            if flat < start:
                continue
            if flat >= start + len(values):
                break
            entries.append((logical, values[flat - start]))
        self.write_many(entries)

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
