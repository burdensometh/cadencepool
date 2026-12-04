"""Fan-out merge ledger: one shared view, several successors.

The scenario this module implements:

* One forward pass hands the *same* view (a shared-storage :class:`Tensor`,
  often a transpose) to two or more different successors.
* Every successor computes a real contribution (for example a gradient with
  respect to the view) and delivers it through :meth:`FanoutMerge.deliver`.
* The contribution is scattered through the view layout into the base
  tensor's physical coordinates and accumulated.
* Repeated delivery of the same successor with the same identity
  fingerprint is deduplicated (counted once).
* Re-delivery under the same successor identity with a changed layout or
  changed gradient content raises :class:`~cadencepool.errors.ConflictError`.
* Cancelling a successor withdraws exactly its contribution; the other
  successors' contributions and the underlying activations stay usable.
* The merge is JSON-serializable so it survives a snapshot reopen, after
  which :meth:`FanoutMerge.provenance_at` answers which valid successors
  contributed to each physical position.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..errors import ConflictError, LayoutError, PoolStateError
from ..tensor import Storage, Tensor, TensorLayout
from .scatter import (
    content_digest,
    delivery_fingerprint,
    layout_is_plain,
    logical_physical_indices,
    scatter_add,
)

_merge_ids = count(1)


def _new_merge_id() -> str:
    return f"fanout-merge-{next(_merge_ids)}"


@dataclass(frozen=True, slots=True)
class Delivery:
    """One accepted successor submission."""

    successor_id: str
    fingerprint: str
    layout_id: str
    content_digest: str
    values: tuple[float, ...]
    physical_indices: tuple[int, ...]
    sequence: int = 0
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "successor_id": self.successor_id,
            "fingerprint": self.fingerprint,
            "layout_id": self.layout_id,
            "content_digest": self.content_digest,
            "values": list(self.values),
            "physical_indices": list(self.physical_indices),
            "sequence": self.sequence,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Delivery":
        values = tuple(float(x) for x in raw["values"])
        indices = tuple(int(x) for x in raw.get("physical_indices", ()))
        return cls(
            successor_id=str(raw.get("successor_id", raw.get("id", ""))),
            fingerprint=str(raw.get("fingerprint", "")),
            layout_id=str(raw.get("layout_id", "")),
            content_digest=str(raw.get("content_digest", "")),
            values=values,
            physical_indices=indices,
            sequence=int(raw.get("sequence", 0)),
            label=str(raw.get("label", "")),
        )


@dataclass(frozen=True, slots=True)
class DeliveryReceipt:
    """Result of a ``deliver`` call."""

    successor_id: str
    fingerprint: str
    applied: bool
    duplicate: bool
    positions: tuple[int, ...]
    active_successors: tuple[str, ...]
    delivery_sequence: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "successor_id": self.successor_id,
            "fingerprint": self.fingerprint,
            "applied": self.applied,
            "duplicate": self.duplicate,
            "positions": list(self.positions),
            "active_successors": list(self.active_successors),
            "delivery_sequence": self.delivery_sequence,
        }


@dataclass(frozen=True, slots=True)
class MergeResult:
    """Immutable snapshot of a merge's accumulated state."""

    merge_id: str
    physical_values: tuple[float, ...]
    provenance: dict[int, tuple[str, ...]]
    successor_ids: tuple[str, ...]
    cancelled_successors: tuple[str, ...]
    base_shape: tuple[int, ...] | None
    storage_size: int
    duplicate_deliveries: int
    delivery_count: int

    def provenance_at(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance.get(int(physical_index), ())

    def sources(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def to_tensor(self, base: Tensor | None = None, name: str = "fanout.merged") -> Tensor:
        target = base
        if target is not None:
            if len(target.storage.values) != self.storage_size:
                raise LayoutError(
                    f"base storage has {len(target.storage.values)} slots but merge has {self.storage_size}"
                )
            return Tensor(Storage(list(self.physical_values)), target.layout, name)
        shape = self.base_shape or (self.storage_size,)
        return Tensor.from_values(list(self.physical_values), shape, name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "merge_id": self.merge_id,
            "physical_values": list(self.physical_values),
            "provenance": {str(index): list(sources) for index, sources in sorted(self.provenance.items())},
            "successor_ids": list(self.successor_ids),
            "cancelled_successors": list(self.cancelled_successors),
            "base_shape": list(self.base_shape) if self.base_shape is not None else None,
            "storage_size": self.storage_size,
            "duplicate_deliveries": self.duplicate_deliveries,
            "delivery_count": self.delivery_count,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MergeResult":
        provenance = {
            int(key): tuple(str(sid) for sid in sources)
            for key, sources in raw.get("provenance", {}).items()
        }
        base_shape = raw.get("base_shape")
        return cls(
            merge_id=str(raw["merge_id"]),
            physical_values=tuple(float(x) for x in raw.get("physical_values", [])),
            provenance=provenance,
            successor_ids=tuple(str(x) for x in raw.get("successor_ids", [])),
            cancelled_successors=tuple(str(x) for x in raw.get("cancelled_successors", [])),
            base_shape=tuple(int(x) for x in base_shape) if base_shape is not None else None,
            storage_size=int(raw.get("storage_size", 0)),
            duplicate_deliveries=int(raw.get("duplicate_deliveries", 0)),
            delivery_count=int(raw.get("delivery_count", len(raw.get("successor_ids", [])))),
        )


class FanoutMerge:
    """Ledger and scatter accumulator for one shared view fan-out."""

    def __init__(
        self,
        view: Tensor | TensorLayout | None = None,
        base: Tensor | None = None,
        *,
        merge_id: str | None = None,
        storage_size: int | None = None,
        layout: TensorLayout | None = None,
    ) -> None:
        if layout is not None and view is None:
            view = layout
        # Tolerate (base, view) positional order: the shared view is usually
        # the non-plain layout (transpose/reverse/offset) over base storage.
        if isinstance(view, Tensor) and isinstance(base, Tensor):
            view_plain = layout_is_plain(view.layout, len(view.storage.values))
            base_plain = layout_is_plain(base.layout, len(base.storage.values))
            if view_plain and not base_plain:
                view, base = base, view
        view_tensor: Tensor | None = None
        if isinstance(view, Tensor):
            view_tensor = view
            view_layout = view.layout
            view_size = len(view.storage.values)
        elif isinstance(view, TensorLayout):
            view_layout = view
            view_size = view.max_storage_index + 1
        elif view is None:
            raise LayoutError("FanoutMerge requires the shared view (Tensor or TensorLayout)")
        else:  # pragma: no cover - defensive
            raise LayoutError(f"unsupported view specification: {type(view)!r}")

        self.view_tensor = view_tensor
        self._layout = view_layout
        self.base = base
        self._base_layout: TensorLayout | None = base.layout if base is not None else None

        size = storage_size
        if size is None:
            size = view_size
        if base is not None:
            size = max(size, len(base.storage.values))
            if base is not view_tensor and view_tensor is not None:
                # Views normally share storage with their base; sizes agree.
                size = max(size, len(view_tensor.storage.values))
        self._storage_size = int(size)
        if self._layout.max_storage_index >= self._storage_size:
            raise LayoutError("view layout addresses storage beyond the merge accumulator")

        self.merge_id = merge_id or _new_merge_id()
        self._accumulator: list[float] = [0.0] * self._storage_size
        self._deliveries: dict[str, Delivery] = {}
        self._provenance: dict[int, set[str]] = {}
        self._cancelled: list[str] = []
        self.duplicate_count = 0
        self._sequence = 0

    # ------------------------------------------------------------------ props
    @property
    def layout(self) -> TensorLayout:
        return self._layout

    @property
    def storage_size(self) -> int:
        return self._storage_size

    @property
    def merge_id_value(self) -> str:
        return self.merge_id

    @property
    def accumulator(self) -> tuple[float, ...]:
        """Current merged contribution in physical storage order."""
        return tuple(self._accumulator)

    @property
    def merged_values(self) -> tuple[float, ...]:
        return tuple(self._accumulator)

    @property
    def active_successor_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._deliveries))

    @property
    def valid_successors(self) -> tuple[str, ...]:
        """Successors whose contributions are currently merged (not cancelled)."""
        return self.active_successor_ids

    @property
    def successor_ids(self) -> tuple[str, ...]:
        return self.active_successor_ids

    @property
    def cancelled_successor_ids(self) -> tuple[str, ...]:
        return tuple(self._cancelled)

    def __contains__(self, successor_id: object) -> bool:
        return str(successor_id) in self._deliveries

    def __len__(self) -> int:
        return len(self._deliveries)

    # ------------------------------------------------------------- delivery
    @staticmethod
    def _values_and_layout(
        contribution: Tensor | Sequence[float],
        fallback_layout: TensorLayout,
        contribution_layout: TensorLayout | None,
    ) -> tuple[tuple[float, ...], TensorLayout]:
        if isinstance(contribution, Tensor):
            return tuple(contribution.values), contribution.layout
        values = tuple(float(value) for value in contribution)
        return values, contribution_layout or fallback_layout

    def deliver(
        self,
        successor_id: str,
        contribution: Tensor | Sequence[float],
        layout: TensorLayout | None = None,
        *,
        label: str = "",
    ) -> DeliveryReceipt:
        """Accept one successor contribution and scatter it into the base.

        Identical re-delivery from the same id is a deduplicated no-op.  A
        different layout identity or content digest for the same id raises
        :class:`ConflictError`.
        """
        sid = str(successor_id)
        if not sid:
            raise LayoutError("successor id must be non-empty")
        values, contribution_layout = self._values_and_layout(contribution, self._layout, layout)
        if len(values) != self._layout.numel:
            raise LayoutError(
                f"contribution for successor {sid!r} has {len(values)} values; "
                f"the shared view has {self._layout.numel} logical elements"
            )

        layout_id = contribution_layout.identity()
        digest = content_digest(values)
        fingerprint = delivery_fingerprint(layout_id, values)

        existing = self._deliveries.get(sid)
        if existing is not None:
            if existing.fingerprint == fingerprint:
                self.duplicate_count += 1
                return DeliveryReceipt(
                    sid, existing.fingerprint, False, True,
                    existing.physical_indices, self.active_successor_ids, existing.sequence,
                )
            raise ConflictError(
                f"successor {sid!r} already submitted under identity "
                f"{existing.fingerprint[:16]} with layout/content "
                f"{existing.layout_id[:12]}/{existing.content_digest[:12]}; "
                f"new submission is {fingerprint[:16]} with "
                f"{layout_id[:12]}/{digest[:12]} (same successor identity but "
                "layout or gradient content changed)"
            )

        indices = logical_physical_indices(self._layout)
        if len(indices) != len(values):  # pragma: no cover - guarded above
            raise LayoutError("view index count does not match contribution")
        for value, physical_index in zip(values, indices):
            if physical_index < 0 or physical_index >= self._storage_size:
                raise LayoutError(
                    f"physical index {physical_index} outside merge storage of size {self._storage_size}"
                )

        self._sequence += 1
        delivery = Delivery(
            successor_id=sid,
            fingerprint=fingerprint,
            layout_id=layout_id,
            content_digest=digest,
            values=values,
            physical_indices=indices,
            sequence=self._sequence,
            label=label,
        )
        self._deliveries[sid] = delivery
        scatter_add(self._accumulator, self._layout, values)
        for physical_index in indices:
            self._provenance.setdefault(physical_index, set()).add(sid)
        return DeliveryReceipt(
            sid, fingerprint, True, False, indices, self.active_successor_ids, self._sequence
        )

    # Aliases for callers that prefer submission vocabulary.
    submit = deliver
    add = deliver
    add_contribution = deliver
    record_delivery = deliver
    deliver_contribution = deliver

    def cancel(self, successor_id: str) -> bool:
        """Withdraw a successor's contribution. Returns True if it was active."""
        sid = str(successor_id)
        delivery = self._deliveries.pop(sid, None)
        if delivery is None:
            return False
        if sid not in self._cancelled:
            self._cancelled.append(sid)
        self._rebuild()
        return True

    revoke = cancel
    withdraw = cancel
    cancel_successor = cancel
    remove_successor = cancel

    def _rebuild(self) -> None:
        """Recompute accumulator and provenance from active deliveries."""
        self._accumulator = [0.0] * self._storage_size
        self._provenance = {}
        for delivery in self._deliveries.values():
            scatter_add(self._accumulator, self._layout, delivery.values)
            for physical_index in delivery.physical_indices:
                self._provenance.setdefault(physical_index, set()).add(delivery.successor_id)

    # ------------------------------------------------------------- queries
    def provenance_map(self) -> dict[int, tuple[str, ...]]:
        """Physical position -> sorted valid successor ids."""
        return {
            index: tuple(sorted(sources))
            for index, sources in sorted(self._provenance.items())
        }

    def provenance(self) -> dict[int, tuple[str, ...]]:
        return self.provenance_map()

    def provenance_at(self, physical_index: int) -> tuple[str, ...]:
        return tuple(sorted(self._provenance.get(int(physical_index), ())))

    def sources(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def contributors(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def sources_for_position(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def origin(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def provenance_for(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def contributors_at(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def sources_of(self, physical_index: int) -> tuple[str, ...]:
        return self.provenance_at(physical_index)

    def physical_provenance(self) -> dict[int, tuple[str, ...]]:
        return self.provenance_map()

    def successor_positions(self) -> dict[str, tuple[int, ...]]:
        """Inverse provenance: each active successor -> physical indices touched."""
        result: dict[str, list[int]] = {sid: [] for sid in self._deliveries}
        for physical_index, sources in self._provenance.items():
            for sid in sources:
                result.setdefault(sid, []).append(physical_index)
        return {sid: tuple(sorted(indices)) for sid, indices in result.items()}

    def physical_sources(self) -> dict[str, list[str]]:
        """JSON-friendly provenance keyed by decimal physical position."""
        return {str(index): list(sources) for index, sources in self.provenance_map().items()}

    def contribution_values(self, successor_id: str) -> tuple[float, ...] | None:
        delivery = self._deliveries.get(str(successor_id))
        return delivery.values if delivery is not None else None

    def scattered_contribution(self, successor_id: str) -> tuple[float, ...]:
        """The successor's contribution expanded onto the physical vector."""
        sid = str(successor_id)
        vector = [0.0] * self._storage_size
        delivery = self._deliveries.get(sid)
        if delivery is None:
            return tuple(vector)
        for value, index in zip(delivery.values, delivery.physical_indices):
            vector[index] += value
        return tuple(vector)

    def delivery(self, successor_id: str) -> Delivery | None:
        return self._deliveries.get(str(successor_id))

    # -------------------------------------------------------------- merge
    def merge(self) -> MergeResult:
        return MergeResult(
            merge_id=self.merge_id,
            physical_values=tuple(self._accumulator),
            provenance=self.provenance_map(),
            successor_ids=self.active_successor_ids,
            cancelled_successors=tuple(self._cancelled),
            base_shape=self._base_layout.shape if self._base_layout is not None else None,
            storage_size=self._storage_size,
            duplicate_deliveries=self.duplicate_count,
            delivery_count=len(self._deliveries),
        )

    finalize = merge
    finish = merge
    result = merge

    def merged_tensor(self, base: Tensor | None = None, name: str = "fanout.merged") -> Tensor:
        return self.merge().to_tensor(base or self.base, name)

    def report(self) -> dict[str, Any]:
        result = self.merge()
        return {
            "merge_id": result.merge_id,
            "storage_size": result.storage_size,
            "base_shape": list(result.base_shape) if result.base_shape else None,
            "view_layout": self._layout.to_dict(),
            "physical_values": list(result.physical_values),
            "provenance": self.physical_sources(),
            "active_successors": list(result.successor_ids),
            "cancelled_successors": list(result.cancelled_successors),
            "duplicate_deliveries": result.duplicate_deliveries,
            "deliveries": [item.to_dict() for item in self._deliveries.values()],
        }

    # --------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "cadencepool-fanout-merge",
            "version": 1,
            "merge_id": self.merge_id,
            "view_layout": self._layout.to_dict(),
            "base_layout": self._base_layout.to_dict() if self._base_layout is not None else None,
            "storage_size": self._storage_size,
            "accumulator": list(self._accumulator),
            "deliveries": [delivery.to_dict() for delivery in self._deliveries.values()],
            "cancelled": list(self._cancelled),
            "duplicate_count": self.duplicate_count,
            "sequence": self._sequence,
            "provenance": {
                str(index): sorted(sources) for index, sources in self._provenance.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FanoutMerge":
        if not isinstance(raw, dict):
            raise PoolStateError("fanout merge document must be an object")
        layout_raw = raw.get("view_layout", raw.get("layout"))
        if layout_raw is None:
            raise PoolStateError("fanout merge document is missing view_layout")
        view_layout = TensorLayout.from_dict(layout_raw)
        base_layout_raw = raw.get("base_layout")
        base_layout = TensorLayout.from_dict(base_layout_raw) if base_layout_raw else None
        storage_size = int(raw.get("storage_size", view_layout.max_storage_index + 1))

        merge = cls.__new__(cls)
        merge.view_tensor = None
        merge._layout = view_layout
        merge.base = None
        merge._base_layout = base_layout
        merge._storage_size = storage_size
        merge.merge_id = str(raw.get("merge_id", raw.get("id", _new_merge_id())))
        merge._accumulator = [float(x) for x in raw.get("accumulator", raw.get("merged_values", []))]
        if len(merge._accumulator) != storage_size:
            merge._accumulator.extend([0.0] * (storage_size - len(merge._accumulator)))
        merge._deliveries = {}
        for item in raw.get("deliveries", raw.get("submissions", raw.get("contributions", []))):
            delivery = Delivery.from_dict(item)
            if not delivery.physical_indices and len(delivery.values) == view_layout.numel:
                delivery = Delivery(
                    delivery.successor_id, delivery.fingerprint, delivery.layout_id,
                    delivery.content_digest, delivery.values,
                    logical_physical_indices(view_layout), delivery.sequence, delivery.label,
                )
            merge._deliveries[delivery.successor_id] = delivery
        merge._provenance = {}
        provenance_raw = raw.get("provenance", {})
        if isinstance(provenance_raw, dict):
            for key, sources in provenance_raw.items():
                index = int(key)
                merge._provenance[index] = {str(sid) for sid in sources}
        elif isinstance(provenance_raw, list):
            for entry in provenance_raw:
                index = int(entry.get("physical_index", entry.get("index")))
                sources = entry.get("successors", entry.get("sources", entry.get("contributors", [])))
                merge._provenance[index] = {str(sid) for sid in sources}
        merge._cancelled = [str(sid) for sid in raw.get("cancelled", raw.get("cancelled_successors", []))]
        merge.duplicate_count = int(raw.get("duplicate_count", raw.get("duplicate_deliveries", 0)))
        merge._sequence = int(raw.get("sequence", len(merge._deliveries)))
        if not merge._provenance and merge._deliveries:
            merge._rebuild()
        return merge

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "FanoutMerge":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            from ..errors import SnapshotError

            raise SnapshotError(f"cannot read fanout merge: {exc}") from exc
        return cls.from_dict(raw)


class FanoutRegistry:
    """Collection of named :class:`FanoutMerge` ledgers owned by a pool."""

    def __init__(self) -> None:
        self._merges: dict[str, FanoutMerge] = {}

    def create(
        self,
        view: Tensor | TensorLayout | None = None,
        base: Tensor | None = None,
        *,
        merge_id: str | None = None,
        **kwargs: Any,
    ) -> FanoutMerge:
        merge = FanoutMerge(view=view, base=base, merge_id=merge_id, **kwargs)
        self.register(merge)
        return merge

    def register(self, merge: FanoutMerge, *, replace: bool = False) -> FanoutMerge:
        if merge.merge_id in self._merges and not replace:
            raise PoolStateError(f"fanout merge {merge.merge_id!r} is already registered")
        self._merges[merge.merge_id] = merge
        return merge

    def get(self, merge_id: str) -> FanoutMerge:
        try:
            return self._merges[str(merge_id)]
        except KeyError as exc:
            raise PoolStateError(f"unknown fanout merge {merge_id!r}") from exc

    def __getitem__(self, merge_id: str) -> FanoutMerge:
        return self.get(merge_id)

    def __contains__(self, merge_id: object) -> bool:
        return str(merge_id) in self._merges

    def __iter__(self) -> Iterable[str]:
        return iter(self._merges)

    def __len__(self) -> int:
        return len(self._merges)

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._merges))

    def all(self) -> tuple[FanoutMerge, ...]:
        return tuple(self._merges[key] for key in sorted(self._merges))

    def values(self) -> tuple[FanoutMerge, ...]:
        return self.all()

    def items(self) -> tuple[tuple[str, FanoutMerge], ...]:
        return tuple((key, self._merges[key]) for key in sorted(self._merges))

    def to_dict_list(self) -> list[dict[str, Any]]:
        return [merge.to_dict() for merge in self.all()]

    def restore(self, raw_list: Sequence[dict[str, Any]]) -> tuple[FanoutMerge, ...]:
        restored = []
        for raw in raw_list:
            merge = FanoutMerge.from_dict(raw)
            self.register(merge, replace=True)
            restored.append(merge)
        return tuple(restored)


# Descriptive aliases for callers that use merge/fan-out vocabulary.
Merge = FanoutMerge
ContributionMerge = FanoutMerge
SuccessorMerge = FanoutMerge
Fanout = FanoutMerge
FanOut = FanoutMerge
MergeLedger = FanoutMerge
MergeRegistry = FanoutRegistry
FanoutManager = FanoutRegistry


def merge_fanout(
    view: Tensor | TensorLayout,
    deliveries: dict[str, Tensor | Sequence[float]],
    base: Tensor | None = None,
    *,
    merge_id: str | None = None,
) -> FanoutMerge:
    """Functional shortcut: build a merge and deliver ``{successor: contribution}``.

    Deliveries are applied in mapping iteration order; duplicate/conflict
    rules still apply.  Returns the populated :class:`FanoutMerge`.
    """
    merge = FanoutMerge(view=view, base=base, merge_id=merge_id)
    for successor_id, contribution in deliveries.items():
        merge.deliver(str(successor_id), contribution)
    return merge
