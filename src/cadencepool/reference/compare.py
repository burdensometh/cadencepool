from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from ..tensor import Tensor


@dataclass(frozen=True, slots=True)
class DifferenceReport:
    count: int
    max_absolute: float
    max_relative: float
    l2_relative: float
    worst_index: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "max_absolute": self.max_absolute,
            "max_relative": self.max_relative,
            "l2_relative": self.l2_relative,
            "worst_index": self.worst_index,
        }


def compare_values(left: Sequence[float], right: Sequence[float]) -> DifferenceReport:
    if len(left) != len(right):
        raise ValueError("comparison inputs have different lengths")
    maximum = 0.0
    maximum_relative = 0.0
    worst: int | None = None
    squared = 0.0
    reference_squared = 0.0
    for index, (expected, actual) in enumerate(zip(left, right)):
        difference = abs(expected - actual)
        relative = difference / max(abs(expected), 1e-12)
        squared += difference * difference
        reference_squared += expected * expected
        if difference > maximum:
            maximum = difference
            worst = index
        maximum_relative = max(maximum_relative, relative)
    l2 = math.sqrt(squared) / max(math.sqrt(reference_squared), 1e-12)
    return DifferenceReport(len(left), maximum, maximum_relative, l2, worst)


def compare_gradients(reference: Tensor, candidate: Tensor) -> DifferenceReport:
    if reference.layout.shape != candidate.layout.shape:
        raise ValueError("gradient shapes differ")
    return compare_values(reference.values, candidate.values)

