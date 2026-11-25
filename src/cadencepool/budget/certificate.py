from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True, slots=True)
class ErrorCertificate:
    max_absolute: float
    max_relative: float
    mean_squared: float
    l2_relative: float
    interval_min: float
    interval_max: float
    sign_flips: int
    finite_count: int

    @classmethod
    def compare(cls, original: Sequence[float], decoded: Sequence[float]) -> "ErrorCertificate":
        if len(original) != len(decoded):
            raise ValueError("error certificate inputs differ in length")
        absolute: list[float] = []
        relative: list[float] = []
        squared = 0.0
        source_squared = 0.0
        sign_flips = 0
        finite_count = 0
        for left, right in zip(original, decoded):
            if not math.isfinite(left) or not math.isfinite(right):
                error = 0.0 if (math.isnan(left) and math.isnan(right)) or left == right else math.inf
            else:
                finite_count += 1
                error = abs(left - right)
                squared += error * error
                source_squared += left * left
                if (left < 0 <= right) or (left > 0 >= right):
                    sign_flips += 1
            absolute.append(error)
            denominator = max(abs(left), 1e-12)
            relative.append(error / denominator)
        mse = squared / max(1, finite_count)
        l2 = math.sqrt(squared) / max(math.sqrt(source_squared), 1e-12)
        return cls(
            max(absolute, default=0.0),
            max(relative, default=0.0),
            mse,
            l2,
            min(decoded, default=0.0),
            max(decoded, default=0.0),
            sign_flips,
            finite_count,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_absolute": self.max_absolute,
            "max_relative": self.max_relative,
            "mean_squared": self.mean_squared,
            "l2_relative": self.l2_relative,
            "interval_min": self.interval_min,
            "interval_max": self.interval_max,
            "sign_flips": self.sign_flips,
            "finite_count": self.finite_count,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "ErrorCertificate":
        return cls(
            float(value["max_absolute"]), float(value["max_relative"]),
            float(value["mean_squared"]), float(value["l2_relative"]),
            float(value["interval_min"]), float(value["interval_max"]),
            int(value["sign_flips"]), int(value["finite_count"]),
        )

