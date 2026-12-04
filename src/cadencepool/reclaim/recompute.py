from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..tensor import Tensor


@dataclass(frozen=True, slots=True)
class RecomputeRecipe:
    """Replay plan for an evicted activation.

    A recipe may only depend on the retained source activation of the same
    training step (``source_activation_id``) and on operator parameters
    captured by ``replay``. Anything the previous operators produced that
    cannot be replayed this way must stay stored in the pool.
    """

    source_activation_id: str
    operator: str
    replay: Callable[[Tensor], Tensor]
