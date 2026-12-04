"""Shim allowing ``from cadencepool.fanout.registry import FanoutRegistry``."""

from .core import FanoutRegistry, FanoutManager, MergeRegistry

__all__ = ["FanoutRegistry", "MergeRegistry", "FanoutManager"]
