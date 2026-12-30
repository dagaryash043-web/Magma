"""Magma — Native AMD RDNA3/RDNA4 LLM Inference Engine."""

from magma.runtime import AmdRuntime
from magma.engine import MagmaEngine

__all__ = ["AmdRuntime", "MagmaEngine"]
