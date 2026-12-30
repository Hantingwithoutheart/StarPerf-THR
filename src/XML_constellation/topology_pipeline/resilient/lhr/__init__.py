"""LHR-Adaptive：面向流量加权跳数的局部动态拓扑重连。"""

from .optimizer import (
    HopOptimizationContext,
    HopRewiringResult,
    optimize_adaptive_hop_topology,
    optimize_hop_topology,
    prepare_hop_context,
)

__all__ = [
    "HopOptimizationContext",
    "HopRewiringResult",
    "optimize_adaptive_hop_topology",
    "optimize_hop_topology",
    "prepare_hop_context",
]
